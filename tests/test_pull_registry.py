"""Runtime GGUF resolution: real trees, real repos, repo-specific mmproj."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from neon import pull
from neon.gguf_registry import (
    ATOMIC,
    GATED,
    ISTA,
    SC117,
    fallback_for,
    tier_for_hardware,
)
from neon.pull import (
    resolve_local_mmproj,
    resolve_local_paths,
    resolve_pull,
    verify_total,
    write_manifest,
)

AD_PREFIX = "Qwen4-35B-A3B-Uncensored-AD-IQ3_S"
UD_PREFIX = "Qwen4-35B-A3B-abliterated-UD-Q4_K_XL"
UD_IQ4 = "Qwen4-35B-A3B-abliterated-UD-IQ4_XS"

ATOMIC_TREE = [
    {"type": "file", "path": f"AD-IQ3_S/{AD_PREFIX}-00001-of-00002.gguf", "size": 19_570_000_000},
    {"type": "file", "path": f"AD-IQ3_S/{AD_PREFIX}-00002-of-00002.gguf", "size": 11_520_000_000},
    {"type": "file", "path": "AD-IQ4_XS/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf", "size": 22_630_000_000},
    {"type": "file", "path": "AD-IQ4_XS/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf", "size": 12_800_000_000},
    {"type": "file", "path": "mmproj-Qwen4-35B-A3B-BF16.gguf", "size": 902_822_144},
    {"type": "file", "path": "README.md", "size": 1200},
]

SC117_TREE = [
    {"type": "file", "path": f"UD-IQ4_XS/{UD_IQ4}-00001-of-00002.gguf", "size": 20_520_000_000},
    {"type": "file", "path": f"UD-IQ4_XS/{UD_IQ4}-00002-of-00002.gguf", "size": 11_520_000_000},
    {"type": "file", "path": f"UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf", "size": 23_660_000_000},
    {"type": "file", "path": f"UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf", "size": 11_520_000_000},
    {"type": "file", "path": f"UD-Q4_K_XL/{UD_PREFIX}-00001-of-00002.gguf", "size": 24_720_000_000},
    {"type": "file", "path": f"UD-Q4_K_XL/{UD_PREFIX}-00002-of-00002.gguf", "size": 11_520_000_000},
    {"type": "file", "path": "mmproj-BF16.gguf", "size": 902_822_144},
    {"type": "file", "path": "mtp_patch/UD-Qwen4-mtp.bin", "size": 590_000_000},
]

TREES = {ATOMIC: ATOMIC_TREE, SC117: SC117_TREE}


def fake_tree(repo: str):
    return TREES[repo]


def test_fallback_for_tier_is_uncensored_and_never_unsloth():
    forty = fallback_for("A100_40")
    assert forty["repo"] == ATOMIC
    assert forty["quant"] == "AD-IQ3_S"
    assert "unsloth" not in forty["repo"]
    for tier in ("A100_80", "G4"):
        selected = fallback_for(tier)
        assert selected["repo"] == SC117
        assert selected["quant"] == "UD-Q4_K_XL"


def test_resolve_40_tier_uses_atomic_ad_iq3_s_from_the_tree():
    resolved = resolve_pull(tier="A100_40", tree=ATOMIC_TREE)
    assert resolved.repo == ATOMIC
    assert resolved.quant == "AD-IQ3_S"
    assert resolved.directory == "AD-IQ3_S"
    assert resolved.files == (
        f"AD-IQ3_S/{AD_PREFIX}-00001-of-00002.gguf",
        f"AD-IQ3_S/{AD_PREFIX}-00002-of-00002.gguf",
    )
    assert resolved.sizes == (19_570_000_000, 11_520_000_000)
    assert resolved.primary.endswith("-00001-of-00002.gguf")
    assert resolved.mmproj == "mmproj-Qwen4-35B-A3B-BF16.gguf"
    assert resolved.mmproj_size == 902_822_144


@pytest.mark.parametrize("tier", ["A100_80", "G4"])
def test_resolve_80_and_g4_use_sc117_ud_q4_k_xl(tier):
    resolved = resolve_pull(tier=tier, tree=SC117_TREE)
    assert resolved.repo == SC117
    assert resolved.quant == "UD-Q4_K_XL"
    assert resolved.files[0].startswith("UD-Q4_K_XL/")
    assert resolved.total_bytes == 36_240_000_000
    assert resolved.mmproj == "mmproj-BF16.gguf"


def test_mmproj_filename_is_repo_specific_from_the_tree():
    atomic = resolve_pull(tier="A100_40", tree=ATOMIC_TREE)
    sc117 = resolve_pull(tier="A100_80", tree=SC117_TREE)
    assert atomic.mmproj != sc117.mmproj
    assert atomic.mmproj == "mmproj-Qwen4-35B-A3B-BF16.gguf"
    assert sc117.mmproj == "mmproj-BF16.gguf"


def test_mmproj_none_and_explicit_missing_filename():
    resolved = resolve_pull(tier="A100_40", tree=ATOMIC_TREE, mmproj="none")
    assert resolved.mmproj is None
    with pytest.raises(ValueError, match="not present"):
        resolve_pull(tier="A100_40", tree=ATOMIC_TREE, mmproj="mmproj-BF16.gguf")


def test_ista_incomplete_and_os_software_gated_are_rejected_before_http():
    def exploding_tree(repo: str):
        raise AssertionError("must not fetch a rejected repo")

    with pytest.raises(ValueError, match="incomplete"):
        resolve_pull(ISTA, tree_fn=exploding_tree)
    with pytest.raises(ValueError, match="401"):
        resolve_pull(GATED, tree_fn=exploding_tree)


def test_missing_shard_two_is_incomplete():
    broken = [ATOMIC_TREE[0], ATOMIC_TREE[4]]
    with pytest.raises(ValueError, match="incomplete"):
        resolve_pull(tier="A100_40", tree=broken)


def test_tree_total_is_checked_against_registry_metadata():
    wrong = [dict(entry) for entry in ATOMIC_TREE]
    wrong[0] = dict(wrong[0], size=12_000_000_000)  # 23.5 GB vs 31.09 GB metadata
    with pytest.raises(ValueError, match="differs from registry metadata"):
        resolve_pull(tier="A100_40", tree=wrong)


def test_default_http_layer_is_used_when_no_tree_is_injected(monkeypatch):
    calls = []

    def spy(repo: str):
        calls.append(repo)
        return TREES[repo]

    monkeypatch.setattr(pull, "hf_tree", spy)
    resolved = resolve_pull(tier="A100_40")
    assert calls == [ATOMIC]
    assert resolved.quant == "AD-IQ3_S"


def test_explicit_repo_and_quant_resolve_from_tree():
    resolved = resolve_pull(ATOMIC, quant="AD-IQ4_XS", tree=ATOMIC_TREE)
    assert resolved.quant == "AD-IQ4_XS"
    assert resolved.files[0].endswith("-00001-of-00002.gguf")
    with pytest.raises(ValueError, match="not in"):
        resolve_pull(ATOMIC, quant="BOGUS", tree=ATOMIC_TREE)


def test_tier_detection_from_hardware():
    assert tier_for_hardware(SimpleNamespace(name="NVIDIA A100-SXM4-40GB", vram_gb=40.0)) == "A100_40"
    assert tier_for_hardware(SimpleNamespace(name="NVIDIA A100-SXM4-80GB", vram_gb=80.0)) == "A100_80"
    assert tier_for_hardware(SimpleNamespace(name="NVIDIA RTX PRO 6000 Blackwell", vram_gb=96.0)) == "G4"


def test_verify_total_and_manifest_roundtrip(tmp_path: Path):
    resolved = resolve_pull(tier="A100_40", tree=ATOMIC_TREE)
    verify_total(resolved, resolved.total_bytes)
    with pytest.raises(Exception, match="tree metadata"):
        verify_total(resolved, resolved.total_bytes - 1)

    models = tmp_path / "models"
    for path, size in zip(resolved.files, resolved.sizes):
        target = models / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * 16)
    (models / resolved.mmproj).write_bytes(b"m" * 16)
    manifest_file = write_manifest(tmp_path, resolved)
    manifest = json.loads(manifest_file.read_text())
    assert manifest["repo"] == ATOMIC
    assert resolve_local_paths(tmp_path, manifest)[0].name.endswith("-00001-of-00002.gguf")
    assert resolve_local_mmproj(tmp_path, manifest) == models / resolved.mmproj
