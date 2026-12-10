"""Corrected GGUF mirror registry: real repos, real sizes, dynamic mmproj."""

from __future__ import annotations

import pytest

from neon.gguf_registry import (
    ATOMIC,
    GATED,
    GGUF_REPOS,
    ISTA,
    SC117,
    assert_usable,
    fallback_candidates,
    pick_mmproj,
    resolve_mmproj_from_tree,
)


def test_a100_40_primary_then_alt_with_real_sizes():
    candidates = fallback_candidates("A100_40")
    assert [c["repo"] for c in candidates] == [ATOMIC, SC117]
    assert candidates[0]["quant"] == "AD-IQ3_S"
    assert candidates[0]["size_gb"] == pytest.approx(31.09, abs=0.01)
    assert candidates[0]["mmproj"] == "mmproj-Qwen4-35B-A3B-BF16.gguf"
    assert candidates[1]["quant"] == "UD-IQ4_XS"
    assert candidates[1]["size_gb"] == pytest.approx(32.04, abs=0.01)
    assert candidates[1]["mmproj"] == "mmproj-BF16.gguf"


def test_a100_80_and_g4_use_ud_q4_k_xl():
    for tier in ("A100_80", "G4"):
        selected = fallback_candidates(tier)[0]
        assert selected["repo"] == SC117
        assert selected["quant"] == "UD-Q4_K_XL"
        assert selected["size_gb"] == pytest.approx(36.24, abs=0.02)
        assert selected["complete"] is True


def test_mmproj_filename_is_resolved_per_repo_not_hardcoded():
    assert GGUF_REPOS[ATOMIC].mmproj != GGUF_REPOS[SC117].mmproj
    tree = [
        {"type": "file", "path": "mmproj-Qwen4-35B-A3B-BF16.gguf"},
        {"type": "file", "path": "AD-IQ3_S/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf"},
    ]
    assert pick_mmproj([entry["path"] for entry in tree]) == "mmproj-Qwen4-35B-A3B-BF16.gguf"
    assert resolve_mmproj_from_tree(ATOMIC, tree) == "mmproj-Qwen4-35B-A3B-BF16.gguf"
    assert pick_mmproj(["README.md"]) is None


def test_ista_is_incomplete_and_never_primary():
    repo = GGUF_REPOS[ISTA]
    assert repo.complete is False
    assert repo.quants["GSQ-RCO-IQ3_S"].complete is False
    for tier in ("A100_40", "A100_80", "G4"):
        assert all(candidate["repo"] != ISTA for candidate in fallback_candidates(tier))
    with pytest.raises(ValueError, match="incomplete"):
        assert_usable(ISTA)


def test_gated_repo_cannot_be_used():
    with pytest.raises(ValueError, match="gated"):
        assert_usable(GATED)
    assert GATED not in GGUF_REPOS
