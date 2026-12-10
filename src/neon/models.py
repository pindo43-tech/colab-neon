"""Model registry.

The Qwen4 GGUF filenames/sizes below were resolved from the real Hugging Face
API on 2026-12-10 (``/api/models/<repo>/tree/main?recursive=true``) and are
stored as an offline snapshot so planning works without network.  ``refresh``
re-queries the live API and keeps the snapshot honest over time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .fetch import FetchError, hf_tree

GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
BASE_REPO = "Qwen/Qwen4-35B-A3B"
FP8_REPO = "Qwen/Qwen4-35B-A3B-FP8"
HF_BASE = "https://huggingface.co"

# Ordered best -> smallest.  ``Q3_XXS`` maps to the repo's UD-IQ3_XXS build:
# the UD-Q3_XXS directory exists in the repo but contains no weights.
QUANT_PRIORITY: tuple[str, ...] = (
    "Q6_K_XL",
    "Q5_K_M",
    "Q4_K_XL",
    "Q4_K_M",
    "Q3_K_XL",
    "Q3_XXS",
)

# Candidate repo directories per rung (first one that has weights wins).
RUNG_DIRS: dict[str, tuple[str, ...]] = {
    "Q6_K_XL": ("UD-Q6_K_XL",),
    "Q5_K_M": ("UD-Q5_K_M",),
    "Q4_K_XL": ("UD-Q4_K_XL",),
    "Q4_K_M": ("UD-Q4_K_M",),
    "Q3_K_XL": ("UD-Q3_K_XL",),
    "Q3_XXS": ("UD-IQ3_XXS", "UD-Q3_XXS"),
}


@dataclass(frozen=True)
class Quant:
    """One GGUF quant of the model (possibly split into shards)."""

    name: str  # "Q4_K_M" (plan/UI label)
    dir: str  # "UD-Q4_K_M" (repo directory)
    files: tuple[str, ...]  # repo-relative paths
    sha256: tuple[Optional[str], ...]  # LFS oids, when available
    sizes: tuple[int, ...]  # exact bytes per shard
    total_bytes: int

    @property
    def size_gb(self) -> float:
        return self.total_bytes / 1e9

    @property
    def primary(self) -> str:
        # llama.cpp loads the remaining shards from the first shard's directory.
        return self.files[0]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "dir": self.dir,
            "files": list(self.files),
            "sizes": list(self.sizes),
            "total_bytes": self.total_bytes,
            "size_gb": round(self.size_gb, 2),
        }


def _quant(
    name: str,
    directory: str,
    shards: tuple[tuple[str, int, str], ...],
) -> Quant:
    files = tuple(shard[0] for shard in shards)
    return Quant(
        name=name,
        dir=directory,
        files=files,
        sha256=tuple(shard[2] for shard in shards),
        sizes=tuple(shard[1] for shard in shards),
        total_bytes=sum(shard[1] for shard in shards),
    )


QUANTS: dict[str, Quant] = {
    spec.name: spec
    for spec in (
        _quant(
            "Q6_K_XL",
            "UD-Q6_K_XL",
            (
                (
                    "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf",
                    30_450_999_392,
                    "106ea147064cf7844dd3c078c294542cdf71280bb71cd9fed33a3cfebbf41f33",
                ),
                (
                    "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",
                    21_760_487_616,
                    "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
                ),
            ),
        ),
        _quant(
            "Q5_K_M",
            "UD-Q5_K_M",
            (
                (
                    "UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf",
                    27_017_822_816,
                    "c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d",
                ),
                (
                    "UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf",
                    15_360_344_256,
                    "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e",
                ),
            ),
        ),
        _quant(
            "Q4_K_XL",
            "UD-Q4_K_XL",
            (
                (
                    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                    24_719_106_144,
                    "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6",
                ),
                (
                    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                    11_520_258_240,
                    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                ),
            ),
        ),
        _quant(
            "Q4_K_M",
            "UD-Q4_K_M",
            (
                (
                    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                    23_664_328_800,
                    "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
                ),
                (
                    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                    11_520_258_240,
                    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                ),
            ),
        ),
        _quant(
            "Q3_K_XL",
            "UD-Q3_K_XL",
            (
                (
                    "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
                    19_360_743_520,
                    "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810",
                ),
                (
                    "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
                    11_520_258_240,
                    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                ),
            ),
        ),
        _quant(
            "Q3_XXS",
            "UD-IQ3_XXS",
            (
                (
                    "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
                    17_214_963_808,
                    "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30",
                ),
                (
                    "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
                    11_520_258_240,
                    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                ),
            ),
        ),
    )
}


@dataclass(frozen=True)
class Model:
    """A supported model family."""

    key: str
    repo: str
    gguf_repo: str
    fp8_repo: str
    vision: bool
    mmproj: Optional[str]
    mmproj_bytes: int
    n_layers: int
    kv_heads: int
    head_dim: int
    full_attn_layers: int
    ctx_max: int
    params_total: str = "35B"
    params_active: str = "3B"
    mmproj_sha256: Optional[str] = None  # LFS oid of the vision projector

    def kv_gb(self, ctx: int, *, bytes_per_element: int = 2, overhead: float = 1.25) -> float:
        """Estimate KV-cache size for ``ctx`` tokens.

        Qwen4-35B-A3B is a hybrid model: only 10 of its 40 layers keep a
        full-attention KV cache (2 KV heads, head_dim 256), so this is tiny.
        """
        tokens = max(int(ctx), 0)
        per_token = 2 * self.kv_heads * self.head_dim * bytes_per_element * self.full_attn_layers
        return per_token * tokens * overhead / 1e9

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "repo": self.repo,
            "gguf_repo": self.gguf_repo,
            "fp8_repo": self.fp8_repo,
            "vision": self.vision,
            "mmproj": self.mmproj,
            "mmproj_sha256": self.mmproj_sha256,
            "n_layers": self.n_layers,
            "ctx_max": self.ctx_max,
        }


QWEN4 = Model(
    key="qwen4-35b-a3b",
    repo=BASE_REPO,
    gguf_repo=GGUF_REPO,
    fp8_repo=FP8_REPO,
    vision=True,
    mmproj="mmproj-BF16.gguf",
    mmproj_bytes=902_822_144,
    n_layers=40,
    kv_heads=2,
    head_dim=256,
    full_attn_layers=10,
    ctx_max=32768,
    mmproj_sha256="db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e",
)

MODELS: dict[str, Model] = {QWEN4.key: QWEN4}


def get_model(name: Optional[str] = None) -> Model:
    """Resolve a model by key, repo id, or the default."""
    if not name or name in ("auto", "default"):
        return QWEN4
    key = name.strip()
    if key in MODELS:
        return MODELS[key]
    for model in MODELS.values():
        if key in (model.repo, model.gguf_repo, model.fp8_repo):
            return model
    raise KeyError(f"unknown model {key!r}; known models: {', '.join(MODELS)}")


def quant_specs() -> dict[str, Quant]:
    """All rungs in best -> smallest order."""
    return {name: QUANTS[name] for name in QUANT_PRIORITY}


def normalize_quant(name: str) -> str:
    label = name.strip()
    if label.startswith("UD-"):
        label = label[3:]
    if label == "IQ3_XXS":
        return "Q3_XXS"
    return label


def get_quant(name: str) -> Quant:
    label = normalize_quant(name)
    if label in QUANTS:
        return QUANTS[label]
    for spec in QUANTS.values():
        if name.strip() == spec.dir:
            return spec
    raise KeyError(f"unknown quant {name!r}; known: {', '.join(QUANT_PRIORITY)}")


def local_quant_paths(state_dir: Path, quant: Quant) -> list[Path]:
    root = Path(state_dir) / "models"
    return [root / path for path in quant.files]


def primary_path(state_dir: Path, quant: Quant) -> Path:
    return Path(state_dir) / "models" / quant.primary


def has_weights(state_dir: Path, quant: Quant) -> bool:
    return all(path.exists() for path in local_quant_paths(state_dir, quant))


def refresh_gguf(
    repo: str = GGUF_REPO,
    *,
    token: Optional[str] = None,
    timeout: float = 30.0,
) -> dict[str, Quant]:
    """Re-resolve quant files/sizes from the live HF tree API."""
    tree = hf_tree(repo, token=token, timeout=timeout)
    by_dir: dict[str, list[dict]] = {}
    for entry in tree:
        if entry.get("type") != "file":
            continue
        path = entry.get("path", "")
        if not path.endswith(".gguf") or "/" not in path:
            continue
        by_dir.setdefault(path.split("/", 1)[0], []).append(entry)

    resolved: dict[str, Quant] = {}
    for rung in QUANT_PRIORITY:
        for directory in RUNG_DIRS[rung]:
            entries = by_dir.get(directory)
            if not entries:
                continue
            ordered = sorted(entries, key=lambda e: e["path"])
            shards = tuple(
                (e["path"], int(e.get("size") or 0), (e.get("lfs") or {}).get("oid"))
                for e in ordered
            )
            resolved[rung] = _quant(rung, directory, shards)
            break
    if not resolved:
        raise FetchError(f"no GGUF quants found in {repo}")
    QUANTS.update(resolved)
    return resolved


def refresh_registry(*, token: Optional[str] = None) -> dict[str, Quant]:
    return refresh_gguf(token=token)


# Image-model placeholders from telemetry; no inference code is wired yet.
# The pack pipeline (neon.pipelines.image) consumes these names but only runs
# callables supplied by the caller, so nothing heavy is imported here.
IMAGE_MODELS: dict[str, dict] = {
    "sdxl-base-1.0": {
        "repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "kind": "image",
        "status": "placeholder",
        "note": "not wired; reserved for the 01..N image pack pipeline",
    },
    "flux.1-dev": {
        "repo": "black-forest-labs/FLUX.1-dev",
        "kind": "image",
        "status": "placeholder",
        "note": "not wired; reserved for the 01..N image pack pipeline",
    },
}
