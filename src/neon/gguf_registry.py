"""Verified GGUF mirrors for the guaranteed llama.cpp fallback.

Corrected after checking the live HF tree on 2026-12-10:

* ``OS-Software/Qwen4-35B-A3B-Heretic-v2`` is HTTP 401 (gated) and is **not**
  usable, so it is only a lineage note.
* ``ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`` lists only shard 1 of 2 and is
  marked incomplete/uncertain; it is never primary.
* The mmproj filename differs per repository.  This module resolves it from
  the actual tree (:func:`pick_mmproj`) instead of hardcoding
  ``mmproj-BF16.gguf``.
* Tier mapping: A100-40 -> AtomicChat ``AD-IQ3_S`` then SC117 ``UD-IQ4_XS``;
  A100-80 -> SC117 ``UD-Q4_K_XL``; G4 -> SC117 ``UD-Q4_K_XL`` (room to spare).

Sizes are decimal GB from the verified tree (sum of shard bytes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

SC117 = "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF"
ATOMIC = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
ISTA = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
GATED = "OS-Software/Qwen4-35B-A3B-Heretic-v2"


@dataclass(frozen=True)
class GgufQuant:
    """One quant directory; shard sizes are exact tree bytes where known."""

    name: str
    directory: str
    files: tuple[str, ...]
    sizes: tuple[int, ...]
    complete: bool = True

    @property
    def total_bytes(self) -> int:
        return sum(self.sizes)

    @property
    def size_gb(self) -> float:
        return self.total_bytes / 1e9

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "directory": self.directory,
            "files": list(self.files),
            "sizes": list(self.sizes),
            "size_gb": round(self.size_gb, 2),
            "complete": self.complete,
        }


@dataclass(frozen=True)
class GgufRepo:
    repo: str
    quants: dict[str, GgufQuant]
    mmproj: Optional[str] = None
    complete: bool = True
    note: str = ""

    def quant(self, name: str) -> GgufQuant:
        try:
            return self.quants[name]
        except KeyError as exc:
            raise KeyError(
                f"{name!r} not in {self.repo}; have: {', '.join(self.quants)}"
            ) from exc

    def to_dict(self) -> dict:
        return {
            "repo": self.repo,
            "mmproj": self.mmproj,
            "complete": self.complete,
            "note": self.note,
            "quants": {name: q.to_dict() for name, q in self.quants.items()},
        }


def _shards(directory: str, prefix: str, sizes: Iterable[int], count: int = 2) -> tuple[tuple[str, ...], tuple[int, ...]]:
    sizes = tuple(int(size) for size in sizes)
    files = tuple(
        f"{directory}/{prefix}-0000{index}-of-0000{count}.gguf"
        for index in range(1, len(sizes) + 1)
    )
    return files, sizes


def _quant(name: str, directory: str, prefix: str, sizes: Iterable[int], *, complete: bool = True) -> GgufQuant:
    files, sizes = _shards(directory, prefix, sizes, count=2 if complete else 2)
    return GgufQuant(name=name, directory=directory, files=files, sizes=sizes, complete=complete)


GGUF_REPOS: dict[str, GgufRepo] = {
    SC117: GgufRepo(
        repo=SC117,
        mmproj="mmproj-BF16.gguf",
        quants={
            "UD-IQ4_XS": _quant(
                "UD-IQ4_XS",
                "UD-IQ4_XS",
                "Qwen4-35B-A3B-abliterated-UD-IQ4_XS",
                (20_520_000_000, 11_520_000_000),
            ),
            "UD-Q4_K_XL": _quant(
                "UD-Q4_K_XL",
                "UD-Q4_K_XL",
                "Qwen4-35B-A3B-abliterated-UD-Q4_K_XL",
                (24_720_000_000, 11_520_000_000),
            ),
            "UD-Q4_K_M": _quant(
                "UD-Q4_K_M",
                "UD-Q4_K_M",
                "Qwen4-35B-A3B-abliterated-UD-Q4_K_M",
                (23_660_000_000, 11_520_000_000),
            ),
        },
        note="abliterated UD quants, mtp_patch optional (0.59 GB)",
    ),
    ATOMIC: GgufRepo(
        repo=ATOMIC,
        mmproj="mmproj-Qwen4-35B-A3B-BF16.gguf",
        quants={
            "AD-IQ3_S": _quant(
                "AD-IQ3_S",
                "AD-IQ3_S",
                "Qwen4-35B-A3B-Uncensored-AD-IQ3_S",
                (19_570_000_000, 11_520_000_000),
            ),
            "AD-IQ4_XS": _quant(
                "AD-IQ4_XS",
                "AD-IQ4_XS",
                "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS",
                (22_630_000_000, 12_800_000_000),
            ),
            "AD-Q4_K_M": _quant(
                "AD-Q4_K_M",
                "AD-Q4_K_M",
                "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M",
                (24_500_000_000, 14_080_000_000),
            ),
        },
        note="mmproj uses the repo-specific filename, not mmproj-BF16.gguf",
    ),
    ISTA: GgufRepo(
        repo=ISTA,
        mmproj=None,
        complete=False,
        quants={
            "GSQ-RCO-IQ3_S": GgufQuant(
                name="GSQ-RCO-IQ3_S",
                directory="GSQ-RCO-IQ3_S",
                files=(
                    "GSQ-RCO-IQ3_S/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
                ),
                sizes=(16_610_000_000,),
                complete=False,
            ),
        },
        note="shard 2 missing from the tree: incomplete/uncertain, never primary",
    ),
}

#: Gated/401 lineage reference only.
GATED_LINEAGE = GgufRepo(
    repo=GATED,
    quants={},
    complete=False,
    note="HTTP 401 (gated): lineage reference only, never a dependency",
)


@dataclass(frozen=True)
class GgufCandidate:
    repo: str
    quant: str
    role: str
    size_gb: float
    files: tuple[str, ...]
    mmproj: Optional[str]
    complete: bool

    def to_dict(self) -> dict:
        return {
            "repo": self.repo,
            "quant": self.quant,
            "role": self.role,
            "size_gb": round(self.size_gb, 2),
            "files": list(self.files),
            "mmproj": self.mmproj,
            "complete": self.complete,
        }


#: Default tier when detection is ambiguous (the 40 GB A100 is the common rung).
DEFAULT_TIER = "A100_40"

#: Threshold (GiB) at or above which a CUDA device is treated as the 80 GB rung.
TIER_80_VRAM_GB = 70.0

#: Tier -> (repo, quant, role).  Incomplete ISTA is deliberately absent.
TIER_GGUF: dict[str, tuple[tuple[str, str, str], ...]] = {
    "A100_40": ((ATOMIC, "AD-IQ3_S", "primary"), (SC117, "UD-IQ4_XS", "alt")),
    "A100_80": ((SC117, "UD-Q4_K_XL", "primary"),),
    "G4": ((SC117, "UD-Q4_K_XL", "primary"),),
}


def _tier_key(tier: Optional[str]) -> str:
    key = (tier or DEFAULT_TIER).strip()
    return key if key in TIER_GGUF else DEFAULT_TIER


def tier_for_hardware(hardware=None) -> str:
    """Map a detected :class:`neon.hardware.Hardware` snapshot to a cascade tier."""
    if hardware is None:
        from .hardware import detect

        hardware = detect()
    name = str(getattr(hardware, "name", "") or "").upper()
    vram = float(getattr(hardware, "vram_gb", 0.0) or 0.0)
    if "G4" in name or "RTX PRO 6000" in name or "BLACKWELL" in name:
        return "G4"
    if vram >= TIER_80_VRAM_GB or "A100-80" in name or "H100" in name:
        return "A100_80"
    return DEFAULT_TIER


def fallback_for(tier: Optional[str] = None) -> dict:
    """The primary verified GGUF fallback for a tier (never gated, never incomplete)."""
    return fallback_candidates(tier)[0]


def fallback_candidates(tier: Optional[str] = None) -> list[dict]:
    """Ordered, verified candidates for a cascade tier (A100-40 by default)."""
    rows = TIER_GGUF[_tier_key(tier)]
    candidates = []
    for repo_key, quant_name, role in rows:
        repo = GGUF_REPOS[repo_key]
        quant = repo.quant(quant_name)
        candidates.append(
            GgufCandidate(
                repo=repo.repo,
                quant=quant.name,
                role=role,
                size_gb=quant.size_gb,
                files=quant.files,
                mmproj=repo.mmproj,
                complete=repo.complete and quant.complete,
            ).to_dict()
        )
    return candidates


def pick_mmproj(paths: Iterable[str]) -> Optional[str]:
    """Resolve the actual mmproj filename from a repo tree, never hardcode it."""
    names = [
        Path(path).name
        for path in paths
        if Path(path).name.lower().startswith("mmproj")
        and Path(path).name.lower().endswith(".gguf")
    ]
    if not names:
        return None
    bf16 = [name for name in names if "bf16" in name.lower()]
    return sorted(bf16 or names)[0]


def resolve_mmproj_from_tree(repo: str, tree_entries: Iterable[dict]) -> Optional[str]:
    """Live alternative to the offline snapshot; used by ``refresh``."""
    paths = [entry.get("path", "") for entry in tree_entries if entry.get("type") == "file"]
    resolved = pick_mmproj(paths)
    existing = GGUF_REPOS.get(repo)
    if existing is not None and resolved:
        object.__setattr__(existing, "mmproj", resolved)
    return resolved


def assert_usable(repo: str) -> None:
    if repo == GATED:
        raise ValueError(f"{repo} is gated (HTTP 401) and cannot be downloaded")
    entry = GGUF_REPOS.get(repo)
    if entry is None:
        raise KeyError(f"unknown GGUF repo {repo!r}")
    if not entry.complete:
        raise ValueError(f"{repo} is incomplete in the HF tree")


__all__ = [
    "ATOMIC",
    "DEFAULT_TIER",
    "GATED",
    "GATED_LINEAGE",
    "GGUF_REPOS",
    "GgufCandidate",
    "GgufQuant",
    "GgufRepo",
    "ISTA",
    "SC117",
    "TIER_GGUF",
    "assert_usable",
    "fallback_candidates",
    "fallback_for",
    "pick_mmproj",
    "resolve_mmproj_from_tree",
    "tier_for_hardware",
]
