"""Runtime GGUF resolution for the uncensored (Heretic / abliterated) mirrors.

The offline :mod:`neon.gguf_registry` snapshot records the *verified* repos,
quant directories and approximate shard sizes, but filenames are resolved from
the live Hugging Face tree at download time.  Nothing here hardcodes a shard
name: a repo that renames or re-shards its build keeps working, while a repo
whose tree is incomplete (``ISTA-DASLab``) or gated/401
(``OS-Software/...Heretic-v2``) is rejected before a byte is fetched.

Only ``127.0.0.1`` is ever used by callers; this module binds nothing itself.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

from .fetch import FetchError, hf_tree
from .gguf_registry import (
    DEFAULT_TIER,
    GATED,
    GGUF_REPOS,
    assert_usable,
    fallback_for,
    pick_mmproj,
    tier_for_hardware,
)

__all__ = [
    "MANIFEST_NAME",
    "ResolvedPull",
    "mmproj_from_manifest",
    "read_manifest",
    "resolve_local_mmproj",
    "resolve_local_paths",
    "resolve_pull",
    "total_bytes_of",
    "verify_download",
    "verify_total",
    "write_manifest",
]

#: Manifest that ``neon pull`` writes so ``neon serve`` needs no network.
MANIFEST_NAME = "pull.json"

#: Registry sizes are stored as decimal GB rounded to 0.01 GB; allow 2% drift.
_SIZE_TOLERANCE = 0.02
_SIZE_FLOOR = 5e7  # 50 MB absolute floor for tiny fixtures

_SHARD = re.compile(r"-(\d{4,5})-of-(\d{4,5})\.gguf$", re.IGNORECASE)


@dataclass(frozen=True)
class ResolvedPull:
    """A quant resolved against the real HF tree, ready to download."""

    repo: str
    tier: str
    quant: str
    directory: str
    files: tuple[str, ...]
    sizes: tuple[int, ...]
    mmproj: Optional[str] = None
    mmproj_size: Optional[int] = None
    role: str = "primary"
    complete: bool = True

    @property
    def total_bytes(self) -> int:
        return int(sum(self.sizes))

    @property
    def size_gb(self) -> float:
        return self.total_bytes / 1e9

    @property
    def primary(self) -> str:
        # llama.cpp loads the remaining shards from part 1's directory.
        return self.files[0]

    def to_dict(self) -> dict:
        return {
            "schema": "neon.pull.v1",
            "repo": self.repo,
            "tier": self.tier,
            "quant": self.quant,
            "quant_dir": self.directory,
            "files": list(self.files),
            "sizes": list(self.sizes),
            "total_bytes": self.total_bytes,
            "size_gb": round(self.size_gb, 2),
            "mmproj": self.mmproj,
            "mmproj_size": self.mmproj_size,
            "role": self.role,
            "complete": self.complete,
        }


# --------------------------------------------------------------------------- #
# Tree helpers (pure; all HTTP goes through ``hf_tree`` / a test double)
# --------------------------------------------------------------------------- #
def _files(tree: Iterable[Mapping]) -> list[dict]:
    return [
        dict(entry)
        for entry in tree
        if str(entry.get("type") or "file") == "file" and entry.get("path")
    ]


def _basename(path: str) -> str:
    return str(path).rsplit("/", 1)[-1]


def _is_mmproj(name: str) -> bool:
    lowered = name.lower()
    return lowered.startswith("mmproj") and lowered.endswith(".gguf")


def _size_of(entry: Mapping) -> int:
    try:
        return int(entry.get("size") or 0)
    except (TypeError, ValueError):
        return 0


def _quant_dirs(tree: Iterable[Mapping]) -> list[str]:
    dirs: set[str] = set()
    for entry in _files(tree):
        path = str(entry.get("path"))
        if not path.lower().endswith(".gguf") or "/" not in path:
            continue
        if _is_mmproj(_basename(path)):
            continue
        dirs.add(path.split("/", 1)[0])
    return sorted(dirs)


def _mmproj_entries(tree: Iterable[Mapping]) -> list[dict]:
    return [
        entry
        for entry in _files(tree)
        if _is_mmproj(_basename(str(entry.get("path"))))
    ]


def _shard_indexes(files: Sequence[str]) -> tuple[int, list[int]]:
    """Return (declared shard count, present indexes) from file names."""
    declared = 0
    indexes: list[int] = []
    for path in files:
        match = _SHARD.search(_basename(path))
        if not match:
            continue
        indexes.append(int(match.group(1)))
        declared = max(declared, int(match.group(2)))
    return declared, indexes


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #
def _registry_quant(repo: str, quant: Optional[str], tier: str):
    """Return the registry snapshot for (repo, quant) when available."""
    entry = GGUF_REPOS.get(repo)
    if entry is None:
        return None, None
    if quant:
        for name, spec in entry.quants.items():
            if quant in (name, spec.directory):
                return entry, spec
        raise ValueError(
            f"quant {quant!r} not in {repo}; have: {', '.join(entry.quants)}"
        )
    # No quant given: use the tier's primary repo choice, else the first quant.
    primary = fallback_for(tier)
    if repo == primary["repo"] and primary["quant"] in entry.quants:
        return entry, entry.quants[primary["quant"]]
    first = next(iter(entry.quants.values()))
    return entry, first


def _pick_directory(
    repo: str,
    quant: Optional[str],
    tier: str,
    tree: Sequence[Mapping],
) -> tuple[str, object, object]:
    entry, spec = _registry_quant(repo, quant, tier)
    if spec is not None:
        return spec.directory, entry, spec

    if quant:
        return quant.rstrip("/"), entry, spec

    dirs = _quant_dirs(tree)
    if len(dirs) == 1:
        return dirs[0], entry, spec
    if not dirs:
        raise ValueError(f"no .gguf quant directories found in {repo}")
    raise ValueError(
        f"{repo} has several quant directories; pass --quant: {', '.join(dirs)}"
    )


def resolve_pull(
    repo: Optional[str] = None,
    *,
    tier: Optional[str] = None,
    quant: Optional[str] = None,
    mmproj: str = "auto",
    tree: Optional[Sequence[Mapping]] = None,
    tree_fn=None,
) -> ResolvedPull:
    """Resolve repo/quant/files/mmproj from the live tree.

    ``repo=None`` defaults to :func:`neon.gguf_registry.fallback_for` for the
    tier, which is the uncensored mirror, never the stock ``unsloth`` release.
    """
    resolved_tier = (tier or DEFAULT_TIER).strip() or DEFAULT_TIER
    if repo is None:
        primary = fallback_for(resolved_tier)
        repo = primary["repo"]
        quant = quant or primary["quant"]
        role = primary["role"]
    else:
        repo = repo.strip()
        role = "custom"

    if repo == GATED or repo in GGUF_REPOS:
        assert_usable(repo)  # clear ValueError for 401 / incomplete trees

    tree_fn = tree_fn or hf_tree
    entries = list(tree) if tree is not None else list(tree_fn(repo))
    files = _files(entries)
    if not files:
        raise ValueError(f"HF tree for {repo} contains no files")

    directory, _entry, spec = _pick_directory(repo, quant, resolved_tier, files)
    prefix = directory.rstrip("/") + "/"
    weight_entries = [
        entry
        for entry in files
        if str(entry["path"]).startswith(prefix)
        and str(entry["path"]).lower().endswith(".gguf")
        and not _is_mmproj(_basename(str(entry["path"])))
    ]
    if not weight_entries:
        dirs = _quant_dirs(files)
        raise ValueError(
            f"{repo}: no .gguf weights under {directory!r}; "
            f"available: {', '.join(dirs) or '(none)'}"
        )
    weight_entries.sort(key=lambda entry: str(entry["path"]))
    paths = [str(entry["path"]) for entry in weight_entries]
    sizes = [_size_of(entry) for entry in weight_entries]

    declared, indexes = _shard_indexes(paths)
    if declared:
        missing = sorted(set(range(1, declared + 1)) - set(indexes))
        if missing:
            raise ValueError(
                f"{repo}/{directory} is incomplete: missing shard(s) "
                f"{', '.join(str(index) for index in missing)} of {declared}"
            )
        if sorted(indexes) != list(range(1, declared + 1)):
            raise ValueError(
                f"{repo}/{directory} has duplicate/extra shards: {sorted(indexes)}"
            )
    if any(size <= 0 for size in sizes):
        raise ValueError(f"{repo}/{directory}: tree is missing shard sizes")

    total = sum(sizes)
    if spec is not None:
        expected = int(getattr(spec, "total_bytes", 0) or 0)
        if expected:
            tolerance = max(expected * _SIZE_TOLERANCE, _SIZE_FLOOR)
            if abs(total - expected) > tolerance:
                raise ValueError(
                    f"{repo}/{directory}: tree total {total} bytes differs from "
                    f"registry metadata {expected} bytes by more than "
                    f"{int(tolerance)} bytes"
                )
        if not bool(getattr(spec, "complete", True)):
            raise ValueError(f"{repo}/{directory} is marked incomplete")

    # mmproj: the filename differs per repo, so always use the tree's own name.
    mmproj_entries = _mmproj_entries(files)
    chosen_mmproj: Optional[str] = None
    chosen_mmproj_size: Optional[int] = None
    if str(mmproj).lower() != "none":
        if str(mmproj).lower() == "auto":
            name = pick_mmproj(str(entry["path"]) for entry in files)
            if name is not None:
                matches = [
                    entry
                    for entry in mmproj_entries
                    if _basename(str(entry["path"])) == name
                ]
                if matches:
                    chosen_mmproj = name
                    chosen_mmproj_size = _size_of(matches[0])
        else:
            requested = str(mmproj)
            matches = [
                entry
                for entry in mmproj_entries
                if _basename(str(entry["path"])) == requested
            ]
            if not matches:
                available = ", ".join(
                    _basename(str(entry["path"])) for entry in mmproj_entries
                ) or "(none)"
                raise ValueError(
                    f"{requested!r} is not present in {repo}; available: {available}"
                )
            chosen_mmproj = requested
            chosen_mmproj_size = _size_of(matches[0])

    return ResolvedPull(
        repo=repo,
        tier=resolved_tier,
        quant=spec.name if spec is not None else directory,
        directory=directory,
        files=tuple(paths),
        sizes=tuple(int(size) for size in sizes),
        mmproj=chosen_mmproj,
        mmproj_size=chosen_mmproj_size,
        role=role,
        complete=bool(spec.complete) if spec is not None else True,
    )


# --------------------------------------------------------------------------- #
# Download verification + local manifest
# --------------------------------------------------------------------------- #
def total_bytes_of(paths: Iterable[Path]) -> int:
    return sum(Path(path).stat().st_size for path in paths if Path(path).exists())


def verify_total(resolved: ResolvedPull, actual_bytes: int) -> None:
    """Compare downloaded bytes with the tree metadata we resolved from."""
    if int(actual_bytes) != resolved.total_bytes:
        raise FetchError(
            f"{resolved.repo}/{resolved.directory}: downloaded "
            f"{int(actual_bytes)} bytes, tree metadata says "
            f"{resolved.total_bytes} bytes"
        )


def verify_download(resolved: ResolvedPull, models_dir: Path) -> int:
    """Verify every shard exists and the total matches the HF tree metadata."""
    models = Path(models_dir)
    paths = [models / path for path in resolved.files]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FetchError("missing downloaded shards: " + ", ".join(missing))
    total = total_bytes_of(paths)
    verify_total(resolved, total)
    if resolved.mmproj:
        mmproj_path = models / resolved.mmproj
        if not mmproj_path.exists():
            raise FetchError(f"missing vision projector: {mmproj_path}")
    return total


def manifest_path(state_dir: Path | str) -> Path:
    return Path(state_dir) / "models" / MANIFEST_NAME


def write_manifest(
    state_dir: Path | str,
    resolved: ResolvedPull,
    *,
    files: Optional[Sequence[Mapping]] = None,
    mmproj: Optional[Mapping] = None,
) -> Path:
    payload = resolved.to_dict()
    if files is not None:
        payload["downloads"] = [dict(entry) for entry in files]
    if mmproj is not None:
        payload["mmproj_download"] = dict(mmproj)
    target = manifest_path(state_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(target) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def read_manifest(state_dir: Path | str) -> Optional[dict]:
    path = manifest_path(state_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("files") else None


def resolve_local_paths(state_dir: Path | str, manifest: Mapping) -> list[Path]:
    models = Path(state_dir) / "models"
    return [models / str(path) for path in manifest.get("files") or []]


def resolve_local_mmproj(
    state_dir: Path | str,
    manifest: Optional[Mapping] = None,
) -> Optional[Path]:
    """Return the projector that is actually on disk (repo-specific name)."""
    models = Path(state_dir) / "models"
    if manifest and manifest.get("mmproj"):
        candidate = models / str(manifest["mmproj"])
        if candidate.exists():
            return candidate
    candidates = sorted(models.glob("mmproj*.gguf")) if models.exists() else []
    if not candidates:
        return None
    bf16 = [path for path in candidates if "bf16" in path.name.lower()]
    return (bf16 or candidates)[0]
