"""Generic, resumable image-pack pipeline (contract only, no model code).

A pack is N deterministic slots named ``01 .. N``.  The caller supplies one
callable per slot; this module owns slot naming, atomic output writes and the
manifest so an interrupted Colab session resumes exactly where it stopped.
"""

from __future__ import annotations

import os
import shutil
import struct
import tempfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

from ..jobs import JobRunner

SlotOutput = Union[Path, bytes, bytearray, None]
SlotFn = Callable[[str, dict], SlotOutput]


def slot_name(index: int) -> str:
    """1 -> '01' .. 999 -> '999' (zero padded, stable and sortable)."""
    if index < 1:
        raise ValueError("slot index starts at 1")
    return f"{index:02d}"


@dataclass
class PackSpec:
    """What to generate; only metadata is stored, no model imports."""

    name: str = "pack"
    prompts: list[str] = field(default_factory=list)
    width: int = 1024
    height: int = 1024
    steps: int = 30
    seed: int = 1234

    def slots(self, count: Optional[int] = None) -> list[dict]:
        total = int(count if count is not None else max(len(self.prompts), 0))
        if total <= 0:
            total = max(len(self.prompts), 1)
        prompt_pool = self.prompts or [""]
        out = []
        for index in range(1, total + 1):
            out.append(
                {
                    "slot": slot_name(index),
                    "index": index,
                    "prompt": prompt_pool[(index - 1) % len(prompt_pool)],
                    "seed": self.seed + index,
                    "width": self.width,
                    "height": self.height,
                    "steps": self.steps,
                }
            )
        return out


def png_bytes(r: int, g: int, b: int) -> bytes:
    """Minimal valid 1x1 RGB PNG (used by the dry-run pack, no PIL needed)."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)  # 1x1, 8-bit RGB
    raw = bytes((0, r & 0xFF, g & 0xFF, b & 0xFF))  # filter byte + pixel
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def placeholder_png(seed: int) -> bytes:
    """Deterministic placeholder for dry runs and mock UI output."""
    return png_bytes((seed * 37) % 256, (seed * 59) % 256, (seed * 89) % 256)


def placeholder_slot(spec: PackSpec) -> SlotFn:
    """A slot_fn that returns a deterministic placeholder PNG."""

    def _slot(name: str, meta: dict) -> bytes:
        return placeholder_png(int(meta.get("seed", spec.seed)))

    return _slot


def _atomic_write(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp-", suffix=target.suffix)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp-", suffix=target.suffix)
    try:
        with os.fdopen(fd, "wb") as dst, open(source, "rb") as src:
            shutil.copyfileobj(src, dst, length=1 << 20)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def run_pack(
    slot_fn: SlotFn,
    spec: PackSpec,
    out_dir: Path,
    *,
    home: Optional[Path] = None,
    runner: Optional[JobRunner] = None,
    count: Optional[int] = None,
    retries: int = 0,
    on_event=None,
) -> dict:
    """Generate (or resume) slots 01..N, one file per slot.

    ``slot_fn(slot_name, meta)`` may return bytes, a Path to a produced file,
    or None (treated as failure).  Results are written atomically, and every
    slot is recorded in ``$NEON_HOME/jobs/image-<pack>`` so re-running the same
    pack skips finished slots.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = runner or JobRunner(home=home, name=f"image-{spec.name}", retries=retries)
    slots = spec.slots(count)
    for meta in slots:
        jobs.add(
            "image",
            key=f"{spec.name}:{meta['slot']}",
            id=f"image-{spec.name}-{meta['slot']}",
            meta=meta,
        )

    def _handle(job) -> dict:
        meta = job.meta
        suffix = str(meta.get("ext") or "png").lstrip(".")
        target = out / f"{meta['slot']}.{suffix}"
        if target.exists() and target.stat().st_size > 0:
            return {"path": str(target), "reused": True}
        produced = slot_fn(meta["slot"], meta)
        if produced is None:
            raise RuntimeError(f"slot {meta['slot']} produced no output")
        if isinstance(produced, (bytes, bytearray)):
            _atomic_write(target, bytes(produced))
        else:
            source = Path(produced)
            if not source.exists() or source.stat().st_size == 0:
                raise RuntimeError(f"slot {meta['slot']} output is missing/empty: {source}")
            if source.resolve() != target.resolve():
                _atomic_copy(source, target)
        return {"path": str(target), "bytes": target.stat().st_size}

    summary = jobs.run(_handle, on_event=on_event)
    outputs = []
    for meta in slots:
        suffix = str(meta.get("ext") or "png").lstrip(".")
        candidate = out / f"{meta['slot']}.{suffix}"
        if candidate.exists() and candidate.stat().st_size > 0:
            outputs.append(str(candidate))
    return {
        "pack": spec.name,
        "out_dir": str(out),
        "summary": summary.to_dict(),
        "outputs": outputs,
    }
