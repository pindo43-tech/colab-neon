"""Accelerator detection (CUDA / TPU / CPU) that never raises.

The whole point of this module is that ``python -m neon status`` works on a
laptop with no torch, no nvidia-smi and no TPU, and also on a Google Colab VM
with any of them.  Every probe is individually guarded.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import psutil

GB = 1_000_000_000  # decimal GB for RAM / disk reporting
GIB = 1024 ** 3  # VRAM is reported by nvidia-smi in MiB; 40960 MiB -> 40.0 "GB"

# Qwen4 v6e single chip reports bytes_limit = 33.5 GB and no nvidia-smi.
DEFAULT_TPU_VRAM_GB = 33.5
TPU_INFO_BIN = "/usr/local/bin/tpu-info"


@dataclass
class Hardware:
    """A snapshot of what this VM can actually do."""

    kind: str = "cpu"  # cuda | tpu | cpu
    name: str = "cpu"
    vram_gb: float = 0.0  # GiB for CUDA, HBM GiB for TPU, 0 for CPU
    ram_gb: float = 0.0
    disk_gb: float = 0.0  # free disk under NEON_HOME
    cpu_count: int = 1
    torch_ver: Optional[str] = None
    has_nvidia_smi: bool = False
    cuda_ver: Optional[str] = None
    tpu_info: Optional[str] = None

    @property
    def is_gpu(self) -> bool:
        return self.kind == "cuda"

    @property
    def is_tpu(self) -> bool:
        return self.kind == "tpu"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key, value in list(data.items()):
            if isinstance(value, float):
                data[key] = round(value, 2)
        return data

    def __str__(self) -> str:  # one-line human summary
        return (
            f"{self.kind}: {self.name} | vram={self.vram_gb:.1f}GB "
            f"ram={self.ram_gb:.0f}GB disk={self.disk_gb:.0f}GB cpus={self.cpu_count}"
        )


def _run(cmd: list[str], timeout: float = 8.0) -> Optional[str]:
    """Run a probe binary; return stripped stdout or None on any failure."""
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    out = (proc.stdout or "").strip()
    return out or None


def _mib_to_gb(text: str) -> Optional[float]:
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)
    if not match:
        return None
    return float(match.group(1)) / 1024.0


def parse_nvidia_smi(text: Optional[str]) -> Optional[tuple[str, float]]:
    """Parse ``name, memory.total [MiB]`` output from nvidia-smi."""
    if not text:
        return None
    line = text.splitlines()[0].strip()
    if "," not in line:
        return None
    name, _, memory = line.rpartition(",")
    name = name.strip()
    vram = _mib_to_gb(memory.strip())
    if not name or vram is None:
        return None
    return name, vram


def gpu_from_nvidia_smi() -> Optional[tuple[str, float]]:
    if not (shutil.which("nvidia-smi") or Path("/usr/bin/nvidia-smi").exists()):
        return None
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    return parse_nvidia_smi(out)


def _bytes_from_match(num: str, unit: str) -> float:
    value = float(num)
    unit = unit.lower()
    if unit.startswith("t"):
        return value * 1024
    if unit.startswith("m"):
        return value / 1024
    return value  # GB / GiB are treated as the same planning unit


def parse_tpu_info(text: Optional[str]) -> tuple[Optional[str], float]:
    """Extract TPU generation and HBM bytes_limit from ``tpu-info`` output."""
    if not text:
        return None, 0.0
    name: Optional[str] = None
    gen = re.search(r"\b(v\d+e\d*)\b", text, re.IGNORECASE)
    if gen:
        name = "TPU " + gen.group(1).lower()
    hbm = 0.0
    for line in text.splitlines():
        low = line.lower()
        if "bytes_limit" not in low and "hbm" not in low:
            continue
        match = re.search(
            r"([0-9]+(?:\.[0-9]+)?)\s*(TiB|TB|GiB|GB|MiB|MB)", line, re.IGNORECASE
        )
        if match:
            hbm = max(hbm, _bytes_from_match(match.group(1), match.group(2)))
    return name, hbm


def tpu_info_text() -> Optional[str]:
    """Run tpu-info if present; TPU VMs ship it at /usr/local/bin/tpu-info."""
    candidates = [c for c in (shutil.which("tpu-info"), TPU_INFO_BIN) if c]
    for binary in candidates:
        out = _run([binary], timeout=12.0)
        if out:
            return out
    return None


def _tpu_signal() -> bool:
    if os.environ.get("PJRT_DEVICE", "").upper() == "TPU":
        return True
    if os.environ.get("TPU_NAME") or os.environ.get("COLAB_TPU_ADDR"):
        return True
    if os.environ.get("COLAB_ACCELERATOR", "").upper() == "TPU":
        return True
    return bool(shutil.which("tpu-info") or Path(TPU_INFO_BIN).exists())


@lru_cache(maxsize=1)
def torch_probe() -> dict[str, Any]:
    """Best-effort torch inspection; cached because importing torch is slow."""
    try:
        import torch  # noqa: PLC0415 - optional dependency, guarded
    except Exception:  # ImportError, OSError on broken CUDA libs, etc.
        return {}
    info: dict[str, Any] = {
        "torch_ver": getattr(torch, "__version__", None),
        "cuda_ver": getattr(getattr(torch, "version", None), "cuda", None),
    }
    try:
        if torch.cuda.is_available():
            info["name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_gb"] = round(props.total_memory / GIB, 1)
    except Exception:
        pass
    return info


def _free_disk_gb(start: Path) -> float:
    path = Path(start)
    for candidate in [path, *path.parents]:
        try:
            if candidate.exists():
                return shutil.disk_usage(candidate).free / GB
        except OSError:
            continue
    return 0.0


def _cpu_name(cpu_count: int) -> str:
    try:
        model = platform.processor() or platform.machine() or "unknown"
    except Exception:
        model = "unknown"
    return f"CPU ({cpu_count} vCPU, {model})"


def detect(state_dir: Optional[Path] = None) -> Hardware:
    """Detect cuda/tpu/cpu.  Never raises, always returns a Hardware."""
    hw = Hardware()

    try:
        hw.ram_gb = psutil.virtual_memory().total / GB
    except Exception:
        hw.ram_gb = 0.0

    hw.cpu_count = os.cpu_count() or 1

    try:
        from . import home as _home  # local import keeps this module import-safe

        probe_path = Path(state_dir) if state_dir else _home()
        hw.disk_gb = _free_disk_gb(probe_path)
    except Exception:
        hw.disk_gb = 0.0

    torch_info = torch_probe()
    if torch_info.get("torch_ver"):
        hw.torch_ver = torch_info["torch_ver"]
    if torch_info.get("cuda_ver"):
        hw.cuda_ver = torch_info["cuda_ver"]
    hw.has_nvidia_smi = bool(shutil.which("nvidia-smi"))

    if _tpu_signal():
        text = tpu_info_text()
        hw.kind = "tpu"
        hw.tpu_info = text
        name, hbm = parse_tpu_info(text)
        hw.name = name or "TPU (v6e-class)"
        hw.vram_gb = hbm or DEFAULT_TPU_VRAM_GB
        # torch on a TPU runtime is a CPU build; VRAM stays TPU HBM for reporting.
        return hw

    if torch_info.get("name") and torch_info.get("vram_gb"):
        hw.kind = "cuda"
        hw.name = str(torch_info["name"])
        hw.vram_gb = float(torch_info["vram_gb"])
        return hw

    smi = gpu_from_nvidia_smi()
    if smi:
        hw.kind = "cuda"
        hw.name, hw.vram_gb = smi
        return hw

    hw.kind = "cpu"
    hw.name = _cpu_name(hw.cpu_count)
    return hw


def summarize(hw: Optional[Hardware] = None) -> dict[str, Any]:
    """JSON-friendly status block used by the CLI."""
    return (hw or detect()).to_dict()
