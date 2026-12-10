"""Hardware-adaptive planning: one code path for CUDA, TPU and CPU.

Quant choice is *size driven*: for every rung we know the exact bytes of the
split GGUF shards, and we pick the largest rung that fits the usable VRAM
budget.  That is why an A100-40GB lands on Q4_K_M (35.18 GB) while a 96 GB
card would land on Q6_K_XL (52.21 GB).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

from .hardware import Hardware
from .models import (
    QUANT_PRIORITY,
    Model,
    Quant,
    get_model,
    quant_specs,
)

#: Fraction of physical VRAM we consider usable (CUDA context, compute buffers,
#: allocator fragmentation all live in the remaining ~8%).
BUDGET_FACTOR = 0.92

#: Minimum KV-cache + compute-buffer reserve.  Qwen4's hybrid attention makes
#: the real KV tiny (~0.17 GB at 8k), so 1.0 GB is a conservative floor.
MIN_RESERVE_GB = 1.0

#: Below this fraction of weights resident on GPU a partial offload is not
#: worth it; llama.cpp runs on CPU instead.
MIN_RESIDENT_FRACTION = 0.15

#: ctx default: 8k on >=48 GB cards, 4k on smaller ones / CPU.
LARGE_VRAM_GB = 48
DEFAULT_CTX_LARGE = 8192
DEFAULT_CTX_SMALL = 4096

#: llama.cpp convention for "all layers on the GPU".
ALL_LAYERS = 99

#: Smallest K-quant, used for CPU/TPU and as the partial-offload candidate.
FALLBACK_RUNG = "Q3_K_XL"


@dataclass
class Plan:
    """Everything the rest of the system needs to run this VM well."""

    model: str
    repo: str
    backend: str  # cuda-llama | cpu-llama
    quant: str  # "Q4_K_M"
    quant_dir: str  # "UD-Q4_K_M"
    ctx: int
    n_gpu_layers: int
    threads: int
    est_vram_gb: float
    gguf_size_gb: float
    kv_reserve_gb: float
    partial_offload: bool
    reason: str
    warning: Optional[str]
    mmproj: Optional[str]
    mmproj_gb: float
    vision: bool
    n_layers: int
    files: list[str] = field(default_factory=list)
    port: int = 8090

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in ("est_vram_gb", "gguf_size_gb", "kv_reserve_gb", "mmproj_gb"):
            data[key] = round(float(data[key]), 2)
        return data

    def summary(self) -> str:
        gpu = "GPU" if self.backend.startswith("cuda") else "CPU"
        return (
            f"{self.quant} ({self.quant_dir}) on {gpu} | ctx={self.ctx} "
            f"ngl={self.n_gpu_layers} threads={self.threads} "
            f"est_vram={self.est_vram_gb:.2f}GB"
        )


def default_ctx(vram_gb: float) -> int:
    return DEFAULT_CTX_LARGE if vram_gb >= LARGE_VRAM_GB else DEFAULT_CTX_SMALL


def kv_reserve_gb(model: Model, ctx: int) -> float:
    """KV-cache + compute reserve in GB, floored so planners never under-budget."""
    return round(max(MIN_RESERVE_GB, model.kv_gb(ctx) + 0.85), 2)


def _rejected(specs: dict[str, Quant], chosen: str, budget: float) -> list[str]:
    """Rungs better than ``chosen`` that did not fit, formatted with real GB."""
    index = QUANT_PRIORITY.index(chosen)
    out = []
    for name in QUANT_PRIORITY[:index]:
        quant = specs[name]
        if quant.size_gb > budget:
            out.append(f"{name} {quant.size_gb:.2f}GB")
    return out


def _cpu_plan(
    hw: Hardware,
    model: Model,
    *,
    ctx: Optional[int],
    vision: bool,
    port: int,
) -> Plan:
    threads = max(1, int(hw.cpu_count))
    specs = quant_specs()
    quant = specs[FALLBACK_RUNG]
    ctx = int(ctx or DEFAULT_CTX_SMALL)
    ctx = max(512, min(ctx, model.ctx_max))

    if hw.kind == "tpu":
        warning = f"llama.cpp has no TPU backend; running on CPU with {threads} threads"
        reason = (
            f"TPU detected ({hw.name}, {hw.vram_gb:.1f}GB HBM) but llama.cpp cannot "
            f"use TPU; CPU fallback with {threads} threads at ctx {ctx} selects "
            f"{quant.name} {quant.size_gb:.2f}GB"
        )
    else:
        warning = f"no CUDA GPU detected; llama.cpp runs on CPU with {threads} threads"
        reason = (
            f"CPU-only host ({threads} threads, {hw.ram_gb:.0f}GB RAM) at ctx {ctx} "
            f"selects {quant.name} {quant.size_gb:.2f}GB"
        )

    if hw.ram_gb and quant.size_gb > hw.ram_gb * 0.8:
        warning = (
            f"{warning} | WARNING: {quant.name} {quant.size_gb:.2f}GB exceeds "
            f"{hw.ram_gb:.0f}GB RAM; the host will swap"
        )

    return Plan(
        model=model.key,
        repo=model.gguf_repo,
        backend="cpu-llama",
        quant=quant.name,
        quant_dir=quant.dir,
        ctx=ctx,
        n_gpu_layers=0,
        threads=threads,
        est_vram_gb=0.0,
        gguf_size_gb=round(quant.size_gb, 2),
        kv_reserve_gb=kv_reserve_gb(model, ctx),
        partial_offload=False,
        reason=reason,
        warning=warning,
        mmproj=model.mmproj if (vision and model.vision) else None,
        mmproj_gb=round(model.mmproj_bytes / 1e9, 2) if (vision and model.vision) else 0.0,
        vision=bool(vision and model.vision),
        n_layers=model.n_layers,
        files=list(quant.files),
        port=port,
    )


def choose_plan(
    hw: Hardware,
    model: Optional[str | Model] = None,
    *,
    ctx: Optional[int] = None,
    vision: bool = True,
    port: int = 8090,
) -> Plan:
    """Pick backend/quant/ctx/threads/offload for the detected hardware."""
    resolved = model if isinstance(model, Model) else get_model(model)
    specs = quant_specs()

    if hw.kind in ("tpu", "cpu"):
        return _cpu_plan(hw, resolved, ctx=ctx, vision=vision, port=port)

    vram = float(hw.vram_gb or 0.0)
    ctx = int(ctx or default_ctx(vram))
    ctx = max(512, min(ctx, resolved.ctx_max))
    reserve = kv_reserve_gb(resolved, ctx)
    usable = vram * BUDGET_FACTOR
    budget = usable - reserve
    mmproj_gb = round(resolved.mmproj_bytes / 1e9, 2) if (vision and resolved.vision) else 0.0
    mmproj = resolved.mmproj if (vision and resolved.vision) else None

    fitting = [name for name in QUANT_PRIORITY if specs[name].size_gb <= budget]

    if fitting:
        name = fitting[0]
        quant = specs[name]
        rejected = _rejected(specs, name, budget)
        rejected_text = f"; rejected: {', '.join(rejected)}" if rejected else ""
        reason = (
            f"{name} {quant.size_gb:.2f}GB fits {vram:.0f}GB VRAM "
            f"({usable:.2f}GB usable, {reserve:.2f}GB KV+compute reserve, "
            f"budget {budget:.2f}GB){rejected_text}"
        )
        est = quant.size_gb + reserve + mmproj_gb
        warning = None
        if est > vram:
            warning = (
                f"estimated {est:.2f}GB ({quant.name} {quant.size_gb:.2f} + "
                f"reserve {reserve:.2f} + mmproj {mmproj_gb:.2f}) exceeds "
                f"{vram:.0f}GB VRAM; reduce ctx or drop vision"
            )
        return Plan(
            model=resolved.key,
            repo=resolved.gguf_repo,
            backend="cuda-llama",
            quant=quant.name,
            quant_dir=quant.dir,
            ctx=ctx,
            n_gpu_layers=ALL_LAYERS,
            threads=max(1, min(int(hw.cpu_count), 32)),
            est_vram_gb=round(min(est, max(vram, 0.0)), 2),
            gguf_size_gb=round(quant.size_gb, 2),
            kv_reserve_gb=reserve,
            partial_offload=False,
            reason=reason,
            warning=warning,
            mmproj=mmproj,
            mmproj_gb=mmproj_gb,
            vision=bool(vision and resolved.vision),
            n_layers=resolved.n_layers,
            files=list(quant.files),
            port=port,
        )

    # Nothing fits fully: offload the smallest K-quant's non-resident layers.
    quant = specs[FALLBACK_RUNG]
    fraction = max(0.0, budget) / quant.size_gb if quant.size_gb else 0.0

    if fraction >= MIN_RESIDENT_FRACTION:
        ngl = max(1, min(int(fraction * resolved.n_layers), resolved.n_layers - 1))
        est = min(quant.size_gb, max(budget, 0.0)) + reserve + mmproj_gb
        warning = None
        if est > vram:
            warning = (
                f"tight VRAM: estimated {est:.2f}GB vs {vram:.0f}GB; "
                f"consider ctx <= 4096 or --no-vision"
            )
        reason = (
            f"no quant fits {vram:.0f}GB VRAM fully ({usable:.2f}GB usable, "
            f"{reserve:.2f}GB reserve, budget {budget:.2f}GB); partial offload of "
            f"{quant.name} {quant.size_gb:.2f}GB with {ngl}/{resolved.n_layers} "
            f"layers resident (~{fraction:.0%} of weights on GPU)"
        )
        return Plan(
            model=resolved.key,
            repo=resolved.gguf_repo,
            backend="cuda-llama",
            quant=quant.name,
            quant_dir=quant.dir,
            ctx=ctx,
            n_gpu_layers=ngl,
            threads=max(1, min(int(hw.cpu_count), 32)),
            est_vram_gb=round(min(est, max(vram, 0.0)), 2),
            gguf_size_gb=round(quant.size_gb, 2),
            kv_reserve_gb=reserve,
            partial_offload=True,
            reason=reason,
            warning=warning,
            mmproj=mmproj,
            mmproj_gb=mmproj_gb,
            vision=bool(vision and resolved.vision),
            n_layers=resolved.n_layers,
            files=list(quant.files),
            port=port,
        )

    # VRAM is too small to be useful even for partial offload -> CPU.
    threads = max(1, int(hw.cpu_count))
    reason = (
        f"{vram:.0f}GB VRAM leaves only {budget:.2f}GB after reserve "
        f"({fraction:.0%} of {quant.name}); GPU path would be slower than CPU, "
        f"using CPU with {threads} threads"
    )
    return Plan(
        model=resolved.key,
        repo=resolved.gguf_repo,
        backend="cpu-llama",
        quant=quant.name,
        quant_dir=quant.dir,
        ctx=ctx,
        n_gpu_layers=0,
        threads=threads,
        est_vram_gb=0.0,
        gguf_size_gb=round(quant.size_gb, 2),
        kv_reserve_gb=reserve,
        partial_offload=False,
        reason=reason,
        warning=f"GPU VRAM too small for llama.cpp; CPU fallback with {threads} threads",
        mmproj=mmproj,
        mmproj_gb=mmproj_gb,
        vision=bool(vision and resolved.vision),
        n_layers=resolved.n_layers,
        files=list(quant.files),
        port=port,
    )
