"""vLLM launch matrix for Qwen4-35B-A3B plus an anti-bug fallback ladder.

This module builds argv and profiles only; it never spawns vLLM in tests.

Verified / corrected facts encoded here:

* ``lued/Qwen4-35B-A3B-Heretic-W4A16-EfficientQAT`` (``model_type=qwen4_exp``)
  is the **preferred** vLLM target: stable Engram docs explicitly cover
  ``Qwen4Exp`` PLE tables with ``disk_offload``.  Marlin handles the W4A16
  group_size-16 weights.
* ``dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`` (``model_type=qwen4_moe``) is
  ``maybe-nightly``: it is allowed but may need a nightly/alias patch, so it
  is never the first attempt when a Qwen4Exp profile is available.
* ``--language-model-only`` disables all multimodal limits for text/code
  subagents.
* ``--compilation-config '{"cudagraph_mode":"PIECEWISE"}'`` is the documented
  JSON form; PIECEWISE is mandatory for Qwen4Exp because the host/mmap PLE
  lookup cannot be captured in a monolithic CUDA graph.
* Trying ``--kv-cache-dtype fp8`` requires ``--disable-extensible-kv-cache``.
  If the QSA kernel rejects fp8, fall back to ``auto`` (bf16) with the exact
  reason recorded on the ladder step; never crash.
* ``--engram-config '{"disk_offload": true}'`` only on A100-40/RAM-tight
  tiers, so ``ple-*`` shards do not exhaust host RAM.
* ``VLLM_QWEN4_NGRAM_BITS`` / ``VLLM_QWEN4_VISION_ON_HOST`` are best-effort
  child env vars; unknown env vars are inert in vLLM.
* The guaranteed final rung is :mod:`neon.llama` + :mod:`neon.plan` with the
  corrected GGUF registry in :mod:`neon.gguf_registry`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

HOST = "127.0.0.1"
PORT = 8000

ENV_GUARDS: dict[str, str] = {
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}

#: Best-effort vars: vLLM ignores unknowns, so they cannot crash a launch.
BEST_EFFORT_ENV: dict[str, str] = {
    "VLLM_QWEN4_NGRAM_BITS": "8",
    "VLLM_QWEN4_VISION_ON_HOST": "1",
}

A100_40_CONTEXTS = (1048576, 524288)


@dataclass(frozen=True)
class ModelSupport:
    """vLLM support level for a ``model_type`` (verified, not guessed)."""

    model_type: str
    vllm_supported: object  # True | False | "maybe-nightly"
    preferred: bool
    note: str


MODEL_REGISTRY: dict[str, ModelSupport] = {
    "qwen4_exp": ModelSupport(
        model_type="qwen4_exp",
        vllm_supported=True,
        preferred=True,
        note="Qwen4Exp is documented in stable vLLM (Engram PLE disk_offload, CUDA).",
    ),
    "qwen4_moe": ModelSupport(
        model_type="qwen4_moe",
        vllm_supported="maybe-nightly",
        preferred=False,
        note="qwen4_moe may need a nightly/alias patch; never the first attempt.",
    ),
}

VLLM_SUPPORTED = tuple(
    name for name, support in MODEL_REGISTRY.items() if support.vllm_supported is True
)
VLLM_MAYBE_NIGHTLY = tuple(
    name
    for name, support in MODEL_REGISTRY.items()
    if support.vllm_supported == "maybe-nightly"
)

#: Backwards-compatible union, ordered preferred first.
SUPPORTED_MODEL_TYPES = VLLM_SUPPORTED + VLLM_MAYBE_NIGHTLY


def model_support(model_type: str) -> ModelSupport:
    return MODEL_REGISTRY.get(
        model_type,
        ModelSupport(
            model_type=model_type or "unknown",
            vllm_supported=False,
            preferred=False,
            note="architecture not present in the verified vLLM registry",
        ),
    )


@dataclass(frozen=True)
class Profile:
    """One (tier, model, context, sampling) configuration."""

    name: str
    model: str
    model_type: str
    max_model_len: int
    kv_cache_dtypes: tuple[str, ...]
    gpu_memory_utilization: float
    max_num_seqs: int
    max_num_batched_tokens: int
    quantization: Optional[str] = None
    #: Kernel backend (``--linear-backend``). Marlin is a *kernel*, NOT a
    #: ``--quantization`` method: weights are W4A16 compressed-tensors and vLLM
    #: auto-detects the method from ``quantization_config`` in config.json.
    linear_backend: Optional[str] = None
    reasoning_parser: str = "qwen4"
    tool_call_parser: str = "qwen4"
    cudagraph_mode: str = "PIECEWISE"
    engram_disk_offload: bool = False
    best_effort_env: dict[str, str] = field(
        default_factory=lambda: dict(BEST_EFFORT_ENV)
    )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["kv_cache_dtypes"] = list(self.kv_cache_dtypes)
        return data


@dataclass(frozen=True)
class SpeculativeStep:
    """One rung of the speculation ladder, with the reason to leave it."""

    name: str
    config: Optional[dict]
    argv_flags: tuple[str, ...]
    until: str

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "config": dict(self.config) if self.config else None,
            "argv_flags": list(self.argv_flags),
            "until": self.until,
        }


@dataclass(frozen=True)
class KVStep:
    """KV-cache fallback rung; carries the exact hand-off reason."""

    dtype: str
    argv_flags: tuple[str, ...]
    until: str

    def to_dict(self) -> dict:
        return {
            "dtype": self.dtype,
            "argv_flags": list(self.argv_flags),
            "until": self.until,
        }


SPECULATIVE_LADDER: tuple[SpeculativeStep, ...] = (
    SpeculativeStep(
        name="dflash",
        config={
            "method": "dflash",
            "model": "incoai/Qwen4-35B-A3B-DFlash2",
            "num_speculative_tokens": 7,
            "rejection_sample_method": "block",
            "draft_sample_method": "greedy",
        },
        argv_flags=("--speculative-draft-kv-cache-dtype", "bf16"),
        until="draft load/start failure or acceptance rate < 0.40",
    ),
    SpeculativeStep(
        name="mtp",
        config={"method": "mtp", "num_speculative_tokens": 3},
        argv_flags=(),
        until="MTP unsupported or acceptance rate < 0.50",
    ),
    SpeculativeStep(
        name="none",
        config=None,
        argv_flags=(),
        until="baseline: no speculation, lowest memory and highest stability",
    ),
)


_COMMON = dict(
    max_model_len=1048576,
    gpu_memory_utilization=0.90,
)

PROFILES: dict[str, Profile] = {
    # Preferred G4 profile: the supported Qwen4Exp W4A16 build.
    "g4_w4a16": Profile(
        name="g4_w4a16",
        model="lued/Qwen4-35B-A3B-Heretic-W4A16-EfficientQAT",
        model_type="qwen4_exp",
        kv_cache_dtypes=("fp8", "auto"),
        max_num_seqs=32,
        max_num_batched_tokens=16384,
        linear_backend="marlin",
        engram_disk_offload=False,
        **_COMMON,
    ),
    # Maybe-nightly NVFP4 alternative, kept for 96 GB G4 as a second attempt.
    "g4_nvfp4": Profile(
        name="g4_nvfp4",
        model="dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4",
        model_type="qwen4_moe",
        kv_cache_dtypes=("nvfp4", "fp8", "auto"),
        max_num_seqs=32,
        max_num_batched_tokens=16384,
        **_COMMON,
    ),
    "a100_80": Profile(
        name="a100_80",
        model="lued/Qwen4-35B-A3B-Heretic-W4A16-EfficientQAT",
        model_type="qwen4_exp",
        kv_cache_dtypes=("fp8", "auto"),
        max_num_seqs=24,
        max_num_batched_tokens=16384,
        linear_backend="marlin",
        engram_disk_offload=False,
        **_COMMON,
    ),
    "a100_40": Profile(
        name="a100_40",
        model="lued/Qwen4-35B-A3B-Heretic-W4A16-EfficientQAT",
        model_type="qwen4_exp",
        kv_cache_dtypes=("fp8", "auto"),
        max_num_seqs=24,
        max_num_batched_tokens=16384,
        linear_backend="marlin",
        engram_disk_offload=True,  # host RAM is the constraint at 40 GB
        **_COMMON,
    ),
}

#: Preferred first; maybe-nightly only as an explicit second attempt.
TIER_PROFILES = {"G4": "g4_w4a16", "A100_80": "a100_80", "A100_40": "a100_40"}
TIER_FALLBACK_PROFILES = {"G4": ("g4_nvfp4",)}


def profile_for_tier(tier: Optional[str]) -> Profile:
    return PROFILES[TIER_PROFILES.get(tier or "", "a100_40")]


def profile_sequence_for_tier(tier: Optional[str]) -> list[Profile]:
    """Ordered attempts for a tier; Qwen4Exp always precedes maybe-nightly."""
    primary = profile_for_tier(tier)
    extras = TIER_FALLBACK_PROFILES.get(tier or "", ())
    return [primary] + [PROFILES[name] for name in extras if name in PROFILES]


def specific_step(index: int) -> SpeculativeStep:
    try:
        return SPECULATIVE_LADDER[int(index)]
    except (IndexError, TypeError) as exc:
        raise ValueError(f"speculative ladder index out of range: {index}") from exc


def specific_kv_step(profile: Profile, index: int) -> KVStep:
    ladder = kv_ladder(profile)
    try:
        return ladder[int(index)]
    except (IndexError, TypeError) as exc:
        raise ValueError(f"KV ladder index out of range: {index}") from exc


def kv_ladder(profile: Profile) -> list[KVStep]:
    """KV dtypes ordered best-effort -> guaranteed-safe, with reasons."""
    steps: list[KVStep] = []
    for dtype in profile.kv_cache_dtypes:
        if dtype == "nvfp4":
            steps.append(
                KVStep(
                    dtype="nvfp4",
                    argv_flags=(),
                    until="NVFP4 KV rejected by the kernel; fall back to fp8",
                )
            )
        elif dtype == "fp8":
            steps.append(
                KVStep(
                    dtype="fp8",
                    argv_flags=("--disable-extensible-kv-cache",),
                    until=(
                        "QSA kernel rejected fp8 KV: record the exact startup "
                        "reason; fall back to auto (bf16)"
                    ),
                )
            )
        elif dtype == "auto":
            steps.append(
                KVStep(
                    dtype="auto",
                    argv_flags=(),
                    until="bf16 KV baseline: no quantized cache, always supported",
                )
            )
        else:
            steps.append(KVStep(dtype=dtype, argv_flags=(), until="custom KV dtype"))
    return steps


def build_argv(
    profile: Profile,
    *,
    host: str = HOST,
    port: int = PORT,
    max_model_len: Optional[int] = None,
    kv_cache_dtype: Optional[str] = None,
    speculative: int = 0,
    language_model_only: bool = True,
    vllm_bin: str = "vllm",
    extra: Sequence[str] = (),
) -> list[str]:
    """Build ``vllm serve`` argv; localhost-only and deterministic."""
    if host != HOST:
        raise ValueError(
            f"colab-neon binds {HOST} only and never exposes ports; "
            f"refusing host={host!r}"
        )
    if not 1 <= int(port) <= 65535:
        raise ValueError(f"invalid port {port}")

    ctx = int(max_model_len or profile.max_model_len)
    if profile.name == "a100_40" and max_model_len is not None and ctx not in A100_40_CONTEXTS:
        raise ValueError(f"a100_40 supports {A100_40_CONTEXTS} tokens; got {ctx}")

    dtype = kv_cache_dtype or profile.kv_cache_dtypes[0]
    if dtype not in profile.kv_cache_dtypes:
        raise ValueError(
            f"{dtype!r} not in {profile.name} KV ladder {profile.kv_cache_dtypes}"
        )

    argv = [
        vllm_bin,
        "serve",
        profile.model,
        "--host",
        HOST,
        "--port",
        str(int(port)),
        "--kv-cache-dtype",
        dtype,
    ]
    if dtype == "fp8":
        # Documented requirement: fp8 KV needs the non-extensible cache.
        argv.append("--disable-extensible-kv-cache")
    argv += [
        "--gpu-memory-utilization",
        f"{profile.gpu_memory_utilization:.2f}",
        "--max-model-len",
        str(ctx),
        "--max-num-seqs",
        str(profile.max_num_seqs),
        "--max-num-batched-tokens",
        str(profile.max_num_batched_tokens),
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--compilation-config",
        json.dumps({"cudagraph_mode": profile.cudagraph_mode}, separators=(",", ":")),
        "--reasoning-parser",
        profile.reasoning_parser,
        "--tool-call-parser",
        profile.tool_call_parser,
    ]
    if language_model_only:
        argv.append("--language-model-only")
    if profile.quantization:
        # Only for explicit overrides. Never pass a kernel name here.
        argv += ["--quantization", profile.quantization]
    if profile.linear_backend:
        argv += ["--linear-backend", profile.linear_backend]
    if profile.engram_disk_offload:
        argv += ["--engram-config", json.dumps({"disk_offload": True}, separators=(",", ":"))]

    step = specific_step(speculative)
    if step.config is not None:
        argv += [
            "--speculative-config",
            json.dumps(step.config, separators=(",", ":")),
        ]
        argv += list(step.argv_flags)
    argv += [str(token) for token in extra]
    return argv


def env_for(profile: Optional[Profile] = None) -> dict[str, str]:
    """Guards plus best-effort vars, combined for the child process."""
    env = dict(ENV_GUARDS)
    if profile is not None:
        env.update(profile.best_effort_env)
    else:
        env.update(BEST_EFFORT_ENV)
    return env


def _vllm_bin(vllm_python: Optional[str]) -> str:
    """Use the isolated venv's console script, never ``sys.executable``."""
    if not vllm_python:
        return "vllm"
    return str(Path(vllm_python).with_name("vllm"))


@dataclass
class StackChoice:
    """What to actually launch, including the guaranteed llama.cpp fallback."""

    backend: str  # "vllm" | "llama-gguf"
    model: str
    argv: list[str]
    env: dict
    reason: str
    profile: Optional[str] = None
    speculative: Optional[dict] = None
    ladder: list[dict] = field(default_factory=list)
    kv_ladder: list[dict] = field(default_factory=list)
    attempts: list[dict] = field(default_factory=list)
    fallback: Optional[dict] = None
    warning: Optional[str] = None
    python: Optional[str] = None
    env_best_effort: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "model": self.model,
            "argv": list(self.argv),
            "env": dict(self.env),
            "env_best_effort": list(self.env_best_effort),
            "reason": self.reason,
            "profile": self.profile,
            "python": self.python,
            "speculative": dict(self.speculative) if self.speculative else None,
            "ladder": [dict(step) for step in self.ladder],
            "kv_ladder": [dict(step) for step in self.kv_ladder],
            "attempts": [dict(attempt) for attempt in self.attempts],
            "fallback": dict(self.fallback) if self.fallback else None,
            "warning": self.warning,
        }


def llama_fallback(
    *,
    hardware=None,
    model: Optional[str] = None,
    port: int = 8090,
    reason: str = "",
    tier: Optional[str] = None,
) -> StackChoice:
    """Return the existing llama.cpp/GGUF route with the corrected registry."""
    from .gguf_registry import fallback_candidates
    from .hardware import detect
    from .plan import choose_plan

    hw = hardware if hardware is not None else detect()
    plan = choose_plan(hw, model=model, port=port)
    candidates = fallback_candidates(tier)
    selected = candidates[0] if candidates else None
    argv = [
        "python",
        "-m",
        "neon",
        "serve",
        "--port",
        str(plan.port),
    ]
    why = reason or "vLLM path unavailable"
    quant_label = selected["quant"] if selected else plan.quant
    size_label = f"{selected['size_gb']:.2f}GB" if selected else f"{plan.gguf_size_gb:.2f}GB"
    return StackChoice(
        backend="llama-gguf",
        model="qwen4-35b-a3b",
        argv=argv,
        env={},
        reason=(
            f"{why}; falling back to llama.cpp/GGUF "
            f"({selected['repo'] + ' ' if selected else ''}{quant_label} {size_label})"
        ),
        fallback={
            "plan": plan.to_dict(),
            "argv_template": argv,
            "tier": tier,
            "selected": selected,
            "candidates": candidates,
            "hint": "python -m neon pull && python -m neon serve",
        },
        warning=plan.warning,
    )


def _attempt_record(
    profile: Profile,
    *,
    max_model_len: Optional[int],
    vllm_python: Optional[str],
) -> dict:
    support = model_support(profile.model_type)
    return {
        "profile": profile.name,
        "model": profile.model,
        "model_type": profile.model_type,
        "vllm_supported": support.vllm_supported,
        "reason": support.note,
        "argv": build_argv(
            profile,
            max_model_len=max_model_len,
            vllm_bin=_vllm_bin(vllm_python),
        ),
        "kv_ladder": [step.to_dict() for step in kv_ladder(profile)],
    }


def choose_stack(
    profile: Optional[Profile] = None,
    *,
    tier: Optional[str] = None,
    model_type: Optional[str] = None,
    vllm_available: bool = True,
    started: bool = True,
    max_model_len: Optional[int] = None,
    startup_error: str = "",
    hardware=None,
    model: Optional[str] = None,
    vllm_python: Optional[str] = None,
) -> StackChoice:
    """Pick vLLM or the llama.cpp fallback from verified facts only.

    When ``tier`` is given, the preferred Qwen4Exp profile is attempt #1 and
    the maybe-nightly NVFP4 profile (G4 only) is attempt #2.  An unsupported
    ``model_type``, an import failure, or a startup failure goes straight to
    the corrected GGUF fallback.
    """
    if tier:
        sequence = profile_sequence_for_tier(tier)
    else:
        sequence = [profile or PROFILES["a100_40"]]
    resolved = sequence[0]
    mtype = model_type or resolved.model_type
    support = model_support(mtype)
    ladder = [step.to_dict() for step in SPECULATIVE_LADDER]
    kv = [step.to_dict() for step in kv_ladder(resolved)]

    if not vllm_available:
        return llama_fallback(
            hardware=hardware,
            model=model,
            tier=tier,
            reason=startup_error or "vLLM is not importable on this runtime",
        )
    if not started:
        return llama_fallback(
            hardware=hardware,
            model=model,
            tier=tier,
            reason=startup_error or "vLLM failed to start with this profile",
        )
    if support.vllm_supported is False:
        return llama_fallback(
            hardware=hardware,
            model=model,
            tier=tier,
            reason=f"model_type={mtype} is not a supported vLLM architecture",
        )

    warning = None
    if support.vllm_supported == "maybe-nightly":
        warning = (
            f"model_type={mtype}: vLLM support is {support.vllm_supported!r}; "
            "a nightly/alias patch may be required and it is never the first attempt"
        )
    step = SPECULATIVE_LADDER[0]
    attempts = [
        _attempt_record(
            candidate,
            max_model_len=max_model_len,
            vllm_python=vllm_python,
        )
        for candidate in sequence
    ]
    return StackChoice(
        backend="vllm",
        model=resolved.model,
        argv=attempts[0]["argv"],
        env=env_for(resolved),
        reason=(
            f"{resolved.name}: {mtype} (vllm_supported={support.vllm_supported}), "
            f"ctx={max_model_len or resolved.max_model_len}, "
            f"KV={resolved.kv_cache_dtypes[0]}, speculation={step.name}"
        ),
        profile=resolved.name,
        speculative=step.to_dict(),
        ladder=ladder,
        kv_ladder=kv,
        attempts=attempts,
        warning=warning,
        python=vllm_python,
        env_best_effort=sorted(resolved.best_effort_env),
    )
