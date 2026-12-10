"""Measurement, not guesses: parse real vLLM startup logs and Prometheus text.

vLLM prints its real budget at startup, e.g.::

    Available KV cache memory: 51.25 GiB
    GPU KV cache size: 2,269,184 tokens
    Maximum concurrency for 1,048,576 tokens per request: 2.16x

and exposes live counters over ``/metrics``::

    vllm:gpu_cache_usage_perc{engine="0"} 0.42
    vllm:num_preemptions_total{engine="0"} 3.0
    vllm:spec_decode_num_accepted_tokens_total{engine="0"} 150.0
    vllm:spec_decode_num_draft_tokens_total{engine="0"} 200.0

This module turns those into a :class:`CapacityReport` with a ``1m`` and a
``500k`` profile.  ``decide_profile`` only accepts a zero-preemption profile,
so a report that preempts at 1M can never win over a clean 500k one.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

_AVAILABLE_KV = re.compile(
    r"Available KV cache memory:\s*([0-9]+(?:\.[0-9]+)?)\s*([KMG]i?B)",
    re.IGNORECASE,
)
_KV_TOKENS = re.compile(
    r"GPU KV cache size:\s*([0-9][0-9,]*)\s*tokens",
    re.IGNORECASE,
)
_MAX_CONCURRENCY = re.compile(
    r"Maximum concurrency for\s*([0-9][0-9,]*)\s*tokens per request:\s*"
    r"([0-9]+(?:\.[0-9]+)?)x",
    re.IGNORECASE,
)
_METRIC_LINE = re.compile(
    r"^([A-Za-z0-9_:]+)(?:\{[^}]*\})?\s+"
    r"([+-]?(?:[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|NaN|Inf))$"
)

_GIB = float(1024**3)
_MIB = float(1024**2)
_KIB = float(1024)


def _number(text: str) -> Optional[float]:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _as_gib(value: float, unit: str) -> float:
    unit = unit.upper()
    if unit == "GIB":
        return value
    if unit == "MIB":
        return value / 1024.0
    if unit == "KIB":
        return value / (1024.0 * 1024.0)
    if unit == "GB":
        return value * 1e9 / _GIB
    if unit == "MB":
        return value * 1e6 / _GIB
    if unit == "KB":
        return value * 1e3 / _GIB
    return value


def parse_vllm_startup(log_text: str) -> dict[str, float]:
    """Extract real KV memory, token capacity and measured concurrency."""
    text = log_text or ""
    available = 0.0
    kv_tokens = 0
    concurrency = 0.0

    match = _AVAILABLE_KV.search(text)
    if match:
        number = _number(match.group(1))
        if number is not None:
            available = round(_as_gib(number, match.group(2)), 3)

    match = _KV_TOKENS.search(text)
    if match:
        try:
            kv_tokens = int(match.group(1).replace(",", ""))
        except ValueError:
            kv_tokens = 0

    match = _MAX_CONCURRENCY.search(text)
    if match:
        number = _number(match.group(2))
        if number is not None:
            concurrency = round(number, 3)

    return {
        "available_kv_gb": available,
        "kv_cache_tokens_max": kv_tokens,
        "max_concurrency_for_len": concurrency,
    }


def _metric_values(text: str) -> dict[str, list[float]]:
    values: dict[str, list[float]] = {}
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _METRIC_LINE.match(stripped)
        if not match:
            continue
        number = _number(match.group(2))
        if number is None:
            continue
        values.setdefault(match.group(1), []).append(number)
    return values


def parse_metrics(prometheus_text: str) -> dict[str, float]:
    """Parse the three live signals the router needs.

    Counters are summed across label sets (engines), gauges take the maximum.
    """
    values = _metric_values(prometheus_text)

    def _max(name: str) -> float:
        candidates = values.get(name) or values.get(name.split(":")[-1]) or []
        return max(candidates) if candidates else 0.0

    def _sum(*names: str) -> float:
        for name in names:
            candidates = values.get(name) or values.get(name.split(":")[-1])
            if candidates:
                return float(sum(candidates))
        return 0.0

    usage = _max("vllm:gpu_cache_usage_perc")
    preemptions = _sum("vllm:num_preemptions_total", "num_preemptions_total")

    rate = _max("vllm:spec_decode_acceptance_rate")
    if not rate:
        draft = _sum(
            "vllm:spec_decode_num_draft_tokens_total",
            "spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_draft_tokens",
        )
        accepted = _sum(
            "vllm:spec_decode_num_accepted_tokens_total",
            "spec_decode_num_accepted_tokens_total",
            "vllm:spec_decode_num_accepted_tokens",
        )
        rate = (accepted / draft) if draft > 0 else 0.0

    return {
        "gpu_cache_usage_perc": round(float(usage), 4),
        "num_preemptions_total": round(float(preemptions), 4),
        "spec_acceptance_rate": round(float(rate), 4),
    }


@dataclass
class ProfileReport:
    """One measured context profile (``1m`` or ``500k``)."""

    name: str
    max_model_len: int
    available_kv_gb: float
    kv_bytes: int
    kv_tokens: int
    max_concurrency_for_len: float
    safe_max_concurrent_subagents: int
    num_preemptions_total: int
    throughput_tok_s: float
    ttft_ms: float
    gpu_cache_usage_perc: float = 0.0
    spec_acceptance_rate: float = 0.0

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in (
            "available_kv_gb",
            "max_concurrency_for_len",
            "throughput_tok_s",
            "ttft_ms",
            "gpu_cache_usage_perc",
            "spec_acceptance_rate",
        ):
            data[key] = round(float(data[key]), 4)
        return data


def build_profile(
    name: str,
    *,
    max_model_len: int,
    startup_log: str,
    metrics_text: str = "",
    throughput_tok_s: float = 0.0,
    ttft_ms: float = 0.0,
    safety: float = 0.8,
    safe_max_concurrent_subagents: Optional[int] = None,
) -> ProfileReport:
    """Measure and assemble one profile; safe slots derive from the log."""
    startup = parse_vllm_startup(startup_log)
    metrics = parse_metrics(metrics_text)
    if safe_max_concurrent_subagents is None:
        safe_max_concurrent_subagents = max(
            1, math.floor(startup["max_concurrency_for_len"] * float(safety))
        )
    kv_bytes = int(round(startup["available_kv_gb"] * _GIB))
    return ProfileReport(
        name=name,
        max_model_len=int(max_model_len),
        available_kv_gb=float(startup["available_kv_gb"]),
        kv_bytes=kv_bytes,
        kv_tokens=int(startup["kv_cache_tokens_max"]),
        max_concurrency_for_len=float(startup["max_concurrency_for_len"]),
        safe_max_concurrent_subagents=max(1, int(safe_max_concurrent_subagents)),
        num_preemptions_total=int(round(metrics["num_preemptions_total"])),
        throughput_tok_s=float(throughput_tok_s),
        ttft_ms=float(ttft_ms),
        gpu_cache_usage_perc=float(metrics["gpu_cache_usage_perc"]),
        spec_acceptance_rate=float(metrics["spec_acceptance_rate"]),
    )


@dataclass
class CapacityReport:
    """The JSON artefact the live run writes and the router consumes."""

    gpu: str = ""
    model: str = "Qwen4-35B-A3B"
    generated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    profiles: dict[str, ProfileReport] = field(default_factory=dict)

    @property
    def safe_max_concurrent_subagents(self) -> int:
        return max(
            (profile.safe_max_concurrent_subagents for profile in self.profiles.values()),
            default=0,
        )

    def to_dict(self) -> dict:
        return {
            "schema": "neon.capacity.v1",
            "gpu": self.gpu,
            "model": self.model,
            "generated_at": self.generated_at,
            "safe_max_concurrent_subagents": self.safe_max_concurrent_subagents,
            "profiles": {
                name: profile.to_dict() for name, profile in self.profiles.items()
            },
        }

    def write(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return target


def load_report(path: Path | str) -> CapacityReport:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    profiles = {
        name: ProfileReport(**values)
        for name, values in (data.get("profiles") or {}).items()
    }
    return CapacityReport(
        gpu=data.get("gpu", ""),
        model=data.get("model", "Qwen4-35B-A3B"),
        generated_at=data.get("generated_at", ""),
        profiles=profiles,
    )


def _normalize_profiles(reports: Any) -> list[ProfileReport]:
    if isinstance(reports, CapacityReport):
        return list(reports.profiles.values())
    if isinstance(reports, Mapping):
        inner = reports.get("profiles") if "profiles" in reports else reports
        if isinstance(inner, Mapping):
            out = []
            for name, value in inner.items():
                if isinstance(value, ProfileReport):
                    out.append(value)
                elif isinstance(value, Mapping):
                    out.append(ProfileReport(**value))
            return out
    if isinstance(reports, Iterable) and not isinstance(reports, (str, bytes)):
        out = []
        for value in reports:
            if isinstance(value, ProfileReport):
                out.append(value)
            elif isinstance(value, Mapping):
                out.append(ProfileReport(**value))
        return out
    return []


def decide_profile(reports: Any) -> Optional[ProfileReport]:
    """Pick the zero-preemption profile with the most safe subagents.

    Tie-break: lower TTFT.  If every profile preempted, the least-preempting
    one wins (and the caller should treat capacity as degraded).
    """
    profiles = _normalize_profiles(reports)
    if not profiles:
        return None

    clean = [p for p in profiles if int(p.num_preemptions_total) == 0]
    if clean:
        return max(
            clean,
            key=lambda p: (int(p.safe_max_concurrent_subagents), -float(p.ttft_ms)),
        )
    return min(
        profiles,
        key=lambda p: (
            int(p.num_preemptions_total),
            -int(p.safe_max_concurrent_subagents),
            float(p.ttft_ms),
        ),
    )


__all__ = [
    "CapacityReport",
    "ProfileReport",
    "build_profile",
    "decide_profile",
    "load_report",
    "parse_metrics",
    "parse_vllm_startup",
]
