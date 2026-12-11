"""Execute the live capacity measurement: vLLM, /metrics, and a stress probe.

``python -m neon capacity run`` is pure orchestration.  Every effect (env
setup, process spawn, HTTP, clock, sleep, log read) is injectable, so the
whole measurement is unit-testable with no GPU, no vLLM and no real network.

The runner always binds ``127.0.0.1`` only, writes ``--out`` even when the
backend cannot be installed (``"backend":"llama-gguf"``), and terminates the
child in a ``finally`` block (SIGTERM -> wait -> SIGKILL).
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Sequence

import requests

from . import vllm_env, vllm_stack
from .capacity import parse_metrics, parse_vllm_startup, ProfileReport, decide_profile
from .gguf_registry import fallback_candidates

HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_OUT = "/content/capacity_report.json"
DEFAULT_RUNS = (1, 4, 8, 12, 16)
DEFAULT_PROFILES = ("1m", "500k")
DEFAULT_SHARED_PREFIX_TOKENS = 65536
DEFAULT_PER_AGENT_TOKENS = 32768
STARTUP_BUDGET_S = 360.0
METRICS_TIMEOUT_S = 10.0
REQUEST_TIMEOUT_S = 1800.0
TERMINATE_GRACE_S = 15.0
KILL_GRACE_S = 5.0

PROFILE_MAX_MODEL_LEN: dict[str, int] = {
    "1m": 1048576,
    "500k": 524288,
}

_PROMPT_TAIL = "Write a terse operational status line for agent {index}."
_PREFIX_SENTENCE = (
    "The quick brown fox jumps over the lazy dog while the crew checks every "
    "rack, cable, and cache line before the shift starts. "
)
_LOG_TAIL_CHARS = 2000


class CapacityRunError(RuntimeError):
    """A measurement step failed; the report is still written."""


# --------------------------------------------------------------------------- #
# Process lifecycle
# --------------------------------------------------------------------------- #
def _close_log(proc: object) -> None:
    handle = getattr(proc, "_neon_log_handle", None)
    if handle is not None:
        try:
            handle.close()
        except OSError:
            pass


def _signal_proc(proc: object, sig: int) -> None:
    """Signal the child (and its process group when we created one)."""
    pid = getattr(proc, "pid", None)
    if getattr(proc, "_neon_process_group", False) and pid:
        try:
            os.killpg(int(pid), sig)
            return
        except (OSError, ValueError):
            pass
    if sig == signal.SIGTERM:
        proc.terminate()  # type: ignore[attr-defined]
    else:
        proc.kill()  # type: ignore[attr-defined]


def terminate_process(
    proc: object,
    *,
    grace: float = TERMINATE_GRACE_S,
    kill_grace: float = KILL_GRACE_S,
) -> dict:
    """SIGTERM, wait ``grace``, then SIGKILL; never leave a child behind."""
    result = {"pid": getattr(proc, "pid", None), "terminated": False, "killed": False}
    if proc is None:
        return result
    try:
        if proc.poll() is not None:
            _close_log(proc)
            return result
    except OSError:
        pass

    try:
        _signal_proc(proc, signal.SIGTERM)
        result["terminated"] = True
    except (OSError, ValueError):
        pass

    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    except OSError:
        pass

    try:
        still_alive = proc.poll() is None
    except OSError:
        still_alive = False
    if still_alive:
        try:
            _signal_proc(proc, signal.SIGKILL)
            result["killed"] = True
        except (OSError, ValueError):
            pass
        try:
            proc.wait(timeout=kill_grace)
        except (subprocess.TimeoutExpired, OSError):
            pass
    _close_log(proc)
    return result


def default_spawn(argv: Sequence[str], env: Mapping[str, str], log_path: Path):
    """Start ``vllm serve`` with the log redirected to a file (never a pipe)."""
    log = Path(log_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log, "ab")
    proc = subprocess.Popen(
        list(argv),
        stdout=handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=dict(env),
        start_new_session=True,
    )
    proc._neon_log_handle = handle  # type: ignore[attr-defined]
    proc._neon_process_group = True  # type: ignore[attr-defined]
    return proc


# --------------------------------------------------------------------------- #
# HTTP defaults
# --------------------------------------------------------------------------- #
def default_metrics(port: int) -> str:
    url = f"http://{HOST}:{port}/metrics"
    response = requests.get(url, timeout=METRICS_TIMEOUT_S)
    if response.status_code != 200:
        raise CapacityRunError(f"GET {url} -> HTTP {response.status_code}")
    return response.text


def default_chat(port: int, payload: Mapping, timeout: float = REQUEST_TIMEOUT_S) -> dict:
    """One streamed chat completion; returns TTFT, seconds and token count."""
    url = f"http://{HOST}:{port}/v1/chat/completions"
    started = time.monotonic()
    first_token: Optional[float] = None
    streamed_tokens = 0
    usage_tokens = 0
    with requests.post(url, json=dict(payload), stream=True, timeout=timeout) as response:
        if response.status_code != 200:
            raise CapacityRunError(
                f"POST {url} -> HTTP {response.status_code}: {response.text[:200]}"
            )
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith(":"):  # SSE comment / keepalive
                continue
            data = line[5:].strip() if line.startswith("data:") else line.strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            usage = chunk.get("usage") or {}
            if usage.get("completion_tokens"):
                usage_tokens = int(usage["completion_tokens"])
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                text = delta.get("content")
                if not text and not delta.get("reasoning"):
                    continue
                if first_token is None:
                    first_token = time.monotonic() - started
                if text:
                    streamed_tokens += 1
    seconds = time.monotonic() - started
    tokens = usage_tokens or streamed_tokens
    return {
        "ttft_s": first_token if first_token is not None else seconds,
        "seconds": seconds,
        "tokens": tokens,
    }


# --------------------------------------------------------------------------- #
# Prompt building / log tailing
# --------------------------------------------------------------------------- #
def shared_prefix_text(tokens: int) -> str:
    """A deterministic shared prefix large enough for prefix-cache hits."""
    repeats = max(1, int(tokens) // 9)
    return _PREFIX_SENTENCE * repeats


def _chat_payload(index: int, prefix: str, per_agent_tokens: int) -> dict:
    return {
        "model": "local",
        "messages": [
            {
                "role": "user",
                "content": prefix + "\n" + _PROMPT_TAIL.format(index=index),
            }
        ],
        "max_tokens": int(per_agent_tokens),
        "temperature": 0.0,
        "stream": True,
    }


def _tail(text: str) -> str:
    return (text or "")[-_LOG_TAIL_CHARS:]


def read_log(log_path: Path) -> str:
    try:
        return Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def wait_for_startup(
    log_path: Path,
    proc: object,
    *,
    budget_s: float = STARTUP_BUDGET_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str, dict]:
    """Tail the log file until the three real vLLM budget lines appear."""
    deadline = clock() + float(budget_s)
    while True:
        try:
            if proc.poll() is not None:
                raise CapacityRunError(
                    "vllm exited before startup finished; log tail:\n"
                    + _tail(read_log(log_path))
                )
        except OSError:
            pass
        text = read_log(log_path)
        parsed = parse_vllm_startup(text)
        if all(
            float(parsed[key]) > 0
            for key in ("available_kv_gb", "kv_cache_tokens_max", "max_concurrency_for_len")
        ):
            return text, parsed
        remaining = deadline - clock()
        if remaining <= 0:
            raise CapacityRunError(
                f"startup budget {budget_s:.0f}s expired before the KV budget "
                "lines appeared; log tail:\n" + _tail(text)
            )
        sleep(min(1.0, max(0.05, remaining)))


# --------------------------------------------------------------------------- #
# Stress measurement
# --------------------------------------------------------------------------- #
@dataclass
class RunResult:
    concurrency: int
    ttft_ms: float
    tok_s_single: float
    tok_s_aggregate: float
    requests_ok: int

    def to_dict(self) -> dict:
        return {
            "concurrency": self.concurrency,
            "ttft_ms": round(self.ttft_ms, 2),
            "tok_s_single": round(self.tok_s_single, 2),
            "tok_s_aggregate": round(self.tok_s_aggregate, 2),
            "requests_ok": self.requests_ok,
        }


def stress_round(
    port: int,
    concurrency: int,
    *,
    prefix: str,
    per_agent_tokens: int,
    chat_fn: Callable[[int, Mapping, float], dict],
    timeout: float = REQUEST_TIMEOUT_S,
) -> RunResult:
    """Fire ``concurrency`` concurrent requests sharing one prefix."""
    payloads = [_chat_payload(index, prefix, per_agent_tokens) for index in range(concurrency)]
    wall_start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(chat_fn, port, payload, timeout) for payload in payloads
        ]
        results = [future.result() for future in futures]
    wall = max(time.monotonic() - wall_start, 1e-9)

    ttfts = [float(result.get("ttft_s") or 0.0) for result in results]
    tokens = [int(result.get("tokens") or 0) for result in results]
    seconds = [max(float(result.get("seconds") or 0.0), 1e-9) for result in results]
    per_request_rates = [token / second for token, second in zip(tokens, seconds)]

    return RunResult(
        concurrency=int(concurrency),
        ttft_ms=(sum(ttfts) / len(ttfts)) * 1000.0 if ttfts else 0.0,
        tok_s_single=sum(per_request_rates) / len(per_request_rates) if per_request_rates else 0.0,
        tok_s_aggregate=sum(tokens) / wall,
        requests_ok=sum(1 for token in tokens if token > 0),
    )


# --------------------------------------------------------------------------- #
# Report assembly
# --------------------------------------------------------------------------- #
def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_metrics(metrics_fn: Callable[[int], str], port: int) -> dict:
    try:
        return parse_metrics(metrics_fn(port))
    except Exception:  # noqa: BLE001 - metrics must never abort a measurement
        return {
            "gpu_cache_usage_perc": 0.0,
            "num_preemptions_total": 0.0,
            "spec_acceptance_rate": 0.0,
        }


def _report_payload(
    *,
    tier: str,
    host: str,
    gpu: str,
    backend: str,
    profiles: Mapping[str, dict],
    winner: Optional[str],
    safe_slots: int,
    degraded: bool,
    **extra,
) -> dict:
    payload = {
        "schema": "neon.capacity.v1",
        "backend": backend,
        "tier": tier,
        "host": host,
        "gpu": gpu,
        "model": "Qwen4-35B-A3B",
        "generated_at": _now(),
        "profiles": dict(profiles),
        "winner": winner,
        "safe_max_concurrent_subagents": int(safe_slots),
        "degraded": bool(degraded),
    }
    payload.update(extra)
    return payload


def write_report(path: Path | str, payload: Mapping) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(target) + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def _gguf_fallback_report(
    *,
    tier: str,
    host: str,
    reason: str,
    env: Optional[Mapping] = None,
    error: Optional[str] = None,
) -> dict:
    candidates = fallback_candidates(tier)
    return _report_payload(
        tier=tier,
        host=host,
        gpu="",
        backend="llama-gguf",
        profiles={},
        winner=None,
        safe_slots=0,
        degraded=True,
        reason=reason,
        env=dict(env) if env else None,
        error=error,
        fallback={
            "selected": candidates[0] if candidates else None,
            "candidates": candidates,
            "hint": "python -m neon pull && python -m neon serve",
        },
    )


def _profile_entry(
    name: str,
    *,
    max_model_len: int,
    startup: Mapping[str, float],
    metrics_before: Mapping[str, float],
    metrics_after: Mapping[str, float],
    runs: Sequence[RunResult],
    status: str = "ok",
    error: str = "",
) -> tuple[dict, ProfileReport]:
    delta = max(
        0,
        int(
            round(
                float(metrics_after.get("num_preemptions_total") or 0.0)
                - float(metrics_before.get("num_preemptions_total") or 0.0)
            )
        ),
    )
    stable = status == "ok" and delta == 0
    mean_ttft = sum(run.ttft_ms for run in runs) / len(runs) if runs else 0.0
    single_runs = [run.tok_s_single for run in runs if run.concurrency == 1]
    single = single_runs[0] if single_runs else (
        sum(run.tok_s_single for run in runs) / len(runs) if runs else 0.0
    )
    aggregate = max((run.tok_s_aggregate for run in runs), default=0.0)

    available_kv = float(startup.get("available_kv_gb") or 0.0)
    kv_tokens = int(startup.get("kv_cache_tokens_max") or 0)
    concurrency = float(startup.get("max_concurrency_for_len") or 0.0)
    safe = max(1, int(concurrency * 0.8)) if concurrency else 0
    usage = float(metrics_after.get("gpu_cache_usage_perc") or 0.0)
    acceptance = float(metrics_after.get("spec_acceptance_rate") or 0.0)

    entry = {
        "max_model_len": int(max_model_len),
        "kv_gb": round(available_kv, 4),
        "kv_tokens": kv_tokens,
        "max_concurrency_reported": round(concurrency, 4),
        "safe_max_concurrent_subagents": safe,
        "measured": {
            "ttft_ms": round(mean_ttft, 2),
            "tok_s_single": round(single, 2),
            "tok_s_aggregate": round(aggregate, 2),
        },
        "preemptions": delta,
        "stable": bool(stable),
        "gpu_cache_usage_perc": round(usage, 4),
        "spec_acceptance_rate": round(acceptance, 4),
        "runs": [run.to_dict() for run in runs],
        "status": status,
        "error": error,
    }
    profile = ProfileReport(
        name=name,
        max_model_len=int(max_model_len),
        available_kv_gb=available_kv,
        kv_bytes=int(round(available_kv * 1024**3)),
        kv_tokens=kv_tokens,
        max_concurrency_for_len=concurrency,
        safe_max_concurrent_subagents=safe,
        num_preemptions_total=delta,
        throughput_tok_s=aggregate,
        ttft_ms=mean_ttft,
        gpu_cache_usage_perc=usage,
        spec_acceptance_rate=acceptance,
    )
    return entry, profile


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _vllm_binary(python: Optional[str]) -> str:
    if not python:
        return "vllm"
    return str(Path(python).with_name("vllm"))


def _resolve_profiles(profiles: Iterable[str]) -> list[str]:
    names = [str(name).strip() for name in profiles if str(name).strip()]
    unknown = [name for name in names if name not in PROFILE_MAX_MODEL_LEN]
    if unknown:
        raise ValueError(
            f"unknown profile(s) {', '.join(unknown)}; use: "
            f"{', '.join(PROFILE_MAX_MODEL_LEN)}"
        )
    return names


def run_capacity(
    *,
    tier: str = "A100_40",
    profiles: Iterable[str] = DEFAULT_PROFILES,
    out: Path | str = DEFAULT_OUT,
    runs: Iterable[int] = DEFAULT_RUNS,
    shared_prefix_tokens: int = DEFAULT_SHARED_PREFIX_TOKENS,
    per_agent_tokens: int = DEFAULT_PER_AGENT_TOKENS,
    port: int = DEFAULT_PORT,
    host: str = HOST,
    ensure_env: Optional[Callable[..., object]] = None,
    argv_builder: Optional[Callable[..., list[str]]] = None,
    spawn: Optional[Callable[..., object]] = None,
    terminate: Optional[Callable[..., dict]] = None,
    metrics_fn: Optional[Callable[[int], str]] = None,
    chat_fn: Optional[Callable[[int, Mapping, float], dict]] = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    startup_budget: float = STARTUP_BUDGET_S,
    request_timeout: float = REQUEST_TIMEOUT_S,
    log_dir: Optional[Path | str] = None,
    gpu_name: Optional[str] = None,
    keep_server: bool = False,
) -> int:
    """Run the measurement and write ``out``; returns a process exit code."""
    if host != HOST:
        raise ValueError(
            f"colab-neon binds {HOST} only and never exposes ports; "
            f"refusing host={host!r}"
        )
    profile_names = _resolve_profiles(profiles)
    run_sizes = [int(value) for value in runs]
    if not run_sizes:
        raise ValueError("--runs must contain at least one concurrency level")
    out_path = Path(out)
    logs = Path(log_dir) if log_dir else out_path.parent / "logs"

    ensure = ensure_env or vllm_env.ensure
    build = argv_builder or vllm_stack.build_argv
    launch = spawn or default_spawn
    stop = terminate or terminate_process
    fetch_metrics = metrics_fn or default_metrics
    do_chat = chat_fn or default_chat

    env_result = ensure()
    env_dict = (
        env_result.to_dict()
        if hasattr(env_result, "to_dict")
        else dict(env_result)  # type: ignore[arg-type]
    )
    if not getattr(env_result, "ok", False):
        reason = str(getattr(env_result, "reason", "vLLM environment unavailable"))
        write_report(
            out_path,
            _gguf_fallback_report(
                tier=tier,
                host=host,
                reason=reason,
                env=env_dict,
            ),
        )
        return 2

    gpu = gpu_name
    if gpu is None:
        try:
            from .hardware import detect

            gpu = detect().name
        except Exception:  # noqa: BLE001
            gpu = ""
    vllm_bin = _vllm_binary(getattr(env_result, "python", None))
    prefix = shared_prefix_text(shared_prefix_tokens)

    profile_payload: dict[str, dict] = {}
    profile_reports: list[ProfileReport] = []
    failures: list[str] = []

    for name in profile_names:
        max_model_len = PROFILE_MAX_MODEL_LEN[name]
        profile = vllm_stack.profile_for_tier(tier)
        argv = build(
            profile,
            host=host,
            port=port,
            max_model_len=max_model_len,
            language_model_only=True,
            vllm_bin=vllm_bin,
        )
        log_path = logs / f"vllm-{name}-{port}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")

        proc = None
        startup: dict = {}
        metrics_before: dict = {}
        metrics_after: dict = {}
        run_results: list[RunResult] = []
        status = "ok"
        error = ""
        try:
            env_vars = dict(os.environ)
            env_vars.update(vllm_stack.env_for(profile))
            proc = launch(argv, env_vars, log_path)
            log_text, startup = wait_for_startup(
                log_path,
                proc,
                budget_s=startup_budget,
                clock=clock,
                sleep=sleep,
            )
            metrics_before = _safe_metrics(fetch_metrics, port)
            for concurrency in run_sizes:
                run_results.append(
                    stress_round(
                        port,
                        concurrency,
                        prefix=prefix,
                        per_agent_tokens=per_agent_tokens,
                        chat_fn=do_chat,
                        timeout=request_timeout,
                    )
                )
            metrics_after = _safe_metrics(fetch_metrics, port)
        except Exception as exc:  # noqa: BLE001 - report every failure, never crash
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
            failures.append(f"{name}: {error}")
            metrics_after = metrics_after or metrics_before
        finally:
            # Production mode: the server must stay hot for OpenCode/Hermes.
            if not keep_server:
                stop(proc, grace=TERMINATE_GRACE_S, kill_grace=KILL_GRACE_S)

        entry, profile_report = _profile_entry(
            name,
            max_model_len=max_model_len,
            startup=startup,
            metrics_before=metrics_before,
            metrics_after=metrics_after,
            runs=run_results,
            status=status,
            error=error,
        )
        entry["argv"] = list(argv)
        profile_payload[name] = entry
        profile_reports.append(profile_report)

    winner = decide_profile(profile_reports)
    strict_winner = None
    for report in [winner] if winner is not None else []:
        if int(report.num_preemptions_total) == 0 and report.safe_max_concurrent_subagents > 0:
            strict_winner = report
    payload = _report_payload(
        tier=tier,
        host=host,
        gpu=gpu or "",
        backend="vllm",
        profiles=profile_payload,
        winner=strict_winner.name if strict_winner else None,
        safe_slots=strict_winner.safe_max_concurrent_subagents if strict_winner else 0,
        degraded=strict_winner is None,
        runs=[int(value) for value in run_sizes],
        shared_prefix_tokens=int(shared_prefix_tokens),
        per_agent_tokens=int(per_agent_tokens),
        errors=failures,
    )
    write_report(out_path, payload)
    return 0 if not failures else 2


__all__ = [
    "CapacityRunError",
    "DEFAULT_PORT",
    "HOST",
    "PROFILE_MAX_MODEL_LEN",
    "RunResult",
    "default_chat",
    "default_metrics",
    "default_spawn",
    "read_log",
    "run_capacity",
    "shared_prefix_text",
    "stress_round",
    "terminate_process",
    "wait_for_startup",
    "write_report",
]
