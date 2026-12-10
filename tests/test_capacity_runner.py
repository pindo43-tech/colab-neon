"""Capacity runner orchestration: both profiles, instability, fallback, cleanup."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from neon.capacity_run import (
    PROFILE_MAX_MODEL_LEN,
    run_capacity,
    terminate_process,
)


class FakeEnv:
    def __init__(self, ok: bool = True, reason: str = "vLLM installed"):
        self.ok = ok
        self.reason = reason
        self.python = "/tmp/neon-vllm/bin/python" if ok else None

    def to_dict(self) -> dict:
        return {"ok": self.ok, "python": self.python, "reason": self.reason, "elapsed_s": 1.0}


class FakeProc:
    """Records lifecycle calls; writes the startup log the runner tails."""

    def __init__(self, log_path: Path, startup_text: str, *, stubborn: bool = False):
        Path(log_path).write_text(startup_text, encoding="utf-8")
        self.pid = 4242
        self._alive = True
        self._stubborn = stubborn
        self.terminated = 0
        self.killed = 0

    def poll(self):
        return None if self._alive else 0

    def terminate(self):
        self.terminated += 1
        if not self._stubborn:
            self._alive = False

    def kill(self):
        self.killed += 1
        self._alive = False

    def wait(self, timeout=None):
        if self._alive:
            raise subprocess.TimeoutExpired("fake-vllm", timeout or 0)
        return 0


class MetricsProvider:
    """Baseline has 0 preemptions; the final poll can report a delta."""

    def __init__(self, usage: float = 0.42, acceptance: float = 0.7):
        self.usage = usage
        self.acceptance = acceptance
        self.after_preemptions = 0.0
        self.phase = 0

    def reset(self, after_preemptions: float = 0.0) -> None:
        self.phase = 0
        self.after_preemptions = after_preemptions

    def __call__(self, port: int) -> str:
        self.phase += 1
        preemptions = self.after_preemptions if self.phase > 1 else 0.0
        return (
            "# HELP vllm counters\n"
            f'vllm:gpu_cache_usage_perc{{engine="0"}} {self.usage}\n'
            f'vllm:num_preemptions_total{{engine="0"}} {preemptions}\n'
            f'vllm:spec_decode_acceptance_rate{{engine="0"}} {self.acceptance}\n'
        )


def startup_for(ctx: int) -> str:
    concurrency = "2.16" if ctx == 1048576 else "4.00"
    return (
        "INFO Initializing vLLM\n"
        "INFO Available KV cache memory: 51.25 GiB\n"
        "INFO GPU KV cache size: 2,269,184 tokens\n"
        f"INFO Maximum concurrency for {ctx:,} tokens per request: {concurrency}x\n"
    )


def fake_chat(port: int, payload: dict, timeout: float) -> dict:
    time.sleep(0.005)
    assert payload["max_tokens"] == 8
    return {"ttft_s": 0.05, "seconds": 0.1, "tokens": 8}


def make_spawn(procs: list, metrics: MetricsProvider, after_by_ctx: dict[int, float]):
    def spawn(argv, env, log_path):
        ctx = int(argv[argv.index("--max-model-len") + 1])
        assert argv[argv.index("--host") + 1] == "127.0.0.1"
        assert "--language-model-only" in argv
        proc = FakeProc(log_path, startup_for(ctx))
        procs.append(proc)
        metrics.reset(after_by_ctx.get(ctx, 0.0))
        return proc

    return spawn


def run(tmp_path: Path, metrics: MetricsProvider, spawn, **kwargs):
    out = tmp_path / "capacity_report.json"
    env = kwargs.pop("env", FakeEnv())
    chat = kwargs.pop("chat_fn", fake_chat)
    code = run_capacity(
        tier="A100_40",
        profiles=["1m", "500k"],
        out=out,
        runs=[1, 4],
        shared_prefix_tokens=64,
        per_agent_tokens=8,
        ensure_env=lambda: env,
        spawn=spawn,
        metrics_fn=metrics,
        chat_fn=chat,
        startup_budget=5,
        sleep=lambda _seconds: None,
        log_dir=tmp_path / "logs",
        **kwargs,
    )
    return code, out, json.loads(out.read_text(encoding="utf-8"))


def test_happy_path_both_profiles_picks_500k(tmp_path):
    metrics = MetricsProvider()
    procs: list[FakeProc] = []
    code, out, report = run(tmp_path, metrics, make_spawn(procs, metrics, {}))

    assert code == 0
    assert report["backend"] == "vllm"
    assert report["host"] == "127.0.0.1"
    assert set(report["profiles"]) == {"1m", "500k"}
    assert report["winner"] == "500k"
    assert report["safe_max_concurrent_subagents"] == 3

    assert report["profiles"]["500k"]["stable"] is True
    assert report["profiles"]["500k"]["preemptions"] == 0
    assert report["profiles"]["500k"]["kv_gb"] == pytest.approx(51.25)
    assert report["profiles"]["500k"]["kv_tokens"] == 2_269_184
    assert report["profiles"]["500k"]["max_concurrency_reported"] == pytest.approx(4.0)
    measured = report["profiles"]["500k"]["measured"]
    assert measured["ttft_ms"] > 0
    assert measured["tok_s_single"] > 0
    assert measured["tok_s_aggregate"] > 0

    assert len(procs) == 2
    assert all(proc.terminated for proc in procs)
    assert all(proc.killed == 0 for proc in procs)
    assert "0.0.0.0" not in out.read_text()
    assert all(profile["argv"][profile["argv"].index("--host") + 1] == "127.0.0.1"
               for profile in report["profiles"].values())


def test_preempting_profile_is_unstable_and_cannot_win(tmp_path):
    metrics = MetricsProvider()
    procs: list[FakeProc] = []
    spawn = make_spawn(procs, metrics, {PROFILE_MAX_MODEL_LEN["1m"]: 3.0})
    code, _, report = run(tmp_path, metrics, spawn)

    assert code == 0
    assert report["profiles"]["1m"]["preemptions"] == 3
    assert report["profiles"]["1m"]["stable"] is False
    assert report["profiles"]["500k"]["stable"] is True
    assert report["winner"] == "500k"
    assert report["degraded"] is False


def test_vllm_env_failure_writes_gguf_fallback_report(tmp_path):
    procs: list[FakeProc] = []
    metrics = MetricsProvider()
    code, out, report = run(
        tmp_path,
        metrics,
        lambda *args: pytest.fail("must not spawn without vLLM"),
        env=FakeEnv(ok=False, reason="uv is not installed"),
    )

    assert code != 0
    assert out.exists()
    assert report["backend"] == "llama-gguf"
    assert "uv is not installed" in report["reason"]
    assert report["fallback"]["selected"]["repo"].startswith("AtomicChat/")
    assert report["profiles"] == {}
    assert not procs


def test_server_is_always_terminated_when_stress_raises(tmp_path):
    metrics = MetricsProvider()
    procs: list[FakeProc] = []

    def exploding_chat(port, payload, timeout):
        raise RuntimeError("boom during stress")

    code, _, report = run(
        tmp_path,
        metrics,
        make_spawn(procs, metrics, {}),
        chat_fn=exploding_chat,
    )

    assert code != 0
    assert report["profiles"]["1m"]["status"] == "error"
    assert "boom during stress" in report["profiles"]["1m"]["error"]
    assert procs and all(proc.terminated for proc in procs)
    assert all(proc.poll() is not None for proc in procs)


def test_stubborn_server_gets_sigkill_after_sigterm(tmp_path):
    metrics = MetricsProvider()

    class StubbornSpawn:
        def __init__(self):
            self.procs = []

        def __call__(self, argv, env, log_path):
            ctx = int(argv[argv.index("--max-model-len") + 1])
            proc = FakeProc(log_path, startup_for(ctx), stubborn=True)
            self.procs.append(proc)
            metrics.reset()
            return proc

    spawn = StubbornSpawn()
    code, _, _ = run(tmp_path, metrics, spawn)

    assert code == 0
    assert all(proc.terminated == 1 for proc in spawn.procs)
    assert all(proc.killed == 1 for proc in spawn.procs)


def test_terminate_process_sigterm_then_sigkill():
    quiet = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        result = terminate_process(quiet, grace=2.0, kill_grace=1.0)
        assert result["terminated"] is True
        assert quiet.returncode is not None
    finally:
        if quiet.poll() is None:
            quiet.kill()
            quiet.wait(timeout=2)

    stubborn = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time, sys; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); time.sleep(60)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert stubborn.stdout is not None
        assert stubborn.stdout.readline().strip() == "ready"
        result = terminate_process(stubborn, grace=0.2, kill_grace=2.0)
        assert result["killed"] is True
        stubborn.wait(timeout=2)
        assert stubborn.returncode == -signal.SIGKILL
    finally:
        if stubborn.poll() is None:
            stubborn.kill()
            stubborn.wait(timeout=2)
        if stubborn.stdout is not None:
            stubborn.stdout.close()
