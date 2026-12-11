"""Isolated vLLM venv: uv only, wheels only, hard 420 s budget, no system pip."""

from __future__ import annotations

import subprocess

from neon.vllm_env import (
    DEFAULT_TIMEOUT_S,
    DEFAULT_TORCH_INDEX,
    ensure_vllm_env,
    status,
    venv_python,
)


class Proc:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class FakeRunner:
    def __init__(self, fail_at: int | None = None, exception: Exception | None = None):
        self.calls: list[tuple[list[str], float]] = []
        self.fail_at = fail_at
        self.exception = exception
        self.index = 0

    def __call__(self, argv, *, timeout, env=None):
        self.calls.append((list(argv), float(timeout)))
        index = self.index
        self.index += 1
        if self.exception is not None:
            raise self.exception
        if self.fail_at is not None and index == self.fail_at:
            return Proc(1, stderr="resolve failed")
        return Proc(0, stdout="ok")


def test_ensure_uses_uv_venv_and_wheels_with_420s_budget():
    runner = FakeRunner()
    result = ensure_vllm_env(
        "/tmp/vllm-env",
        runner=runner,
        which=lambda name: "/usr/bin/uv",
        clock=lambda: 0.0,
    )
    assert result.ok is True
    assert result.python == "/tmp/vllm-env/bin/python"
    assert runner.calls[0][0] == ["/usr/bin/uv", "venv", "/tmp/vllm-env", "--python", "3.12"]
    install, timeout = runner.calls[1]
    assert install[:5] == ["/usr/bin/uv", "pip", "install", "--python", "/tmp/vllm-env/bin/python"]
    assert "vllm" in install
    assert install.index("vllm") < install.index("--extra-index-url")
    assert "--no-build-isolation" not in " ".join(install)
    probe = runner.calls[2][0]
    assert probe[:2] == ["/tmp/vllm-env/bin/python", "-c"]
    assert "torch.cuda.is_available()" in probe[2]  # refuse a CPU-only venv torch
    assert all(timeout <= DEFAULT_TIMEOUT_S for _argv, timeout in runner.calls)


def test_extra_index_url_is_forwarded_verbatim():
    runner = FakeRunner()
    result = ensure_vllm_env(
        runner=runner,
        which=lambda name: "/usr/bin/uv",
        clock=lambda: 0.0,
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    install = runner.calls[1][0]
    assert "--extra-index-url" in install
    assert install[install.index("--extra-index-url") + 1] == "https://download.pytorch.org/whl/cu128"
    assert result.ok


def test_missing_uv_fails_fast_without_running_anything():
    runner = FakeRunner()
    result = ensure_vllm_env(runner=runner, which=lambda name: None)
    assert result.ok is False
    assert result.python is None
    assert "uv is not installed" in result.reason
    assert runner.calls == []


def test_install_failure_returns_fallback_signal():
    runner = FakeRunner(fail_at=1)
    result = ensure_vllm_env(runner=runner, which=lambda name: "/usr/bin/uv", clock=lambda: 0.0)
    assert result.ok is False
    assert result.python is None
    assert "failed" in result.reason
    # There is never a vLLM launch from this module; caller falls back to GGUF.
    assert [call[0][:3] for call in runner.calls][-1] == ["/usr/bin/uv", "pip", "install"]


def test_timeout_is_hard_even_before_the_first_step():
    clock = [0.0]

    def tick():
        clock[0] += 300.0
        return clock[0]

    runner = FakeRunner()
    result = ensure_vllm_env(
        runner=runner,
        which=lambda name: "/usr/bin/uv",
        clock=tick,
        timeout_s=120.0,
    )
    assert result.ok is False
    assert "timeout" in result.reason.lower()
    assert runner.calls == []  # deadline was already exceeded


def test_step_timeout_exception_is_contained():
    runner = FakeRunner(exception=subprocess.TimeoutExpired(["uv"], 240))
    result = ensure_vllm_env(
        runner=runner, which=lambda name: "/usr/bin/uv", clock=lambda: 0.0
    )
    assert result.ok is False
    assert "timeout" in result.reason.lower()
    assert result.python is None


def test_status_reports_isolation():
    payload = status("/tmp/vllm-env")
    assert payload["python"] == str(venv_python("/tmp/vllm-env"))
    assert set(payload) == {"venv", "python", "exists", "isolated"}


def test_default_extra_index_is_the_cu130_torch_index():
    """vLLM pins torch==2.14.0; PyPI default is CPU-only, so cu130 must be used."""
    runner = FakeRunner()
    result = ensure_vllm_env(
        runner=runner,
        which=lambda name: "/usr/bin/uv",
        clock=lambda: 0.0,
    )
    install = runner.calls[1][0]
    idx = install.index("--extra-index-url")
    assert install[idx + 1] == DEFAULT_TORCH_INDEX
    assert DEFAULT_TORCH_INDEX.endswith("/cu130")
    assert result.ok
