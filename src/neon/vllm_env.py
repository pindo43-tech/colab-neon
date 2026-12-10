"""Isolated vLLM environment built with ``uv`` — never touch Colab's python.

Colab's system interpreter is shared; a ``pip install vllm`` there can drag in
a torch downgrade.  This module creates a disposable venv under ``/tmp`` and
installs binary wheels only:

* ``uv venv /tmp/vllm-env --python 3.12``
* ``uv pip install --python /tmp/vllm-env/bin/python vllm``
* every resolve/install step has a **hard 240 s** budget; a timeout or any
  failure means the caller must fall back to ``StackChoice(backend=
  "llama-gguf")``.
* ``--no-build-isolation`` is never used: wheels only, no compiling.

Returned ``VllmEnv.python`` is the interpreter all launches and probes must use.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

DEFAULT_VENV = Path("/tmp/vllm-env")
DEFAULT_TIMEOUT_S = 240.0
UV_HTTP_TIMEOUT = "600"

#: vLLM 0.35.0 pins ``torch==2.14.0``.  PyPI's default torch wheel is NOT the
#: CUDA 13 build Colab ships (2.14.1+cu130); without this index the venv gets a
#: CPU-only torch and ``import vllm`` dies on a kernel-less build.  Override with
#: ``NEON_TORCH_INDEX`` for a CUDA 12.x host.
DEFAULT_TORCH_INDEX = os.environ.get(
    "NEON_TORCH_INDEX", "https://download.pytorch.org/whl/cu130"
)


class VllmEnvError(RuntimeError):
    """The isolated environment could not be built in time."""


@dataclass
class VllmEnv:
    ok: bool
    python: Optional[str]
    reason: str
    elapsed_s: float
    commands: list[list[str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["elapsed_s"] = round(float(data["elapsed_s"]), 1)
        data["python"] = str(self.python) if self.python else None
        return data


def _default_runner(
    argv: Sequence[str], *, timeout: float, env: Optional[dict] = None
):
    return subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )


def _proc_ok(proc: object) -> bool:
    return getattr(proc, "returncode", 1) == 0


def _proc_text(proc: object) -> str:
    stdout = getattr(proc, "stdout", "") or ""
    stderr = getattr(proc, "stderr", "") or ""
    return f"{stdout}\n{stderr}".strip()


def ensure_vllm_env(
    venv_dir: Path | str = DEFAULT_VENV,
    *,
    python_version: str = "3.12",
    timeout_s: float = DEFAULT_TIMEOUT_S,
    extra_index_url: Optional[str] = None,
    runner: Optional[Callable[..., object]] = None,
    which: Callable[[str], Optional[str]] = shutil.which,
    clock: Callable[[], float] = time.monotonic,
    probe_import: bool = True,
) -> VllmEnv:
    """Create the venv and install vLLM wheels under a hard wall-clock budget."""
    started = clock()
    deadline = started + float(timeout_s)
    run = runner or _default_runner
    commands: list[list[str]] = []

    def remaining() -> float:
        return deadline - clock()

    uv = which("uv")
    if not uv:
        return VllmEnv(
            ok=False,
            python=None,
            reason="uv is not installed; cannot build the isolated vLLM venv",
            elapsed_s=clock() - started,
        )

    env = dict(os.environ)
    env["UV_HTTP_TIMEOUT"] = UV_HTTP_TIMEOUT
    extra_index_url = extra_index_url or DEFAULT_TORCH_INDEX
    # Never mutate Colab's system site-packages.
    env.pop("PIP_EXTRA_INDEX_URL", None)

    venv = Path(venv_dir)
    py = venv / "bin" / "python"
    steps: list[list[str]] = [
        [uv, "venv", str(venv), "--python", python_version],
        [uv, "pip", "install", "--python", str(py), "vllm"],
    ]
    if extra_index_url:
        steps[1] += ["--extra-index-url", extra_index_url]

    for argv in steps:
        left = remaining()
        if left <= 0:
            return VllmEnv(
                ok=False,
                python=None,
                reason=f"timeout after {timeout_s:.0f}s before: {' '.join(argv)}",
                elapsed_s=clock() - started,
                commands=commands,
            )
        commands.append(list(argv))
        try:
            proc = run(argv, timeout=max(1.0, left), env=env)
        except subprocess.TimeoutExpired as exc:
            return VllmEnv(
                ok=False,
                python=None,
                reason=f"timeout after {timeout_s:.0f}s during: {' '.join(argv)} ({exc})",
                elapsed_s=clock() - started,
                commands=commands,
            )
        except Exception as exc:  # noqa: BLE001 - any failure means fallback
            return VllmEnv(
                ok=False,
                python=None,
                reason=f"{type(exc).__name__}: {exc}",
                elapsed_s=clock() - started,
                commands=commands,
            )
        if not _proc_ok(proc):
            return VllmEnv(
                ok=False,
                python=None,
                reason=f"{' '.join(argv[:3])} failed: {_proc_text(proc)[:500]}",
                elapsed_s=clock() - started,
                commands=commands,
            )

    if probe_import:
        left = remaining()
        if left <= 0:
            return VllmEnv(
                ok=False,
                python=None,
                reason=f"timeout after {timeout_s:.0f}s before import probe",
                elapsed_s=clock() - started,
                commands=commands,
            )
        probe = [str(py), "-c", "import vllm, torch; assert torch.cuda.is_available(), 'venv torch is CPU-only: wrong --extra-index-url'; print(vllm.__version__)"]
        commands.append(probe)
        try:
            proc = run(probe, timeout=max(1.0, left), env=env)
            if not _proc_ok(proc):
                return VllmEnv(
                    ok=False,
                    python=None,
                    reason=f"import vllm failed: {_proc_text(proc)[:500]}",
                    elapsed_s=clock() - started,
                    commands=commands,
                )
        except Exception as exc:  # noqa: BLE001
            return VllmEnv(
                ok=False,
                python=None,
                reason=f"import vllm probe threw {type(exc).__name__}: {exc}",
                elapsed_s=clock() - started,
                commands=commands,
            )

    return VllmEnv(
        ok=True,
        python=str(py),
        reason=f"vLLM installed in {venv}",
        elapsed_s=clock() - started,
        commands=commands,
    )


def venv_python(venv_dir: Path | str = DEFAULT_VENV) -> Path:
    return Path(venv_dir) / "bin" / "python"


#: The stable public name used by the capacity runner.
ensure = ensure_vllm_env


def status(venv_dir: Path | str = DEFAULT_VENV) -> dict:
    py = venv_python(venv_dir)
    return {
        "venv": str(venv_dir),
        "python": str(py),
        "exists": py.exists(),
        "isolated": py.exists() and Path(sys.executable).resolve() != py.resolve(),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="isolated vLLM venv (uv, wheels only)")
    sub = parser.add_subparsers(dest="command", required=True)
    ensure = sub.add_parser("ensure", help="create /tmp/vllm-env and install vLLM")
    ensure.add_argument("--venv", default=str(DEFAULT_VENV))
    ensure.add_argument("--python", default="3.12")
    ensure.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ensure.add_argument("--extra-index-url", default=None)
    status_parser = sub.add_parser("status", help="show the isolated environment state")
    status_parser.add_argument("--venv", default=str(DEFAULT_VENV))
    args = parser.parse_args(argv)

    if args.command == "status":
        print(json.dumps(status(args.venv), indent=2, sort_keys=True))
        return 0

    result = ensure_vllm_env(
        args.venv,
        python_version=args.python,
        timeout_s=args.timeout,
        extra_index_url=args.extra_index_url,
    )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0 if result.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
