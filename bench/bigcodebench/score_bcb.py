"""Score a BigCodeBench samples file with the official BigCodeBench harness.

The official harness (PyPI ``bigcodebench`` 0.2.5) exposes the module entry
point ``python -m bigcodebench.evaluate`` (Fire CLI).  This wrapper shell-outs to
it with the documented flags, prints the exact command line, parses ``pass@1``
and writes a ``score.json`` next to the samples file.

Flag adaptation (checked against ``--help`` at runtime)
-------------------------------------------------------
The official parameter is ``--calibrated`` (not ``--calibrate``), ``--pass_k``
(not ``--pass-k``), ``--subset full|hard``, ``--execution local`` and
``--parallel N``.  ``bigcodebench.evaluate`` has **no** ``--timeout``; the
per-task timeout is ``--min_time_limit`` (plus the harness's own 240 s cap and
the ``BIGCODEBENCH_TIMEOUT_PER_TASK`` env var, which we deliberately leave
unset).  ``--timeout`` here is the wall-clock limit of the whole evaluation
subprocess; on expiry the process group is killed and the failure is recorded
instead of a number.

The official evaluation also prompts on ``input()`` when a previous result file
exists, so stale ``*_eval_results.json`` / ``*_pass_at_k.json`` files are
removed first and stdin is never inherited.

Usage::

    python bench/bigcodebench/score_bcb.py \
        --samples /content/bcb/samples.jsonl \
        --out /content/bcb/score.json [--subset full|hard] [--json]

Only the standard library is used; the harness itself runs in a subprocess.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HARNESS_PACKAGE = "bigcodebench"
HARNESS_MODULE = "bigcodebench.evaluate"
HARNESS_VERSION = "0.2.5"
HARNESS_VERSION_FALLBACK = "unknown"
DEFAULT_TIMEOUT = 21600.0  # 6 h for the full 1140-task evaluation on 12 vCPU
DEFAULT_DATASET_JSONL = Path(__file__).resolve().parent / "data" / "v0.1.4.jsonl"

# Fire flags that must never be dropped by the --help adaptation.
_REQUIRED_FLAGS = frozenset({"samples", "split", "subset", "execution"})

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_PASS_AT_1_RE = re.compile(
    rf"pass@1\W{{0,8}}(?:np\.float(?:16|32|64)\(\s*)?({_NUMBER})"
)


# --------------------------------------------------------------------------- #
# harness discovery / install
# --------------------------------------------------------------------------- #


def harness_available() -> bool:
    """Return True when the ``bigcodebench`` package is importable."""
    return importlib.util.find_spec("bigcodebench") is not None


def harness_version() -> str:
    """Return the installed ``bigcodebench`` version (or ``unknown``)."""
    try:
        return importlib.metadata.version(HARNESS_PACKAGE)
    except importlib.metadata.PackageNotFoundError:
        return HARNESS_VERSION_FALLBACK


def install_commands() -> list[list[str]]:
    """Candidate ``pip install bigcodebench`` commands, most specific first."""
    pinned = f"{HARNESS_PACKAGE}=={HARNESS_VERSION}"
    commands: list[list[str]] = []
    python3 = shutil.which("python3")
    if python3:
        commands.append([python3, "-m", "pip", "install", "-q", pinned])
    commands.append([sys.executable, "-m", "pip", "install", "-q", pinned])
    if python3 and python3 != sys.executable:
        commands.append([sys.executable, "-m", "pip", "install", "-q", HARNESS_PACKAGE])
    unique: list[list[str]] = []
    for command in commands:
        if command not in unique:
            unique.append(command)
    return unique


def install_harness() -> str:
    """Install ``bigcodebench`` with pip when the package is missing."""
    commands = install_commands()
    if not commands:
        raise RuntimeError(  # pragma: no cover - sys.executable always exists
            f"no pip found; install {HARNESS_PACKAGE} manually and rerun"
        )
    errors: list[str] = []
    for command in commands:
        print(f"[score_bcb] installing harness: {shlex.join(command)}", file=sys.stderr)
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip().splitlines()
            errors.append(
                f"{shlex.join(command)} -> exit {completed.returncode}: "
                f"{detail[-1] if detail else ''}"
            )
            continue
        if harness_available():
            return harness_version()
        errors.append(f"{shlex.join(command)} -> installed but import still fails")
    raise RuntimeError("could not install bigcodebench: " + " | ".join(errors))


def ensure_harness(auto_install: bool = True) -> str:
    """Return the harness version, installing it first when needed."""
    if harness_available():
        version = harness_version()
        if version not in (HARNESS_VERSION, HARNESS_VERSION_FALLBACK):
            print(
                f"[score_bcb] warning: installed bigcodebench {version}, "
                f"the harness was verified with {HARNESS_VERSION}; "
                "scores may not be directly reproducible",
                file=sys.stderr,
            )
        return version
    if not auto_install:
        raise RuntimeError(
            f"{HARNESS_PACKAGE} not found; install it with: "
            f"python3 -m pip install -q {HARNESS_PACKAGE}=={HARNESS_VERSION}"
        )
    return install_harness()


# --------------------------------------------------------------------------- #
# runtime flag adaptation (Fire --help)
# --------------------------------------------------------------------------- #


def help_text(python: str = sys.executable) -> str:
    """Return the installed CLI's help text, or ``""`` when it cannot run."""
    try:
        completed = subprocess.run(
            [python, "-m", HARNESS_MODULE, "--help"],
            capture_output=True,
            text=True,
            timeout=180,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return (completed.stdout or "") + (completed.stderr or "")


def supported_flag_pairs(
    pairs: list[tuple[str, str | None]], text: str
) -> tuple[list[tuple[str, str | None]], list[str]]:
    """Drop flags the installed CLI does not advertise.

    ``text`` is the ``--help`` output.  Required flags are always kept so a
    changed help layout can never silently produce a useless command; optional
    ones are only kept when ``--name`` (with ``=`` or whitespace) appears.
    """
    if not text.strip():
        return list(pairs), []
    kept: list[tuple[str, str | None]] = []
    dropped: list[str] = []
    for flag, value in pairs:
        name = flag.lstrip("-")
        if name in _REQUIRED_FLAGS or re.search(
            rf"--{re.escape(name)}(?:=|\s|$)", text
        ):
            kept.append((flag, value))
        else:
            dropped.append(flag)
    return kept, dropped


def build_command(
    samples: Path | str,
    *,
    split: str = "instruct",
    subset: str = "full",
    parallel: int = 8,
    pass_k: str = "1",
    calibrated: bool = True,
    min_time_limit: float = 1.0,
    no_gt: bool = False,
    selective: str = "",
    text: str = "",
    python: str = sys.executable,
) -> tuple[list[str], list[str]]:
    """Build the official ``bigcodebench.evaluate`` argv (plus dropped flags).

    The command is adapted to the installed CLI; ``--calibrated True`` is the
    official protocol and is safe here because ``solution`` is always a full
    program and ``code_prompt`` is a syntactically open ``def``/``class`` header
    (verified for all 1140 tasks).
    """
    pairs: list[tuple[str, str | None]] = [
        ("--samples", str(samples)),
        ("--split", split),
        ("--subset", subset),
        ("--execution", "local"),
        ("--parallel", str(int(parallel))),
        ("--pass_k", str(pass_k)),
        ("--calibrated", "True" if calibrated else "False"),
        ("--min_time_limit", f"{float(min_time_limit):g}"),
    ]
    if no_gt:
        pairs.append(("--no_gt", "True"))
    if selective:
        pairs.append(("--selective_evaluate", str(selective)))

    kept, dropped = supported_flag_pairs(pairs, text)
    command = [python, "-m", HARNESS_MODULE]
    for flag, value in kept:
        if value is None:
            command.append(flag)
        else:
            command.append(f"{flag}={value}")
    return command, dropped


# --------------------------------------------------------------------------- #
# result files / stale cleanup
# --------------------------------------------------------------------------- #


def resolve_result_paths(samples: Path | str) -> tuple[Path, Path]:
    """Return ``(eval_results, pass_at_k)`` paths exactly as the harness does."""
    samples = Path(samples)
    if not str(samples).endswith(".jsonl"):
        raise ValueError(f"official harness requires a .jsonl samples path, got {samples}")
    result_path = Path(str(samples).replace(".jsonl", "_eval_results.json"))
    pass_path = Path(str(result_path).replace("eval_results.json", "pass_at_k.json"))
    return result_path, pass_path


def clear_stale_results(samples: Path | str) -> list[Path]:
    """Remove previous result files (the harness would ask on stdin otherwise)."""
    removed: list[Path] = []
    for path in resolve_result_paths(samples):
        if path.exists():
            path.unlink()
            removed.append(path)
    return removed


# --------------------------------------------------------------------------- #
# output parsing
# --------------------------------------------------------------------------- #


def _coerce_number(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(_NUMBER, str(value))
    if not match:
        raise ValueError(f"cannot parse pass@1 value: {value!r}")
    return float(match.group(0))


def parse_pass_at_1_text(output: str) -> float:
    """Parse ``pass@1`` from the harness output (ANSI escapes and np wrappers ok)."""
    text = _ANSI_RE.sub("", output or "")
    matches = _PASS_AT_1_RE.findall(text)
    if not matches:
        tail = "\n".join(text.splitlines()[-8:])
        raise ValueError(f"could not find pass@1 in harness output:\n{tail}")
    rate = float(matches[-1])
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"pass@1 out of range [0, 1]: {rate}")
    return rate


def parse_pass_at_1_file(path: Path | str) -> float | None:
    """Parse ``pass@1`` from the official ``*_pass_at_k.json`` file."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or "pass@1" not in payload:
        return None
    rate = _coerce_number(payload["pass@1"])
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"pass@1 out of range [0, 1]: {rate}")
    return rate


def parse_eval_results(path: Path | str) -> dict[str, Any] | None:
    """Summarise the official ``*_eval_results.json`` file."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    evals = payload.get("eval") if isinstance(payload, dict) else None
    if not isinstance(evals, dict):
        return None
    total = len(evals)
    samples = 0
    passed = 0
    for task_results in evals.values():
        if not isinstance(task_results, list):
            continue
        samples += len(task_results)
        if any(
            isinstance(item, dict) and item.get("status") == "pass"
            for item in task_results
        ):
            passed += 1
    return {"total": total, "passed": passed, "samples": samples}


def count_unique_task_ids(samples: Path | str) -> int:
    """Count unique ``task_id`` values in a samples jsonl file."""
    seen: set[str] = set()
    for line in Path(samples).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and isinstance(record.get("task_id"), str):
            seen.add(record["task_id"])
    return len(seen)


# --------------------------------------------------------------------------- #
# execution
# --------------------------------------------------------------------------- #


def run_evaluation(
    command: list[str],
    *,
    timeout: float,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run the harness in its own process group and kill it on timeout."""
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        env=env,
    )
    started = time.perf_counter()
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except ProcessLookupError:  # pragma: no cover - already gone
            pass
        stdout, stderr = process.communicate()
    return {
        "returncode": process.returncode,
        "stdout": stdout or "",
        "stderr": stderr or "",
        "timed_out": timed_out,
        "seconds": round(time.perf_counter() - started, 3),
    }


def score(
    samples: Path | str,
    *,
    subset: str = "full",
    split: str = "instruct",
    parallel: int = 8,
    pass_k: str = "1",
    calibrated: bool = True,
    min_time_limit: float = 1.0,
    no_gt: bool = False,
    selective: str = "",
    timeout: float = DEFAULT_TIMEOUT,
    auto_install: bool = True,
    dataset: Path | str | None = None,
    use_local_dataset: bool = True,
) -> dict[str, Any]:
    """Run the official evaluation and return the ``score.json`` payload."""
    samples = Path(samples)
    if not samples.exists():
        raise FileNotFoundError(f"samples file not found: {samples}")
    resolve_result_paths(samples)  # validates the extension

    version = ensure_harness(auto_install=auto_install)
    text = help_text()

    override: Path | None = None
    if use_local_dataset and subset == "full":
        candidate = Path(dataset) if dataset is not None else DEFAULT_DATASET_JSONL
        if candidate.suffix == ".parquet":
            raise ValueError(
                f"--dataset must be the jsonl produced by fetch_dataset.py, got {candidate}; "
                "run: python bench/bigcodebench/fetch_dataset.py"
            )
        if candidate.exists():
            override = candidate

    command, dropped = build_command(
        samples,
        split=split,
        subset=subset,
        parallel=parallel,
        pass_k=pass_k,
        calibrated=calibrated,
        min_time_limit=min_time_limit,
        no_gt=no_gt,
        selective=selective,
        text=text,
    )
    command_line = shlex.join(command)

    env = os.environ.copy()
    if override is not None:
        # The harness honours this variable and skips its Hugging Face download,
        # so evaluation runs on the sha256-verified v0.1.4 parquet cache.
        env["BIGCODEBENCH_OVERRIDE_PATH"] = str(override)

    removed = clear_stale_results(samples)
    print(f"[score_bcb] command: {command_line}", file=sys.stderr, flush=True)
    if override is not None:
        print(f"[score_bcb] dataset override: {override}", file=sys.stderr, flush=True)
    if dropped:
        print(
            f"[score_bcb] dropped flags not advertised by --help: {', '.join(dropped)}",
            file=sys.stderr,
            flush=True,
        )
    if removed:
        print(
            f"[score_bcb] removed stale results: {', '.join(str(path) for path in removed)}",
            file=sys.stderr,
            flush=True,
        )

    run = run_evaluation(command, timeout=timeout, env=env)
    if run["timed_out"]:
        print(
            f"[score_bcb] evaluation cut at --timeout {timeout}s "
            "(full evaluation needs more time on this VM); no numbers recorded",
            file=sys.stderr,
            flush=True,
        )

    result_path, pass_path = resolve_result_paths(samples)
    summary = parse_eval_results(result_path)
    rate: float | None = None
    gt_pass_rate: float | None = None
    if not run["timed_out"]:
        rate = parse_pass_at_1_file(pass_path)
        if rate is None:
            try:
                rate = parse_pass_at_1_text(run["stdout"] + "\n" + run["stderr"])
            except ValueError:
                rate = None
        if pass_path.exists():
            try:
                saved = json.loads(pass_path.read_text(encoding="utf-8"))
                value = saved.get("gt_pass_rate") if isinstance(saved, dict) else None
                if value is not None:
                    gt_pass_rate = _coerce_number(value)
            except (OSError, json.JSONDecodeError):
                gt_pass_rate = None

    total = (summary or {}).get("total") or count_unique_task_ids(samples)
    passed = (summary or {}).get("passed")
    payload: dict[str, Any] = {
        "pass@1": rate,
        "passed": passed,
        "total": int(total),
        "harness": HARNESS_PACKAGE,
        "harness_version": version,
        "command_line": command_line,
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "samples": str(samples),
        "split": split,
        "subset": subset,
        "calibrated": calibrated,
        "pass_k": pass_k,
        "parallel": int(parallel),
        "min_time_limit": float(min_time_limit),
        "no_gt": bool(no_gt),
        "returncode": run["returncode"],
        "timed_out": run["timed_out"],
        "seconds": run["seconds"],
        "dataset_override": str(override) if override is not None else None,
        "gt_pass_rate": gt_pass_rate,
        "samples_evaluated": (summary or {}).get("samples"),
        "stdout_tail": run["stdout"][-800:],
        "stderr_tail": run["stderr"][-800:],
    }

    if run["timed_out"]:
        payload["error"] = (
            f"evaluation timed out after {timeout}s; process group killed, "
            "no pass@1 was parsed"
        )
    elif rate is None:
        payload["error"] = (
            f"could not parse pass@1 (harness exit {run['returncode']}); see "
            "stdout_tail/stderr_tail for the real error"
        )
    elif run["returncode"] not in (0, None):
        payload["pass@1"] = None
        payload["error"] = f"harness exited with code {run['returncode']}"
    return payload


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score a BigCodeBench samples file with the official "
        "bigcodebench.evaluate harness"
    )
    parser.add_argument("--samples", required=True, help="samples jsonl file")
    parser.add_argument(
        "--out",
        default=None,
        help="score.json output path (default: next to --samples)",
    )
    parser.add_argument(
        "--subset",
        default="full",
        choices=("full", "hard"),
        help="official subset name",
    )
    parser.add_argument(
        "--split", default="instruct", choices=("instruct", "complete")
    )
    parser.add_argument("--pass-k", default="1", help="official --pass_k value")
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--min-time-limit", type=float, default=1.0)
    parser.add_argument(
        "--calibrated", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--no-gt", action="store_true", help="skip groundtruth timing")
    parser.add_argument(
        "--selective",
        default="",
        help="comma-separated task ids for the official --selective_evaluate",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="jsonl produced by fetch_dataset.py "
        "(default: bench/bigcodebench/data/v0.1.4.jsonl when present)",
    )
    parser.add_argument(
        "--no-local-dataset",
        action="store_true",
        help="let the official harness download the dataset from Hugging Face",
    )
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="fail instead of pip-installing bigcodebench when it is missing",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="wall-clock limit for the whole evaluation subprocess (seconds)",
    )
    parser.add_argument("--json", action="store_true", help="print the payload as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    samples = Path(args.samples)
    score_path = (
        Path(args.out) if args.out else samples.parent / "score.json"
    )

    try:
        payload = score(
            samples,
            subset=args.subset,
            split=args.split,
            parallel=args.parallel,
            pass_k=args.pass_k,
            calibrated=args.calibrated,
            min_time_limit=args.min_time_limit,
            no_gt=args.no_gt,
            selective=args.selective,
            timeout=args.timeout,
            auto_install=not args.no_install,
            dataset=args.dataset,
            use_local_dataset=not args.no_local_dataset,
        )
    except Exception as exc:  # noqa: BLE001 - reported as a CLI error
        print(f"[score_bcb] error: {exc}", file=sys.stderr)
        return 2

    write_json_atomic(score_path, payload)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        if payload["pass@1"] is None:
            print(f"pass@1: unavailable -> {score_path}", file=sys.stderr)
            print(f"error: {payload.get('error')}", file=sys.stderr)
        else:
            print(
                f"pass@1: {payload['pass@1']:.4f}  "
                f"passed: {payload['passed']}/{payload['total']}  "
                f"-> {score_path}"
            )
        print(f"command: {payload['command_line']}")
    return 0 if payload["pass@1"] is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
