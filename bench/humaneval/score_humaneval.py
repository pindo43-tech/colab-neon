"""Score a HumanEval samples file with the official OpenAI harness.

The official harness (verified with ``human-eval`` 1.0.3) exposes the console
script ``evaluate_functional_correctness``.  This wrapper shells out to it with
the documented flags, prints the exact command line, parses ``pass@1`` and
writes a ``score.json`` next to the samples file.

Official output is a Python dict, e.g. ``{'pass@1': 0.4573}`` (newer NumPy may
render ``np.float64(0.4573)``), so the parser accepts JSON, Python dict repr and
table/``key: value`` forms.

Usage::

    python bench/humaneval/score_humaneval.py \
        --samples /content/humaneval/samples.jsonl \
        --data bench/humaneval/data/HumanEval.jsonl.gz [--json]

Only the standard library is used; the harness itself runs in a subprocess.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.metadata
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HARNESS_ENTRY = "evaluate_functional_correctness"
HARNESS_PACKAGE = "human-eval"
HARNESS_VERSION_FALLBACK = "unknown"
DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "HumanEval.jsonl.gz"

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_PASS_AT_1_RE = re.compile(
    rf"pass@1\W{{0,4}}(?:np\.float(?:16|32|64)\(\s*)?({_NUMBER})"
)


# --------------------------------------------------------------------------- #
# harness discovery / install
# --------------------------------------------------------------------------- #


def find_harness() -> str | None:
    """Return the ``evaluate_functional_correctness`` executable, if present."""
    found = shutil.which(HARNESS_ENTRY)
    if found:
        return found
    candidate = Path(sys.executable).parent / HARNESS_ENTRY
    if candidate.exists():
        return str(candidate)
    return None


def pip_install_commands() -> list[list[str]]:
    """Candidate ``pip install human-eval`` commands, most specific first."""
    commands: list[list[str]] = []
    if importlib.util.find_spec("pip") is not None:
        commands.append([sys.executable, "-m", "pip", "install", "-q", HARNESS_PACKAGE])
    python3 = shutil.which("python3")
    if python3 and python3 != sys.executable:
        commands.append([python3, "-m", "pip", "install", "-q", HARNESS_PACKAGE])
    pip = shutil.which("pip3") or shutil.which("pip")
    if pip:
        commands.append([pip, "install", "-q", HARNESS_PACKAGE])
    return commands


def _harness_in_interpreter_bin(command: list[str]) -> str | None:
    candidate = Path(command[0]).resolve().parent / HARNESS_ENTRY
    if candidate.exists():
        return str(candidate)
    return None


def install_harness() -> str:
    """Install ``human-eval`` with pip when the console script is missing."""
    commands = pip_install_commands()
    if not commands:
        raise RuntimeError(
            f"no pip found; install {HARNESS_PACKAGE} manually and rerun"
        )
    errors: list[str] = []
    for command in commands:
        print(f"[score] installing harness: {shlex.join(command)}", file=sys.stderr)
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip().splitlines()
            errors.append(f"{shlex.join(command)} -> exit {completed.returncode}: {detail[-1] if detail else ''}")
            continue
        harness = find_harness() or _harness_in_interpreter_bin(command)
        if harness:
            return harness
        errors.append(f"{shlex.join(command)} -> installed but {HARNESS_ENTRY} not found")
    raise RuntimeError("could not install human-eval: " + " | ".join(errors))


def ensure_harness(auto_install: bool = True) -> str:
    harness = find_harness()
    if harness:
        return harness
    if not auto_install:
        raise RuntimeError(
            f"{HARNESS_ENTRY} not found; install it with: "
            f"{sys.executable} -m pip install -q {HARNESS_PACKAGE}"
        )
    return install_harness()


def harness_version() -> str:
    try:
        return importlib.metadata.version(HARNESS_PACKAGE)
    except importlib.metadata.PackageNotFoundError:
        return HARNESS_VERSION_FALLBACK


# --------------------------------------------------------------------------- #
# problem counting / results
# --------------------------------------------------------------------------- #


def count_problems(problem_file: Path | str) -> int:
    """Count unique ``task_id`` values in the (optionally gzipped) dataset."""
    path = Path(problem_file)
    opener = gzip.open if path.name.endswith(".gz") else open
    task_ids: set[str] = set()
    with opener(path, "rt", encoding="utf-8") as handle:  # type: ignore[operator]
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            task_ids.add(record["task_id"])
    return len(task_ids)


def count_passed_tasks(samples: Path | str) -> int | None:
    """Count tasks with a passing sample from ``<samples>_results.jsonl``.

    Returns ``None`` when the official result file is absent (for example after
    a harness failure), so the caller can fall back to ``round(pass@1 * total)``.
    """
    results_path = Path(str(samples) + "_results.jsonl")
    if not results_path.exists():
        return None
    passed: set[str] = set()
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("passed") and record.get("task_id"):
            passed.add(record["task_id"])
    return len(passed)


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


def parse_pass_at_1(output: str, total: int) -> dict[str, Any]:
    """Parse ``pass@1`` from harness output and derive the passed count.

    Accepts JSON (``{"pass@1": 0.25}``), Python dict repr (``{'pass@1': 0.25}``
    or ``{'pass@1': np.float64(0.25)}``) and table / ``key: value`` text.
    """
    text = output or ""
    rate: float | None = None
    for raw_line in reversed(text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        candidate: float | None = None
        if line.startswith("{"):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict) and "pass@1" in payload:
                candidate = _coerce_number(payload["pass@1"])
        if candidate is None:
            match = _PASS_AT_1_RE.search(line)
            if match:
                candidate = float(match.group(1))
        if candidate is not None:
            rate = candidate
            break

    if rate is None:
        tail = "\n".join(text.splitlines()[-8:])
        raise ValueError(f"could not find pass@1 in harness output:\n{tail}")
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"pass@1 out of range [0, 1]: {rate}")

    total = int(total)
    if total <= 0:
        raise ValueError(f"total problem count must be positive, got {total}")
    passed = int(round(rate * total))
    passed = max(0, min(total, passed))
    return {"pass@1": rate, "passed": passed, "total": total}


# --------------------------------------------------------------------------- #
# command
# --------------------------------------------------------------------------- #


def build_score_command(
    harness: str | Path,
    samples: str | Path,
    data: str | Path,
    *,
    timeout: float = 5,
    n_workers: int = 8,
) -> list[str]:
    return [
        str(harness),
        str(samples),
        f"--problem_file={data}",
        f"--timeout={timeout}",
        f"--n_workers={n_workers}",
    ]


def run_score_command(
    command: list[str], *, harness_timeout: float = 1800.0
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, capture_output=True, text=True, timeout=harness_timeout
    )


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #


def score(
    samples: Path | str,
    data: Path | str = DEFAULT_DATA,
    *,
    timeout: float = 5,
    n_workers: int = 8,
    auto_install: bool = True,
    harness_timeout: float = 1800.0,
) -> tuple[dict[str, Any], subprocess.CompletedProcess[str]]:
    """Run the official harness and return ``(payload, completed_process)``."""
    samples = Path(samples)
    data = Path(data)
    if not samples.exists():
        raise FileNotFoundError(f"samples file not found: {samples}")
    if not data.exists():
        raise FileNotFoundError(
            f"problem file not found: {data}; run: python bench/humaneval/fetch_dataset.py"
        )

    harness = ensure_harness(auto_install=auto_install)
    total = count_problems(data)
    command = build_score_command(
        harness,
        samples,
        data,
        timeout=timeout,
        n_workers=n_workers,
    )
    command_line = shlex.join(command)
    print(f"[score] command: {command_line}", file=sys.stderr, flush=True)

    started = time.perf_counter()
    completed = run_score_command(command, harness_timeout=harness_timeout)
    duration = time.perf_counter() - started

    try:
        parsed = parse_pass_at_1(completed.stdout, total)
    except ValueError:
        parsed = parse_pass_at_1(completed.stdout + "\n" + completed.stderr, total)

    passed = count_passed_tasks(samples)
    if passed is None:
        passed = parsed["passed"]

    payload: dict[str, Any] = {
        "samples": str(samples),
        "problem_file": str(data),
        "command": command,
        "command_line": command_line,
        "pass@1": parsed["pass@1"],
        "passed": passed,
        "total": parsed["total"],
        "harness": HARNESS_PACKAGE,
        "harness_version": harness_version(),
        "n_workers": n_workers,
        "timeout": timeout,
        "returncode": completed.returncode,
        "harness_seconds": round(duration, 3),
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stdout_tail": completed.stdout[-800:],
        "stderr_tail": completed.stderr[-800:],
    }
    return payload, completed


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
        description="Score a HumanEval samples file with the official human-eval harness"
    )
    parser.add_argument("--samples", required=True, help="samples jsonl (one per sample index)")
    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA),
        help="official HumanEval.jsonl.gz problem file",
    )
    parser.add_argument(
        "--json", action="store_true", help="print the score payload as JSON"
    )
    parser.add_argument("--timeout", type=float, default=5, help="per-test timeout")
    parser.add_argument("--n-workers", type=int, default=8)
    parser.add_argument(
        "--score-out",
        default=None,
        help="output path (default: score.json next to --samples)",
    )
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="fail instead of pip-installing human-eval when the script is missing",
    )
    parser.add_argument(
        "--harness-timeout", type=float, default=1800.0, help="subprocess timeout (s)"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    samples = Path(args.samples)
    score_path = (
        Path(args.score_out)
        if args.score_out
        else samples.parent / "score.json"
    )

    try:
        payload, completed = score(
            samples,
            args.data,
            timeout=args.timeout,
            n_workers=args.n_workers,
            auto_install=not args.no_install,
            harness_timeout=args.harness_timeout,
        )
    except subprocess.TimeoutExpired as exc:
        print(f"[score] harness timed out after {exc.timeout}s", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - reported as CLI error
        print(f"[score] error: {exc}", file=sys.stderr)
        return 2

    write_json_atomic(score_path, payload)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(
            f"pass@1: {payload['pass@1']:.4f}  "
            f"passed: {payload['passed']}/{payload['total']}  "
            f"-> {score_path}"
        )
        print(f"command: {payload['command_line']}")
        if completed.returncode != 0:
            print(f"warning: harness exit code {completed.returncode}", file=sys.stderr)
    return 0 if completed.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
