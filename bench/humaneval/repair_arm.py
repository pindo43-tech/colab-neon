"""HumanEval with an EXECUTION-FEEDBACK repair arm.

Plain ``run_humaneval.py`` is single-shot: the model never sees the official
tests, so tools/agents cannot help.  This module adds a *measurable* variant:

* **Round 0** uses exactly the same message as ``run_humaneval.py``.
* The candidate code (``prompt + completion``) is executed against the
  problem's official ``test`` in an isolated subprocess (temporary directory,
  ``python -I``, 10 s timeout, cleaned environment).
* When it fails and rounds remain, the model receives the official test, the
  current full file and the tail of the traceback, and must return the whole
  file in a ``\u0060\u0060\u0060python`` fence.
* The loop stops at the first pass or when rounds are exhausted.

The *final* number must still come from the official ``human-eval`` harness:
the regression sidecar writes ``samples.jsonl`` in the official format
(``{"task_id", "completion"}`` where ``completion`` is the code *after* the
prompt), so ``score_humaneval.py`` can score it unchanged.

This is a **non-standard HumanEval variant**.  Report it separately from plain
pass@1 and never merge the two numbers.

Usage::

    python bench/humaneval/repair_arm.py \
        --out /content/humaneval_repair/ \
        --rounds 3 --temp 0.2 --limit 164 --port 8000 \
        --max-tokens 700 --concurrency 8 --no-thinking \
        --baseline-samples /content/humaneval/samples.jsonl

Only the standard library is used.  ``--host`` is restricted to loopback and
the script never binds a port, downloads models or touches the live server.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:  # package import (tests, ``python -m bench.humaneval.repair_arm``)
    from . import fetch_dataset, run_humaneval, score_humaneval  # type: ignore[import-not-found]
except ImportError:  # script import (``python bench/humaneval/repair_arm.py``)
    import fetch_dataset  # type: ignore[no-redef]
    import run_humaneval  # type: ignore[no-redef]
    import score_humaneval  # type: ignore[no-redef]

REPAIR_INSTRUCTION = (
    "Corrige el archivo para que pase este test. Devuelve SOLO el bloque "
    "```python completo del archivo."
)

ERROR_TAIL_LINES = 15
DEFAULT_TEST_TIMEOUT = 10.0
SAMPLES_NAME = "samples.jsonl"
PER_PROBLEM_NAME = "per_problem.jsonl"
REPORT_NAME = "report.json"


# --------------------------------------------------------------------------- #
# messages / code reconstruction
# --------------------------------------------------------------------------- #


def build_repair_message(test_code: str, current_file: str, error_tail: str) -> str:
    """Repair prompt: official test + current file + last error lines.

    The instruction is deliberate: the model must return the *whole* file so
    the repair round can be executed again deterministically.
    """
    return (
        REPAIR_INSTRUCTION
        + "\n\nTest oficial:\n```python\n"
        + (test_code or "").strip("\n")
        + "\n```\n\nArchivo actual:\n```python\n"
        + (current_file or "").rstrip("\n")
        + "\n```\n\nUltimo error:\n```\n"
        + (error_tail or "").strip("\n")
        + "\n```\n"
    )


def assemble_file(prompt: str, completion: str) -> str:
    """Official HumanEval concatenation: ``prompt + completion`` (verbatim)."""
    return (prompt or "") + (completion or "")


def reconstruct_completion(
    prompt: str, final_code: str, entry_point: str = ""
) -> str:
    """Return the code *after* the prompt, preserving indentation.

    ``final_code`` may be the full file (prompt echoed back) or only the
    continuation.  The exact prompt prefix is removed first; otherwise the
    line-anchored echo stripper from ``run_humaneval`` handles a repeated
    signature/docstring.  Only leading blank lines are removed: the four
    spaces of a function body are semantic and must survive.
    """
    code = final_code or ""
    if not prompt:
        return code.lstrip("\n")

    stripped = code.lstrip("\n")
    if stripped.startswith(prompt):
        return stripped[len(prompt):].lstrip("\n")

    prompt_stripped = prompt.strip()
    if prompt_stripped and stripped.startswith(prompt_stripped):
        return stripped[len(prompt_stripped):].lstrip("\n")

    # Signature-only / partial echo: anchored on ``def <entry_point>``.
    return run_humaneval.strip_echoed_prompt(prompt, code, entry_point)


def extract_round_completion(raw: str | None, problem: dict) -> str:
    """Fence extraction + prompt-prefix removal for one model response."""
    return reconstruct_completion(
        problem.get("prompt", ""),
        run_humaneval.extract_code(raw),
        problem.get("entry_point", ""),
    )


# --------------------------------------------------------------------------- #
# sandboxed execution
# --------------------------------------------------------------------------- #


@dataclass
class TestOutcome:
    """Result of one local execution attempt."""

    passed: bool
    returncode: int
    error_tail: str
    output: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "returncode": self.returncode,
            "error_tail": self.error_tail,
        }


def tail_lines(text: str, limit: int = ERROR_TAIL_LINES) -> str:
    """Last ``limit`` non-empty lines of ``text`` (traceback tail)."""
    lines = [line for line in (text or "").splitlines() if line.strip()]
    return "\n".join(lines[-limit:])


def _sandbox_env(home: str) -> dict[str, str]:
    """Minimal environment; proxy variables point at a dead local port.

    This is a best-effort isolation (no kernel namespaces on macOS/Colab),
    enough for official HumanEval tests which never use the network.
    """
    dead_proxy = "http://127.0.0.1:9"
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": home,
        "TMPDIR": home,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "http_proxy": dead_proxy,
        "https_proxy": dead_proxy,
        "HTTP_PROXY": dead_proxy,
        "HTTPS_PROXY": dead_proxy,
        "ALL_PROXY": dead_proxy,
        "NO_PROXY": "",
    }


# Prepended to the sandboxed program: official HumanEval tests never use the
# network, and this makes an accidental attempt fail loudly instead of hanging.
_NETWORK_GUARD = (
    "import socket as _he_socket\n"
    "class _HeNoNetworkSocket(_he_socket.socket):\n"
    "    def __init__(self, *args, **kwargs):\n"
    "        raise OSError('network access is disabled in the HumanEval sandbox')\n"
    "_he_socket.socket = _HeNoNetworkSocket\n"
    "def _he_no_network(*args, **kwargs):\n"
    "    raise OSError('network access is disabled in the HumanEval sandbox')\n"
    "_he_socket.create_connection = _he_no_network\n"
)


def _program_source(candidate_file: str, test_code: str, entry_point: str) -> str:
    source = _NETWORK_GUARD + "\n" + (candidate_file or "")
    if not source.endswith("\n"):
        source += "\n"
    source += test_code or ""
    if not source.endswith("\n"):
        source += "\n"
    source += f"\ncheck({entry_point})\n"
    return source


def run_official_test(
    candidate_file: str,
    test_code: str,
    entry_point: str,
    *,
    timeout: float = DEFAULT_TEST_TIMEOUT,
    python: str | None = None,
) -> TestOutcome:
    """Execute ``candidate_file + test + check(entry_point)`` in a sandbox.

    A temporary directory holds the script; the interpreter runs isolated
    (``-I``) with a cleaned environment and a hard timeout.  Running from a
    temp-dir file (rather than ``-c``) keeps source lines in the traceback, so
    the repair prompt can quote the failing assertion.  Assertions and
    exceptions are reported through the last traceback lines only.
    """
    interpreter = python or sys.executable
    source = _program_source(candidate_file, test_code, entry_point)
    with tempfile.TemporaryDirectory(prefix="humaneval-repair-") as tmpdir:
        script = Path(tmpdir) / "main.py"
        script.write_text(source, encoding="utf-8")
        try:
            completed = subprocess.run(
                [interpreter, "-I", str(script)],
                cwd=tmpdir,
                env=_sandbox_env(tmpdir),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return TestOutcome(
                passed=False,
                returncode=124,
                error_tail=f"TimeoutExpired: execution exceeded {timeout:g}s",
                output="",
            )
        output = (completed.stderr or "") + "\n" + (completed.stdout or "")
        tail = tail_lines(output)
        return TestOutcome(
            passed=completed.returncode == 0,
            returncode=completed.returncode,
            error_tail=tail,
            output=output[-4000:],
        )


# --------------------------------------------------------------------------- #
# per-problem repair loop
# --------------------------------------------------------------------------- #

SampleFn = Callable[[str], str]
TestFn = Callable[[str], TestOutcome]


def repair_problem(
    problem: dict,
    sample_fn: SampleFn,
    run_tests: TestFn,
    *,
    rounds: int = 3,
) -> dict[str, Any]:
    """Run round 0 plus up to ``rounds - 1`` execution-feedback repairs.

    ``rounds`` counts generation attempts *including* round 0.  ``sample_fn``
    receives the user message and returns raw model text; ``run_tests``
    receives the assembled ``prompt + completion`` file and returns a
    :class:`TestOutcome`.  Both are injectable so the loop stays pure in tests.

    Returns a record with ``rounds_used``, ``passed_final``, per-round
    outcomes, final file/completion and (if any) the last error.
    """
    attempts = max(1, int(rounds))
    prompt = problem.get("prompt", "")
    entry_point = problem.get("entry_point", "")
    test_code = problem.get("test", "")

    current_file = ""
    completion = ""
    passed_final = False
    rounds_used = 0
    round_records: list[dict[str, Any]] = []
    last_error: str | None = None

    for round_index in range(attempts):
        rounds_used = round_index + 1
        if round_index == 0:
            message = run_humaneval.build_user_message(problem)
        else:
            message = build_repair_message(test_code, current_file, last_error or "")

        try:
            raw = sample_fn(message)
        except Exception as exc:  # noqa: BLE001 - one problem must not kill the run
            last_error = f"sampling error: {exc}"
            round_records.append(
                {
                    "round": round_index,
                    "passed": False,
                    "error_tail": tail_lines(last_error),
                    "chars": len(current_file),
                }
            )
            continue

        completion = extract_round_completion(raw, problem)
        current_file = assemble_file(prompt, completion)

        try:
            outcome = run_tests(current_file)
        except Exception as exc:  # noqa: BLE001 - reported as a failed attempt
            outcome = TestOutcome(
                passed=False,
                returncode=-1,
                error_tail=tail_lines(f"execution error: {exc}"),
            )

        round_records.append(
            {
                "round": round_index,
                "passed": outcome.passed,
                "returncode": outcome.returncode,
                "error_tail": outcome.error_tail,
                "chars": len(current_file),
            }
        )
        last_error = None if outcome.passed else outcome.error_tail

        if outcome.passed:
            passed_final = True
            break

    return {
        "task_id": problem.get("task_id", ""),
        "rounds_used": rounds_used,
        "passed_final": passed_final,
        "rounds": round_records,
        "chars": len(current_file),
        "completion_chars": len(completion),
        "error": last_error,
        "completion": completion,
    }


# --------------------------------------------------------------------------- #
# jsonl / report
# --------------------------------------------------------------------------- #


def load_jsonl_records(path: Path | str) -> list[dict[str, Any]]:
    """Load a jsonl file, ignoring blank/corrupt lines and non-object rows."""
    path = Path(path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def read_per_problem_results(samples: Path | str) -> dict[str, bool] | None:
    """Per-task pass flags from ``<samples>_results.jsonl`` (official sidecar)."""
    results_path = Path(str(samples) + "_results.jsonl")
    if not results_path.exists():
        return None
    flags: dict[str, bool] = {}
    for record in load_jsonl_records(results_path):
        task_id = record.get("task_id")
        if isinstance(task_id, str):
            flags[task_id] = bool(record.get("passed"))
    return flags


def build_report(
    per_problem: list[dict[str, Any]],
    *,
    baseline_passed: dict[str, bool] | None = None,
    repaired_passed: dict[str, bool] | None = None,
    wall_s: float = 0.0,
    baseline_samples: str | None = None,
    samples: str | None = None,
    scoring_source: str = "local",
    scoring_error: str | None = None,
) -> dict[str, Any]:
    """Aggregate per-problem records into the public ``report.json`` payload.

    ``repaired_passed`` (official results) wins over the local ``passed_final``
    flag.  ``fixed_by_repair``/``broken_by_repair`` are only computed when a
    baseline per-problem map is available.
    """
    records = list(per_problem)
    task_ids = [record.get("task_id", "") for record in records]

    if repaired_passed is not None:
        repaired_map: dict[str, bool] = dict(repaired_passed)
        local_repaired = {tid: False for tid in task_ids}
    else:
        repaired_map = {}
        local_repaired = {
            record.get("task_id", ""): bool(record.get("passed_final")) for record in records
        }

    fixed = 0
    broken = 0
    enriched: list[dict[str, Any]] = []
    for record in records:
        task_id = record.get("task_id", "")
        if repaired_passed is not None:
            repaired_flag = bool(repaired_map.get(task_id, False))
        else:
            repaired_flag = bool(local_repaired.get(task_id, False))
        baseline_flag = (
            bool(baseline_passed.get(task_id, False))
            if baseline_passed is not None
            else None
        )
        if baseline_flag is not None:
            if not baseline_flag and repaired_flag:
                fixed += 1
            elif baseline_flag and not repaired_flag:
                broken += 1
        enriched.append(
            {
                "task_id": task_id,
                "rounds_used": record.get("rounds_used", 0),
                "passed_final": bool(record.get("passed_final")),
                "baseline_passed": baseline_flag,
                "repaired_passed": repaired_flag,
                "chars": record.get("chars", 0),
                "completion_chars": record.get("completion_chars", 0),
                "error": record.get("error"),
            }
        )

    baseline_rate: float | None = None
    if baseline_passed:
        baselines = [
            baseline_passed[task_id]
            for task_id in task_ids
            if task_id in baseline_passed
        ]
        if baselines:
            baseline_rate = sum(1 for flag in baselines if flag) / len(baselines)

    repaired_rate: float | None = None
    if records:
        repaired_flags = [
            bool(repaired_map.get(task_id, local_repaired.get(task_id, False)))
            for task_id in task_ids
        ]
        repaired_rate = sum(1 for flag in repaired_flags if flag) / len(repaired_flags)

    histogram = Counter(int(record.get("rounds_used", 0) or 0) for record in records)
    histogram_sorted = dict(sorted(histogram.items()))

    return {
        "baseline_samples": baseline_samples,
        "samples": samples,
        "baseline_pass@1": baseline_rate,
        "repaired_pass@1": repaired_rate,
        "fixed_by_repair": fixed if baseline_passed is not None else None,
        "broken_by_repair": broken if baseline_passed is not None else None,
        "net_delta": (fixed - broken) if baseline_passed is not None else None,
        "rounds_histogram": histogram_sorted,
        "per_problem": enriched,
        "scoring_source": scoring_source,
        "scoring_error": scoring_error,
        "wall_s": round(float(wall_s), 3),
    }


def format_delta_table(report: dict[str, Any]) -> str:
    """Human-readable delta table printed at the end of a run."""
    baseline = report.get("baseline_pass@1")
    repaired = report.get("repaired_pass@1")
    lines = ["", "execution-feedback repair arm"]
    lines.append(
        "  baseline pass@1 : "
        + ("n/a" if baseline is None else f"{baseline:.4f}")
    )
    lines.append(
        "  repaired pass@1 : "
        + ("n/a" if repaired is None else f"{repaired:.4f}")
    )
    fixed = report.get("fixed_by_repair")
    broken = report.get("broken_by_repair")
    net = report.get("net_delta")
    lines.append(f"  fixed {fixed if fixed is not None else 'n/a'}")
    lines.append(f"  broke {broken if broken is not None else 'n/a'}")
    if net is None:
        lines.append("  net delta n/a")
    else:
        lines.append(f"  net delta {'+' if net > 0 else ''}{net}")
    histogram = report.get("rounds_histogram") or {}
    if histogram:
        lines.append(
            "  rounds histogram: "
            + ", ".join(f"{key}: {value}" for key, value in histogram.items())
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# official scoring helpers
# --------------------------------------------------------------------------- #


def official_data_path(data_dir: Path | str | None) -> Path:
    directory = Path(data_dir) if data_dir is not None else fetch_dataset.DATA_DIR
    return directory / fetch_dataset.GZ_NAME


def score_with_official(
    samples: Path | str,
    data: Path | str,
    *,
    timeout: float = 5,
    n_workers: int = 8,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run ``score_humaneval.score``; return ``(payload, error)``.

    The official harness needs every problem attempted, so a ``--limit <
    164`` smoke run cannot be scored by it.  Callers fall back to the local
    execution flags in that case.
    """
    try:
        payload, _completed = score_humaneval.score(
            samples,
            data,
            timeout=timeout,
            n_workers=n_workers,
            auto_install=True,
        )
        return payload, None
    except Exception as exc:  # noqa: BLE001 - reported, never fatal
        return None, f"{type(exc).__name__}: {exc}"


def _baseline_map(
    samples: Path | str,
    data: Path | str,
    *,
    timeout: float,
    n_workers: int,
) -> tuple[dict[str, bool] | None, str | None]:
    """Reuse a fresh official results sidecar, else score the baseline."""
    samples_path = Path(samples)
    results_path = Path(str(samples_path) + "_results.jsonl")
    if (
        results_path.exists()
        and samples_path.exists()
        and results_path.stat().st_mtime >= samples_path.stat().st_mtime
    ):
        return read_per_problem_results(samples_path), None
    payload, error = score_with_official(samples_path, data, timeout=timeout, n_workers=n_workers)
    if payload is None:
        return None, error
    return read_per_problem_results(samples_path), None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HumanEval with execution-feedback repair (non-standard variant)"
    )
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="generation attempts per problem including round 0 (default 3)",
    )
    parser.add_argument("--temp", type=float, default=0.2, help="sampling temperature")
    parser.add_argument("--limit", type=int, default=164, help="number of problems")
    parser.add_argument("--host", default="127.0.0.1", help="loopback host only")
    parser.add_argument("--port", type=int, default=8000, help="llama.cpp port")
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--model", default="local", help="model name sent to the server")
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument(
        "--test-timeout",
        type=float,
        default=DEFAULT_TEST_TIMEOUT,
        help="sandboxed test timeout in seconds (default 10)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip task ids already present in per_problem.jsonl and samples.jsonl",
    )
    parser.add_argument(
        "--no-thinking",
        dest="no_thinking",
        action="store_true",
        default=True,
        help="send chat_template_kwargs={enable_thinking:false} (default)",
    )
    parser.add_argument(
        "--thinking",
        dest="no_thinking",
        action="store_false",
        help="allow the model to emit reasoning (not recommended for this budget)",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="dataset cache directory (default: bench/humaneval/data)",
    )
    parser.add_argument(
        "--baseline-samples",
        default=None,
        help="plain pass@1 samples.jsonl used to compute the per-task delta",
    )
    parser.add_argument(
        "--score-timeout", type=float, default=5, help="official per-test timeout"
    )
    parser.add_argument(
        "--score-workers", type=int, default=8, help="official harness workers"
    )
    return parser


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        host = run_humaneval.validate_host(args.host)
    except ValueError as exc:
        print(f"[repair] error: {exc}", file=sys.stderr)
        return 2
    if not (1 <= args.port <= 65535):
        print(f"[repair] error: --port out of range: {args.port}", file=sys.stderr)
        return 2
    if args.rounds < 1:
        print(f"[repair] error: --rounds must be >= 1, got {args.rounds}", file=sys.stderr)
        return 2
    if args.concurrency < 1:
        print(f"[repair] error: --concurrency must be >= 1, got {args.concurrency}", file=sys.stderr)
        return 2
    if args.limit < 1:
        print(f"[repair] error: --limit must be >= 1, got {args.limit}", file=sys.stderr)
        return 2
    if args.test_timeout <= 0:
        print(f"[repair] error: --test-timeout must be > 0", file=sys.stderr)
        return 2

    data_path = official_data_path(args.data_dir)
    try:
        problems = fetch_dataset.prepare(args.data_dir)
    except Exception as exc:  # noqa: BLE001 - reported as a CLI error
        print(f"[repair] error: could not load dataset: {exc}", file=sys.stderr)
        return 2

    problems = problems[: min(args.limit, len(problems))]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / SAMPLES_NAME
    per_problem_path = out_dir / PER_PROBLEM_NAME

    if not args.resume:
        for path in (samples_path, per_problem_path):
            if path.exists():
                path.unlink()
    else:
        done_ids = run_humaneval.load_done_task_ids(per_problem_path) & (
            run_humaneval.load_done_task_ids(samples_path)
        )
        problems = [p for p in problems if p.get("task_id") not in done_ids]

    existing_records = load_jsonl_records(per_problem_path)
    base_url = run_humaneval.base_url_for(host, args.port)

    def sample_fn(message: str) -> str:
        return run_humaneval.chat_completion(
            base_url,
            message,
            model=args.model,
            temperature=args.temp,
            max_tokens=args.max_tokens,
            timeout=args.request_timeout,
            disable_thinking=args.no_thinking,
        )

    def make_run_tests(problem: dict) -> TestFn:
        def run_tests(file_text: str) -> TestOutcome:
            return run_official_test(
                file_text,
                problem.get("test", ""),
                problem.get("entry_point", ""),
                timeout=args.test_timeout,
            )

        return run_tests

    started = time.perf_counter()
    if not problems:
        print("[repair] nothing to do: all requested problems already recorded", flush=True)
    else:
        print(
            f"[repair] {len(problems)} problems, rounds={args.rounds}, "
            f"concurrency={args.concurrency}, temp={args.temp}, "
            f"thinking={not args.no_thinking} via {base_url}",
            flush=True,
        )

    new_records: list[dict[str, Any]] = []

    def work(problem: dict) -> dict[str, Any]:
        return repair_problem(
            problem,
            sample_fn,
            make_run_tests(problem),
            rounds=args.rounds,
        )

    completed = 0
    if problems:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {pool.submit(work, problem): problem for problem in problems}
            for future in as_completed(futures):
                problem = futures[future]
                try:
                    record = future.result()
                except Exception as exc:  # noqa: BLE001 - one problem must not kill the run
                    record = {
                        "task_id": problem.get("task_id", ""),
                        "rounds_used": 0,
                        "passed_final": False,
                        "rounds": [],
                        "chars": 0,
                        "completion_chars": 0,
                        "error": f"{type(exc).__name__}: {exc}",
                        "completion": "",
                    }
                new_records.append(record)
                _append_jsonl(
                    per_problem_path,
                    {key: value for key, value in record.items() if key != "completion"},
                )
                _append_jsonl(
                    samples_path,
                    {"task_id": record["task_id"], "completion": record.get("completion", "")},
                )
                completed += 1
                if completed % 20 == 0 or completed == len(problems):
                    elapsed = time.perf_counter() - started
                    passed = sum(
                        1 for item in new_records if item.get("passed_final")
                    )
                    print(
                        f"[repair] {completed}/{len(problems)} problems, "
                        f"{passed} passed locally, {elapsed:.1f}s",
                        flush=True,
                    )

    wall_s = time.perf_counter() - started
    all_records = existing_records + new_records

    # Local per-problem flags are the fallback if the official score fails.
    repaired_official: dict[str, bool] | None = None
    scoring_source = "local"
    scoring_error: str | None = None
    repaired_payload: dict[str, Any] | None = None

    if samples_path.exists():
        repaired_payload, scoring_error = score_with_official(
            samples_path,
            data_path,
            timeout=args.score_timeout,
            n_workers=args.score_workers,
        )
        if repaired_payload is not None:
            sidecar = read_per_problem_results(samples_path)
            if sidecar:
                repaired_official = sidecar
                scoring_source = "official"

    baseline_map: dict[str, bool] | None = None
    baseline_error: str | None = None
    if args.baseline_samples:
        baseline_map, baseline_error = _baseline_map(
            args.baseline_samples,
            data_path,
            timeout=args.score_timeout,
            n_workers=args.score_workers,
        )
        if not baseline_map:
            baseline_map = None

    report = build_report(
        all_records,
        baseline_passed=baseline_map,
        repaired_passed=repaired_official,
        wall_s=wall_s,
        baseline_samples=args.baseline_samples,
        samples=str(samples_path),
        scoring_source=scoring_source,
        scoring_error=scoring_error,
    )
    if baseline_error:
        report["baseline_error"] = baseline_error
    if repaired_payload is not None:
        report["repaired_official"] = {
            "pass@1": repaired_payload.get("pass@1"),
            "passed": repaired_payload.get("passed"),
            "total": repaired_payload.get("total"),
            "command_line": repaired_payload.get("command_line"),
        }

    _write_json_atomic(out_dir / REPORT_NAME, report)

    print(format_delta_table(report), flush=True)
    print(f"[repair] wrote {samples_path}, {per_problem_path}, {out_dir / REPORT_NAME}", flush=True)
    if scoring_source != "official":
        print(
            "[repair] WARNING: official harness did not produce per-problem results; "
            "repaired_pass@1 is the local-execution estimate. Run the full 164 "
            "problems and install human-eval for the official number.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
