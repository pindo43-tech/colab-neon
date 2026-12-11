"""Pure-logic tests for the HumanEval execution-feedback repair arm.

No network, no GPU, no model, no ``human-eval`` import.  The repair loop is
exercised with an injected ``sample_fn`` and ``run_tests``; one small test runs
the real sandboxed runner against trivial code to prove the wrapper works.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.humaneval import repair_arm, run_humaneval  # noqa: E402

PROMPT = 'def add(a, b):\n    """Return the sum of a and b."""\n'
TEST_CODE = (
    "def check(candidate):\n"
    "    assert candidate(1, 2) == 3\n"
    "    assert candidate(0, 0) == 0\n"
)
BODY = "    return a + b\n"


def _problem(
    index: int = 0,
    *,
    prompt: str = PROMPT,
    test: str = TEST_CODE,
    entry_point: str = "add",
) -> dict:
    return {
        "task_id": f"HumanEval/{index}",
        "prompt": prompt,
        "canonical_solution": BODY,
        "test": test,
        "entry_point": entry_point,
    }


def _outcome(passed: bool, tail: str = "") -> repair_arm.TestOutcome:
    return repair_arm.TestOutcome(
        passed=passed,
        returncode=0 if passed else 1,
        error_tail=tail,
    )


def _record(task_id: str, rounds_used: int, passed: bool) -> dict:
    return {
        "task_id": task_id,
        "rounds_used": rounds_used,
        "passed_final": passed,
        "rounds": [],
        "chars": 100,
        "completion_chars": 10,
        "error": None if passed else "AssertionError",
    }


# --------------------------------------------------------------------------- #
# repair message
# --------------------------------------------------------------------------- #


def test_repair_message_includes_test_file_error_tail_and_instruction():
    current_file = PROMPT + "    return a - b\n"
    last_error = (
        "Traceback (most recent call last):\n"
        '  File "main.py", line 12, in <module>\n'
        "    check(add)\n"
        '  File "main.py", line 3, in check\n'
        "    assert candidate(1, 2) == 3\n"
        "AssertionError"
    )
    message = repair_arm.build_repair_message(TEST_CODE, current_file, last_error)

    assert repair_arm.REPAIR_INSTRUCTION in message
    assert "SOLO el bloque" in message
    assert "assert candidate(1, 2) == 3" in message
    assert current_file.strip() in message
    assert "AssertionError" in message
    assert message.rstrip().endswith("```")


# --------------------------------------------------------------------------- #
# completion reconstruction
# --------------------------------------------------------------------------- #


def test_reconstruct_completion_strips_the_exact_prompt_prefix():
    final_file = PROMPT + BODY
    assert repair_arm.reconstruct_completion(PROMPT, final_file, "add") == BODY


def test_reconstruct_completion_keeps_leading_indentation():
    final_file = PROMPT + "        return a + b\n"
    assert (
        repair_arm.reconstruct_completion(PROMPT, final_file, "add")
        == "        return a + b\n"
    )


def test_reconstruct_completion_tolerates_leading_blank_lines_and_signature_echo():
    echoed = "def add(a, b):\n" + BODY
    assert repair_arm.reconstruct_completion(PROMPT, echoed, "add") == BODY

    padded = "\n\n" + PROMPT + BODY
    assert repair_arm.reconstruct_completion(PROMPT, padded, "add") == BODY


def test_reconstruct_completion_passes_through_a_body_only_reply():
    assert repair_arm.reconstruct_completion(PROMPT, BODY, "add") == BODY


# --------------------------------------------------------------------------- #
# regression: extraction must not dedent a continuation
# --------------------------------------------------------------------------- #


def test_repair_extraction_keeps_leading_indentation():
    raw = "```python\n    return a + b\n```\n"
    assert run_humaneval.extract_code(raw) == "    return a + b"
    assert (
        repair_arm.extract_round_completion(raw, _problem()) == "    return a + b"
    )


# --------------------------------------------------------------------------- #
# repair loop
# --------------------------------------------------------------------------- #


def test_round_zero_message_is_the_plain_humaneval_message():
    problem = _problem()
    seen: list[str] = []

    def sample_fn(message: str) -> str:
        seen.append(message)
        return "```python\n" + BODY + "```\n"

    result = repair_arm.repair_problem(
        problem,
        sample_fn,
        lambda _file: _outcome(True),
        rounds=3,
    )

    assert seen == [run_humaneval.build_user_message(problem)]
    assert result["rounds_used"] == 1
    assert result["passed_final"] is True


def test_repair_loop_passes_on_second_round_and_uses_the_error_tail():
    problem = _problem()
    messages: list[str] = []
    test_calls: list[str] = []
    outcomes = iter(
        [_outcome(False, "AssertionError: round 0"), _outcome(True)]
    )

    def sample_fn(message: str) -> str:
        messages.append(message)
        return "```python\n" + PROMPT + "    return a - b\n```\n"

    def run_tests(file_text: str) -> repair_arm.TestOutcome:
        test_calls.append(file_text)
        return next(outcomes)

    result = repair_arm.repair_problem(problem, sample_fn, run_tests, rounds=3)

    assert result["rounds_used"] == 2
    assert result["passed_final"] is True
    assert len(messages) == 2
    assert len(test_calls) == 2
    assert test_calls[0] == PROMPT + "    return a - b"
    assert "AssertionError: round 0" in messages[1]
    assert TEST_CODE.strip() in messages[1]
    assert [item["passed"] for item in result["rounds"]] == [False, True]


def test_repair_loop_stops_at_the_first_pass():
    problem = _problem()
    calls = {"samples": 0, "tests": 0}

    def sample_fn(_message: str) -> str:
        calls["samples"] += 1
        return BODY

    def run_tests(_file_text: str) -> repair_arm.TestOutcome:
        calls["tests"] += 1
        return _outcome(True)

    result = repair_arm.repair_problem(problem, sample_fn, run_tests, rounds=5)

    assert calls == {"samples": 1, "tests": 1}
    assert result["rounds_used"] == 1
    assert result["passed_final"] is True
    assert len(result["rounds"]) == 1


def test_repair_loop_stops_at_max_rounds_when_it_never_passes():
    problem = _problem()
    sample_calls = 0

    def sample_fn(_message: str) -> str:
        nonlocal sample_calls
        sample_calls += 1
        return "```python\n" + PROMPT + "    return a - b\n```\n"

    def run_tests(_file_text: str) -> repair_arm.TestOutcome:
        return _outcome(False, "AssertionError: still failing")

    result = repair_arm.repair_problem(problem, sample_fn, run_tests, rounds=3)

    assert sample_calls == 3
    assert result["rounds_used"] == 3
    assert result["passed_final"] is False
    assert len(result["rounds"]) == 3
    assert all(item["passed"] is False for item in result["rounds"])
    assert "still failing" in result["error"]
    # The best (last) completion is still emitted for the official scorer.
    assert result["completion"] == "    return a - b"


def test_sampling_error_is_recorded_and_does_not_abort_the_problem():
    problem = _problem()
    messages: list[str] = []

    def sample_fn(message: str) -> str:
        messages.append(message)
        if len(messages) == 1:
            raise RuntimeError("server exploded")
        return BODY

    result = repair_arm.repair_problem(
        problem,
        sample_fn,
        lambda _file: _outcome(True),
        rounds=2,
    )

    assert result["rounds_used"] == 2
    assert result["passed_final"] is True
    assert result["rounds"][0]["passed"] is False
    assert "server exploded" in result["rounds"][0]["error_tail"]


# --------------------------------------------------------------------------- #
# sandboxed execution (real subprocess, no network/model)
# --------------------------------------------------------------------------- #


def test_run_official_test_accepts_and_rejects_real_code():
    problem = _problem()

    good = repair_arm.run_official_test(
        PROMPT + BODY, problem["test"], problem["entry_point"], timeout=5
    )
    assert good.passed is True
    assert good.returncode == 0
    assert good.error_tail == ""

    bad = repair_arm.run_official_test(
        PROMPT + "    return a - b\n", problem["test"], problem["entry_point"], timeout=5
    )
    assert bad.passed is False
    assert bad.returncode != 0
    assert "assert candidate(1, 2) == 3" in bad.error_tail


def test_run_official_test_blocks_network_access():
    candidate = (
        "def boom():\n"
        "    import socket\n"
        "    socket.create_connection(('127.0.0.1', 9), timeout=1)\n"
    )
    test_code = "def check(candidate):\n    candidate()\n"

    outcome = repair_arm.run_official_test(candidate, test_code, "boom", timeout=5)

    assert outcome.passed is False
    assert "network access is disabled" in outcome.error_tail


# --------------------------------------------------------------------------- #
# report aggregation
# --------------------------------------------------------------------------- #


def test_report_aggregates_fixed_broken_net_and_histogram():
    records = [
        _record("HumanEval/0", 1, False),
        _record("HumanEval/1", 2, True),
        _record("HumanEval/2", 1, True),
        _record("HumanEval/3", 3, False),
    ]
    baseline = {
        "HumanEval/0": True,
        "HumanEval/1": False,
        "HumanEval/2": True,
        "HumanEval/3": False,
    }
    repaired = {
        "HumanEval/0": False,
        "HumanEval/1": True,
        "HumanEval/2": False,
        "HumanEval/3": False,
    }

    report = repair_arm.build_report(
        records,
        baseline_passed=baseline,
        repaired_passed=repaired,
        wall_s=1.25,
    )

    assert report["fixed_by_repair"] == 1  # HumanEval/1
    assert report["broken_by_repair"] == 2  # HumanEval/0, HumanEval/2
    assert report["net_delta"] == -1
    assert report["rounds_histogram"] == {1: 2, 2: 1, 3: 1}
    assert report["baseline_pass@1"] == pytest.approx(0.5)
    assert report["repaired_pass@1"] == pytest.approx(0.25)
    assert report["wall_s"] == 1.25
    assert report["scoring_source"] == "local"

    per_problem = {item["task_id"]: item for item in report["per_problem"]}
    assert per_problem["HumanEval/1"]["baseline_passed"] is False
    assert per_problem["HumanEval/1"]["repaired_passed"] is True


def test_report_without_baseline_uses_local_flags():
    records = [
        _record("HumanEval/0", 1, True),
        _record("HumanEval/1", 2, False),
    ]
    report = repair_arm.build_report(records, wall_s=0.5)

    assert report["fixed_by_repair"] is None
    assert report["broken_by_repair"] is None
    assert report["net_delta"] is None
    assert report["repaired_pass@1"] == pytest.approx(0.5)
    assert report["rounds_histogram"] == {1: 1, 2: 1}


def test_delta_table_prints_fixed_broke_and_net():
    report = {
        "baseline_pass@1": 0.5,
        "repaired_pass@1": 0.75,
        "fixed_by_repair": 2,
        "broken_by_repair": 1,
        "net_delta": 1,
        "rounds_histogram": {1: 3, 2: 1},
    }
    table = repair_arm.format_delta_table(report)

    assert "fixed 2" in table
    assert "broke 1" in table
    assert "net delta +1" in table
    assert "baseline pass@1" in table
    assert "repaired pass@1" in table


def test_read_per_problem_results_maps_official_sidecar(tmp_path):
    samples = tmp_path / "samples.jsonl"
    samples.write_text('{"task_id": "HumanEval/0", "completion": ""}\n', encoding="utf-8")
    results = Path(str(samples) + "_results.jsonl")
    results.write_text(
        "\n".join(
            [
                '{"task_id": "HumanEval/0", "passed": true}',
                '{"task_id": "HumanEval/1", "passed": false}',
                "not json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert repair_arm.read_per_problem_results(samples) == {
        "HumanEval/0": True,
        "HumanEval/1": False,
    }
    assert repair_arm.read_per_problem_results(tmp_path / "missing.jsonl") is None


# --------------------------------------------------------------------------- #
# CLI wiring
# --------------------------------------------------------------------------- #


def test_cli_writes_official_samples_and_resumes(tmp_path, monkeypatch):
    problems = [_problem(0), _problem(1)]
    monkeypatch.setattr(
        repair_arm.fetch_dataset, "prepare", lambda *_args, **_kwargs: problems
    )
    monkeypatch.setattr(
        repair_arm.run_humaneval,
        "chat_completion",
        lambda *_args, **_kwargs: "```python\n    return a + b\n```\n",
    )
    monkeypatch.setattr(
        repair_arm,
        "run_official_test",
        lambda *_args, **_kwargs: _outcome(True),
    )
    monkeypatch.setattr(
        repair_arm,
        "score_with_official",
        lambda *_args, **_kwargs: (None, "harness unavailable"),
    )

    out_dir = tmp_path / "repair"
    argv = [
        "--out",
        str(out_dir),
        "--limit",
        "2",
        "--rounds",
        "2",
        "--no-thinking",
    ]
    assert repair_arm.main(argv) == 0

    samples = (out_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    per_problem = (out_dir / "per_problem.jsonl").read_text(encoding="utf-8").splitlines()
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))

    assert len(samples) == 2
    assert len(per_problem) == 2
    assert all(json.loads(line)["completion"] == "    return a + b" for line in samples)
    assert report["repaired_pass@1"] == 1.0
    assert report["rounds_histogram"] == {"1": 2}

    # --resume must not duplicate already recorded task ids.
    assert repair_arm.main([*argv, "--resume"]) == 0
    assert len((out_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert (
        len((out_dir / "per_problem.jsonl").read_text(encoding="utf-8").splitlines())
        == 2
    )


# --------------------------------------------------------------------------- #
# style guard (same policy as the plain harness)
# --------------------------------------------------------------------------- #


def test_repair_arm_does_not_import_heavy_or_web_frameworks():
    source = (ROOT / "bench" / "humaneval" / "repair_arm.py").read_text(encoding="utf-8")
    for forbidden in (
        "import torch",
        "from torch",
        "import numpy",
        "from numpy",
        "import datasets",
        "from datasets",
        "import openai",
        "from openai",
    ):
        assert forbidden not in source, f"repair_arm.py imports {forbidden}"
