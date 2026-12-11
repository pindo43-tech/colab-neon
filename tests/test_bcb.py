"""Pure-logic tests for the BigCodeBench harness.

No network, no GPU, no model, no ``bigcodebench`` and no ``pyarrow`` import:
every test exercises prompt hygiene, code extraction, sample formatting,
resume logic, output parsing or dataset guards only.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.bigcodebench import fetch_dataset, run_bcb, score_bcb  # noqa: E402

BCB_DIR = ROOT / "bench" / "bigcodebench"

INSTRUCT_PROMPT = (
    "Write a function that returns the sum of a list.\n"
    "You should write self-contained code starting with:\n"
    "```\n"
    "import itertools\n"
    "def task_func(numbers=list(range(1, 3))):\n"
    "```"
)

CODE_PROMPT = "import itertools\ndef task_func(numbers=list(range(1, 3))):"

TEST_SENTINEL = "TEST_SENTINEL"
CANONICAL_SENTINEL = "CANONICAL_SENTINEL"
ENTRY_SENTINEL = "ENTRY_SENTINEL"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _problem(**overrides) -> dict:
    problem = {
        "task_id": "BigCodeBench/0",
        "instruct_prompt": INSTRUCT_PROMPT,
        "complete_prompt": CODE_PROMPT + "\n",
        "code_prompt": CODE_PROMPT,
        "canonical_solution": f"    # {CANONICAL_SENTINEL}\n    return 0\n",
        "test": f"def check(candidate):\n    assert candidate() == 0  # {TEST_SENTINEL}\n",
        "entry_point": ENTRY_SENTINEL,
    }
    problem.update(overrides)
    return problem


def _row(index: int, **overrides) -> dict:
    row = {column: f"{column}-value-{index}" for column in fetch_dataset.REQUIRED_COLUMNS}
    row["task_id"] = f"BigCodeBench/{index}"
    row.update(overrides)
    return row


def _rows(count: int) -> list[dict]:
    return [_row(index) for index in range(count)]


# --------------------------------------------------------------------------- #
# prompt hygiene: only instruct_prompt reaches the model
# --------------------------------------------------------------------------- #


def test_user_message_contains_instruction_and_instruct_prompt_verbatim():
    problem = _problem()
    message = run_bcb.build_user_message(problem)

    assert run_bcb.INSTRUCTION in message
    assert problem["instruct_prompt"] in message
    assert message == run_bcb.INSTRUCTION + "\n\n" + problem["instruct_prompt"]


def test_user_message_never_renders_tests_solution_or_entry_point():
    problem = _problem()
    message = run_bcb.build_user_message(problem)

    assert TEST_SENTINEL not in message
    assert CANONICAL_SENTINEL not in message
    assert ENTRY_SENTINEL not in message
    assert "def check(" not in message
    assert "assert" not in message


def test_user_message_accepts_a_plain_prompt_string():
    message = run_bcb.build_user_message(INSTRUCT_PROMPT)
    assert message == run_bcb.INSTRUCTION + "\n\n" + INSTRUCT_PROMPT


def test_instruction_matches_the_documented_wording():
    assert run_bcb.INSTRUCTION == (
        "Completa el codigo. Devuelve SOLO un bloque ```python completo y ejecutable."
    )


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #


def test_extract_uses_the_last_python_fence():
    text = (
        "primera version\n"
        "```python\nprint('one')\n```\n"
        "segunda version\n"
        "```python\nprint('two')\n```\n"
    )
    assert run_bcb.extract_code(text) == "print('two')"


def test_extract_returns_raw_text_without_a_fence():
    assert run_bcb.extract_code("print('raw')\n") == "print('raw')"


def test_extract_preserves_indentation_inside_a_fence():
    program = (
        "import itertools\n"
        "\n"
        "def task_func(numbers):\n"
        "    if numbers:\n"
        "        return sum(numbers)\n"
        "    return 0\n"
    )
    assert run_bcb.extract_code("```python\n" + program + "```\n") == program.rstrip("\n")


def test_extract_handles_empty_input():
    assert run_bcb.extract_code("") == ""
    assert run_bcb.extract_code(None) == ""
    assert run_bcb.extract_code("   \n\t ") == ""


def test_strip_removes_an_echoed_instruct_prompt():
    completion = (
        INSTRUCT_PROMPT
        + "\n\n```python\nimport itertools\n\n"
        + "def task_func(numbers):\n    return sum(numbers)\n```"
    )
    stripped = run_bcb.strip_echoed_prompt(INSTRUCT_PROMPT, completion)
    assert stripped.startswith("```python")
    assert "Write a function that returns" not in stripped


def test_strip_keeps_a_normal_reply_untouched():
    completion = "```python\nimport itertools\n\ndef f():\n    return 1\n```"
    assert run_bcb.strip_echoed_prompt(INSTRUCT_PROMPT, completion) == completion


def test_strip_of_empty_completion_or_empty_prompt():
    assert run_bcb.strip_echoed_prompt(INSTRUCT_PROMPT, "") == ""
    assert run_bcb.strip_echoed_prompt("", "    return 1\n") == "    return 1\n"


# --------------------------------------------------------------------------- #
# full-program guarantee
# --------------------------------------------------------------------------- #


def test_body_only_reply_is_completed_with_the_code_prompt_scaffold():
    solution = run_bcb.ensure_full_solution("    return sum(numbers)\n", "task_func", CODE_PROMPT)
    assert solution == CODE_PROMPT + "\n    return sum(numbers)\n"
    compile(solution, "<solution>", "exec")


def test_full_program_reply_is_kept_unchanged():
    program = "import itertools\n\ndef task_func(numbers):\n    return sum(numbers)\n"
    assert run_bcb.ensure_full_solution(program, "task_func", CODE_PROMPT) == program


def test_unindented_reply_without_definitions_is_kept_unchanged():
    code = "x = 1\nprint(x)\n"
    assert run_bcb.ensure_full_solution(code, "task_func", CODE_PROMPT) == code


def test_empty_reply_stays_empty():
    assert run_bcb.ensure_full_solution("", "task_func", CODE_PROMPT) == ""
    assert run_bcb.ensure_full_solution("   \n", "task_func", CODE_PROMPT) == ""


# --------------------------------------------------------------------------- #
# output format / resume
# --------------------------------------------------------------------------- #


def test_samples_file_lines_are_task_id_and_full_solution(tmp_path):
    samples = tmp_path / "samples.jsonl"
    program = "import itertools\n\ndef task_func(numbers):\n    return sum(numbers)\n"
    run_bcb._write_record(samples, "BigCodeBench/0", program, None)
    run_bcb._write_record(samples, "BigCodeBench/1", "", "request failed")

    lines = [json.loads(line) for line in samples.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert set(lines[0]) == {"task_id", "solution"}
    assert set(lines[1]) == {"task_id", "solution", "error"}
    assert lines[0]["task_id"] == "BigCodeBench/0"
    assert lines[0]["solution"] == program
    compile(lines[0]["solution"], "<solution>", "exec")


def test_load_done_counts_counts_repeated_task_ids(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text(
        '{"task_id": "BigCodeBench/0", "solution": "x"}\n'
        "not json\n"
        '{"task_id": "BigCodeBench/0", "solution": "y"}\n'
        '{"task_id": "BigCodeBench/1", "solution": ""}\n',
        encoding="utf-8",
    )
    assert run_bcb.load_done_counts(path) == Counter(
        {"BigCodeBench/0": 2, "BigCodeBench/1": 1}
    )


def test_pending_jobs_respects_n_and_resume_state():
    problems = [{"task_id": "BigCodeBench/0"}, {"task_id": "BigCodeBench/1"}]
    done = Counter({"BigCodeBench/0": 1})
    jobs = run_bcb.pending_jobs(problems, 2, done)
    assert jobs == [(0, 1), (1, 0), (1, 1)]

    assert run_bcb.pending_jobs(problems, 1, Counter({"BigCodeBench/0": 1})) == [
        (1, 0)
    ]
    assert run_bcb.pending_jobs(problems, 1, Counter({})) == [(0, 0), (1, 0)]


def test_chat_payload_disables_thinking_by_default():
    payload = run_bcb.build_chat_payload("hola")
    assert payload["messages"] == [{"role": "user", "content": "hola"}]
    assert payload["stream"] is False
    assert payload["temperature"] == 0.2
    assert payload["max_tokens"] == 900
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}

    thinking = run_bcb.build_chat_payload("hola", disable_thinking=False)
    assert "chat_template_kwargs" not in thinking


def test_host_is_loopback_only():
    for host in ("127.0.0.1", "localhost", "::1", "[::1]"):
        assert run_bcb.validate_host(host) in {"127.0.0.1", "localhost", "::1"}
    for host in ("0.0.0.0", "example.com", "192.168.1.10"):
        with pytest.raises(ValueError):
            run_bcb.validate_host(host)
    assert run_bcb.base_url_for("::1", 8000) == "http://[::1]:8000/v1"


# --------------------------------------------------------------------------- #
# pass@1 parsing (captured official output + result files)
# --------------------------------------------------------------------------- #

OFFICIAL_OUTPUT = (
    "Reading samples...\n"
    "100%|##########| 1140/1140 [00:00<00:00, 5000.00it/s]\n"
    "BigCodeBench-Instruct (Full)\n"
    "Groundtruth pass rate: 1.000\n"
    "pass@1:\t0.606\n"
)


def test_parse_pass_at_1_from_captured_official_output():
    assert score_bcb.parse_pass_at_1_text(OFFICIAL_OUTPUT) == pytest.approx(0.606)


def test_parse_pass_at_1_tolerates_ansi_colours_and_numpy_wrappers():
    colored = "\x1b[32mpass@1:\x1b[0m\t0.5\x1b[0m\n"
    assert score_bcb.parse_pass_at_1_text(colored) == 0.5
    assert score_bcb.parse_pass_at_1_text("{'pass@1': np.float64(0.25)}") == 0.25


def test_parse_pass_at_1_rejects_missing_and_out_of_range_values():
    with pytest.raises(ValueError):
        score_bcb.parse_pass_at_1_text("Groundtruth pass rate: 1.000")
    with pytest.raises(ValueError):
        score_bcb.parse_pass_at_1_text("pass@1: 1.5")


def test_parse_pass_at_1_file_reads_the_official_pass_at_k_json(tmp_path):
    path = tmp_path / "samples_pass_at_k.json"
    path.write_text(
        json.dumps({"pass@1": 0.6061, "gt_pass_rate": 1.0, "subset": "full"}),
        encoding="utf-8",
    )
    assert score_bcb.parse_pass_at_1_file(path) == pytest.approx(0.6061)
    assert score_bcb.parse_pass_at_1_file(tmp_path / "missing.json") is None


def test_parse_eval_results_counts_passing_tasks(tmp_path):
    path = tmp_path / "samples_eval_results.json"
    path.write_text(
        json.dumps(
            {
                "date": "2026-12-11 06:00",
                "eval": {
                    "BigCodeBench/0": [
                        {"task_id": "BigCodeBench/0", "status": "pass", "details": {}},
                        {"task_id": "BigCodeBench/0", "status": "fail", "details": {}},
                    ],
                    "BigCodeBench/1": [
                        {"task_id": "BigCodeBench/1", "status": "fail", "details": {}},
                    ],
                    "BigCodeBench/2": [
                        {"task_id": "BigCodeBench/2", "status": "pass", "details": {}},
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    summary = score_bcb.parse_eval_results(path)
    assert summary == {"total": 3, "passed": 2, "samples": 4}


def test_result_paths_match_the_official_naming(tmp_path):
    samples = tmp_path / "samples.jsonl"
    eval_path, pass_path = score_bcb.resolve_result_paths(samples)
    assert eval_path.name == "samples_eval_results.json"
    assert pass_path.name == "samples_pass_at_k.json"
    with pytest.raises(ValueError):
        score_bcb.resolve_result_paths(tmp_path / "samples.txt")


def test_clear_stale_results_removes_both_files(tmp_path):
    samples = tmp_path / "samples.jsonl"
    samples.write_text('{"task_id": "BigCodeBench/0", "solution": ""}\n', encoding="utf-8")
    eval_path, pass_path = score_bcb.resolve_result_paths(samples)
    eval_path.write_text("{}", encoding="utf-8")
    pass_path.write_text("{}", encoding="utf-8")

    removed = score_bcb.clear_stale_results(samples)
    assert removed == [eval_path, pass_path]
    assert not eval_path.exists() and not pass_path.exists()


# --------------------------------------------------------------------------- #
# failure is recorded, never faked
# --------------------------------------------------------------------------- #


def _fake_harness(monkeypatch, *, timed_out: bool, returncode: int):
    monkeypatch.setattr(score_bcb, "ensure_harness", lambda auto_install=True: "0.2.5")
    monkeypatch.setattr(score_bcb, "help_text", lambda python=sys.executable: "")
    monkeypatch.setattr(score_bcb, "DEFAULT_DATASET_JSONL", Path("/nonexistent.jsonl"))

    def run(command, *, timeout, env=None):
        return {
            "returncode": returncode,
            "stdout": "",
            "stderr": "boom",
            "timed_out": timed_out,
            "seconds": 1.0,
        }

    monkeypatch.setattr(score_bcb, "run_evaluation", run)
    return run


def test_failed_evaluation_records_null_not_a_number(monkeypatch, tmp_path):
    samples = tmp_path / "samples.jsonl"
    samples.write_text('{"task_id": "BigCodeBench/0", "solution": "x"}\n', encoding="utf-8")

    _fake_harness(monkeypatch, timed_out=False, returncode=1)
    payload = score_bcb.score(samples, use_local_dataset=False)

    assert payload["pass@1"] is None
    assert payload["total"] == 1
    assert "could not parse pass@1" in payload["error"]
    assert payload["returncode"] == 1


def test_timed_out_evaluation_records_the_cut_message(monkeypatch, tmp_path):
    samples = tmp_path / "samples.jsonl"
    samples.write_text('{"task_id": "BigCodeBench/0", "solution": "x"}\n', encoding="utf-8")

    _fake_harness(monkeypatch, timed_out=True, returncode=None)
    payload = score_bcb.score(samples, timeout=1, use_local_dataset=False)

    assert payload["pass@1"] is None
    assert payload["timed_out"] is True
    assert "timed out after 1s" in payload["error"]


def test_successful_evaluation_reads_the_official_files(monkeypatch, tmp_path):
    samples = tmp_path / "samples.jsonl"
    samples.write_text(
        '{"task_id": "BigCodeBench/0", "solution": "x"}\n'
        '{"task_id": "BigCodeBench/1", "solution": "y"}\n',
        encoding="utf-8",
    )
    eval_path, pass_path = score_bcb.resolve_result_paths(samples)

    monkeypatch.setattr(score_bcb, "ensure_harness", lambda auto_install=True: "0.2.5")
    monkeypatch.setattr(score_bcb, "help_text", lambda python=sys.executable: "")
    monkeypatch.setattr(score_bcb, "DEFAULT_DATASET_JSONL", Path("/nonexistent.jsonl"))

    def run(command, *, timeout, env=None):
        eval_path.write_text(
            json.dumps(
                {
                    "eval": {
                        "BigCodeBench/0": [{"status": "pass", "details": {}}],
                        "BigCodeBench/1": [{"status": "fail", "details": {}}],
                    }
                }
            ),
            encoding="utf-8",
        )
        pass_path.write_text(json.dumps({"pass@1": 0.5}), encoding="utf-8")
        return {
            "returncode": 0,
            "stdout": "pass@1:\t0.5\n",
            "stderr": "",
            "timed_out": False,
            "seconds": 2.0,
        }

    monkeypatch.setattr(score_bcb, "run_evaluation", run)
    payload = score_bcb.score(samples, use_local_dataset=False)

    assert payload["pass@1"] == 0.5
    assert payload["passed"] == 1
    assert payload["total"] == 2
    assert payload["harness"] == "bigcodebench"
    assert payload["harness_version"] == "0.2.5"
    assert "bigcodebench.evaluate" in payload["command_line"]
    assert payload["date_utc"].endswith("Z")


def test_score_payload_has_all_required_keys_on_failure(monkeypatch, tmp_path):
    samples = tmp_path / "samples.jsonl"
    samples.write_text('{"task_id": "BigCodeBench/0", "solution": "x"}\n', encoding="utf-8")
    _fake_harness(monkeypatch, timed_out=False, returncode=2)

    payload = score_bcb.score(samples, use_local_dataset=False)
    for key in (
        "pass@1",
        "passed",
        "total",
        "harness",
        "harness_version",
        "command_line",
        "date_utc",
    ):
        assert key in payload


# --------------------------------------------------------------------------- #
# official CLI flag adaptation
# --------------------------------------------------------------------------- #

FIRE_HELP = (
    "INFO: Showing help with the command 'bigcodebench.evaluate -- --help'.\n"
    "NAME\n"
    "    bigcodebench.evaluate\n"
    "FLAGS\n"
    "    --samples=SAMPLES\n"
    "    --split=SPLIT\n"
    "    --subset=SUBSET\n"
    "    --execution=EXECUTION\n"
    "    --parallel=PARALLEL\n"
    "    --pass_k=PASS_K\n"
    "    --calibrated=CALIBRATED\n"
    "    --min_time_limit=MIN_TIME_LIMIT\n"
    "    --no_gt=NO_GT\n"
    "    --selective_evaluate=SELECTIVE_EVALUATE\n"
)


def test_build_command_uses_the_real_fire_flag_names():
    command, dropped = score_bcb.build_command(
        "/content/bcb/samples.jsonl", subset="full", text=FIRE_HELP
    )
    assert dropped == []
    tokens = " ".join(command)
    assert command[:3] == [sys.executable, "-m", "bigcodebench.evaluate"]
    for expected in (
        "--samples=/content/bcb/samples.jsonl",
        "--split=instruct",
        "--subset=full",
        "--execution=local",
        "--parallel=8",
        "--pass_k=1",
        "--calibrated=True",
        "--min_time_limit=1",
    ):
        assert expected in tokens


def test_build_command_drops_flags_the_cli_does_not_advertise():
    partial_help = (
        "--samples=SAMPLES\n--split=SPLIT\n--subset=SUBSET\n"
        "--execution=EXECUTION\n--calibrated=CALIBRATED\n"
    )
    command, dropped = score_bcb.build_command(
        "samples.jsonl", subset="hard", no_gt=True, text=partial_help
    )
    assert "--parallel" in dropped
    assert "--pass_k" in dropped
    assert "--min_time_limit" in dropped
    assert "--no_gt" in dropped
    # never drop the flags that make the command meaningful
    joined = " ".join(command)
    assert "--samples=samples.jsonl" in joined
    assert "--split=instruct" in joined
    assert "--subset=hard" in joined
    assert "--execution=local" in joined


def test_build_command_keeps_everything_without_help_text():
    command, dropped = score_bcb.build_command("samples.jsonl", text="")
    assert dropped == []
    assert "--pass_k=1" in " ".join(command)


# --------------------------------------------------------------------------- #
# dataset validation
# --------------------------------------------------------------------------- #


def test_validate_rows_accepts_exactly_1140():
    assert len(fetch_dataset.validate_rows(_rows(1140))) == 1140


@pytest.mark.parametrize("count", [1139, 1141])
def test_validate_rows_rejects_a_wrong_row_count_with_the_real_number(count):
    with pytest.raises(fetch_dataset.DatasetValidationError) as excinfo:
        fetch_dataset.validate_rows(_rows(count))
    assert str(count) in str(excinfo.value)


def test_validate_rows_rejects_missing_columns():
    rows = _rows(1140)
    del rows[7]["code_prompt"]
    with pytest.raises(fetch_dataset.DatasetValidationError) as excinfo:
        fetch_dataset.validate_rows(rows)
    assert "missing" in str(excinfo.value)


def test_validate_rows_rejects_non_string_columns():
    rows = _rows(1140)
    rows[3]["test"] = 123
    with pytest.raises(fetch_dataset.DatasetValidationError) as excinfo:
        fetch_dataset.validate_rows(rows)
    assert "non-string" in str(excinfo.value)


def test_validate_rows_rejects_duplicate_and_foreign_task_ids():
    rows = _rows(1140)
    rows[1]["task_id"] = rows[0]["task_id"]
    with pytest.raises(fetch_dataset.DatasetValidationError) as excinfo:
        fetch_dataset.validate_rows(rows)
    assert "unique task ids" in str(excinfo.value)

    rows = _rows(1140)
    rows[0]["task_id"] = "BigCodeBench/9999"
    with pytest.raises(fetch_dataset.DatasetValidationError) as excinfo:
        fetch_dataset.validate_rows(rows)
    assert "task_id set differs" in str(excinfo.value)


def test_dataset_constants_are_pinned():
    assert fetch_dataset.DATASET_VERSION == "v0.1.4"
    assert fetch_dataset.DATASET_URL.endswith("v0.1.4-00000-of-00001.parquet")
    assert "bigcode/bigcodebench" in fetch_dataset.DATASET_URL
    assert re.fullmatch(r"[0-9a-f]{64}", fetch_dataset.DATASET_SHA256)
    assert fetch_dataset.EXPECTED_ROWS == 1140
    assert len(fetch_dataset.EXPECTED_TASK_IDS) == 1140
    assert fetch_dataset.PARQUET_NAME == "v0.1.4.parquet"
    assert fetch_dataset.JSONL_NAME == "v0.1.4.jsonl"


def test_jsonl_cache_writer_is_one_object_per_line(tmp_path):
    path = tmp_path / "v0.1.4.jsonl"
    fetch_dataset.write_jsonl_atomic(_rows(3), path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["task_id"] == "BigCodeBench/0"


# --------------------------------------------------------------------------- #
# scope guards
# --------------------------------------------------------------------------- #


def test_package_does_not_import_heavy_or_project_frameworks():
    for path in sorted(BCB_DIR.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        for forbidden in (
            "import torch",
            "from torch",
            "import neon",
            "from neon",
            "import numpy",
            "from numpy",
            "import datasets",
            "from datasets",
        ):
            assert forbidden not in source, f"{path.name} imports {forbidden}"


def test_no_canonical_bigcodebench_solution_is_shipped():
    # Canonical solution of BigCodeBench/0, used purely as a sentinel.
    sentinel = "permutations = list(itertools.permutations(numbers))"
    for path in sorted(BCB_DIR.glob("*.py")):
        assert sentinel not in path.read_text(encoding="utf-8"), path.name


def test_main_writes_samples_end_to_end(monkeypatch, tmp_path):
    """Regression: work() returns 3 values, the consumer used to unpack 2."""
    import json as _json

    from bench.bigcodebench import run_bcb

    problems = [
        {
            "task_id": "BigCodeBench/0",
            "instruct_prompt": "Escribe codigo",
            "complete_prompt": "",
            "canonical_solution": "",
            "test": "",
            "code_prompt": "def f():\n",
            "entry_point": "f",
        }
    ]
    monkeypatch.setattr(run_bcb.fetch_dataset, "prepare", lambda *a, **k: problems)
    monkeypatch.setattr(run_bcb, "chat_completion", lambda *a, **k: "```python\nprint(1)\n```")

    out = tmp_path / "samples.jsonl"
    rc = run_bcb.main(
        ["--out", str(out), "--limit", "1", "--n", "1", "--port", "8000"]
    )
    assert rc == 0
    lines = [line for line in out.read_text().splitlines() if line.strip()]
    assert len(lines) == 1
    record = _json.loads(lines[0])
    assert record["task_id"] == "BigCodeBench/0"
    assert "solution" in record
