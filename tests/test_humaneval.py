"""Pure-logic tests for the HumanEval harness.

No network, no GPU, no model, no ``human-eval`` import: every test exercises
string handling, validation or output parsing only.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.humaneval import fetch_dataset, run_humaneval, score_humaneval  # noqa: E402

HUMANEVAL_DIR = ROOT / "bench" / "humaneval"

PROMPT = 'def add(a, b):\n    """Return the sum of a and b."""\n'


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _problem(
    index: int = 0,
    *,
    prompt: str = PROMPT,
    canonical_solution: str = "    return a + b\n",
    test: str = "def check(candidate):\n    assert candidate(1, 2) == 3\n",
    entry_point: str = "add",
) -> dict:
    return {
        "task_id": f"HumanEval/{index}",
        "prompt": prompt,
        "canonical_solution": canonical_solution,
        "test": test,
        "entry_point": entry_point,
    }


def _problems(count: int) -> list[dict]:
    return [_problem(index) for index in range(count)]


# --------------------------------------------------------------------------- #
# prompt hygiene: only the prompt field reaches the model
# --------------------------------------------------------------------------- #


def test_user_message_contains_instruction_and_prompt_verbatim():
    problem = _problem(canonical_solution="    # CANONICAL_SENTINEL\n    return a + b\n")
    message = run_humaneval.build_user_message(problem)

    assert run_humaneval.INSTRUCTION in message
    assert problem["prompt"] in message
    assert message.startswith(run_humaneval.INSTRUCTION)


def test_user_message_never_renders_tests_or_canonical_solution():
    problem = _problem(
        canonical_solution="    # CANONICAL_SENTINEL\n    return a + b\n",
        test=(
            "def check(candidate):\n"
            "    assert candidate(1, 2) == 3\n"
            "    assert candidate(0, 0) == 0\n"
        ),
    )
    message = run_humaneval.build_user_message(problem)

    assert "CANONICAL_SENTINEL" not in message
    assert "def check(" not in message
    assert "assert" not in message


def test_user_message_accepts_a_plain_prompt_string():
    message = run_humaneval.build_user_message(PROMPT)
    assert message == run_humaneval.INSTRUCTION + "\n\n" + PROMPT


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #


def test_extract_uses_the_last_python_fence():
    text = (
        "primera version\n"
        "```python\nx = 1\n```\n"
        "segunda version\n"
        "```python\ndef f():\n    return 2\n```\n"
    )
    assert run_humaneval.extract_code(text) == "def f():\n    return 2"


def test_extract_returns_raw_text_without_a_fence():
    assert run_humaneval.extract_code("    return a + b\n") == "    return a + b"


def test_extract_preserves_continuation_indentation_inside_a_fence():
    # HumanEval appends completion after the prompt, so leading indentation
    # is semantic and must never be stripped.
    assert (
        run_humaneval.extract_code("```python\n    return a + b\n```\n")
        == "    return a + b"
    )


def test_extract_handles_empty_input():
    assert run_humaneval.extract_code("") == ""
    assert run_humaneval.extract_code(None) == ""
    assert run_humaneval.extract_code("   \n\t ") == ""


# --------------------------------------------------------------------------- #
# prompt echo stripping
# --------------------------------------------------------------------------- #


def test_strip_removes_a_full_prompt_echo():
    completion = PROMPT + "    return a + b\n"
    assert (
        run_humaneval.strip_echoed_prompt(PROMPT, completion, "add")
        == "    return a + b\n"
    )


def test_strip_removes_a_signature_only_echo():
    completion = "def add(a, b):\n    return a + b\n"
    assert (
        run_humaneval.strip_echoed_prompt(PROMPT, completion, "add")
        == "    return a + b\n"
    )


def test_strip_keeps_a_normal_continuation_untouched():
    completion = "    return a + b\n"
    assert run_humaneval.strip_echoed_prompt(PROMPT, completion, "add") == completion


def test_strip_removes_prompt_echo_with_imports_and_docstring():
    prompt = (
        "from typing import List\n"
        "\n"
        "\n"
        "def add_many(xs: List[int]) -> int:\n"
        '    """Return the sum."""\n'
    )
    completion = prompt + "    return sum(xs)\n"
    assert (
        run_humaneval.strip_echoed_prompt(prompt, completion, "add_many")
        == "    return sum(xs)\n"
    )


def test_strip_of_empty_completion_or_empty_prompt():
    assert run_humaneval.strip_echoed_prompt(PROMPT, "", "add") == ""
    assert run_humaneval.strip_echoed_prompt("", "    return 1\n", "add") == "    return 1\n"


# --------------------------------------------------------------------------- #
# dataset validation
# --------------------------------------------------------------------------- #


def test_validate_problems_accepts_exactly_164():
    assert len(fetch_dataset.validate_problems(_problems(164))) == 164


@pytest.mark.parametrize("count", [163, 165])
def test_validate_problems_rejects_wrong_count_with_real_number(count):
    with pytest.raises(fetch_dataset.DatasetValidationError) as excinfo:
        fetch_dataset.validate_problems(_problems(count))
    assert str(count) in str(excinfo.value)


@pytest.mark.parametrize("count", [163, 165])
def test_parse_problems_rejects_wrong_line_count_with_real_number(count):
    text = "\n".join(
        json.dumps({"task_id": f"HumanEval/{index}"}) for index in range(count)
    )
    with pytest.raises(fetch_dataset.DatasetValidationError) as excinfo:
        fetch_dataset.parse_problems(text)
    assert str(count) in str(excinfo.value)


def test_validate_problems_rejects_a_wrong_task_id_set():
    problems = _problems(164)
    problems[0]["task_id"] = "HumanEval/999"
    with pytest.raises(fetch_dataset.DatasetValidationError) as excinfo:
        fetch_dataset.validate_problems(problems)
    assert "task_id set differs" in str(excinfo.value)


def test_validate_problems_rejects_missing_fields():
    problems = _problems(164)
    del problems[7]["test"]
    with pytest.raises(fetch_dataset.DatasetValidationError) as excinfo:
        fetch_dataset.validate_problems(problems)
    assert "missing" in str(excinfo.value)


def test_dataset_constants_are_pinned():
    assert fetch_dataset.DATASET_URL.endswith("HumanEval.jsonl.gz")
    assert re.fullmatch(r"[0-9a-f]{64}", fetch_dataset.DATASET_SHA256)
    assert len(fetch_dataset.EXPECTED_TASK_IDS) == 164
    assert fetch_dataset.EXPECTED_PROBLEMS == 164


# --------------------------------------------------------------------------- #
# pass@1 parsing (JSON and table forms)
# --------------------------------------------------------------------------- #


def test_parse_pass_at_1_from_json_line():
    output = (
        "Reading samples...\n"
        "Running test suites...\n"
        '{"pass@1": 0.4573}\n'
        "Writing results to samples.jsonl_results.jsonl...\n"
    )
    parsed = score_humaneval.parse_pass_at_1(output, 164)
    assert parsed["pass@1"] == pytest.approx(0.4573)
    assert parsed["total"] == 164
    assert parsed["passed"] == 75  # round(0.4573 * 164)


def test_parse_pass_at_1_from_python_dict_and_numpy_repr():
    assert score_humaneval.parse_pass_at_1("{'pass@1': 0.5}", 164)["pass@1"] == 0.5
    parsed = score_humaneval.parse_pass_at_1("{'pass@1': np.float64(0.25)}", 164)
    assert parsed["pass@1"] == 0.25
    assert parsed["passed"] == 41


def test_parse_pass_at_1_from_a_table():
    output = (
        "+---------+--------+\n"
        "| pass@1  | 0.2500 |\n"
        "+---------+--------+\n"
    )
    parsed = score_humaneval.parse_pass_at_1(output, 164)
    assert parsed["pass@1"] == 0.25
    assert parsed["passed"] == 41
    assert parsed["total"] == 164


def test_parse_pass_at_1_from_key_value_text():
    parsed = score_humaneval.parse_pass_at_1("pass@1: 0.75", 164)
    assert parsed["pass@1"] == 0.75
    assert parsed["passed"] == 123


def test_parse_pass_at_1_rejects_missing_and_out_of_range_values():
    with pytest.raises(ValueError):
        score_humaneval.parse_pass_at_1("no metrics here", 164)
    with pytest.raises(ValueError):
        score_humaneval.parse_pass_at_1('{"pass@1": 1.5}', 164)


def test_count_problems_plain_and_gzip(tmp_path):
    rows = "\n".join(json.dumps({"task_id": f"HumanEval/{i}"}) for i in range(3))
    plain = tmp_path / "problems.jsonl"
    plain.write_text(rows, encoding="utf-8")
    compressed = tmp_path / "problems.jsonl.gz"
    with gzip.open(compressed, "wt", encoding="utf-8") as handle:
        handle.write(rows)

    assert score_humaneval.count_problems(plain) == 3
    assert score_humaneval.count_problems(compressed) == 3


def test_count_passed_tasks_reads_the_official_results_file(tmp_path):
    samples = tmp_path / "samples.jsonl"
    samples.write_text('{"task_id": "HumanEval/0", "completion": ""}\n', encoding="utf-8")
    results = Path(str(samples) + "_results.jsonl")
    results.write_text(
        "\n".join(
            json.dumps({"task_id": f"HumanEval/{index}", "passed": index in (0, 2)})
            for index in range(4)
        ),
        encoding="utf-8",
    )
    assert score_humaneval.count_passed_tasks(samples) == 2


def test_count_passed_tasks_without_results_file():
    assert score_humaneval.count_passed_tasks("does-not-exist.jsonl") is None


# --------------------------------------------------------------------------- #
# runner plumbing
# --------------------------------------------------------------------------- #


def test_sample_paths_are_per_index_for_n_greater_than_one():
    out = Path("/content/humaneval/samples.jsonl")
    assert run_humaneval.resolve_sample_paths(out, 1) == [out]
    paths = run_humaneval.resolve_sample_paths(out, 3)
    assert [path.name for path in paths] == [
        "samples_0.jsonl",
        "samples_1.jsonl",
        "samples_2.jsonl",
    ]


def test_load_done_task_ids_ignores_corrupt_lines(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text(
        '{"task_id": "HumanEval/0", "completion": ""}\n'
        "not json\n"
        '{"task_id": "HumanEval/1", "completion": "    pass\\n"}\n',
        encoding="utf-8",
    )
    assert run_humaneval.load_done_task_ids(path) == {"HumanEval/0", "HumanEval/1"}


def test_chat_payload_disables_thinking_by_default():
    payload = run_humaneval.build_chat_payload("hola")
    assert payload["messages"] == [{"role": "user", "content": "hola"}]
    assert payload["stream"] is False
    assert payload["temperature"] == 0.2
    assert payload["max_tokens"] == 700
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}

    thinking = run_humaneval.build_chat_payload("hola", disable_thinking=False)
    assert "chat_template_kwargs" not in thinking


def test_host_is_loopback_only():
    for host in ("127.0.0.1", "localhost", "::1", "[::1]"):
        assert run_humaneval.validate_host(host) in {"127.0.0.1", "localhost", "::1"}
    for host in ("0.0.0.0", "example.com", "192.168.1.10"):
        with pytest.raises(ValueError):
            run_humaneval.validate_host(host)
    assert run_humaneval.base_url_for("::1", 8000) == "http://[::1]:8000/v1"


def test_runtime_does_not_import_heavy_or_web_frameworks():
    for path in sorted(HUMANEVAL_DIR.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        for forbidden in (
            "import torch",
            "from torch",
            "import numpy",
            "from numpy",
            "import datasets",
            "from datasets",
        ):
            assert forbidden not in source, f"{path.name} imports {forbidden}"


def test_no_canonical_humaneval_solution_is_shipped():
    for path in sorted(HUMANEVAL_DIR.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        # The official solutions always define the prompt's entry point body;
        # none of our harness modules may contain one.
        assert '"""Return the sum of a and b."""' not in source
