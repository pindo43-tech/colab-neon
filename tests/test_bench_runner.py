"""Unit tests for the blind benchmark harness (no GPU, no network, no neon)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import run_arm, score  # noqa: E402

BENCH_PY_FILES = sorted((ROOT / "bench").glob("*.py"))


# --------------------------------------------------------------------------- #
# code extraction
# --------------------------------------------------------------------------- #


def test_extract_single_fenced_block():
    text = 'Claro:\n```python\nclass IntervalMap:\n    pass\n```\nListo.'
    assert run_arm.extract_code(text) == "class IntervalMap:\n    pass"


def test_extract_uses_the_last_fenced_block():
    text = (
        "primera version\n"
        "```python\nfoo = 1\n```\n"
        "segunda version\n"
        "```python\nbar = 2\nbaz = 3\n```\n"
    )
    assert run_arm.extract_code(text) == "bar = 2\nbaz = 3"


def test_extract_prefers_python_fence_over_later_text_fence():
    text = "```python\nvalue = 42\n```\n```text\nexplicacion\n```\n"
    assert run_arm.extract_code(text) == "value = 42"


def test_extract_falls_back_to_whole_text_without_fence():
    code = "import threading\n\nclass IntervalMap:\n    pass\n"
    assert run_arm.extract_code(code) == code.strip()


def test_extract_returns_none_for_prose_and_empty_text():
    assert run_arm.extract_code("No puedo ayudar con eso.") is None
    assert run_arm.extract_code("") is None
    assert run_arm.extract_code(None) is None
    assert run_arm.extract_code("   \n\t ") is None


# --------------------------------------------------------------------------- #
# pytest summary parsing
# --------------------------------------------------------------------------- #


def test_parse_summary_all_passed():
    parsed = run_arm.parse_pytest_summary("........\n18 passed in 0.42s\n")
    assert parsed == {"passed": 18, "failed": 0, "errors": 0, "total": 18}


def test_parse_summary_mixed_results_with_ansi():
    output = (
        "\x1b[32m...F.\x1b[0m\n"
        "\x1b[31mFAILED bench/test_interval_map.py::test_x\x1b[0m\n"
        "===== 2 passed, 3 failed, 1 error in 0.77s =====\n"
    )
    assert run_arm.parse_pytest_summary(output) == {
        "passed": 2,
        "failed": 3,
        "errors": 1,
        "total": 6,
    }


def test_parse_summary_no_tests_and_error_only():
    no_tests = run_arm.parse_pytest_summary("no tests ran in 0.01s\n")
    assert no_tests == {"passed": 0, "failed": 0, "errors": 0, "total": 0}
    error_only = run_arm.parse_pytest_summary("1 error in 0.10s\n")
    assert error_only == {"passed": 0, "failed": 0, "errors": 1, "total": 1}


# --------------------------------------------------------------------------- #
# resumability
# --------------------------------------------------------------------------- #


def test_plan_sample_indexes_skips_completed_ones():
    existing = [{"index": 0, "passed": 3}, {"index": 2, "passed": 5}]
    assert run_arm.plan_sample_indexes(existing, 4) == [1, 3]
    assert run_arm.plan_sample_indexes(existing, 2) == [1]
    assert run_arm.plan_sample_indexes([], 3) == [0, 1, 2]
    assert run_arm.plan_sample_indexes(existing, 0) == []


def test_plan_ignores_out_of_range_and_bad_indexes():
    existing = [{"index": 9}, {"index": -1}, {"index": "0"}, {}]
    assert run_arm.plan_sample_indexes(existing, 3) == [0, 1, 2]


def test_merge_samples_is_ordered_deduped_and_bounded():
    existing = [{"index": 2, "passed": 1}, {"index": 0, "passed": 2}, {"index": 7, "passed": 9}]
    new = [{"index": 1, "passed": 3}, {"index": 2, "passed": 4}]
    merged = run_arm.merge_samples(existing, new, 3)
    assert [sample["index"] for sample in merged] == [0, 1, 2]
    assert merged[2]["passed"] == 4  # new record wins for the same index
    assert all(sample["index"] < 3 for sample in merged)


def test_aggregate_reports_best_any_all_and_mean_rate():
    samples = [
        {"passed": 18, "total": 18},
        {"passed": 9, "total": 18},
        {"passed": 0, "total": 0},
    ]
    totals = run_arm.aggregate(samples)
    assert totals["best_passed"] == 18
    assert totals["any_all"] is True
    assert totals["pass_rate_mean"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)

    assert run_arm.aggregate([]) == {"best_passed": 0, "any_all": False, "pass_rate_mean": 0.0}
    assert run_arm.aggregate([{"passed": 0, "total": 18}])["any_all"] is False


# --------------------------------------------------------------------------- #
# prompt hygiene (no test leakage)
# --------------------------------------------------------------------------- #


def test_prompt_contains_spec_but_no_test_material():
    spec = run_arm.read_spec()
    prompt = run_arm.build_prompt(spec)

    assert run_arm.PROMPT_INSTRUCTION in prompt
    assert spec.strip() in prompt
    assert "interval_map.py" in prompt

    lowered = prompt.lower()
    for forbidden in ("pytest", "assert", "bench_module_dir", "test_interval_map", "def test_"):
        assert forbidden not in lowered, f"prompt leaks {forbidden!r}"


def test_bench_sources_have_no_reference_implementation():
    for path in BENCH_PY_FILES:
        text = path.read_text(encoding="utf-8")
        assert "class IntervalMap:" not in text, f"{path} contains an implementation"
        assert "def cover(self, start" not in text, f"{path} contains interval plumbing"
        assert "bisect.insort" not in text, f"{path} contains interval plumbing"


def test_bench_package_does_not_import_neon_or_torch():
    for path in BENCH_PY_FILES:
        text = path.read_text(encoding="utf-8")
        for forbidden in ("import neon", "from neon", "import torch", "from torch"):
            assert forbidden not in text, f"{path} imports {forbidden}"


# --------------------------------------------------------------------------- #
# harness plumbing
# --------------------------------------------------------------------------- #


def test_evaluate_text_without_code_records_a_zero_sample(tmp_path):
    record = run_arm.evaluate_text(0, "Sorry, no code here.")
    assert record["index"] == 0
    assert record["extracted_ok"] is False
    assert (record["passed"], record["failed"], record["errors"], record["total"]) == (0, 0, 0, 0)
    assert record["exit_code"] is None


def test_evaluate_text_runs_the_hidden_suite_on_a_stub_and_cleans_up():
    stub = "class IntervalMap:\n    def __init__(self):\n        self.items = []\n"
    temp_root = Path(tempfile.gettempdir())
    before = {p.name for p in temp_root.glob("bench_interval_map_*")}
    record = run_arm.evaluate_text(1, f"```python\n{stub}\n```\n")
    after = {p.name for p in temp_root.glob("bench_interval_map_*")}
    assert record["extracted_ok"] is True
    assert record["total"] > 0
    assert record["passed"] == 0
    assert record["exit_code"] not in (None, 0)
    assert after <= before, "candidate temp dir was left behind"


def test_score_summarize_and_table():
    data = {
        "arm": "qwen",
        "label": "Qwen solo",
        "n": 3,
        "samples": [
            {"index": 0, "passed": 18, "total": 18, "chars": 400},
            {"index": 1, "passed": 9, "total": 18, "chars": 300},
            {"index": 2, "passed": 0, "total": 0, "chars": 100},
        ],
    }
    row = score.summarize(data)
    assert row["arm"] == "qwen"
    assert row["best_passed"] == 18 and row["best_total"] == 18
    assert row["any_all"] is True
    assert row["pass_rate_mean"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert row["mean_chars"] == pytest.approx(800 / 3)

    table = score.render_table([row])
    assert "arm" in table and "18/18" in table and "Qwen solo" in table


def test_score_cli_json_mode(tmp_path, capsys):
    path = tmp_path / "arm.json"
    path.write_text(
        json.dumps(
            {
                "arm": "base",
                "n": 1,
                "samples": [{"index": 0, "passed": 4, "total": 4, "chars": 120}],
            }
        ),
        encoding="utf-8",
    )
    assert score.main([str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["arm"] == "base"
    assert payload[0]["any_all"] is True
    assert payload[0]["mean_chars"] == pytest.approx(120.0)


def test_run_arm_never_binds_a_port():
    source = (ROOT / "bench" / "run_arm.py").read_text(encoding="utf-8")
    for forbidden in ("socket", "http.server", "bind(", "listen("):
        assert forbidden not in source


def test_no_thinking_sends_chat_template_kwargs(monkeypatch):
    """Qwen4 burns its budget on reasoning; the switch must reach the payload."""
    import json as _json

    from bench import run_arm as R

    captured: dict = {}

    class FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout=None):  # noqa: ARG001
        captured["payload"] = _json.loads(req.data.decode())
        return FakeResp(
            b'{"choices":[{"message":{"content":"```python\\nx=1\\n```"}}],'
            b'"usage":{"completion_tokens":5}}'
        )

    monkeypatch.setattr(R.urllib.request, "urlopen", fake_urlopen)
    text = R.chat_completion(
        "http://127.0.0.1:9/v1", "hola", disable_thinking=True, attempts=1
    )
    assert captured["payload"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "```python" in text
