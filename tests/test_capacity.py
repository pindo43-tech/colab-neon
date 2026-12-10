"""Capacity measurement: parse real vLLM logs/metrics and decide 1M vs 500K."""

from __future__ import annotations

import pytest

from neon.capacity import (
    CapacityReport,
    ProfileReport,
    build_profile,
    decide_profile,
    parse_metrics,
    parse_vllm_startup,
)
from neon.vllm_stack import PROFILES, build_argv

STARTUP = """
INFO 12-10 10:00:00 gpu_worker.py:281] Initializing a V1 LLM engine
INFO 12-10 10:00:12 model_runner.py:42] Available KV cache memory: 51.25 GiB
INFO 12-10 10:00:12 kv_cache.py:88] GPU KV cache size: 2,269,184 tokens
INFO 12-10 10:00:12 kv_cache.py:90] Maximum concurrency for 1,048,576 tokens per request: 4.00x
"""

METRICS = """
# HELP vllm:gpu_cache_usage_perc GPU KV-cache usage.
vllm:gpu_cache_usage_perc{engine="0",model="qwen4"} 0.42
vllm:gpu_cache_usage_perc{engine="1",model="qwen4"} 0.30
vllm:num_preemptions_total{engine="0",model="qwen4"} 3.0
vllm:num_preemptions_total{engine="1",model="qwen4"} 2.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model="qwen4"} 200.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model="qwen4"} 150.0
vllm:spec_decode_num_draft_tokens_total{engine="1",model="qwen4"} 100.0
vllm:spec_decode_num_accepted_tokens_total{engine="1",model="qwen4"} 50.0
"""


def test_parse_startup_real_log_lines():
    parsed = parse_vllm_startup(STARTUP)
    assert parsed["available_kv_gb"] == pytest.approx(51.25)
    assert parsed["kv_cache_tokens_max"] == 2_269_184
    assert parsed["max_concurrency_for_len"] == pytest.approx(4.0)
    assert parse_vllm_startup("nothing here") == {
        "available_kv_gb": 0.0,
        "kv_cache_tokens_max": 0,
        "max_concurrency_for_len": 0.0,
    }


def test_parse_startup_converts_mib():
    parsed = parse_vllm_startup("Available KV cache memory: 20480 MiB")
    assert parsed["available_kv_gb"] == pytest.approx(20.0)


def test_parse_metrics_sums_counters_and_derives_acceptance():
    parsed = parse_metrics(METRICS)
    assert parsed["gpu_cache_usage_perc"] == pytest.approx(0.42)
    assert parsed["num_preemptions_total"] == pytest.approx(5.0)
    assert parsed["spec_acceptance_rate"] == pytest.approx(200 / 300, abs=1e-4)
    direct = parse_metrics('vllm:spec_decode_acceptance_rate{engine="0"} 0.73\n')
    assert direct["spec_acceptance_rate"] == pytest.approx(0.73)
    empty = parse_metrics("")
    assert empty == {
        "gpu_cache_usage_perc": 0.0,
        "num_preemptions_total": 0.0,
        "spec_acceptance_rate": 0.0,
    }


def test_build_profile_derives_safe_slots_from_measured_concurrency():
    profile = build_profile(
        "500k",
        max_model_len=524288,
        startup_log=STARTUP,
        metrics_text=METRICS,
        throughput_tok_s=38.5,
        ttft_ms=180.0,
    )
    assert profile.safe_max_concurrent_subagents == 3  # floor(4.00 * 0.8)
    assert profile.kv_tokens == 2_269_184
    assert profile.kv_bytes == int(round(51.25 * 1024**3))
    assert profile.num_preemptions_total == 5
    assert profile.throughput_tok_s == 38.5
    assert profile.to_dict()["name"] == "500k"


def test_a100_40_capacity_probe_uses_language_model_only():
    argv = build_argv(PROFILES["a100_40"], max_model_len=524288)
    assert "--language-model-only" in argv
    assert argv[argv.index("--max-model-len") + 1] == "524288"


def _profile(name: str, *, safe: int, preemptions: int, ttft: float) -> ProfileReport:
    return ProfileReport(
        name=name,
        max_model_len=1048576 if name == "1m" else 524288,
        available_kv_gb=51.25,
        kv_bytes=int(51.25 * 1024**3),
        kv_tokens=2_269_184,
        max_concurrency_for_len=4.0,
        safe_max_concurrent_subagents=safe,
        num_preemptions_total=preemptions,
        throughput_tok_s=35.0,
        ttft_ms=ttft,
    )


def test_decide_profile_rejects_preempting_1m_and_picks_clean_500k():
    one_m = _profile("1m", safe=1, preemptions=4, ttft=120.0)
    five = _profile("500k", safe=3, preemptions=0, ttft=180.0)
    report = CapacityReport(gpu="A100-SXM4-40GB", profiles={"1m": one_m, "500k": five})
    winner = decide_profile(report)
    assert winner is not None
    assert winner.name == "500k"
    assert winner.num_preemptions_total == 0
    assert report.safe_max_concurrent_subagents == 3
    assert report.to_dict()["schema"] == "neon.capacity.v1"


def test_decide_profile_tie_breaks_on_ttft():
    slow = _profile("1m", safe=3, preemptions=0, ttft=240.0)
    fast = _profile("500k", safe=3, preemptions=0, ttft=90.0)
    mapping = {"profiles": {"1m": slow.to_dict(), "500k": fast.to_dict()}}
    winner = decide_profile(mapping)
    assert winner is not None and winner.name == "500k"


def test_decide_profile_degrades_when_all_preempt():
    a = _profile("1m", safe=2, preemptions=7, ttft=80.0)
    b = _profile("500k", safe=3, preemptions=2, ttft=150.0)
    winner = decide_profile([a, b])
    assert winner is not None and winner.name == "500k"


def test_decide_profile_empty_is_none():
    assert decide_profile({}) is None
    assert decide_profile([]) is None
