"""vLLM argv matrix, verified flags, speculation ladder and GGUF fallback."""

from __future__ import annotations

import json
import sys

import pytest

from neon.hardware import Hardware
from neon.vllm_stack import (
    A100_40_CONTEXTS,
    BEST_EFFORT_ENV,
    ENV_GUARDS,
    MODEL_REGISTRY,
    PROFILES,
    SPECULATIVE_LADDER,
    build_argv,
    choose_stack,
    env_for,
    kv_ladder,
    model_support,
    profile_for_tier,
    profile_sequence_for_tier,
    specific_step,
)


def _value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_a100_80_argv_has_verified_flags_and_localhost_only():
    argv = build_argv(PROFILES["a100_80"])
    assert _value(argv, "--gpu-memory-utilization") == "0.90"
    assert _value(argv, "--host") == "127.0.0.1"
    assert _value(argv, "--port") == "8000"
    assert _value(argv, "--kv-cache-dtype") == "fp8"
    assert "--disable-extensible-kv-cache" in argv
    assert _value(argv, "--max-num-seqs") == "24"
    assert _value(argv, "--max-num-batched-tokens") == "16384"
    assert "--enable-prefix-caching" in argv
    assert "--enable-chunked-prefill" in argv
    assert "--language-model-only" in argv
    assert json.loads(_value(argv, "--compilation-config")) == {
        "cudagraph_mode": "PIECEWISE"
    }
    assert _value(argv, "--reasoning-parser") == "qwen4"
    assert _value(argv, "--tool-call-parser") == "qwen4"
    assert "--quantization" not in argv  # vLLM auto-detects compressed-tensors
    assert _value(argv, "--linear-backend") == "marlin"  # Marlin is a kernel
    assert "--engram-config" not in argv  # 80 GB does not need PLE disk offload
    assert "0.0.0.0" not in " ".join(argv)


def test_a100_40_adds_engram_disk_offload_and_selectable_context():
    argv = build_argv(PROFILES["a100_40"])
    assert _value(argv, "--engram-config") == '{"disk_offload":true}'
    assert "--language-model-only" in argv
    for ctx in A100_40_CONTEXTS:
        selected = build_argv(PROFILES["a100_40"], max_model_len=ctx)
        assert _value(selected, "--max-model-len") == str(ctx)
        assert "--language-model-only" in selected
    with pytest.raises(ValueError, match="1048576"):
        build_argv(PROFILES["a100_40"], max_model_len=262144)


def test_g4_prefers_qwen4_exp_and_nvfp4_is_second_attempt():
    assert profile_for_tier("G4").name == "g4_w4a16"
    sequence = profile_sequence_for_tier("G4")
    assert [profile.name for profile in sequence] == ["g4_w4a16", "g4_nvfp4"]
    assert model_support("qwen4_exp").vllm_supported is True
    assert model_support("qwen4_moe").vllm_supported == "maybe-nightly"

    choice = choose_stack(tier="G4", max_model_len=1048576)
    assert choice.backend == "vllm"
    assert choice.profile == "g4_w4a16"
    assert len(choice.attempts) == 2
    first, second = choice.attempts
    assert first["model_type"] == "qwen4_exp" and first["vllm_supported"] is True
    assert second["model_type"] == "qwen4_moe"
    assert second["vllm_supported"] == "maybe-nightly"


def test_g4_nvfp4_kv_ladder_nvfp4_then_fp8_then_auto():
    profile = PROFILES["g4_nvfp4"]
    argv = build_argv(profile)
    assert _value(argv, "--kv-cache-dtype") == "nvfp4"
    fp8 = build_argv(profile, kv_cache_dtype="fp8")
    assert _value(fp8, "--kv-cache-dtype") == "fp8"
    assert "--disable-extensible-kv-cache" in fp8
    auto = build_argv(profile, kv_cache_dtype="auto")
    assert _value(auto, "--kv-cache-dtype") == "auto"
    with pytest.raises(ValueError, match="KV ladder"):
        build_argv(profile, kv_cache_dtype="int4")


def test_kv_fp8_failure_records_the_auto_fallback_reason():
    ladder = kv_ladder(PROFILES["a100_40"])
    assert [step.dtype for step in ladder] == ["fp8", "auto"]
    fp8, auto = ladder
    assert fp8.argv_flags == ("--disable-extensible-kv-cache",)
    assert "QSA kernel rejected fp8" in fp8.until
    assert "auto (bf16)" in fp8.until
    assert auto.dtype == "auto" and not auto.argv_flags


def test_speculative_ladder_order_and_argv_flags():
    assert [step.name for step in SPECULATIVE_LADDER] == ["dflash", "mtp", "none"]
    dflash, mtp, none = SPECULATIVE_LADDER
    assert dflash.config["method"] == "dflash"
    assert dflash.config["model"] == "incoai/Qwen4-35B-A3B-DFlash2"
    assert dflash.config["num_speculative_tokens"] == 7
    assert dflash.config["rejection_sample_method"] == "block"
    assert dflash.config["draft_sample_method"] == "greedy"
    assert dflash.argv_flags == ("--speculative-draft-kv-cache-dtype", "bf16")
    assert mtp.config == {"method": "mtp", "num_speculative_tokens": 3}
    assert none.config is None
    assert all(step.until for step in SPECULATIVE_LADDER)


def test_build_argv_embeds_step_1_and_step_3_omits_speculation():
    dflash_argv = build_argv(PROFILES["a100_80"], speculative=0)
    config = json.loads(_value(dflash_argv, "--speculative-config"))
    assert config["method"] == "dflash"
    assert _value(dflash_argv, "--speculative-draft-kv-cache-dtype") == "bf16"

    mtp_argv = build_argv(PROFILES["a100_80"], speculative=1)
    assert json.loads(_value(mtp_argv, "--speculative-config"))["method"] == "mtp"

    plain = build_argv(PROFILES["a100_80"], speculative=2)
    assert "--speculative-config" not in plain
    assert "--speculative-draft-kv-cache-dtype" not in plain
    with pytest.raises(ValueError, match="out of range"):
        specific_step(99)


def test_never_binds_0000():
    with pytest.raises(ValueError, match="never exposes ports"):
        build_argv(PROFILES["a100_80"], host="0.0.0.0")


def test_unsupported_model_type_uses_corrected_gguf_registry():
    hw = Hardware(kind="cpu", name="test-cpu", ram_gb=16, disk_gb=64, cpu_count=4)
    choice = choose_stack(
        PROFILES["a100_80"],
        model_type="qwen3_moe",
        hardware=hw,
        tier="A100_40",
    )
    assert choice.backend == "llama-gguf"
    assert choice.fallback["selected"]["repo"] == "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
    assert choice.fallback["selected"]["quant"] == "AD-IQ3_S"
    assert choice.fallback["candidates"][1]["repo"] == "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF"
    assert choice.fallback["plan"]["quant"]


def test_vllm_import_or_start_failure_falls_back():
    hw = Hardware(kind="cpu", name="test-cpu", ram_gb=16, disk_gb=64, cpu_count=4)
    missing = choose_stack(PROFILES["a100_80"], vllm_available=False, hardware=hw)
    crashed = choose_stack(
        PROFILES["a100_80"], started=False, startup_error="CUDA OOM", hardware=hw, tier="A100_80"
    )
    assert missing.backend == "llama-gguf"
    assert crashed.backend == "llama-gguf"
    assert "CUDA OOM" in crashed.reason
    assert crashed.fallback["selected"]["quant"] == "UD-Q4_K_XL"


def test_qwen4_exp_is_preferred_and_moe_warns_nightly():
    assert MODEL_REGISTRY["qwen4_exp"].preferred is True
    assert MODEL_REGISTRY["qwen4_moe"].preferred is False
    assert choose_stack(PROFILES["a100_80"]).warning is None
    nightly = choose_stack(PROFILES["g4_nvfp4"])
    assert nightly.warning and "maybe-nightly" in nightly.warning


def test_env_includes_guards_and_best_effort_marked():
    choice = choose_stack(tier="A100_40")
    assert choice.env[ "PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    for key, value in BEST_EFFORT_ENV.items():
        assert choice.env[key] == value
        assert key in choice.env_best_effort
    assert ENV_GUARDS == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    assert env_for(PROFILES["a100_40"])["VLLM_QWEN4_NGRAM_BITS"] == "8"


def test_isolated_venv_python_replaces_sys_executable():
    python = "/tmp/vllm-env/bin/python"
    choice = choose_stack(tier="A100_40", vllm_python=python)
    assert choice.python == python
    assert choice.argv[0] == "/tmp/vllm-env/bin/vllm"
    assert choice.argv[0] != sys.executable
    assert choice.attempts[0]["argv"][0] == "/tmp/vllm-env/bin/vllm"
    assert not choice.argv[0].endswith("python")
