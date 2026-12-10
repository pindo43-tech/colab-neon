"""Plan tests: size-driven quant selection on the measured hardware."""

from __future__ import annotations

import json

import pytest

from neon.hardware import Hardware
from neon.models import QUANTS, QWEN4, get_quant
from neon.plan import choose_plan, kv_reserve_gb


def hw_cuda(vram: float, name: str = "NVIDIA A100-SXM4-40GB", cpus: int = 12) -> Hardware:
    return Hardware(
        kind="cuda",
        name=name,
        vram_gb=vram,
        ram_gb=83,
        disk_gb=236,
        cpu_count=cpus,
        torch_ver="2.14.1+cu130",
        has_nvidia_smi=True,
        cuda_ver="13.0",
    )


def hw_cpu(cpus: int = 12) -> Hardware:
    return Hardware(kind="cpu", name="CPU", ram_gb=16, disk_gb=64, cpu_count=cpus)


def hw_tpu() -> Hardware:
    return Hardware(
        kind="tpu",
        name="TPU v6e",
        vram_gb=33.5,
        ram_gb=181,
        disk_gb=226,
        cpu_count=2,
        tpu_info="TPU v6e bytes_limit: 33.5 GB",
    )


def test_a100_40gb_picks_q4_k_m_with_real_numbers():
    plan = choose_plan(hw_cuda(40))
    assert plan.backend == "cuda-llama"
    assert plan.quant == "Q4_K_M"
    assert plan.quant_dir == "UD-Q4_K_M"
    assert plan.n_gpu_layers == 99
    assert plan.partial_offload is False
    assert plan.ctx == 4096
    assert plan.gguf_size_gb == pytest.approx(35.18, abs=0.01)
    assert plan.est_vram_gb == pytest.approx(37.09, abs=0.05)
    assert plan.mmproj == "mmproj-BF16.gguf"
    # The reason must cite the real sizes that made the decision.
    assert "35.18" in plan.reason
    assert "Q5_K_M" in plan.reason and "42.38" in plan.reason
    assert "Q4_K_XL" in plan.reason and "36.24" in plan.reason
    assert "rejected" in plan.reason


def test_a100_ctx_8192_still_fits_q4_k_m():
    plan = choose_plan(hw_cuda(40), ctx=8192)
    assert plan.ctx == 8192
    assert plan.quant == "Q4_K_M"
    assert kv_reserve_gb(QWEN4, 8192) >= 1.0


def test_l4_24gb_drops_to_q3_k_xl_with_partial_offload():
    plan = choose_plan(hw_cuda(24, name="NVIDIA L4"))
    assert plan.quant == "Q3_K_XL"
    assert plan.partial_offload is True
    assert 0 < plan.n_gpu_layers < 40
    assert "partial offload" in plan.reason
    assert plan.est_vram_gb <= 24


def test_16gb_partial_offload():
    plan = choose_plan(hw_cuda(16, name="Tesla T4"))
    assert plan.partial_offload is True
    assert 0 < plan.n_gpu_layers < 40
    assert plan.gguf_size_gb == pytest.approx(30.88, abs=0.01)


def test_8gb_still_partial_but_resident():
    plan = choose_plan(hw_cuda(8, name="RTX 3060"))
    assert plan.partial_offload is True
    assert plan.n_gpu_layers >= 1
    assert plan.est_vram_gb <= 8


def test_tiny_vram_falls_back_to_cpu():
    plan = choose_plan(hw_cuda(2, name="MX150"))
    assert plan.backend == "cpu-llama"
    assert plan.n_gpu_layers == 0
    assert plan.warning is not None


@pytest.mark.parametrize("vram,quant", [(48, "Q5_K_M"), (80, "Q6_K_XL"), (96, "Q6_K_XL")])
def test_large_cards_pick_bigger_quants(vram, quant):
    plan = choose_plan(hw_cuda(vram, name="big"))
    assert plan.quant == quant
    assert plan.n_gpu_layers == 99


def test_tpu_is_explicit_cpu_fallback():
    plan = choose_plan(hw_tpu())
    assert plan.backend == "cpu-llama"
    assert plan.quant == "Q3_K_XL"
    assert plan.n_gpu_layers == 0
    assert plan.threads == 2
    assert "no TPU backend" in (plan.warning or "")
    assert "llama.cpp has no TPU backend; running on CPU with 2 threads" == plan.warning
    assert plan.est_vram_gb == 0.0


def test_cpu_plan_uses_all_threads():
    hw = hw_cpu(8)
    plan = choose_plan(hw)
    assert plan.backend == "cpu-llama"
    assert plan.threads == 8
    assert plan.n_gpu_layers == 0
    assert plan.quant == "Q3_K_XL"


def test_vision_flag_controls_mmproj():
    with_vision = choose_plan(hw_cuda(40))
    assert with_vision.mmproj == "mmproj-BF16.gguf"
    assert with_vision.mmproj_gb == pytest.approx(0.9, abs=0.01)
    without = choose_plan(hw_cuda(40), vision=False)
    assert without.mmproj is None
    assert without.mmproj_gb == 0.0
    assert without.est_vram_gb < with_vision.est_vram_gb


def test_plan_is_json_serialisable_with_reason():
    payload = choose_plan(hw_cuda(40)).to_dict()
    text = json.dumps(payload)
    assert "reason" in json.loads(text)
    assert "quant" in json.loads(text)
    assert payload["files"]


def test_all_quant_sizes_match_hf_snapshot():
    # Values measured on 2026-12-10 from the live HF tree API.
    expected = {
        "Q6_K_XL": 52.211487008,
        "Q5_K_M": 42.378167072,
        "Q4_K_XL": 36.239364384,
        "Q4_K_M": 35.18458704,
        "Q3_K_XL": 30.88100176,
        "Q3_XXS": 28.735222048,
    }
    for name, size in expected.items():
        assert QUANTS[name].size_gb == pytest.approx(size, abs=1e-6)
        assert len(QUANTS[name].files) == len(QUANTS[name].sizes)


def test_get_quant_accepts_repo_dir_names():
    assert get_quant("UD-Q4_K_M").name == "Q4_K_M"
    assert get_quant("UD-IQ3_XXS").name == "Q3_XXS"
    with pytest.raises(KeyError):
        get_quant("Q9_Z")
