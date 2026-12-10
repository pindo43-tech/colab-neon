"""Hardware detection tests: no GPU required, must never crash."""

from __future__ import annotations

import json

import pytest

from neon.hardware import (
    Hardware,
    detect,
    parse_nvidia_smi,
    parse_tpu_info,
)


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _tpu_available() -> bool:
    return detect().kind == "tpu"


def test_detect_never_raises_and_is_json_serialisable():
    hw = detect()
    assert isinstance(hw, Hardware)
    assert hw.kind in {"cuda", "tpu", "cpu"}
    assert hw.cpu_count >= 1
    assert hw.ram_gb > 0
    assert hw.disk_gb >= 0
    assert hw.vram_gb >= 0
    payload = hw.to_dict()
    json.dumps(payload)  # must be serialisable for `neon status --json`


def test_parse_nvidia_smi_a100():
    name, vram = parse_nvidia_smi("NVIDIA A100-SXM4-40GB, 40960")
    assert name == "NVIDIA A100-SXM4-40GB"
    assert vram == pytest.approx(40.0)


def test_parse_nvidia_smi_l4_and_t4():
    assert parse_nvidia_smi("NVIDIA L4, 23034")[1] == pytest.approx(22.49, abs=0.01)
    assert parse_nvidia_smi("Tesla T4, 15360")[1] == pytest.approx(15.0, abs=0.01)
    assert parse_nvidia_smi(None) is None
    assert parse_nvidia_smi("garbage") is None


def test_parse_tpu_info_v6e():
    text = (
        "TPU v6e\n"
        "  device: /dev/vfio/0\n"
        "  memory: 181 GB RAM\n"
        "  bytes_limit: 33.5 GB\n"
    )
    name, hbm = parse_tpu_info(text)
    assert name == "TPU v6e"
    assert hbm == pytest.approx(33.5)


def test_parse_tpu_info_empty():
    assert parse_tpu_info("") == (None, 0.0)
    assert parse_tpu_info(None) == (None, 0.0)


def test_hardware_dataclass_defaults():
    hw = Hardware()
    assert hw.kind == "cpu"
    assert hw.is_gpu is False
    assert hw.is_tpu is False
    assert "cpu" in str(hw)


@pytest.mark.skipif(not _cuda_available(), reason="no CUDA GPU on this machine")
def test_detect_real_cuda():
    hw = detect()
    assert hw.kind == "cuda"
    assert hw.vram_gb > 0


@pytest.mark.skipif(not _tpu_available(), reason="no TPU runtime on this machine")
def test_detect_real_tpu():
    hw = detect()
    assert hw.kind == "tpu"
    assert hw.vram_gb > 0
