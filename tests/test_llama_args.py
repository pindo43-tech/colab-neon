"""llama.cpp argv + asset selection tests (no GPU, no network, no download)."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from neon.llama import (
    LlamaError,
    LlamaServer,
    _ld_library_path,
    chat_stream,
    parse_devices,
    require_cuda_device,
    select_assets,
)


def _asset(build: int, version: str, kind: str = "cuda") -> dict:
    return {
        "name": f"llama-b{build}-bin-ubuntu-{kind}-{version}-x64.tar.gz",
        "browser_download_url": f"https://example.invalid/llama-{version}.tar.gz",
        "size": 1234,
    }


def _cudart(build: int, version: str) -> dict:
    return {
        "name": f"cudart-llama-b{build}-bin-ubuntu-cuda-{version}-x64.tar.gz",
        "browser_download_url": f"https://example.invalid/cudart-{version}.tar.gz",
        "size": 999,
    }


def _release(tag: str, assets: list[dict]) -> dict:
    return {"tag_name": tag, "assets": assets}


def test_select_assets_prefers_cuda_12_8_over_13_5():
    releases = [
        _release("b13146", [_asset(13146, "12.8"), _cudart(13146, "12.8"), _asset(13146, "13.5"), _cudart(13146, "13.5")]),
        _release("b13145", [_asset(13145, "13.5")]),
    ]
    release, main, cudart = select_assets(releases, "cuda")
    assert release["tag_name"] == "b13146"
    assert "ubuntu-cuda-12.8-x64" in main["name"]
    assert cudart is not None and "cuda-12.8" in cudart["name"]


def test_select_assets_refuses_cuda_13_only():
    releases = [_release("b13146", [_asset(13146, "13.5"), _cudart(13146, "13.5")])]
    with pytest.raises(LlamaError, match="12.8"):
        select_assets(releases, "cuda")


def test_select_assets_honours_explicit_override():
    releases = [_release("b13146", [_asset(13146, "12.8"), _asset(13146, "13.5")])]
    _, main, _ = select_assets(releases, "cuda", cuda_ver="13.5")
    assert "cuda-13.5" in main["name"]


def test_select_assets_picks_highest_build():
    releases = [
        _release("b13145", [_asset(13145, "12.8")]),
        _release("b13146", [_asset(13146, "12.8")]),
        _release("v1.1.1", []),
    ]
    release, main, _ = select_assets(releases, "cuda")
    assert release["tag_name"] == "b13146"
    assert "b13146" in main["name"]


def test_select_assets_cpu():
    releases = [
        _release(
            "b13146",
            [{"name": "llama-b13146-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://x", "size": 1}],
        )
    ]
    release, main, cudart = select_assets(releases, "cpu")
    assert "ubuntu-x64.tar.gz" in main["name"]
    assert cudart is None


def test_ld_library_path_includes_nvidia_runtime():
    ld = _ld_library_path("/opt/llama", "/opt/cudart")
    assert ld.split(":")[0] == "/opt/llama"
    assert "/opt/cudart" in ld.split(":")
    assert "/usr/lib64-nvidia" in ld.split(":")
    assert _ld_library_path("/opt/llama").endswith("/usr/lib64-nvidia")


def test_parse_devices_and_verification():
    output = (
        "Available devices:\n"
        "  CUDA0: NVIDIA A100-SXM4-40GB (40960 MiB, 40000 MiB free)\n"
    )
    devices = parse_devices(output)
    assert len(devices) == 1
    assert "A100" in devices[0]
    require_cuda_device(devices, "NVIDIA A100-SXM4-40GB")

    with pytest.raises(LlamaError, match="LD_LIBRARY_PATH"):
        require_cuda_device([], "A100")
    with pytest.raises(LlamaError, match="wrong device"):
        require_cuda_device(devices, "NVIDIA H100")


def test_command_includes_fit_off_ngl_mmproj_and_fa(tmp_path: Path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"mmproj")
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")

    server = LlamaServer(
        model,
        server_bin=binary,
        mmproj=mmproj,
        ctx=4096,
        n_gpu_layers=99,
        threads=12,
        port=8081,
    )
    argv = server.command()

    assert "--fit" in argv and argv[argv.index("--fit") + 1] == "off"
    assert argv[argv.index("-ngl") + 1] == "99"
    assert argv[argv.index("-c") + 1] == "4096"
    assert argv[argv.index("-t") + 1] == "12"
    assert argv[argv.index("--port") + 1] == "8081"
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv[argv.index("--mmproj") + 1] == str(mmproj)
    assert argv[argv.index("-fa") + 1] == "on"
    assert "0.0.0.0" not in argv


def test_command_refuses_non_loopback_host(tmp_path: Path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    server = LlamaServer(model, server_bin=tmp_path / "llama-server", host="0.0.0.0")
    with pytest.raises(ValueError, match="127.0.0.1"):
        server.command()


def test_ld_library_path_property_matches_required_env(tmp_path: Path):
    binary = tmp_path / "llama.cpp" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    cudart = tmp_path / "cudart"
    cudart.mkdir()
    server = LlamaServer(tmp_path / "m.gguf", server_bin=binary, cudart_dir=cudart)
    assert server.ld_library_path == f"{binary.parent}:{cudart}:/usr/lib64-nvidia"


def test_chat_fails_with_clear_message_when_server_down():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    with pytest.raises(LlamaError, match="neon serve"):
        list(chat_stream([{"role": "user", "content": "hi"}], port=port))



def test_select_assets_never_picks_the_cudart_archive_as_the_binary():
    """Regression: 'cudart-llama-b...' contains 'llama-b...', so an unanchored
    substring match selected the CUDA runtime archive instead of llama-server."""
    releases = [
        _release("b13146", [
            _cudart(13146, "12.8"),
            _asset(13146, "12.8"),
            _cudart(13146, "13.5"),
            _asset(13146, "13.5"),
            _asset(13146, "x64", kind="ubuntu"),
        ])
    ]
    _, main, cudart = select_assets(releases, "cuda", cuda_ver="12.8")
    assert main["name"] == "llama-b13146-bin-ubuntu-cuda-12.8-x64.tar.gz"
    assert cudart is not None
    assert cudart["name"] == "cudart-llama-b13146-bin-ubuntu-cuda-12.8-x64.tar.gz"


def test_select_assets_cpu_ignores_cuda_and_cudart_archives():
    cpu_asset = {
        "name": "llama-b13146-bin-ubuntu-x64.tar.gz",
        "browser_download_url": "https://example.invalid/llama-cpu.tar.gz",
        "size": 77,
    }
    releases = [
        _release("b13146", [_cudart(13146, "12.8"), _asset(13146, "12.8"), cpu_asset])
    ]
    _, main, cudart = select_assets(releases, "cpu")
    assert main["name"] == "llama-b13146-bin-ubuntu-x64.tar.gz"
    assert cudart is None
