"""Download verification tests against a local HTTP server (no HF, no GPU)."""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from neon.fetch import FetchError, DiskFullError, download, ensure_space, sha256_file

PAYLOAD = (b"colab-neon" * 128) + b"!"
SHA = hashlib.sha256(PAYLOAD).hexdigest()


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - http.server API
        self.send_response(200)
        self.send_header("Content-Length", str(len(PAYLOAD)))
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        self.wfile.write(PAYLOAD)

    def log_message(self, *_args) -> None:
        pass


@pytest.fixture()
def server_url(tmp_path: Path):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/payload.bin"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_download_verifies_size_and_sha(tmp_path: Path, server_url: str):
    dest = tmp_path / "payload.bin"
    result = download(server_url, dest, expected_size=len(PAYLOAD), sha256=SHA)
    assert result.exists()
    assert result.read_bytes() == PAYLOAD
    assert sha256_file(result) == SHA
    assert not Path(str(dest) + ".part").exists()


def test_download_skips_existing_complete_file(tmp_path: Path, server_url: str):
    dest = tmp_path / "payload.bin"
    download(server_url, dest, expected_size=len(PAYLOAD), sha256=SHA)
    again = download(server_url, dest, expected_size=len(PAYLOAD), sha256=SHA)
    assert again.read_bytes() == PAYLOAD


def test_download_rejects_wrong_size(tmp_path: Path, server_url: str):
    dest = tmp_path / "payload.bin"
    with pytest.raises(FetchError, match="size mismatch"):
        download(server_url, dest, expected_size=len(PAYLOAD) + 10)
    assert not dest.exists()


def test_download_rejects_wrong_sha(tmp_path: Path, server_url: str):
    dest = tmp_path / "payload.bin"
    with pytest.raises(FetchError, match="sha256 mismatch"):
        download(server_url, dest, expected_size=len(PAYLOAD), sha256="0" * 64)
    assert not dest.exists()


def test_disk_guard_blocks_impossible_download(tmp_path: Path):
    with pytest.raises(DiskFullError):
        ensure_space(tmp_path, need_bytes=1 << 50)


def test_sha256_file_matches_hashlib(tmp_path: Path):
    path = tmp_path / "x.bin"
    path.write_bytes(PAYLOAD)
    assert sha256_file(path) == SHA
