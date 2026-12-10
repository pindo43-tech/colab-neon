"""Resumable, size- and sha256-verified downloads (Hugging Face aware).

Downloads write to ``<dest>.part`` and are moved into place with ``os.replace``
only after verification, so an interrupted Colab VM never leaves a corrupt
file that looks complete.  Range requests resume from the partial file.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import quote

import requests

ProgressFn = Callable[[int, Optional[int]], None]

HF = "https://huggingface.co"
HF_API = "https://huggingface.co/api"


class FetchError(RuntimeError):
    """A download failed in a way that is not worth retrying."""


class DiskFullError(FetchError):
    """Not enough free disk space for the requested download."""


def human_bytes(count: Optional[float]) -> str:
    if not count:
        return "0 B"
    size = float(count)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1000
    return f"{size:.1f} TB"


def free_bytes(path: Path) -> int:
    target = Path(path)
    for candidate in [target, *target.parents]:
        try:
            if candidate.exists():
                return shutil.disk_usage(candidate).free
        except OSError:
            continue
    return 0


def ensure_space(
    directory: Path,
    need_bytes: int,
    *,
    factor: float = 1.05,
    floor: int = 512 << 20,
) -> None:
    """Refuse to start a download that cannot fit, leaving headroom."""
    if need_bytes <= 0:
        return
    required = int(need_bytes * factor) + floor
    available = free_bytes(directory)
    if available < required:
        raise DiskFullError(
            f"need {human_bytes(required)} free under {directory}, "
            f"only {human_bytes(available)} available"
        )


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def hf_token() -> Optional[str]:
    """Token from HF_TOKEN / HUGGING_FACE_HUB_TOKEN or the hub's stored login."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    try:
        from huggingface_hub import get_token  # noqa: PLC0415 - optional at runtime

        token = get_token()
    except Exception:
        token = None
    return token.strip() if token else None


def hf_headers(token: Optional[str] = None) -> dict[str, str]:
    token = token or hf_token()
    headers = {"User-Agent": "colab-neon/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def hf_tree(
    repo: str,
    *,
    token: Optional[str] = None,
    revision: str = "main",
    timeout: float = 30.0,
) -> list[dict]:
    """List a repo tree through the public HF API (raises FetchError on failure)."""
    url = f"{HF_API}/models/{repo}/tree/{revision}?recursive=true"
    try:
        response = requests.get(url, headers=hf_headers(token), timeout=timeout)
    except requests.RequestException as exc:
        raise FetchError(f"cannot reach Hugging Face for {repo}: {exc}") from exc
    if response.status_code != 200:
        raise FetchError(f"HF tree {repo} -> HTTP {response.status_code}")
    data = response.json()
    if isinstance(data, dict):  # {"error": ...}
        raise FetchError(f"HF tree {repo} error: {data.get('error')}")
    if not isinstance(data, list):
        raise FetchError(f"unexpected HF tree payload for {repo}")
    return data


def hf_file_url(repo: str, path: str) -> str:
    return f"{HF}/{repo}/resolve/main/{quote(path, safe='/')}"


def _content_length(response: requests.Response) -> Optional[int]:
    header = response.headers.get("Content-Length")
    try:
        return int(header) if header is not None else None
    except (TypeError, ValueError):
        return None


def _content_range_total(response: requests.Response) -> Optional[int]:
    header = response.headers.get("Content-Range", "")
    if "/" in header:
        try:
            return int(header.rsplit("/", 1)[1])
        except ValueError:
            return None
    return None


def _fetch_once(
    url: str,
    part: Path,
    dest: Path,
    expected_size: Optional[int],
    sha256: Optional[str],
    progress: Optional[ProgressFn],
    resume: bool,
    timeout: float,
    headers: dict[str, str],
    chunk: int,
) -> None:
    offset = part.stat().st_size if (resume and part.exists()) else 0
    request_headers = dict(headers)
    if expected_size is not None and offset > expected_size:
        part.unlink(missing_ok=True)
        offset = 0
    if offset:
        request_headers["Range"] = f"bytes={offset}-"

    with requests.get(
        url, headers=request_headers, stream=True, timeout=timeout, allow_redirects=True
    ) as response:
        if response.status_code == 416:  # already complete (or bogus range)
            size = part.stat().st_size if part.exists() else 0
            if expected_size is not None and size == expected_size:
                os.replace(part, dest)
                return
            part.unlink(missing_ok=True)
            raise FetchError(f"range rejected (416) for {url}")
        if response.status_code not in (200, 206):
            raise FetchError(f"HTTP {response.status_code} for {url}")

        if response.status_code == 206 and offset:
            mode = "ab"
            done = offset
            total = expected_size or _content_range_total(response)
        else:
            mode = "wb"
            done = 0
            total = expected_size or _content_length(response)

        with open(part, mode) as handle:
            for block in response.iter_content(chunk_size=chunk):
                if not block:
                    continue
                handle.write(block)
                done += len(block)
                if expected_size is not None and done > expected_size:
                    raise FetchError(
                        f"server sent more than the expected {expected_size} bytes "
                        f"for {url}"
                    )
                if progress is not None:
                    progress(done, total)
            handle.flush()
            os.fsync(handle.fileno())

    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        raise FetchError(
            f"size mismatch for {dest.name}: got {size}, expected {expected_size}"
        )
    if sha256:
        actual = sha256_file(part)
        if actual.lower() != sha256.lower():
            part.unlink(missing_ok=True)
            raise FetchError(
                f"sha256 mismatch for {dest.name}: got {actual}, expected {sha256}"
            )
    os.replace(part, dest)


def download(
    url: str,
    dest: Path,
    *,
    expected_size: Optional[int] = None,
    sha256: Optional[str] = None,
    progress: Optional[ProgressFn] = None,
    resume: bool = True,
    timeout: float = 60.0,
    headers: Optional[dict[str, str]] = None,
    chunk: int = 1 << 20,
    retries: int = 2,
    verify_existing: bool = False,
) -> Path:
    """Download ``url`` to ``dest`` atomically, with resume + verification."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(dest) + ".part")

    if dest.exists():
        size_ok = expected_size is None or dest.stat().st_size == expected_size
        if size_ok:
            if sha256 and verify_existing and sha256_file(dest).lower() != sha256.lower():
                dest.unlink(missing_ok=True)
            else:
                if progress is not None:
                    size = dest.stat().st_size
                    progress(size, size)
                return dest
        else:
            dest.unlink(missing_ok=True)

    ensure_space(dest.parent, expected_size or 0)

    last_error: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            _fetch_once(
                url,
                part,
                dest,
                expected_size,
                sha256,
                progress,
                resume,
                timeout,
                dict(headers or {}),
                chunk,
            )
            return dest
        except requests.RequestException as exc:  # transient network problem
            last_error = exc
            time.sleep(min(2 ** attempt, 5))
    raise FetchError(f"download failed after {retries + 1} attempts: {last_error}") from last_error


def hf_download(
    repo: str,
    path: str,
    dest_dir: Path,
    *,
    expected_size: Optional[int] = None,
    sha256: Optional[str] = None,
    token: Optional[str] = None,
    progress: Optional[ProgressFn] = None,
    resume: bool = True,
    timeout: float = 120.0,
) -> Path:
    """Download one file from a HF repo, preserving its repo-relative path."""
    dest = Path(dest_dir) / path
    return download(
        hf_file_url(repo, path),
        dest,
        expected_size=expected_size,
        sha256=sha256,
        progress=progress,
        resume=resume,
        timeout=timeout,
        headers=hf_headers(token),
        # A same-size corrupt file would otherwise be silently accepted.
        verify_existing=bool(sha256),
    )
