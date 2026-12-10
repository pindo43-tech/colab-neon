"""llama.cpp prebuilt binaries and a localhost-only llama-server lifecycle.

Facts this module encodes (measured live on a Colab A100-SXM4-40GB, driver
580.82.07, torch 2.14.1+cu130):

* The GitHub ``/releases/latest`` endpoint is useless for binaries (tag
  ``v1.1.1`` ships only ``nightly-tag.txt``); nightly assets live in numbered
  ``b<NNNNN>`` tags, so we list releases and pick the highest build with assets.
* Use the **CUDA 12.8** build.  The 13.5 build crashes on sm_80 (A100) inside
  ``ggml_cuda_kernel_can_use_pdl`` (PDL is Hopper+).  Pair it with the matching
  ``cudart-...-cuda-12.8-x64`` tarball.
* ``LD_LIBRARY_PATH`` must include ``/usr/lib64-nvidia`` or ``libcuda.so.1``
  is unresolved, llama.cpp loads zero backends, ``--list-devices`` prints
  ``(none)`` and it silently runs on CPU at ~6 MiB VRAM / ~7 tok/s.
* llama.cpp enables ``--fit`` by default and it hijacks ``-ngl``.  Without
  ``--fit off`` the same A100 ran 1.16 tok/s; with it, 69.5 tok/s.

Nothing here ever binds 0.0.0.0 or asks for a tunnel.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import tarfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Sequence

import requests

from . import ensure_home, logs_root
from .fetch import download

RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
GITHUB_HEADERS = {
    "User-Agent": "colab-neon/0.1",
    "Accept": "application/vnd.github+json",
}
HOST = "127.0.0.1"
DEFAULT_PORT = 8090
ALL_LAYERS = 99
HEALTH_TIMEOUT = 240.0  # cold load of 35 GB took ~115 s on A100

#: The CUDA runtime build known to work on pre-Hopper GPUs (sm_80 A100/L4/T4).
CUDA_BUILD_PREFERENCE = "12.8"
#: Where Colab/driver exposes libcuda.so.1; missing this silently disables CUDA.
LD_NVIDIA = "/usr/lib64-nvidia"

# Anchored on purpose: ``cudart-llama-b123-bin-...`` CONTAINS the plain
# ``llama-b123-bin-...`` substring, so an unanchored ``search`` would happily
# match the cudart runtime archive as if it were the llama.cpp binary archive.
_CPU_ASSET = re.compile(r"^llama-b(\d+)-bin-ubuntu-x64\.(?:tar\.gz|tgz|zip)$")
_CUDA_ASSET = re.compile(
    r"^llama-b(\d+)-bin-ubuntu-cuda-([0-9.]+)-x64\.(?:tar\.gz|tgz|zip)$"
)
_CUDART_ASSET = re.compile(
    r"^cudart-llama-b(\d+)-bin-ubuntu-cuda-([0-9.]+)-x64\.tar\.gz$"
)


class LlamaError(RuntimeError):
    """llama.cpp could not be installed, started, verified, or reached."""


# --------------------------------------------------------------------------- #
# Release assets
# --------------------------------------------------------------------------- #
def _build_of(tag: str) -> Optional[int]:
    match = re.match(r"b(\d+)$", (tag or "").strip())
    return int(match.group(1)) if match else None


def fetch_releases(limit: int = 15, timeout: float = 30.0) -> list[dict]:
    """List numbered nightly releases, newest build first (never ``latest``)."""
    try:
        response = requests.get(
            RELEASES_API,
            headers=GITHUB_HEADERS,
            params={"per_page": max(limit, 5)},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise LlamaError(f"cannot reach GitHub releases: {exc}") from exc
    if response.status_code != 200:
        raise LlamaError(f"GitHub releases API -> HTTP {response.status_code}")
    data = response.json()
    if not isinstance(data, list) or not data:
        raise LlamaError("GitHub releases API returned no releases")
    numbered = [rel for rel in data if _build_of(rel.get("tag_name", ""))]
    if not numbered:
        raise LlamaError(
            "no numbered b<build> llama.cpp releases found (the 'latest' tag "
            "only ships nightly-tag.txt)"
        )
    return sorted(numbered, key=lambda rel: _build_of(rel.get("tag_name", "")) or 0, reverse=True)


def _asset_version(name: str) -> tuple[int, ...]:
    match = _CUDA_ASSET.search(name) or _CUDART_ASSET.search(name)
    if not match:
        return ()
    try:
        return tuple(int(part) for part in match.group(2).split("."))
    except ValueError:
        return ()


def _asset_build(name: str) -> int:
    match = _CUDA_ASSET.search(name) or _CUDART_ASSET.search(name) or _CPU_ASSET.search(name)
    return int(match.group(1)) if match else 0


def _cuda_rank(version: tuple[int, ...], requested: Optional[str]) -> int:
    """Rank CUDA builds: 12.8 is the only build verified safe on sm_80."""
    if not version:
        return 0
    if requested:
        try:
            wanted = tuple(int(p) for p in requested.replace("-", ".").split(".") if p)
        except ValueError:
            wanted = ()
        if wanted and version[: len(wanted)] == wanted:
            return 3
        if wanted and version[:1] == wanted[:1]:
            return 1
        return 0
    preferred = tuple(int(p) for p in CUDA_BUILD_PREFERENCE.split("."))
    if version[:2] == preferred:
        return 3
    if version[:1] == preferred[:1]:
        return 2
    return 0  # 13.x is Hopper+/PDL territory; known to abort on A100


def select_assets(
    releases: Sequence[dict],
    kind: str,
    *,
    cuda_ver: Optional[str] = None,
    tag: Optional[str] = None,
) -> tuple[dict, dict, Optional[dict]]:
    """Pick (release, main asset, matching cudart asset) for cpu/cuda x64."""
    if kind not in ("cpu", "cuda"):
        raise LlamaError(f"unsupported llama.cpp binary kind: {kind!r}")

    ordered = sorted(
        releases, key=lambda rel: _build_of(rel.get("tag_name", "")) or 0, reverse=True
    )
    if tag:
        ordered = [rel for rel in ordered if rel.get("tag_name") == tag]
        if not ordered:
            raise LlamaError(f"llama.cpp release {tag!r} not found")

    for release in ordered:
        assets = release.get("assets") or []
        if kind == "cpu":
            mains = [a for a in assets if _CPU_ASSET.search(a.get("name", ""))]
            if mains:
                return release, mains[0], None
            continue

        candidates = []
        for asset in assets:
            name = asset.get("name", "")
            if not _CUDA_ASSET.search(name):
                continue
            rank = _cuda_rank(_asset_version(name), cuda_ver)
            if rank <= 0:
                continue
            candidates.append((rank, _asset_version(name), asset))
        if not candidates:
            continue
        _, version, best = max(candidates, key=lambda item: (item[0], item[1]))
        cudart = next(
            (
                asset
                for asset in assets
                if _CUDART_ASSET.search(asset.get("name", ""))
                and _asset_version(asset.get("name", "")) == version
            ),
            None,
        )
        return release, best, cudart

    if kind == "cuda":
        raise LlamaError(
            "no CUDA 12.8 llama.cpp build found in the recent nightly releases "
            "(CUDA 13.x builds abort on A100/sm_80 inside "
            "ggml_cuda_kernel_can_use_pdl). Set NEON_LLAMA_CUDA_VERSION="
            "'13.5' only if you are on Hopper+ and want to override."
        )
    raise LlamaError("no prebuilt llama.cpp cpu ubuntu-x64 asset found")


# --------------------------------------------------------------------------- #
# Device verification (the silent CPU-fallback trap)
# --------------------------------------------------------------------------- #
def parse_devices(text: str) -> list[str]:
    """Extract device lines from ``llama-server --list-devices`` output."""
    devices = []
    for line in (text or "").splitlines():
        match = re.search(r"\b(CUDA\d+|ROCm\d+|Vulkan\d+|SYCL\d+|Metal\d+)\s*:\s*(.+)$", line)
        if match:
            devices.append(f"{match.group(1)}: {match.group(2).strip()}")
    return devices


def _normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def require_cuda_device(devices: Sequence[str], expected: Optional[str] = None) -> None:
    if not devices:
        raise LlamaError(
            "llama.cpp loaded no accelerator (--list-devices printed '(none)'). "
            f"This is the classic missing-LD_LIBRARY_PATH trap: libcuda.so.1 must "
            f"be reachable via {LD_NVIDIA}. colab-neon sets LD_LIBRARY_PATH="
            f"<llama_dir>:<cudart_dir>:{LD_NVIDIA} and refuses to start silently "
            "on CPU. Also make sure you are not using the CUDA 13.x build "
            "(it aborts on A100/sm_80)."
        )
    if not any("CUDA" in device.upper() for device in devices):
        raise LlamaError(
            "llama.cpp only sees non-CUDA devices: " + ", ".join(devices)
        )
    if expected:
        wanted = _normalize_name(expected)
        if wanted and not any(
            wanted in _normalize_name(device) or _normalize_name(device) in wanted
            for device in devices
        ):
            raise LlamaError(
                f"llama.cpp sees {devices[0]} but the detected GPU is {expected!r}; "
                "refusing to start with the wrong device"
            )


def _ld_library_path(llama_dir: Path | str, cudart_dir: Optional[Path | str] = None) -> str:
    """Ordered LD_LIBRARY_PATH: llama dir, cudart dir, then /usr/lib64-nvidia."""
    parts = [str(llama_dir)]
    if cudart_dir:
        parts.append(str(cudart_dir))
    parts.append(LD_NVIDIA)
    return ":".join(dict.fromkeys(parts))


# --------------------------------------------------------------------------- #
# Binaries
# --------------------------------------------------------------------------- #
@dataclass
class BinaryInfo:
    server: Path
    directory: Path
    tag: str
    kind: str
    cudart_dir: Optional[Path] = None
    version: str = ""
    cuda_version: str = ""

    def to_dict(self) -> dict:
        return {
            "server": str(self.server),
            "directory": str(self.directory),
            "cudart_dir": str(self.cudart_dir) if self.cudart_dir else None,
            "tag": self.tag,
            "kind": self.kind,
            "version": self.version,
            "cuda_version": self.cuda_version,
            "ld_library_path": _ld_library_path(self.directory, self.cudart_dir),
        }


@dataclass
class BackendInfo:
    kind: str
    binary: Optional[BinaryInfo]
    cuda: bool
    devices: list[str] = field(default_factory=list)
    ld_library_path: str = ""

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "cuda": self.cuda,
            "devices": self.devices,
            "ld_library_path": self.ld_library_path,
            "binary": self.binary.to_dict() if self.binary else None,
        }


def find_server(directory: Path) -> Optional[Path]:
    directory = Path(directory)
    if not directory.exists():
        return None
    direct = directory / "llama-server"
    if direct.is_file():
        return direct
    for candidate in sorted(directory.rglob("llama-server")):
        if candidate.is_file():
            return candidate
    return None


def _extract(archive: Path, dest: Path) -> None:
    """Extract tar.gz/zip and flatten any single top-level directory."""
    tmp = dest.parent / f".extract-{archive.stem}-{int(time.time())}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        if archive.name.endswith(".zip"):
            with zipfile.ZipFile(archive) as handle:
                handle.extractall(tmp)
        else:
            with tarfile.open(archive, "r:*") as handle:
                if hasattr(tarfile, "data_filter"):
                    handle.extractall(tmp, filter="data")
                else:  # pragma: no cover - old pythons
                    handle.extractall(tmp)
        entries = [p for p in tmp.iterdir()]
        source = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp
        dest.mkdir(parents=True, exist_ok=True)
        for entry in source.iterdir():
            target = dest / entry.name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            shutil.move(str(entry), str(target))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _chmod_binaries(directory: Path) -> None:
    for path in directory.iterdir():
        if not path.is_file() or ".so" in path.name or path.suffix in (".json", ".txt"):
            continue
        try:
            path.chmod(0o755)
        except OSError:
            pass


def _write_json(path: Path, payload: dict) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def ensure_binaries(
    kind: str = "cpu",
    *,
    home: Optional[Path] = None,
    cuda_ver: Optional[str] = None,
    tag: Optional[str] = None,
    force: bool = False,
    progress=None,
) -> BinaryInfo:
    """Install prebuilt llama.cpp under ``$NEON_HOME/bin`` (llama/cudart split)."""
    state = Path(home) if home else ensure_home()
    bindir = state / "bin"
    llama_dir = bindir / "llama.cpp"
    cudart_dir = bindir / "cudart"
    meta_path = bindir / "bin.json"

    if not force and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            server = Path(meta.get("server", ""))
            if server.is_file() and meta.get("kind") == kind:
                return BinaryInfo(
                    server=server,
                    directory=Path(meta.get("directory", llama_dir)),
                    cudart_dir=(
                        Path(meta["cudart_dir"]) if meta.get("cudart_dir") else None
                    ),
                    tag=meta.get("tag", ""),
                    kind=meta.get("kind", kind),
                    version=meta.get("version", ""),
                    cuda_version=meta.get("cuda_version", ""),
                )
        except (OSError, ValueError, TypeError, KeyError):
            pass

    requested = cuda_ver or os.environ.get("NEON_LLAMA_CUDA_VERSION") or None
    releases = fetch_releases(15)
    release, asset, cudart = select_assets(
        releases, kind, cuda_ver=requested, tag=tag
    )
    cache = state / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    name = asset.get("name") or "llama-bin"
    archive = cache / name
    if not archive.exists() or (
        asset.get("size") and archive.stat().st_size != asset.get("size")
    ):
        download(
            asset["browser_download_url"],
            archive,
            expected_size=asset.get("size"),
            progress=progress,
            timeout=180,
            retries=3,
        )
    _extract(archive, llama_dir)

    cudart_path: Optional[Path] = None
    if cudart:
        cudart_path = cudart_dir
        cudart_archive = cache / cudart["name"]
        if not cudart_archive.exists() or (
            cudart.get("size") and cudart_archive.stat().st_size != cudart.get("size")
        ):
            download(
                cudart["browser_download_url"],
                cudart_archive,
                expected_size=cudart.get("size"),
                progress=progress,
                timeout=180,
                retries=3,
            )
        _extract(cudart_archive, cudart_dir)

    _chmod_binaries(llama_dir)
    if cudart_path:
        _chmod_binaries(cudart_path)
    server = find_server(llama_dir)
    if server is None:
        raise LlamaError(f"extracted {name} but found no llama-server in {llama_dir}")

    version = str(_asset_build(name))
    cuda_version = ".".join(str(part) for part in _asset_version(name))
    info = BinaryInfo(
        server=server,
        directory=llama_dir,
        cudart_dir=cudart_path,
        tag=release.get("tag_name", ""),
        kind=kind,
        version=version,
        cuda_version=cuda_version,
    )
    _write_json(meta_path, info.to_dict())
    return info


def _env_with_ld(ld_library_path: str) -> dict:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ld_library_path
    return env


def ensure_backend(
    kind: str = "cuda",
    *,
    home: Optional[Path] = None,
    cuda_ver: Optional[str] = None,
    tag: Optional[str] = None,
    expected_gpu: Optional[str] = None,
    force: bool = False,
    progress=None,
) -> BackendInfo:
    """Install binaries and *verify* llama-server actually sees the GPU.

    Runs ``llama-server --list-devices`` with the required LD_LIBRARY_PATH and
    raises a clear error instead of silently continuing on CPU.
    """
    binary = ensure_binaries(
        kind, home=home, cuda_ver=cuda_ver, tag=tag, force=force, progress=progress
    )
    ld_path = _ld_library_path(binary.directory, binary.cudart_dir)
    try:
        proc = subprocess.run(
            [str(binary.server), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=90,
            env=_env_with_ld(ld_path),
        )
        output = (proc.stdout or "") + (proc.stderr or "")
    except (OSError, subprocess.SubprocessError) as exc:
        raise LlamaError(f"cannot run llama-server --list-devices: {exc}") from exc

    devices = parse_devices(output)
    if kind == "cuda":
        require_cuda_device(devices, expected_gpu)
    return BackendInfo(
        kind=kind,
        binary=binary,
        cuda=bool(devices) and any("CUDA" in device.upper() for device in devices),
        devices=devices,
        ld_library_path=ld_path,
    )


# --------------------------------------------------------------------------- #
# Ports + server
# --------------------------------------------------------------------------- #
def port_available(port: int, host: str = HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, int(port)))
            return True
        except OSError:
            return False


def pick_port(preferred: int = DEFAULT_PORT, host: str = HOST) -> int:
    if preferred and port_available(preferred, host):
        return int(preferred)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def healthy(port: int = DEFAULT_PORT, host: str = HOST, timeout: float = 2.0) -> bool:
    try:
        response = requests.get(f"http://{host}:{int(port)}/health", timeout=timeout)
    except requests.RequestException:
        return False
    return response.status_code == 200


def read_log_tail(path: Path, lines: int = 20) -> str:
    try:
        content = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


class LlamaServer:
    """Owns a ``llama-server`` child process bound to 127.0.0.1."""

    def __init__(
        self,
        model: str | Path,
        *,
        server_bin: Optional[str | Path] = None,
        cudart_dir: Optional[str | Path] = None,
        port: int = DEFAULT_PORT,
        ctx: int = 4096,
        n_gpu_layers: int = ALL_LAYERS,
        threads: int = 8,
        mmproj: Optional[str | Path] = None,
        host: str = HOST,
        fit: bool = False,
        flash_attention: bool = True,
        extra_args: Sequence[str] = (),
        env: Optional[dict] = None,
        log_path: Optional[str | Path] = None,
        home: Optional[Path] = None,
        health_timeout: float = HEALTH_TIMEOUT,
    ) -> None:
        self.model = Path(model)
        self.server_bin = Path(server_bin) if server_bin else None
        self.cudart_dir = Path(cudart_dir) if cudart_dir else None
        self.port = int(port)
        self.ctx = int(ctx)
        self.n_gpu_layers = int(n_gpu_layers)
        self.threads = int(threads)
        self.mmproj = Path(mmproj) if mmproj else None
        self.host = host
        self.fit = bool(fit)
        self.flash_attention = bool(flash_attention)
        self.extra_args = list(extra_args)
        self.env_overrides = dict(env or {})
        self.home = Path(home) if home else None
        self.health_timeout = float(health_timeout)
        self.log_path = (
            Path(log_path)
            if log_path
            else (self.home / "logs" if self.home else logs_root())
            / f"llama-server-{self.port}.log"
        )
        self._proc: Optional[subprocess.Popen] = None
        self._log_handle = None

    # -- command ---------------------------------------------------------- #
    def _resolve_binary(self) -> Path:
        binary = self.server_bin
        if binary is None:
            binary = find_server(
                (self.home / "bin" / "llama.cpp")
                if self.home
                else ensure_home() / "bin" / "llama.cpp"
            )
        if binary is None:
            raise LlamaError(
                "llama.cpp binaries are not installed; run `python -m neon pull` "
                "or ensure_backend() first"
            )
        return Path(binary)

    def command(self) -> list[str]:
        if self.host != HOST:
            raise ValueError(
                f"colab-neon binds {HOST} only and never exposes ports; "
                f"refusing host={self.host!r}"
            )
        if not 1 <= self.port <= 65535:
            raise ValueError(f"invalid port {self.port}")
        args = [
            str(self._resolve_binary()),
            "-m",
            str(self.model),
        ]
        if self.mmproj and self.mmproj.exists():
            args += ["--mmproj", str(self.mmproj)]
        if not self.fit:
            # --fit is ON by default and silently floors -ngl (1.16 vs 69.5 tok/s).
            args += ["--fit", "off"]
        args += [
            "-ngl",
            str(self.n_gpu_layers),
            "-c",
            str(self.ctx),
            "-t",
            str(self.threads),
            "--host",
            HOST,
            "--port",
            str(self.port),
        ]
        if self.flash_attention:
            args += ["-fa", "on"]
        args += self.extra_args
        return args

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ld_library_path(self) -> str:
        binary = self._resolve_binary()
        return _ld_library_path(binary.parent, self.cudart_dir)

    # -- lifecycle -------------------------------------------------------- #
    def _environment(self) -> dict:
        env = dict(os.environ)
        env.update(self.env_overrides)
        env["LD_LIBRARY_PATH"] = self.ld_library_path
        return env

    def start(
        self,
        *,
        wait: bool = True,
        timeout: Optional[float] = None,
        detach: bool = False,
    ) -> "LlamaServer":
        if not self.model.exists():
            raise LlamaError(
                f"model file not found: {self.model}\n"
                "run `python -m neon pull` first (it resumes interrupted downloads)"
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = open(self.log_path, "ab")
        cmd = self.command()
        self._log_handle.write(
            f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n".encode()
        )
        self._log_handle.flush()
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                env=self._environment(),
                start_new_session=detach,
                cwd=str(self.log_path.parent),
            )
        except OSError as exc:
            self._close_log()
            raise LlamaError(f"cannot start llama-server: {exc}") from exc
        if wait:
            try:
                self.wait_healthy(
                    timeout=self.health_timeout if timeout is None else timeout
                )
            except LlamaError:
                self.stop()
                raise
        return self

    def wait_healthy(self, timeout: Optional[float] = None, interval: float = 1.0) -> None:
        timeout = self.health_timeout if timeout is None else timeout
        deadline = time.time() + max(timeout, 1.0)
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                tail = read_log_tail(self.log_path)
                raise LlamaError(
                    f"llama-server exited with code {self._proc.returncode}\n{tail}"
                )
            if healthy(self.port, self.host):
                return
            time.sleep(interval)
        tail = read_log_tail(self.log_path)
        raise LlamaError(
            f"llama-server did not become healthy on {self.base_url} after "
            f"{timeout:.0f}s (cold load of a 35 GB model takes ~115 s)\n{tail}"
        )

    def status(self) -> dict:
        return {
            "url": self.base_url,
            "pid": self._proc.pid if self._proc and self._proc.poll() is None else None,
            "healthy": healthy(self.port, self.host),
            "log": str(self.log_path),
        }

    def stop(self, timeout: float = 20.0) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        self._close_log()

    def _close_log(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            finally:
                self._log_handle = None

    def __enter__(self) -> "LlamaServer":
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()


# --------------------------------------------------------------------------- #
# Chat (SSE)
# --------------------------------------------------------------------------- #
def _ensure_up(port: int, host: str) -> None:
    if host != HOST:
        raise LlamaError(f"colab-neon only talks to {HOST}; refusing host={host!r}")
    if not healthy(port, host):
        raise LlamaError(
            f"llama-server is not running at http://{host}:{port}. "
            f"Start it first with: python -m neon serve --port {port}"
        )


def stream_events(
    messages: Sequence[dict],
    *,
    port: int = DEFAULT_PORT,
    host: str = HOST,
    temperature: float = 0.7,
    max_tokens: int = 512,
    timeout: float = 900.0,
    model: str = "local",
) -> Iterator[dict]:
    """Yield ``{"type": "reasoning"|"content", "text": ...}`` deltas.

    Reasoning models can spend the whole ``max_tokens`` budget on
    ``reasoning_content`` and return empty content, so callers must render both
    and keep ``max_tokens`` >= 512.
    """
    _ensure_up(port, host)
    payload = {
        "model": model,
        "messages": list(messages),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": True,
    }
    url = f"http://{host}:{port}/v1/chat/completions"
    try:
        response = requests.post(url, json=payload, stream=True, timeout=timeout)
    except requests.RequestException as exc:
        raise LlamaError(f"cannot reach llama-server: {exc}") from exc

    with response:
        if response.status_code != 200:
            raise LlamaError(
                f"llama-server returned HTTP {response.status_code}: "
                f"{response.text[:400]}"
            )
        for raw in response.iter_lines(chunk_size=1, decode_unicode=True):
            if not raw:
                continue
            line = raw.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if reasoning:
                    yield {"type": "reasoning", "text": reasoning}
                content = delta.get("content")
                if content:
                    yield {"type": "content", "text": content}
                elif choice.get("text"):
                    yield {"type": "content", "text": choice["text"]}


def chat_stream(
    messages: Sequence[dict],
    *,
    port: int = DEFAULT_PORT,
    host: str = HOST,
    temperature: float = 0.7,
    max_tokens: int = 512,
    timeout: float = 900.0,
    model: str = "local",
) -> Iterator[str]:
    """Content-only stream (kept simple for embedders); see ``stream_events``."""
    for event in stream_events(
        messages,
        port=port,
        host=host,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        model=model,
    ):
        if event["type"] == "content":
            yield event["text"]


def chat(
    prompt: str,
    *,
    port: int = DEFAULT_PORT,
    host: str = HOST,
    temperature: float = 0.7,
    max_tokens: int = 512,
    timeout: float = 900.0,
) -> str:
    messages = [{"role": "user", "content": prompt}]
    return "".join(
        chat_stream(
            messages,
            port=port,
            host=host,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    )


def server_status(port: int = DEFAULT_PORT, host: str = HOST) -> dict:
    return {"url": f"http://{host}:{port}", "healthy": healthy(port, host)}
