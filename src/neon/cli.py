"""``python -m neon <command>`` — the headless half of every feature.

Every command here has a notebook twin calling the same Python API, so the
project works identically under ``colab exec`` and inside the Colab web UI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Iterable, Optional

import requests

from . import __version__, ensure_home, home
from .fetch import DiskFullError, FetchError, hf_download, hf_token, human_bytes
from .hardware import detect
from .jobs import JobRunner
from .llama import (
    DEFAULT_PORT,
    HEALTH_TIMEOUT,
    LlamaError,
    LlamaServer,
    ensure_backend,
    ensure_binaries,
    healthy,
    pick_port,
    port_available,
    stream_events,
)
from .models import (
    Quant,
    get_model,
    get_quant,
    local_quant_paths,
    primary_path,
    refresh_registry,
)
from .plan import Plan, choose_plan


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class _Progress:
    """Compact stderr progress for large HF downloads."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.last = -1.0
        self.last_print = 0.0

    def __call__(self, done: int, total: Optional[int]) -> None:
        if not total:
            return
        percent = done * 100.0 / total
        now = time.time()
        if done >= total or percent - self.last >= 2.0 or now - self.last_print >= 1.0:
            self.last = percent
            self.last_print = now
            sys.stderr.write(
                f"\r  {self.label}: {percent:5.1f}%  {human_bytes(done)} / {human_bytes(total)}"
            )
            sys.stderr.flush()

    def close(self) -> None:
        sys.stderr.write("\n")
        sys.stderr.flush()


def _resolve_plan(args, *, port: int = DEFAULT_PORT) -> Plan:
    ctx = getattr(args, "ctx", None)
    vision = not getattr(args, "no_vision", False)
    return choose_plan(
        detect(),
        model=getattr(args, "model", None),
        ctx=ctx,
        vision=vision,
        port=port,
    )


def _resolve_quant(args, plan: Plan) -> Quant:
    try:
        return get_quant(getattr(args, "quant", None) or plan.quant)
    except KeyError as exc:
        raise FetchError(str(exc)) from exc


def _refresh_metadata() -> None:
    try:
        refresh_registry()
    except FetchError as exc:
        sys.stderr.write(f"warning: could not refresh HF metadata: {exc}\n")


def _model_paths(state: Path, spec: Quant) -> list[Path]:
    return local_quant_paths(state, spec)


def _mmproj_path(state: Path, plan: Plan) -> Optional[Path]:
    if not plan.vision:
        return None
    model = get_model(plan.model)
    if not model.mmproj:
        return None
    candidate = state / "models" / model.mmproj
    return candidate if candidate.exists() else None


def _print(payload: dict, as_json: bool, human: Optional[list[str]] = None) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    else:
        for line in human or []:
            print(line)


def _stream_print(events: Iterable[dict]) -> None:
    """Print reasoning separately from the answer (reasoning models!)."""
    mode = None
    for event in events:
        kind = event["type"]
        if kind != mode:
            if kind == "reasoning":
                print("\n[reasoning] ", end="", flush=True)
            elif mode == "reasoning":
                print("\n[answer] ", end="", flush=True)
            mode = kind
        print(event["text"], end="", flush=True)
    print()


# --------------------------------------------------------------------------- #
# status / plan
# --------------------------------------------------------------------------- #
def _status_payload(port: int) -> dict:
    state = home()
    hw = detect()

    models = []
    try:
        root = state / "models"
        if root.exists():
            for path in sorted(root.rglob("*.gguf")):
                models.append(
                    {
                        "file": str(path.relative_to(state)),
                        "gb": round(path.stat().st_size / 1e9, 2),
                    }
                )
    except OSError:
        pass

    llama_meta: dict = {}
    try:
        meta_path = state / "bin" / "bin.json"
        if meta_path.exists():
            llama_meta = json.loads(meta_path.read_text())
    except (OSError, ValueError):
        llama_meta = {}

    server = {"url": f"http://127.0.0.1:{port}", "healthy": False}
    try:
        from .llama import server_status

        server = server_status(port)
    except Exception:
        pass

    jobs = []
    try:
        job_root = state / "jobs"
        if job_root.exists():
            for directory in sorted(p for p in job_root.iterdir() if p.is_dir()):
                jobs.append(
                    {
                        "name": directory.name,
                        "summary": JobRunner(state, directory.name).summary().to_dict(),
                    }
                )
    except Exception:
        pass

    return {
        "version": __version__,
        "home": str(state),
        "hardware": hw.to_dict(),
        "models": models,
        "llama": {
            "installed": bool(llama_meta.get("server")),
            **{
                key: llama_meta[key]
                for key in ("server", "directory", "cudart_dir", "tag", "cuda_version", "ld_library_path")
                if key in llama_meta
            },
        },
        "server": server,
        "jobs": jobs,
    }


def cmd_status(args) -> int:
    payload = _status_payload(args.port)
    hw = payload["hardware"]
    model_text = (
        f"{len(payload['models'])} gguf file(s), "
        f"{sum(m['gb'] for m in payload['models']):.2f} GB"
        if payload["models"]
        else "none (run `python -m neon pull`)"
    )
    llama_text = (
        f"b{payload['llama'].get('tag', '?')} cuda={payload['llama'].get('cuda_version') or '-'}"
        if payload["llama"]["installed"]
        else "not installed (run `python -m neon pull` / `serve`)"
    )
    server = payload["server"]
    server_text = f"{server['url']} {'healthy' if server.get('healthy') else 'down'}"
    _print(
        payload,
        args.json,
        [
            f"colab-neon {payload['version']}",
            f"home: {payload['home']}",
            "hardware: "
            f"{hw['kind']} | {hw['name']} | vram={hw['vram_gb']}GB "
            f"ram={hw['ram_gb']}GB disk={hw['disk_gb']}GB cpus={hw['cpu_count']}",
            f"torch: {hw.get('torch_ver') or 'not installed'} "
            f"(cuda {hw.get('cuda_ver') or '-'}) nvidia-smi={hw['has_nvidia_smi']}",
            f"models: {model_text}",
            f"llama-server: {llama_text}",
            f"server: {server_text}",
        ],
    )
    return 0


def cmd_plan(args) -> int:
    if args.refresh:
        _refresh_metadata()
    plan = _resolve_plan(args, port=args.port)
    _print(
        plan.to_dict(),
        args.json,
        [
            f"backend: {plan.backend}",
            f"quant: {plan.quant} ({plan.quant_dir}) {plan.gguf_size_gb:.2f} GB",
            f"ctx: {plan.ctx}  ngl: {plan.n_gpu_layers}  threads: {plan.threads}",
            f"est_vram: {plan.est_vram_gb:.2f} GB  kv_reserve: {plan.kv_reserve_gb:.2f} GB",
            f"partial_offload: {plan.partial_offload}",
            f"mmproj: {plan.mmproj or '-'} ({plan.mmproj_gb:.2f} GB)",
            f"reason: {plan.reason}",
            f"warning: {plan.warning or '-'}",
        ],
    )
    return 0


# --------------------------------------------------------------------------- #
# pull
# --------------------------------------------------------------------------- #
def cmd_pull(args) -> int:
    state = ensure_home()
    if args.refresh:
        _refresh_metadata()
    plan = _resolve_plan(args, port=args.port)
    spec = _resolve_quant(args, plan)
    model = get_model(plan.model)
    token = hf_token()

    files = []
    for index, path in enumerate(spec.files):
        size = spec.sizes[index]
        sha = spec.sha256[index]
        target = state / "models" / path
        cached = target.exists() and target.stat().st_size == size
        if cached:
            sys.stderr.write(f"  ✓ {path} cached, verifying sha256…\n")
        progress = None if cached else _Progress(Path(path).name)
        try:
            hf_download(
                model.gguf_repo,
                path,
                state / "models",
                expected_size=size,
                sha256=sha,
                token=token,
                progress=progress,
            )
        finally:
            if progress is not None:
                progress.close()
        files.append(
            {
                "file": path,
                "gb": round(size / 1e9, 2),
                "status": "cached" if cached else "downloaded",
            }
        )

    mmproj = None
    if plan.vision and model.mmproj:
        target = state / "models" / model.mmproj
        cached = target.exists() and target.stat().st_size == model.mmproj_bytes
        progress = None if cached else _Progress(model.mmproj)
        try:
            hf_download(
                model.gguf_repo,
                model.mmproj,
                state / "models",
                expected_size=model.mmproj_bytes,
                sha256=model.mmproj_sha256,
                token=token,
                progress=progress,
            )
        finally:
            if progress is not None:
                progress.close()
        mmproj = {
            "file": model.mmproj,
            "gb": round(model.mmproj_bytes / 1e9, 2),
            "status": "cached" if cached else "downloaded",
        }

    payload = {
        "repo": model.gguf_repo,
        "quant": spec.name,
        "quant_dir": spec.dir,
        "home": str(state),
        "files": files,
        "mmproj": mmproj,
    }
    human = [f"pull: {spec.name} ({spec.dir}) from {model.gguf_repo}"]
    human += [f"  {'✓' if f['status'] == 'cached' else '+'} {f['file']} ({f['gb']} GB)" for f in files]
    if mmproj:
        human.append(
            f"  {'✓' if mmproj['status'] == 'cached' else '+'} {mmproj['file']} ({mmproj['gb']} GB)"
        )
    _print(payload, args.json, human)
    return 0


# --------------------------------------------------------------------------- #
# serve / chat
# --------------------------------------------------------------------------- #
def cmd_serve(args) -> int:
    state = ensure_home()
    hw = detect()
    plan = _resolve_plan(args, port=args.port)
    spec = _resolve_quant(args, plan)

    missing = [str(p) for p in _model_paths(state, spec) if not p.exists()]
    if missing:
        sys.stderr.write(
            "error: model weights are missing:\n  "
            + "\n  ".join(missing)
            + "\nRun `python -m neon pull` first.\n"
        )
        return 2

    mmproj = _mmproj_path(state, plan)
    if plan.vision and mmproj is None:
        sys.stderr.write(
            "warning: vision planned but mmproj is missing; starting text-only "
            "(run `python -m neon pull` to fetch it)\n"
        )

    kind = "cuda" if plan.backend.startswith("cuda") else "cpu"
    try:
        if kind == "cuda":
            backend = ensure_backend(
                "cuda",
                home=state,
                cuda_ver=getattr(args, "cuda_ver", None),
                tag=args.tag,
                expected_gpu=hw.name,
            )
            binary = backend.binary
            devices = backend.devices
        else:
            binary = ensure_binaries("cpu", home=state, tag=args.tag)
            devices = []
    except LlamaError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    if binary is None:
        sys.stderr.write("error: llama.cpp binaries unavailable\n")
        return 2

    port = args.port
    if not port_available(port):
        port = pick_port(port)
        sys.stderr.write(f"warning: port {args.port} busy, using {port}\n")

    server = LlamaServer(
        primary_path(state, spec),
        server_bin=binary.server,
        cudart_dir=binary.cudart_dir,
        port=port,
        ctx=plan.ctx,
        n_gpu_layers=plan.n_gpu_layers if args.ngl is None else args.ngl,
        threads=plan.threads if args.threads is None else args.threads,
        mmproj=mmproj,
        home=state,
        flash_attention=kind == "cuda",
    )

    payload = {
        "url": server.base_url,
        "port": port,
        "quant": spec.name,
        "quant_dir": spec.dir,
        "backend": plan.backend,
        "devices": devices,
        "cudart_dir": str(binary.cudart_dir) if binary.cudart_dir else None,
        "ld_library_path": server.ld_library_path,
        "log": str(server.log_path),
        "plan": plan.to_dict(),
    }

    if args.background:
        server.start(wait=False, detach=True)
        payload["pid"] = server._proc.pid if server._proc else None
        payload["note"] = (
            "model is loading in the background (cold start ~115 s for 35 GB); "
            "poll `python -m neon status`"
        )
        _print(payload, args.json, [f"server: {payload['url']} (pid {payload['pid']})", payload["note"]])
        return 0

    sys.stderr.write(
        f"starting llama-server on {server.base_url} ({spec.name}, ctx {plan.ctx}, "
        f"ngl {plan.n_gpu_layers}); cold load can take ~115 s\n"
    )
    try:
        server.start(wait=True, timeout=args.wait)
    except LlamaError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    payload.update(server.status())
    _print(
        payload,
        args.json,
        [
            f"server: {payload['url']} (pid {payload.get('pid')})",
            f"quant: {spec.name} ({spec.dir}) ctx={plan.ctx} ngl={plan.n_gpu_layers}",
            f"devices: {', '.join(devices) if devices else 'cpu'}",
            f"log: {server.log_path}",
            "Ctrl+C to stop.",
        ],
    )
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        sys.stderr.write("\nstopping llama-server...\n")
    finally:
        server.stop()
    return 0


def cmd_chat(args) -> int:
    port = args.port
    try:
        if not healthy(port):
            raise LlamaError(
                f"llama-server is not running at http://127.0.0.1:{port}. "
                f"Start it first with: python -m neon serve --port {port}"
            )
        if args.prompt:
            _stream_print(
                stream_events(
                    [{"role": "user", "content": args.prompt}],
                    port=port,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
            )
            return 0

        print(f"interactive chat on 127.0.0.1:{port} — Ctrl+D or 'exit' to stop")
        while True:
            try:
                line = input("you> ")
            except EOFError:
                break
            if line.strip().lower() in ("exit", "quit"):
                break
            if not line.strip():
                continue
            print("neon> ", end="", flush=True)
            _stream_print(
                stream_events(
                    [{"role": "user", "content": line}],
                    port=port,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
            )
    except LlamaError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    return 0


# --------------------------------------------------------------------------- #
# ui / pack
# --------------------------------------------------------------------------- #
def cmd_ui(args) -> int:
    from .ui import launch

    plan = _resolve_plan(args, port=args.port)
    widget = launch(plan=plan, mock=args.mock, port=args.port)
    payload = {
        "rendered_inline": bool(args.render),
        "widget": type(widget).__name__,
        "children": len(widget.children),
        "mock": args.mock,
        "plan": plan.to_dict(),
        "hint": "Open NEON.ipynb cell 4 to render the same widget inside Colab "
        "(no browser, no tunnel).",
    }
    if args.render:
        try:
            from IPython.display import display

            display(widget)
        except Exception as exc:  # not running under IPython
            sys.stderr.write(f"warning: cannot render inline here: {exc}\n")
        else:
            return 0
    _print(
        payload,
        True,
        [f"built {payload['widget']} with {payload['children']} children", payload["hint"]],
    )
    return 0


def cmd_pack(args) -> int:
    from .pipelines.image import PackSpec, placeholder_slot, run_pack

    if args.mode == "live":
        sys.stderr.write(
            "error: no heavy image backend is wired yet. Use "
            "neon.pipelines.image.run_pack(slot_fn, spec, out_dir) with your own "
            "slot_fn, or `--mode dry-run` for the resumable contract.\n"
        )
        return 2

    spec = PackSpec(name=args.name, prompts=args.prompt or ["untitled slot"])
    state = ensure_home()
    out = Path(args.out) if args.out else state / "packs" / f"pack-{time.strftime('%Y%m%d-%H%M%S')}"
    result = run_pack(
        placeholder_slot(spec),
        spec,
        out,
        home=state,
        count=args.count,
    )
    payload = {
        "mode": args.mode,
        "pack": result["pack"],
        "out_dir": result["out_dir"],
        "summary": result["summary"],
        "outputs": result["outputs"],
        "job_state": str(state / "jobs" / f"image-{spec.name}"),
    }
    _print(
        payload,
        args.json,
        [
            f"pack {result['pack']}: {result['summary']['done']} done, "
            f"{result['summary']['failed']} failed, {result['summary']['pending']} pending",
            f"out: {result['out_dir']}",
            *[f"  {path}" for path in result["outputs"]],
        ],
    )
    return 0


# --------------------------------------------------------------------------- #
# export / import
# --------------------------------------------------------------------------- #
def _state_entries(state: Path, include_models: bool) -> list[Path]:
    entries: list[Path] = []
    for path in state.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(state)
        top = rel.parts[0] if rel.parts else ""
        if path.name.endswith(".part"):
            continue
        if include_models:
            if top == "cache":
                continue
        elif top in ("models", "bin", "cache"):
            continue
        try:
            if path.stat().st_size > (4 << 30):
                continue
        except OSError:
            continue
        entries.append(path)
    return entries


def cmd_export(args) -> int:
    state = home()
    if not state.exists():
        sys.stderr.write("error: no state directory yet; nothing to export\n")
        return 2
    out = (
        Path(args.out)
        if args.out
        else Path.cwd() / f"neon-state-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    )
    entries = _state_entries(state, args.with_models)
    meta = {
        "tool": "colab-neon",
        "version": __version__,
        "created": time.time(),
        "home": str(state),
        "files": len(entries),
        "with_models": bool(args.with_models),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out) + ".part")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr("neon-meta.json", json.dumps(meta, indent=2))
            for path in entries:
                archive.write(path, arcname=str(path.relative_to(state)))
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    payload = {
        "out": str(out),
        "gb": round(out.stat().st_size / 1e9, 3),
        "files": len(entries),
        "with_models": bool(args.with_models),
        "home": str(state),
    }
    _print(
        payload,
        args.json,
        [
            f"exported {payload['files']} file(s) -> {payload['out']} ({payload['gb']} GB)",
            "copy this single zip to another Colab account and run "
            "`python -m neon import neon-state.zip`",
        ],
    )
    return 0


def _safe_member(name: str) -> Optional[Path]:
    if not name or name.startswith(("/", "\\")) or ":" in Path(name).drive:
        return None
    candidate = Path(name)
    if candidate.is_absolute() or ".." in candidate.parts:
        return None
    return candidate


def cmd_import(args) -> int:
    archive = Path(args.zip)
    if not archive.exists():
        sys.stderr.write(f"error: state zip not found: {archive}\n")
        return 2
    state = ensure_home()
    merged = skipped = 0
    try:
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                if info.is_dir():
                    continue
                safe = _safe_member(info.filename)
                if safe is None or str(safe) == "neon-meta.json":
                    skipped += 1
                    continue
                target = state / safe
                data = bundle.read(info)
                if target.exists() and not args.force:
                    if target.name == "manifest.jsonl":
                        existing = target.read_text(errors="replace").splitlines()
                        incoming = data.decode("utf-8", "replace").splitlines()
                        fresh = [line for line in incoming if line.strip() and line not in existing]
                        if fresh:
                            with open(target, "a", encoding="utf-8") as handle:
                                handle.write("\n".join(fresh) + "\n")
                            merged += 1
                    else:
                        skipped += 1
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = Path(str(target) + ".tmp")
                tmp.write_bytes(data)
                os.replace(tmp, target)
                merged += 1
    except zipfile.BadZipFile as exc:
        sys.stderr.write(f"error: {archive} is not a valid zip: {exc}\n")
        return 2
    payload = {
        "zip": str(archive),
        "home": str(state),
        "merged": merged,
        "skipped": skipped,
        "force": bool(args.force),
    }
    _print(
        payload,
        args.json,
        [f"imported {merged} file(s) into {state} ({skipped} skipped)", "resume with `python -m neon status`"],
    )
    return 0


# --------------------------------------------------------------------------- #
# bench
# --------------------------------------------------------------------------- #
def cmd_bench(args) -> int:
    port = args.port
    if not healthy(port):
        payload = {
            "url": f"http://127.0.0.1:{port}",
            "healthy": False,
            "hint": "start the server first: python -m neon serve --background",
        }
        _print(payload, True, ["llama-server is down; nothing to benchmark", payload["hint"]])
        return 0

    started = time.time()
    try:
        response = requests.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={
                "model": "local",
                "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
                "max_tokens": args.tokens,
                "temperature": 0.0,
                "stream": False,
            },
            timeout=900,
        )
        elapsed = time.time() - started
        if response.status_code != 200:
            raise LlamaError(f"HTTP {response.status_code}: {response.text[:300]}")
        data = response.json()
        usage = data.get("usage") or {}
        tokens = usage.get("completion_tokens") or 0
        payload = {
            "url": f"http://127.0.0.1:{port}",
            "healthy": True,
            "tokens": tokens,
            "seconds": round(elapsed, 2),
            "tok_per_s": round(tokens / elapsed, 2) if tokens and elapsed else None,
            "usage": usage,
        }
    except (requests.RequestException, ValueError, LlamaError) as exc:
        payload = {"url": f"http://127.0.0.1:{port}", "healthy": False, "error": str(exc)}
    _print(payload, True)
    return 0


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neon",
        description="Hardware-adaptive, resumable LLM workspace for every Colab accelerator.",
    )
    parser.add_argument("--version", action="version", version=f"neon {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="hardware, models, binaries and server state")
    status.add_argument("--json", action="store_true", help="machine-readable output")
    status.add_argument("--port", type=int, default=DEFAULT_PORT)
    status.set_defaults(func=cmd_status)

    plan = sub.add_parser("plan", help="print the chosen backend/quant/ctx/offload")
    plan.add_argument("--json", action="store_true")
    plan.add_argument("--ctx", type=int, default=None)
    plan.add_argument("--no-vision", action="store_true")
    plan.add_argument("--model", default=None)
    plan.add_argument("--refresh", action="store_true", help="re-resolve sizes from the HF API")
    plan.add_argument("--port", type=int, default=DEFAULT_PORT)
    plan.set_defaults(func=cmd_plan)

    pull = sub.add_parser("pull", help="download the planned GGUF quant (resumable)")
    pull.add_argument("--quant", default=None, help="e.g. Q4_K_M (default: plan quantity)")
    pull.add_argument("--ctx", type=int, default=None)
    pull.add_argument("--no-vision", action="store_true")
    pull.add_argument("--model", default=None)
    pull.add_argument("--refresh", action="store_true")
    pull.add_argument("--json", action="store_true")
    pull.add_argument("--port", type=int, default=DEFAULT_PORT)
    pull.set_defaults(func=cmd_pull)

    serve = sub.add_parser("serve", help="start llama-server on 127.0.0.1 only")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument("--ctx", type=int, default=None)
    serve.add_argument("--ngl", type=int, default=None)
    serve.add_argument("--threads", type=int, default=None)
    serve.add_argument("--quant", default=None)
    serve.add_argument("--model", default=None)
    serve.add_argument("--no-vision", action="store_true")
    serve.add_argument("--background", action="store_true")
    serve.add_argument("--wait", type=float, default=HEALTH_TIMEOUT)
    serve.add_argument("--tag", default=None, help="pin a llama.cpp b<NNNN> release")
    serve.add_argument("--cuda-ver", default=None, help="override CUDA build (default 12.8)")
    serve.add_argument("--json", action="store_true")
    serve.set_defaults(func=cmd_serve)

    chat = sub.add_parser("chat", help="stream a local chat completion")
    chat.add_argument("-p", "--prompt", default=None)
    chat.add_argument("--port", type=int, default=DEFAULT_PORT)
    chat.add_argument("--temperature", type=float, default=0.7)
    chat.add_argument("--max-tokens", type=int, default=512)
    chat.set_defaults(func=cmd_chat)

    ui = sub.add_parser("ui", help="build the inline ipywidgets UI")
    ui.add_argument("--mock", action="store_true", help="render without a model")
    ui.add_argument("--render", action="store_true", help="display() the widget under IPython")
    ui.add_argument("--port", type=int, default=DEFAULT_PORT)
    ui.add_argument("--ctx", type=int, default=None)
    ui.add_argument("--no-vision", action="store_true")
    ui.add_argument("--json", action="store_true")
    ui.set_defaults(func=cmd_ui)

    pack = sub.add_parser("pack", help="resumable 01..N image pack contract")
    pack.add_argument("-n", "--count", type=int, default=4)
    pack.add_argument("--prompt", action="append", default=[])
    pack.add_argument("--out", default=None)
    pack.add_argument("--name", default="cli-pack")
    pack.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    pack.add_argument("--json", action="store_true")
    pack.set_defaults(func=cmd_pack)

    export = sub.add_parser("export", help="zip state + manifest for another account")
    export.add_argument("--out", default=None)
    export.add_argument("--with-models", action="store_true")
    export.add_argument("--json", action="store_true")
    export.set_defaults(func=cmd_export)

    imp = sub.add_parser("import", help="merge a state zip into NEON_HOME")
    imp.add_argument("zip", help="path to neon-state zip")
    imp.add_argument("--force", action="store_true")
    imp.add_argument("--json", action="store_true")
    imp.set_defaults(func=cmd_import)

    bench = sub.add_parser("bench", help="measure tok/s against a running server")
    bench.add_argument("--port", type=int, default=DEFAULT_PORT)
    bench.add_argument("--tokens", type=int, default=64)
    bench.set_defaults(func=cmd_bench)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "func", None)
    if handler is None:  # pragma: no cover - argparse enforces a command
        parser.print_help()
        return 1
    try:
        return int(handler(args) or 0)
    except KeyboardInterrupt:
        return 130
    except (FetchError, DiskFullError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    except LlamaError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI must report, not traceback
        sys.stderr.write(f"error: {type(exc).__name__}: {exc}\n")
        return 1
