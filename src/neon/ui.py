"""Inline ipywidgets UI.

Everything renders inside the Colab cell: no browser window, no Gradio share
link, no tunnel and no exposed port.  ``launch()`` returns the widget tree so a
notebook can simply evaluate it, and tests can render it with ``mock=True``
without any model or server.
"""

from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Iterable, Optional

import ipywidgets as widgets

from . import home as neon_home
from .hardware import detect
from .llama import healthy, stream_events
from .models import QUANT_PRIORITY, quant_specs
from .pipelines.image import placeholder_png
from .plan import Plan, choose_plan

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def mock_events(prompt: str, tokens: int = 32) -> Iterable[dict]:
    """Deterministic fake stream so the widget can be exercised with no model."""
    words = (prompt.split() or ["hello"])[:8]
    for index in range(tokens):
        yield {"type": "content", "text": words[index % len(words)] + " "}


def mock_answer(prompt: str) -> str:
    return "".join(event["text"] for event in mock_events(prompt)).strip()


def save_uploads(upload: widgets.FileUpload, dest: Path) -> list[Path]:
    """Persist FileUpload contents to ``dest`` and return the paths."""
    dest.mkdir(parents=True, exist_ok=True)
    values = upload.value or []
    if isinstance(values, dict):
        items = list(values.items())
    else:
        items = [(entry.get("name", f"file-{i}"), entry) for i, entry in enumerate(values)]
    paths: list[Path] = []
    for name, entry in items:
        content = entry.get("content") if isinstance(entry, dict) else entry
        if content is None:
            continue
        safe = Path(str(name)).name or f"upload-{int(time.time())}"
        target = dest / safe
        target.write_bytes(content if isinstance(content, (bytes, bytearray)) else bytes(content))
        paths.append(target)
    return paths


def build_messages(text: str, files: Optional[list[Path]] = None) -> list[dict]:
    """OpenAI-style messages; images become base64 data URIs for --mmproj."""
    files = files or []
    text_parts = []
    image_parts = []
    other = []
    for path in files:
        mime = mimetypes.guess_type(path.name)[0] or ""
        if mime.startswith("image/"):
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            image_parts.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
            )
        else:
            other.append(path.name)
    prompt = text.strip()
    if other:
        prompt = (prompt + "\n\n[attached files: " + ", ".join(other) + "]").strip()
    if prompt:
        text_parts.append({"type": "text", "text": prompt})
    if not image_parts:
        return [{"role": "user", "content": prompt}]
    return [{"role": "user", "content": text_parts + image_parts}]


def collect_images(directory: Path) -> list[Path]:
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(
        (p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.name,
    )


def image_widget(path: Path, width: int = 240) -> widgets.Image:
    return widgets.Image(
        value=path.read_bytes(),
        format=path.suffix.lstrip(".").lower(),
        width=width,
    )


def _status_html(plan: Plan, mock: bool, server_up: bool, port: int) -> str:
    if mock:
        return (
            "<div style='color:#0a7'>mock mode — no model, no server; "
            "Run generates a local placeholder.</div>"
        )
    if server_up:
        return (
            f"<div style='color:#0a7'>llama-server up on "
            f"<code>127.0.0.1:{port}</code> · {plan.quant} · ctx {plan.ctx}</div>"
        )
    return (
        "<div style='color:#b60'>server down — start it in another cell:<br>"
        f"<code>python -m neon serve --port {port}</code> "
        "(model load takes ~2 min on an A100).</div>"
    )


def launch(
    plan: Optional[Plan] = None,
    *,
    mock: bool = False,
    port: Optional[int] = None,
    home: Optional[Path] = None,
    workdir: Optional[Path] = None,
) -> widgets.VBox:
    """Build the inline UI and return the widget (never opens a browser)."""
    plan = plan or choose_plan(detect())
    port = int(port or plan.port)
    state = Path(home) if home else neon_home()
    work = Path(workdir) if workdir else state / "ui"
    work.mkdir(parents=True, exist_ok=True)
    uploads_dir = work / "uploads"
    outputs_dir = work / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    server_up = False if mock else healthy(port)

    title = widgets.HTML(
        "<div style='font-size:15px;margin-bottom:4px'>"
        "<b>colab-neon</b> — hardware-adaptive local inference, zero exposed ports"
        "</div>"
    )
    status = widgets.HTML(_status_html(plan, mock, server_up, port))
    plan_line = widgets.HTML(
        f"<div style='color:#555;font-size:12px'>backend=<code>{plan.backend}</code> · "
        f"quant=<code>{plan.quant}</code> ({plan.gguf_size_gb:.2f} GB) · "
        f"ctx={plan.ctx} · ngl={plan.n_gpu_layers} · threads={plan.threads} · "
        f"est VRAM {plan.est_vram_gb:.2f} GB</div>"
    )
    warning = widgets.HTML(
        f"<div style='color:#b60;font-size:12px'>{plan.warning}</div>"
        if plan.warning
        else ""
    )

    specs = quant_specs()
    model_dd = widgets.Dropdown(
        options=[(plan.model, plan.model)],
        value=plan.model,
        description="model",
        layout=widgets.Layout(width="240px"),
    )
    quant_options = [
        (f"{name} · {specs[name].size_gb:.2f} GB", name) for name in QUANT_PRIORITY
    ]
    quant_dd = widgets.Dropdown(
        options=quant_options,
        value=plan.quant,
        description="quant",
        layout=widgets.Layout(width="200px"),
    )
    ctx_slider = widgets.IntSlider(
        value=plan.ctx, min=2048, max=32768, step=2048, description="ctx",
        layout=widgets.Layout(width="300px"),
    )
    temperature = widgets.FloatSlider(
        value=0.7, min=0.0, max=2.0, step=0.05, description="temp",
        layout=widgets.Layout(width="260px"),
    )
    max_tokens = widgets.IntSlider(
        value=512, min=128, max=4096, step=64, description="max tok",
        layout=widgets.Layout(width="300px"),
    )
    prompt = widgets.Textarea(
        placeholder="Ask a question, or attach images and ask about them…",
        layout=widgets.Layout(width="100%", height="90px"),
    )
    upload = widgets.FileUpload(
        multiple=True,
        accept="image/*,.txt,.pdf,audio/*,video/*",
        description="Attach",
    )
    files_label = widgets.HTML("")
    run_button = widgets.Button(description="Run", button_style="success", icon="play")
    clear_button = widgets.Button(description="Clear", icon="trash")
    out = widgets.Output(
        layout=widgets.Layout(
            border="1px solid #ddd", padding="8px", height="280px",
            overflow="auto", width="100%",
        )
    )
    gallery = widgets.HBox([], layout=widgets.Layout(overflow_x="auto"))

    def _refresh_gallery() -> None:
        images = collect_images(outputs_dir)[-6:]
        gallery.children = [image_widget(path) for path in images]

    def _on_run(_button) -> None:
        text = (prompt.value or "").strip()
        try:
            attached = save_uploads(upload, uploads_dir)
        except OSError as exc:
            status.value = f"<span style='color:#b00'>upload failed: {exc}</span>"
            return
        if attached:
            files_label.value = (
                "<div style='font-size:12px'>attached: "
                + ", ".join(path.name for path in attached)
                + "</div>"
            )
        if not text and not attached:
            status.value = "<span style='color:#b00'>write a prompt first</span>"
            return

        run_button.disabled = True
        try:
            with out:
                out.clear_output()
                printed_answer = False
                printed_reasoning = False
                try:
                    if mock:
                        events: Iterable[dict] = mock_events(text or "image")
                    else:
                        events = stream_events(
                            build_messages(text, attached),
                            port=port,
                            temperature=temperature.value,
                            max_tokens=max_tokens.value,
                        )
                    for event in events:
                        if event["type"] == "reasoning":
                            if not printed_reasoning:
                                print("[reasoning] ", end="", flush=True)
                                printed_reasoning = True
                            print(event["text"], end="", flush=True)
                        else:
                            if not printed_answer:
                                if printed_reasoning:
                                    print("\n[answer] ", end="", flush=True)
                                printed_answer = True
                            print(event["text"], end="", flush=True)
                    if not printed_answer and not printed_reasoning:
                        print("(empty response — try a higher max tok)")
                    print()
                except Exception as exc:  # noqa: BLE001 - shown inline, never kills the kernel
                    print(f"[error] {exc}")
                    status.value = f"<span style='color:#b00'>{exc}</span>"
            if mock:
                target = outputs_dir / f"mock-{int(time.time())}.png"
                target.write_bytes(placeholder_png(len(text) + 7))
            _refresh_gallery()
        finally:
            run_button.disabled = False

    def _on_clear(_button) -> None:
        prompt.value = ""
        files_label.value = ""
        with out:
            out.clear_output()
        try:
            upload.value = ()
        except Exception:
            pass

    run_button.on_click(_on_run)
    clear_button.on_click(_on_clear)
    _refresh_gallery()

    box = widgets.VBox(
        [
            title,
            status,
            plan_line,
            warning,
            widgets.HBox([model_dd, quant_dd]),
            widgets.HBox([ctx_slider, temperature, max_tokens]),
            prompt,
            widgets.HBox([upload, run_button, clear_button]),
            files_label,
            out,
            gallery,
        ],
        layout=widgets.Layout(width="100%"),
    )
    # Exposed for notebooks/tests that want to drive the UI programmatically.
    box._neon_plan = plan  # type: ignore[attr-defined]
    box._neon_run = _on_run  # type: ignore[attr-defined]
    box._neon_output = out  # type: ignore[attr-defined]
    box._neon_workdir = work  # type: ignore[attr-defined]
    return box
