"""Generate HumanEval completions against a local llama.cpp endpoint.

The output is the official sample format consumed by
``evaluate_functional_correctness``: one jsonl line per sample with
``{"task_id": ..., "completion": ...}``.

Prompt handling
---------------
Each problem gets exactly one user message: the fixed Spanish instruction plus
the ``prompt`` field *verbatim* (the official signature + docstring).  The
``test``, ``canonical_solution`` and hidden-suite material are never rendered.

Sampling
--------
``--n`` samples are requested per problem with ``ThreadPoolExecutor``.  For
``--n 1`` the samples go to ``--out``; for ``--n > 1`` one file per sample
index is written (``samples_0.jsonl``, ``samples_1.jsonl``, ...), which is the
shape the official scorer expects when scoring separately per sample index.

Qwen4 returns empty ``content`` when it spends the whole budget reasoning, so
``chat_template_kwargs={"enable_thinking": false}`` is sent *by default*
(the same payload shape as ``bench/run_arm.py``).  ``--thinking`` opts back in.

Usage::

    python bench/humaneval/run_humaneval.py \
        --out /content/humaneval/samples.jsonl \
        --n 1 --temp 0.2 --limit 164 --port 8000 --max-tokens 700 \
        --concurrency 16 --resume --no-thinking

Only the standard library is used.  ``--host`` is restricted to loopback.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:  # package import (tests, ``python -m bench.humaneval.run_humaneval``)
    from . import fetch_dataset  # type: ignore[import-not-found]
except ImportError:  # script import (``python bench/humaneval/run_humaneval.py``)
    import fetch_dataset  # type: ignore[no-redef]

INSTRUCTION = (
    "Completa el siguiente codigo Python. Devuelve SOLO el bloque de codigo "
    "que continua el prompt, sin repetir la firma. ```python ... ```"
)

_PYTHON_LANGS = frozenset({"", "python", "py", "python3", "py3"})
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+.-]*)[ \t]*\r?\n(.*?)(?:```|\Z)", re.DOTALL)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


# --------------------------------------------------------------------------- #
# prompt construction (never includes tests or canonical solutions)
# --------------------------------------------------------------------------- #


def problem_prompt(problem: dict | str) -> str:
    """Return the ``prompt`` field of a problem (or the string itself)."""
    if isinstance(problem, str):
        return problem
    return problem["prompt"]


def build_user_message(problem: dict | str) -> str:
    """Fixed instruction + the problem's ``prompt`` field, verbatim.

    Only the ``prompt`` key is read.  ``test`` and ``canonical_solution`` are
    intentionally ignored so hidden material can never leak into the request.
    """
    return INSTRUCTION + "\n\n" + problem_prompt(problem)


# --------------------------------------------------------------------------- #
# code extraction / prompt-echo removal
# --------------------------------------------------------------------------- #


def _trim_block(block: str) -> str:
    """Trim blank edge lines while preserving code indentation.

    HumanEval completions are concatenated directly after the prompt
    (``problem["prompt"] + completion``), so a continuation must keep its
    leading four spaces.  ``str.strip()`` would silently dedent every sample.
    """
    lines = block.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def extract_code(text: str | None) -> str:
    """Return the last ```python fence body, else the raw text."""
    if not text or not text.strip():
        return ""
    blocks = [
        (match.group(1).strip().lower(), match.group(2)) for match in _FENCE_RE.finditer(text)
    ]
    python_blocks = [body for lang, body in blocks if lang in _PYTHON_LANGS and body.strip()]
    if python_blocks:
        return _trim_block(python_blocks[-1])
    return _trim_block(text)


def _prompt_def_index(prompt_lines: list[str], entry_point: str) -> int | None:
    prefix = f"def {entry_point}"
    for index, line in enumerate(prompt_lines):
        stripped = line.strip()
        if stripped.startswith(prefix) and stripped[len(prefix):].lstrip().startswith("("):
            return index
    return None


def strip_echoed_prompt(prompt: str, completion: str, entry_point: str = "") -> str:
    """Drop a repeated prompt prefix from ``completion``.

    Detection is anchored on the prompt's ``def <entry_point>`` line, as the
    spec requires.  The exact prompt echo is removed first; otherwise the
    longest run of consecutive matching prompt lines starting at the echoed
    signature is removed (so a repeated signature and/or docstring is dropped,
    while the model's own continuation, which is already indented, is kept).
    """
    if not completion:
        return ""
    if not prompt or not prompt.strip():
        return completion.lstrip("\n")

    prompt_text = prompt.strip()
    echo_at = completion.find(prompt_text)
    if echo_at != -1:
        return completion[echo_at + len(prompt_text):].lstrip("\n")

    if not entry_point:
        return completion

    prompt_lines = prompt_text.splitlines(keepends=True)
    def_index = _prompt_def_index(prompt_lines, entry_point)
    if def_index is None:
        return completion

    signature = prompt_lines[def_index].strip()
    completion_lines = completion.splitlines(keepends=True)
    start = next(
        (index for index, line in enumerate(completion_lines) if line.strip() == signature),
        None,
    )
    if start is None:
        return completion

    matched = 0
    for offset in range(def_index, len(prompt_lines)):
        target = start + matched
        if target >= len(completion_lines):
            break
        if completion_lines[target].strip() != prompt_lines[offset].strip():
            break
        matched += 1
    matched = max(1, matched)  # always drop the echoed signature itself
    return "".join(completion_lines[start + matched:]).lstrip("\n")


# --------------------------------------------------------------------------- #
# output paths / resume
# --------------------------------------------------------------------------- #


def resolve_sample_paths(out: Path | str, n: int) -> list[Path]:
    """One path for ``n <= 1``; one suffixed path per sample index otherwise."""
    out = Path(out)
    if n <= 1:
        return [out]
    return [out.with_name(f"{out.stem}_{index}{out.suffix}") for index in range(n)]


def load_done_task_ids(path: Path | str) -> set[str]:
    """Task ids already present in a jsonl file (corrupt lines are ignored)."""
    path = Path(path)
    done: set[str] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and isinstance(record.get("task_id"), str):
            done.add(record["task_id"])
    return done


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# HTTP payload (same shape as bench/run_arm.py)
# --------------------------------------------------------------------------- #


def build_chat_payload(
    message: str,
    *,
    model: str = "local",
    temperature: float = 0.2,
    max_tokens: int = 700,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": message}],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    if disable_thinking:
        # Qwen4 otherwise burns the token budget on reasoning and returns
        # empty ``content``; the chat template accepts this switch.
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def chat_completion(
    base_url: str,
    message: str,
    *,
    model: str = "local",
    temperature: float = 0.2,
    max_tokens: int = 700,
    timeout: float = 300.0,
    attempts: int = 3,
    disable_thinking: bool = True,
) -> str:
    """POST one non-streaming chat completion and return its text."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        build_chat_payload(
            message,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            disable_thinking=disable_thinking,
        )
    ).encode("utf-8")
    last_error: Exception | None = None
    for attempt in range(max(1, attempts)):
        request = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
            data = json.loads(raw)
            choices = data.get("choices") or []
            if not choices:
                raise ValueError(f"no choices in response: {raw[:200]}")
            choice = choices[0]
            message_obj = choice.get("message") or {}
            text = message_obj.get("content")
            if text is None:
                text = choice.get("text")
            if text is None:
                raise ValueError("response contained no text content")
            return text
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            OSError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            last_error = exc
            if attempt + 1 < max(1, attempts):
                time.sleep(1.0 + attempt * 2.0)
    raise RuntimeError(f"chat completion failed for {endpoint}: {last_error}")


# --------------------------------------------------------------------------- #
# URL / host safety
# --------------------------------------------------------------------------- #


def validate_host(host: str) -> str:
    """Allow loopback hosts only; raise ``ValueError`` otherwise."""
    cleaned = host.strip().strip("[]")
    if cleaned not in _LOOPBACK_HOSTS:
        raise ValueError(f"--host must be loopback ({sorted(_LOOPBACK_HOSTS)}), got {host!r}")
    return cleaned


def base_url_for(host: str, port: int) -> str:
    formatted = f"[{host}]" if ":" in host else host
    return f"http://{formatted}:{port}/v1"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate HumanEval completions from a local llama.cpp server"
    )
    parser.add_argument("--out", required=True, help="samples.jsonl output path")
    parser.add_argument("--n", type=int, default=1, help="samples per problem")
    parser.add_argument("--temp", type=float, default=0.2, help="sampling temperature")
    parser.add_argument("--limit", type=int, default=164, help="number of problems")
    parser.add_argument("--host", default="127.0.0.1", help="loopback host only")
    parser.add_argument("--port", type=int, default=8000, help="llama.cpp port")
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--model", default="local", help="model name sent to the server")
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip task ids already present in the output file(s)",
    )
    parser.add_argument(
        "--no-thinking",
        dest="no_thinking",
        action="store_true",
        default=True,
        help="send chat_template_kwargs={enable_thinking:false} (default)",
    )
    parser.add_argument(
        "--thinking",
        dest="no_thinking",
        action="store_false",
        help="allow the model to emit reasoning (not recommended for this budget)",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="dataset cache directory (default: bench/humaneval/data)",
    )
    return parser


def _write_record(
    path: Path, task_id: str, completion: str, error: str | None
) -> None:
    record: dict[str, Any] = {"task_id": task_id, "completion": completion}
    if error is not None:
        record["error"] = error[:400]
    append_jsonl(path, record)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        host = validate_host(args.host)
    except ValueError as exc:
        print(f"[humaneval] error: {exc}", file=sys.stderr)
        return 2
    if not (1 <= args.port <= 65535):
        print(f"[humaneval] error: --port out of range: {args.port}", file=sys.stderr)
        return 2
    if args.n < 1:
        print(f"[humaneval] error: --n must be >= 1, got {args.n}", file=sys.stderr)
        return 2
    if args.concurrency < 1:
        print(f"[humaneval] error: --concurrency must be >= 1, got {args.concurrency}", file=sys.stderr)
        return 2
    if args.limit < 1:
        print(f"[humaneval] error: --limit must be >= 1, got {args.limit}", file=sys.stderr)
        return 2

    try:
        problems = fetch_dataset.prepare(args.data_dir)
    except Exception as exc:  # noqa: BLE001 - reported as a CLI error
        print(f"[humaneval] error: could not load dataset: {exc}", file=sys.stderr)
        return 2

    limit = min(args.limit, len(problems))
    problems = problems[:limit]
    out_paths = resolve_sample_paths(args.out, args.n)
    base_url = base_url_for(host, args.port)

    if not args.resume:
        for path in out_paths:
            if path.exists():
                path.unlink()
    done_sets = (
        [load_done_task_ids(path) for path in out_paths]
        if args.resume
        else [set() for _ in out_paths]
    )

    messages = [build_user_message(problem) for problem in problems]
    jobs: list[tuple[int, int]] = []
    for problem_index, problem in enumerate(problems):
        for sample_index in range(args.n):
            if problem["task_id"] not in done_sets[sample_index]:
                jobs.append((problem_index, sample_index))

    def complete(problem_index: int) -> bool:
        task_id = problems[problem_index]["task_id"]
        return all(task_id in done_sets[index] for index in range(args.n))

    completed = sum(1 for index in range(len(problems)) if complete(index))

    if not jobs:
        print(
            f"[humaneval] nothing to do: {completed}/{len(problems)} problems already recorded",
            flush=True,
        )
    else:
        print(
            f"[humaneval] {len(problems)} problems x n={args.n}, {len(jobs)} request(s) "
            f"queued via {base_url} temp={args.temp} thinking={not args.no_thinking}",
            flush=True,
        )

    pending = Counter(problem_index for problem_index, _ in jobs)
    written = 0
    errors = 0
    started = time.perf_counter()

    def work(problem_index: int, sample_index: int) -> tuple[int, int, str | None, str | None]:
        try:
            text = chat_completion(
                base_url,
                messages[problem_index],
                model=args.model,
                temperature=args.temp,
                max_tokens=args.max_tokens,
                timeout=args.request_timeout,
                disable_thinking=args.no_thinking,
            )
            return problem_index, sample_index, text, None
        except Exception as exc:  # noqa: BLE001 - recorded per sample
            return problem_index, sample_index, None, str(exc)

    if jobs:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [pool.submit(work, problem_index, sample_index) for problem_index, sample_index in jobs]
            for future in as_completed(futures):
                problem_index, sample_index, text, error = future.result()
                problem = problems[problem_index]
                if error is None:
                    completion = strip_echoed_prompt(
                        problem["prompt"], extract_code(text), problem.get("entry_point", "")
                    )
                else:
                    completion = ""
                    errors += 1
                _write_record(
                    out_paths[sample_index], problem["task_id"], completion, error
                )
                done_sets[sample_index].add(problem["task_id"])
                written += 1

                pending[problem_index] -= 1
                if pending[problem_index] == 0:
                    completed += 1
                    if completed % 20 == 0 or completed == len(problems):
                        elapsed = time.perf_counter() - started
                        print(
                            f"[humaneval] {completed}/{len(problems)} problems, "
                            f"{written} sample(s), {errors} request error(s), {elapsed:.1f}s",
                            flush=True,
                        )

    elapsed = time.perf_counter() - started
    print(
        f"[humaneval] done: {written} sample(s), {errors} request error(s), "
        f"{elapsed:.1f}s -> {', '.join(str(path) for path in out_paths)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
