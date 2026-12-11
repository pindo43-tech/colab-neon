"""Generate BigCodeBench completions against the local llama.cpp endpoint.

The output is the official BigCodeBench sample format consumed by
``bigcodebench.evaluate``: one jsonl line per sample with
``{"task_id": ..., "solution": ...}``, where ``solution`` is the **full
executable program** (BigCodeBench appends the official ``test`` to it and
``exec``s the result).  Only the official ``instruct_prompt`` is sent; the
``test``, ``canonical_solution`` and ``entry_point`` fields are never rendered.

Prompt handling
---------------
Each problem gets exactly one user message: the fixed Spanish instruction plus
the ``instruct_prompt`` field *verbatim*.  ``test``, ``canonical_solution`` and
``entry_point`` are never rendered, so hidden material can never leak.

Sampling
--------
``--n`` samples are requested per problem with ``ThreadPoolExecutor`` and all
lines are appended to ``--out`` (BigCodeBench expects repeated ``task_id`` lines
for ``n > 1``).  Qwen4 returns empty ``content`` when it spends the whole budget
reasoning, so ``chat_template_kwargs={"enable_thinking": false}`` is sent by
default (the same payload shape as ``bench/humaneval/run_humaneval.py``);
``--thinking`` opts back in.

Usage::

    python bench/bigcodebench/run_bcb.py --out /content/bcb/samples.jsonl \
        --n 1 --temp 0.2 --limit 1140 --port 8000 --max-tokens 900 \
        --concurrency 16 --no-thinking [--resume]

Only the standard library is used.  ``--host`` is restricted to loopback and no
port is ever bound.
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

try:  # package import (tests, ``python -m bench.bigcodebench.run_bcb``)
    from . import fetch_dataset  # type: ignore[import-not-found]
except ImportError:  # script import (``python bench/bigcodebench/run_bcb.py``)
    import fetch_dataset  # type: ignore[no-redef]

INSTRUCTION = (
    "Completa el codigo. Devuelve SOLO un bloque ```python completo y ejecutable."
)

_PYTHON_LANGS = frozenset({"", "python", "py", "python3", "py3"})
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+.-]*)[ \t]*\r?\n(.*?)(?:```|\Z)", re.DOTALL)
_TOP_LEVEL_DEF_RE = re.compile(r"^(?:async\s+def|def|class)\s", re.MULTILINE)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


# --------------------------------------------------------------------------- #
# prompt construction (never includes tests or canonical solutions)
# --------------------------------------------------------------------------- #


def problem_prompt(problem: dict | str) -> str:
    """Return the ``instruct_prompt`` field of a problem (or the string itself)."""
    if isinstance(problem, str):
        return problem
    return problem["instruct_prompt"]


def build_user_message(problem: dict | str) -> str:
    """Fixed instruction + the problem's ``instruct_prompt`` field, verbatim.

    Only the ``instruct_prompt`` key is read.  ``test``, ``canonical_solution``
    and ``entry_point`` are intentionally ignored so hidden material can never
    leak into the request.
    """
    return INSTRUCTION + "\n\n" + problem_prompt(problem)


# --------------------------------------------------------------------------- #
# code extraction / prompt-echo removal
# --------------------------------------------------------------------------- #


def _trim_block(block: str) -> str:
    """Trim blank edge lines while preserving code indentation.

    The extracted program is executed as-is, so ``str.strip()`` would silently
    dedent (and break) every sample; only blank edge lines are removed.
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
        (match.group(1).strip().lower(), match.group(2))
        for match in _FENCE_RE.finditer(text)
    ]
    python_blocks = [
        body for lang, body in blocks if lang in _PYTHON_LANGS and body.strip()
    ]
    if python_blocks:
        return _trim_block(python_blocks[-1])
    return _trim_block(text)


def strip_echoed_prompt(prompt: str, completion: str) -> str:
    """Drop a repeated ``instruct_prompt`` prefix from ``completion``.

    The prompt is copied verbatim; when the model echoes it back (including the
    scaffold fence and its trailing instruction) the exact echo is removed.
    Indentation of the model's own continuation is preserved.
    """
    if not completion:
        return ""
    if not prompt or not prompt.strip():
        return completion.lstrip("\n")

    prompt_text = prompt.strip()
    echo_at = completion.find(prompt_text)
    if echo_at != -1:
        return completion[echo_at + len(prompt_text):].lstrip("\n")
    return completion


def ensure_full_solution(
    code: str,
    entry_point: str = "",
    code_prompt: str = "",
) -> str:
    """Guarantee ``solution`` is a complete program, not a bare function body.

    BigCodeBench ``exec``s ``solution + test``, so a continuation that only
    contains the indented body of the entry point would be an
    ``IndentationError``.  When the reply has no top-level definition at all and
    starts indented, the official ``code_prompt`` scaffold (imports + signature)
    is prepended.  A reply that already defines something at column 0 is kept
    exactly as extracted; a missing entry point is a model failure, never
    repaired by inventing code.
    """
    if not code.strip():
        return ""
    if _TOP_LEVEL_DEF_RE.search(code):
        return code
    first_line = code.splitlines()[0]
    if code_prompt.strip() and (first_line.startswith(" ") or first_line.startswith("\t")):
        return code_prompt.rstrip("\n") + "\n" + code
    return code


# --------------------------------------------------------------------------- #
# output paths / resume
# --------------------------------------------------------------------------- #


def load_done_counts(path: Path | str) -> Counter[str]:
    """Number of recorded samples per task id (corrupt lines are ignored)."""
    path = Path(path)
    done: Counter[str] = Counter()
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
            done[record["task_id"]] += 1
    return done


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def pending_jobs(
    problems: list[dict], n: int, done_counts: Counter[str]
) -> list[tuple[int, int]]:
    """Return ``(problem_index, sample_index)`` pairs still to be generated."""
    jobs: list[tuple[int, int]] = []
    for problem_index, problem in enumerate(problems):
        recorded = done_counts[problem["task_id"]]
        for sample_index in range(recorded, n):
            jobs.append((problem_index, sample_index))
    return jobs


# --------------------------------------------------------------------------- #
# HTTP payload (same shape as bench/humaneval/run_humaneval.py)
# --------------------------------------------------------------------------- #


def build_chat_payload(
    message: str,
    *,
    model: str = "local",
    temperature: float = 0.2,
    max_tokens: int = 900,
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
    max_tokens: int = 900,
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
        raise ValueError(
            f"--host must be loopback ({sorted(_LOOPBACK_HOSTS)}), got {host!r}"
        )
    return cleaned


def base_url_for(host: str, port: int) -> str:
    formatted = f"[{host}]" if ":" in host else host
    return f"http://{formatted}:{port}/v1"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate BigCodeBench completions from a local llama.cpp server"
    )
    parser.add_argument("--out", required=True, help="samples.jsonl output path")
    parser.add_argument("--n", type=int, default=1, help="samples per problem")
    parser.add_argument("--temp", type=float, default=0.2, help="sampling temperature")
    parser.add_argument("--limit", type=int, default=1140, help="number of problems")
    parser.add_argument("--host", default="127.0.0.1", help="loopback host only")
    parser.add_argument("--port", type=int, default=8000, help="llama.cpp port")
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--model", default="local", help="model name sent to the server")
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip samples already present in the output file",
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
        help="dataset cache directory (default: bench/bigcodebench/data)",
    )
    return parser


def _write_record(path: Path, task_id: str, solution: str, error: str | None) -> None:
    record: dict[str, Any] = {"task_id": task_id, "solution": solution}
    if error is not None:
        record["error"] = error[:400]
    append_jsonl(path, record)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        host = validate_host(args.host)
    except ValueError as exc:
        print(f"[bigcodebench] error: {exc}", file=sys.stderr)
        return 2
    if not (1 <= args.port <= 65535):
        print(f"[bigcodebench] error: --port out of range: {args.port}", file=sys.stderr)
        return 2
    if args.n < 1:
        print(f"[bigcodebench] error: --n must be >= 1, got {args.n}", file=sys.stderr)
        return 2
    if args.concurrency < 1:
        print(
            f"[bigcodebench] error: --concurrency must be >= 1, got {args.concurrency}",
            file=sys.stderr,
        )
        return 2
    if args.limit < 1:
        print(f"[bigcodebench] error: --limit must be >= 1, got {args.limit}", file=sys.stderr)
        return 2

    try:
        problems = fetch_dataset.prepare(args.data_dir)
    except Exception as exc:  # noqa: BLE001 - reported as a CLI error
        print(f"[bigcodebench] error: could not load dataset: {exc}", file=sys.stderr)
        return 2

    problems = problems[: min(args.limit, len(problems))]
    out_path = Path(args.out)
    base_url = base_url_for(host, args.port)

    if not args.resume and out_path.exists():
        out_path.unlink()
    done_counts = load_done_counts(out_path) if args.resume else Counter()

    messages = [build_user_message(problem) for problem in problems]
    jobs = pending_jobs(problems, args.n, done_counts)
    pending = Counter(index for index, _ in jobs)
    completed = sum(1 for problem in problems if done_counts[problem["task_id"]] >= args.n)

    if not jobs:
        print(
            f"[bigcodebench] nothing to do: {completed}/{len(problems)} problems "
            f"already have n={args.n} sample(s)",
            flush=True,
        )
    else:
        print(
            f"[bigcodebench] {len(problems)} problems x n={args.n}, {len(jobs)} request(s) "
            f"queued via {base_url} temp={args.temp} thinking={not args.no_thinking}",
            flush=True,
        )

    written = 0
    errors = 0
    started = time.perf_counter()

    def work(problem_index: int) -> tuple[int, str | None, str | None]:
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
            return problem_index, text, None
        except Exception as exc:  # noqa: BLE001 - recorded per sample
            return problem_index, None, str(exc)

    if jobs:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {
                pool.submit(work, problem_index): (problem_index, sample_index)
                for problem_index, sample_index in jobs
            }
            # One writer (this thread) keeps the jsonl strictly append-only.
            for future in as_completed(futures):
                problem_index, _sample_index = futures[future]
                _index, text, error = future.result()
                problem = problems[problem_index]
                if error is None:
                    code = extract_code(text)
                    code = strip_echoed_prompt(problem["instruct_prompt"], code)
                    solution = ensure_full_solution(
                        code,
                        problem.get("entry_point", ""),
                        problem.get("code_prompt", ""),
                    )
                    if not solution.strip():
                        error = "empty completion: model returned no code"
                        errors += 1
                else:
                    solution = ""
                    errors += 1

                _write_record(out_path, problem["task_id"], solution, error)
                done_counts[problem["task_id"]] += 1
                written += 1

                pending[problem_index] -= 1
                if pending[problem_index] == 0:
                    completed += 1
                    if completed % 20 == 0 or completed == len(problems):
                        elapsed = time.perf_counter() - started
                        print(
                            f"[bigcodebench] {completed}/{len(problems)} problems, "
                            f"{written} sample(s), {errors} error(s), {elapsed:.1f}s",
                            flush=True,
                        )

    elapsed = time.perf_counter() - started
    print(
        f"[bigcodebench] done: {written} sample(s), {errors} error(s), "
        f"{elapsed:.1f}s -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
