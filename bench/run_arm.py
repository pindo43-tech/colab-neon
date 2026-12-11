"""Blind benchmark arm runner for the `interval_map.py` challenge.

One "arm" is one model/configuration. The runner:

1. reads the spec, wraps it in a single user message (no test hints),
2. fires ``--n`` chat completions concurrently at an OpenAI-compatible server,
3. extracts the last Python fenced block per sample,
4. runs the hidden suite against each candidate in a throwaway temp dir,
5. writes a JSON result file plus an append-only jsonl log.

Only the standard library is used (``urllib`` instead of ``httpx``). The
runner never binds a port and never imports torch.

Usage::

    python bench/run_arm.py --arm qwen --n 4 --temp 0.2 \
        --out /content/bench/qwen.json --port 8000 --label "Qwen solo"

Re-running with an existing ``--out`` file skips sample indexes that already
have a recorded result, so a crashed run can simply be restarted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SPEC_PATH = HERE / "SPEC_interval_map.md"
TESTS_PATH = HERE / "test_interval_map.py"
REL_TEST_PATH = TESTS_PATH.relative_to(REPO_ROOT).as_posix()

PROMPT_INSTRUCTION = (
    "Responde SOLO con un bloque de codigo Python completo para interval_map.py. "
    "Nada de explicaciones."
)
PROMPT_TEMPLATE = (
    PROMPT_INSTRUCTION
    + "\n\n"
    + "Especificacion del reto:\n"
    + "------------------------\n"
    + "{spec}\n"
    + "----------------------------------------------------------------------\n"
    + "Devuelve un unico bloque de codigo ```python con el modulo interval_map.py "
    + "completo e importable. No escribas nada fuera del bloque."
)

_PYTHON_LANGS = frozenset({"", "python", "py", "python3", "py3", "python2"})
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+.-]*)[ \t]*\r?\n(.*?)(?:```|\Z)", re.DOTALL)
_CODE_MARKERS = (
    "class IntervalMap",
    "def set",
    "def get",
    "def clear",
    "def cover",
    "import ",
    "from ",
)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SUMMARY_HINT_RE = re.compile(
    r"\b(?:\d+\s+(?:passed|failed|error|errors|skipped|xfailed|xpassed|warning|warnings)"
    r"|no tests ran)\b"
)
_COUNT_PATTERNS = {
    "passed": re.compile(r"\b(\d+)\s+passed\b"),
    "failed": re.compile(r"\b(\d+)\s+failed\b"),
    "errors": re.compile(r"\b(\d+)\s+errors?\b"),
}


# --------------------------------------------------------------------------- #
# spec / prompt
# --------------------------------------------------------------------------- #


def read_spec(path: Path | str = SPEC_PATH) -> str:
    """Return the challenge spec text (and nothing else)."""
    return Path(path).read_text(encoding="utf-8")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_prompt(spec: str) -> str:
    """Build the single user message. It contains the spec only, no test hints."""
    return PROMPT_TEMPLATE.format(spec=spec.strip())


# --------------------------------------------------------------------------- #
# code extraction
# --------------------------------------------------------------------------- #


def looks_like_code(text: str) -> bool:
    return any(marker in text for marker in _CODE_MARKERS)


def extract_code(text: str | None) -> str | None:
    """Return the last Python fenced block, else the raw text if it looks like code."""
    if not text or not text.strip():
        return None

    blocks = [(match.group(1).strip().lower(), match.group(2)) for match in _FENCE_RE.finditer(text)]
    python_blocks = [body for lang, body in blocks if lang in _PYTHON_LANGS and body.strip()]
    if python_blocks:
        return python_blocks[-1].strip()

    other_blocks = [body for _lang, body in blocks if body.strip()]
    if other_blocks:
        candidate = other_blocks[-1].strip()
        if looks_like_code(candidate):
            return candidate
        return None

    stripped = text.strip()
    return stripped if looks_like_code(stripped) else None


# --------------------------------------------------------------------------- #
# pytest summary parsing
# --------------------------------------------------------------------------- #


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def parse_pytest_summary(output: str) -> dict[str, int]:
    """Parse pytest's last summary line into passed/failed/errors counts."""
    clean = strip_ansi(output or "")
    summary = ""
    for line in clean.splitlines():
        if _SUMMARY_HINT_RE.search(line):
            summary = line
    counts = {"passed": 0, "failed": 0, "errors": 0}
    for key, pattern in _COUNT_PATTERNS.items():
        matches = pattern.findall(summary)
        if matches:
            counts[key] = int(matches[-1])
    return {
        "passed": counts["passed"],
        "failed": counts["failed"],
        "errors": counts["errors"],
        "total": counts["passed"] + counts["failed"] + counts["errors"],
    }


# --------------------------------------------------------------------------- #
# resumability helpers
# --------------------------------------------------------------------------- #


def plan_sample_indexes(existing_samples: list[dict] | None, n: int) -> list[int]:
    """Indexes still to run, given already recorded samples."""
    if n <= 0:
        return []
    done = {
        sample.get("index")
        for sample in (existing_samples or [])
        if isinstance(sample.get("index"), int) and 0 <= sample["index"] < n
    }
    return [index for index in range(n) if index not in done]


def merge_samples(existing_samples: list[dict] | None, new_samples: list[dict], n: int) -> list[dict]:
    """Merge old and new samples, keeping only indexes in ``[0, n)`` and order."""
    by_index: dict[int, dict] = {}
    for sample in existing_samples or []:
        index = sample.get("index")
        if isinstance(index, int) and 0 <= index < n:
            by_index[index] = sample
    for sample in new_samples:
        index = sample.get("index")
        if isinstance(index, int) and 0 <= index < n:
            by_index[index] = sample
    return [by_index[index] for index in sorted(by_index)]


def aggregate(samples: list[dict]) -> dict[str, object]:
    """Compute the arm-level aggregates from per-sample records."""
    if not samples:
        return {"best_passed": 0, "any_all": False, "pass_rate_mean": 0.0}
    rates = []
    for sample in samples:
        total = sample.get("total") or 0
        rates.append((sample.get("passed") or 0) / total if total else 0.0)
    return {
        "best_passed": max((sample.get("passed") or 0) for sample in samples),
        "any_all": any(
            (sample.get("total") or 0) > 0 and sample.get("passed") == sample.get("total")
            for sample in samples
        ),
        "pass_rate_mean": sum(rates) / len(rates),
    }


# --------------------------------------------------------------------------- #
# HTTP (stdlib only)
# --------------------------------------------------------------------------- #


def chat_completion(
    base_url: str,
    prompt: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 1200,
    model: str = "local",
    timeout: float = 300.0,
    attempts: int = 2,
    disable_thinking: bool = False,
) -> str:
    """POST a single non-streaming chat completion and return its text."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    if disable_thinking:
        # Qwen4 spends thousands of tokens in reasoning and returns empty
        # ``content`` when the budget runs out.  The chat template accepts
        # this switch, which is the documented way to turn thinking off.
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    body = json.dumps(payload).encode("utf-8")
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
            message = choice.get("message") or {}
            text = message.get("content")
            if text is None:
                text = choice.get("text")
            if text is None:
                raise ValueError("response contained no text content")
            return text
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt + 1 < max(1, attempts):
                time.sleep(1.0 + attempt * 2.0)
    raise RuntimeError(f"chat completion failed for {endpoint}: {last_error}")


def fetch_sample_texts(
    base_url: str,
    prompt: str,
    indexes: list[int],
    *,
    temperature: float,
    max_tokens: int,
    model: str,
    timeout: float,
    disable_thinking: bool = False,
) -> dict[int, tuple[str | None, str | None]]:
    """Fire all requests concurrently.

    Returns ``index -> (text, error)``: exactly one element is ``None``.
    """
    results: dict[int, tuple[str | None, str | None]] = {}
    if not indexes:
        return results

    def worker(index: int) -> tuple[int, str | None, str | None]:
        try:
            return index, chat_completion(
                base_url,
                prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                model=model,
                timeout=timeout,
                disable_thinking=disable_thinking,
            ), None
        except Exception as exc:  # noqa: BLE001 - stored in the sample record
            return index, None, str(exc)

    with ThreadPoolExecutor(max_workers=len(indexes)) as pool:
        for index, text, error in pool.map(worker, indexes):
            results[index] = (text, error)
    return results


# --------------------------------------------------------------------------- #
# pytest subprocess
# --------------------------------------------------------------------------- #


def pytest_command() -> list[str]:
    """Resolve the local pytest executable without relying on the network."""
    explicit = os.environ.get("PYTEST_BIN")
    if explicit:
        return [explicit]
    for candidate in (REPO_ROOT / ".venv" / "bin" / "pytest", REPO_ROOT / ".venv" / "Scripts" / "pytest.exe"):
        if candidate.exists():
            return [str(candidate)]
    found = shutil.which("pytest")
    if found:
        return [found]
    return [sys.executable, "-m", "pytest"]


def run_pytest_on_candidate(
    module_dir: Path,
    *,
    test_path: Path = TESTS_PATH,
    timeout: float = 120.0,
) -> dict[str, object]:
    """Run the hidden suite against ``module_dir/interval_map.py``."""
    env = dict(os.environ)
    env["BENCH_MODULE_DIR"] = str(module_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = pytest_command() + ["-q", str(test_path), "-p", "no:cacheprovider"]

    started = time.perf_counter()
    timed_out = False
    stdout = ""
    stderr = ""
    exit_code: int | None = None
    try:
        completed = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        stdout, stderr, exit_code = completed.stdout or "", completed.stderr or "", completed.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = 124
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
        stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
    duration = time.perf_counter() - started

    counts = parse_pytest_summary(stdout + "\n" + stderr)
    tail_source = stderr.strip() or stdout.strip()
    return {
        "passed": counts["passed"],
        "failed": counts["failed"],
        "errors": counts["errors"],
        "total": counts["total"],
        "exit_code": exit_code,
        "duration_s": round(duration, 3),
        "timed_out": timed_out,
        "stderr_tail": tail_source[-400:],
    }


def evaluate_text(
    index: int,
    text: str | None,
    *,
    timeout: float = 120.0,
    error: str | None = None,
) -> dict[str, object]:
    """Extract code from one sample, execute the hidden suite, return a record."""
    code = extract_code(text)
    record: dict[str, object] = {
        "index": index,
        "chars": len(text or ""),
        "extracted_ok": code is not None,
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "total": 0,
        "exit_code": None,
        "duration_s": 0.0,
        "timed_out": False,
        "stderr_tail": "",
    }
    if error is not None:
        record["error"] = error[:400]
    if code is None:
        return record

    module_dir = Path(tempfile.mkdtemp(prefix="bench_interval_map_"))
    try:
        (module_dir / "interval_map.py").write_text(code, encoding="utf-8")
        result = run_pytest_on_candidate(module_dir, timeout=timeout)
    finally:
        shutil.rmtree(module_dir, ignore_errors=True)

    record.update(result)
    return record


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #


def load_existing_samples(path: Path) -> list[dict]:
    """Read previously recorded samples from an arm JSON, ignoring corrupt files."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    samples = data.get("samples") if isinstance(data, dict) else None
    return [sample for sample in samples if isinstance(sample, dict)] if isinstance(samples, list) else []


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one blind benchmark arm on interval_map.py")
    parser.add_argument("--arm", required=True, help="arm name, used for the default output path")
    parser.add_argument("--n", type=int, default=1, help="number of samples (concurrent requests)")
    parser.add_argument("--temp", type=float, default=0.2, help="sampling temperature")
    parser.add_argument("--out", default=None, help="output JSON path")
    parser.add_argument("--port", type=int, default=8000, help="local OpenAI-compatible server port")
    parser.add_argument("--base-url", default=None, help="full base URL, overrides --port")
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="send chat_template_kwargs={enable_thinking:false} (Qwen4 otherwise "
        "burns the whole token budget on reasoning and returns empty content)",
    )
    parser.add_argument("--label", default=None, help="human readable arm label")
    parser.add_argument("--model", default="local", help="model name sent to the server")
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--test-timeout", type=float, default=120.0)
    parser.add_argument("--spec", default=str(SPEC_PATH))
    parser.add_argument("--tests", default=str(TESTS_PATH))
    return parser


def default_out_path(arm: str) -> Path:
    out_dir = Path(os.environ.get("BENCH_OUT_DIR", "bench_out"))
    return out_dir / f"{arm}.json"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    spec = read_spec(args.spec)
    prompt = build_prompt(spec)
    spec_sha = sha256_text(spec)
    out_path = Path(args.out) if args.out else default_out_path(args.arm)
    jsonl_path = out_path.with_suffix(".jsonl")
    base_url = args.base_url.rstrip("/") if args.base_url else f"http://127.0.0.1:{args.port}/v1"

    existing = load_existing_samples(out_path)
    todo = plan_sample_indexes(existing, args.n)

    wall_started = time.perf_counter()
    new_samples: list[dict] = []
    if todo:
        print(f"[{args.arm}] {len(todo)} sample(s) via {base_url} temp={args.temp}", flush=True)
        texts = fetch_sample_texts(
            base_url,
            prompt,
            todo,
            temperature=args.temp,
            max_tokens=args.max_tokens,
            disable_thinking=args.no_thinking,
            model=args.model,
            timeout=args.request_timeout,
        )
        for index in todo:
            text, error = texts.get(index, (None, "sample missing from response batch"))
            record = evaluate_text(index, text, timeout=args.test_timeout, error=error)
            new_samples.append(record)
            append_jsonl(
                jsonl_path,
                {
                    "arm": args.arm,
                    "label": args.label,
                    "spec_sha256": spec_sha,
                    "temp": args.temp,
                    **record,
                },
            )
            print(
                f"[{args.arm}] sample {index}: {record['passed']}/{record['total']} passed "
                f"extracted={record['extracted_ok']} {record['duration_s']}s",
                flush=True,
            )
    else:
        print(f"[{args.arm}] nothing to do: all {args.n} sample(s) already recorded", flush=True)

    samples = merge_samples(existing, new_samples, args.n)
    totals = aggregate(samples)
    payload = {
        "arm": args.arm,
        "label": args.label,
        "n": args.n,
        "temp": args.temp,
        "spec_sha256": spec_sha,
        "samples": samples,
        "best_passed": totals["best_passed"],
        "any_all": totals["any_all"],
        "pass_rate_mean": totals["pass_rate_mean"],
        "wall_s": round(time.perf_counter() - wall_started, 3),
    }
    write_json_atomic(out_path, payload)
    print(
        f"[{args.arm}] best={payload['best_passed']} any_all={payload['any_all']} "
        f"pass_rate_mean={payload['pass_rate_mean']:.3f} -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
