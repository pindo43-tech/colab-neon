"""Fetch and cache the official OpenAI HumanEval dataset (164 problems).

The download is idempotent: an existing, hash-valid ``HumanEval.jsonl.gz`` is
reused unless ``--force`` is passed.  Before anything is parsed the compressed
file is checked against the sha256 recorded below, so a corrupted or
substituted cache can never silently feed the benchmark.

Only the standard library is used (``urllib`` + ``gzip``).  No model files,
no GPU, no web browsing beyond the single documented dataset URL.

Usage::

    python bench/humaneval/fetch_dataset.py [--force] [--data-dir DIR]

The canonical files land in ``bench/humaneval/data/``::

    HumanEval.jsonl.gz   # downloaded artifact, sha256 verified
    HumanEval.jsonl      # decompressed cache (164 lines)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Verified 2026-12-11: HTTP 200, application/octet-stream, 44,877 bytes.
DATASET_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
# sha256 of the downloaded ``HumanEval.jsonl.gz`` (not of the decompressed file).
DATASET_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
EXPECTED_PROBLEMS = 164
EXPECTED_TASK_IDS = frozenset(f"HumanEval/{index}" for index in range(EXPECTED_PROBLEMS))
REQUIRED_FIELDS = ("task_id", "prompt", "canonical_solution", "test", "entry_point")

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
GZ_NAME = "HumanEval.jsonl.gz"
JSONL_NAME = "HumanEval.jsonl"


class DatasetValidationError(ValueError):
    """Raised when the cached dataset is not exactly the official 164 problems."""


# --------------------------------------------------------------------------- #
# hashing / IO
# --------------------------------------------------------------------------- #


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """Return the lowercase sha256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path | str, expected: str = DATASET_SHA256) -> str:
    """Verify ``path`` against ``expected`` and return the actual digest."""
    actual = sha256_file(path)
    if actual.lower() != expected.lower():
        raise DatasetValidationError(
            f"sha256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return actual


def _download(url: str, dest: Path, timeout: float = 120.0) -> None:
    """Download ``url`` to ``dest`` atomically via a ``.part`` sibling."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "colab-neon-humaneval/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with part.open("wb") as handle:
                while True:
                    chunk = response.read(1 << 16)
                    if not chunk:
                        break
                    handle.write(chunk)
        os.replace(part, dest)
    finally:
        if part.exists():
            part.unlink(missing_ok=True)


def _decompress(gz_path: Path, jsonl_path: Path) -> None:
    """Atomically decompress ``gz_path`` into ``jsonl_path``."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    part = jsonl_path.with_name(jsonl_path.name + ".part")
    try:
        with gzip.open(gz_path, "rb") as source, part.open("wb") as target:
            shutil.copyfileobj(source, target)
        os.replace(part, jsonl_path)
    finally:
        if part.exists():
            part.unlink(missing_ok=True)


def read_dataset_text(path: Path | str) -> str:
    """Read a plain or gzip-compressed jsonl file as UTF-8 text."""
    path = Path(path)
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:  # type: ignore[operator]
        return handle.read()


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #


def validate_problems(problems: list[dict]) -> list[dict]:
    """Validate count, task-id set and required string fields.

    Raises :class:`DatasetValidationError` with the real counts observed.
    """
    problems = list(problems)
    if len(problems) != EXPECTED_PROBLEMS:
        raise DatasetValidationError(
            f"expected {EXPECTED_PROBLEMS} HumanEval problems, found {len(problems)}"
        )

    task_ids: list[str] = []
    for position, problem in enumerate(problems):
        if not isinstance(problem, dict):
            raise DatasetValidationError(
                f"problem #{position} is {type(problem).__name__}, expected an object"
            )
        missing = [field for field in REQUIRED_FIELDS if field not in problem]
        if missing:
            raise DatasetValidationError(
                f"problem #{position} ({problem.get('task_id')!r}) is missing {missing}"
            )
        bad = [field for field in REQUIRED_FIELDS if not isinstance(problem[field], str)]
        if bad:
            raise DatasetValidationError(
                f"problem #{position} ({problem.get('task_id')!r}) has non-string fields {bad}"
            )
        task_ids.append(problem["task_id"])

    actual = set(task_ids)
    if len(actual) != len(task_ids):
        duplicates = sorted({task_id for task_id in task_ids if task_ids.count(task_id) > 1})
        raise DatasetValidationError(
            f"expected {EXPECTED_PROBLEMS} unique task ids, found {len(actual)}; "
            f"duplicates={duplicates[:5]}"
        )
    if actual != EXPECTED_TASK_IDS:
        missing = sorted(EXPECTED_TASK_IDS - actual)
        extra = sorted(actual - EXPECTED_TASK_IDS)
        raise DatasetValidationError(
            f"task_id set differs: expected {EXPECTED_PROBLEMS} ids "
            f"(HumanEval/0..HumanEval/{EXPECTED_PROBLEMS - 1}), found {len(actual)}; "
            f"missing={missing[:5]}{'...' if len(missing) > 5 else ''} "
            f"extra={extra[:5]}{'...' if len(extra) > 5 else ''}"
        )
    return problems


def parse_problems(text: str) -> list[dict]:
    """Parse jsonl ``text`` after enforcing the exact 164-line count."""
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != EXPECTED_PROBLEMS:
        raise DatasetValidationError(
            f"expected {EXPECTED_PROBLEMS} HumanEval lines, found {len(lines)}"
        )
    problems: list[dict] = []
    for line_number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f"invalid JSON on line {line_number}: {exc}"
            ) from exc
        problems.append(record)
    return validate_problems(problems)


# --------------------------------------------------------------------------- #
# prepare
# --------------------------------------------------------------------------- #


def prepare(
    data_dir: Path | str | None = None,
    *,
    force: bool = False,
    timeout: float = 120.0,
) -> list[dict]:
    """Ensure the cache exists and is valid, then return the 164 problems."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    gz_path = data_dir / GZ_NAME
    jsonl_path = data_dir / JSONL_NAME

    if force or not gz_path.exists():
        _download(DATASET_URL, gz_path, timeout=timeout)

    verify_sha256(gz_path)

    if force or not jsonl_path.exists():
        _decompress(gz_path, jsonl_path)
    elif jsonl_path.stat().st_mtime < gz_path.stat().st_mtime:
        _decompress(gz_path, jsonl_path)

    return parse_problems(read_dataset_text(jsonl_path))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download + validate the official HumanEval dataset (164 problems)"
    )
    parser.add_argument(
        "--data-dir",
        default=str(DATA_DIR),
        help="cache directory (default: bench/humaneval/data)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="redownload and re-decompress even when the cache exists",
    )
    parser.add_argument(
        "--timeout", type=float, default=120.0, help="download timeout in seconds"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_dir = Path(args.data_dir)
    try:
        problems = prepare(data_dir, force=args.force, timeout=args.timeout)
    except DatasetValidationError as exc:
        print(f"[fetch_dataset] validation failed: {exc}", file=sys.stderr)
        return 2
    except (urllib.error.URLError, OSError) as exc:
        print(f"[fetch_dataset] download failed: {exc}", file=sys.stderr)
        return 1

    gz_path = data_dir / GZ_NAME
    jsonl_path = data_dir / JSONL_NAME
    print(f"[fetch_dataset] ok: {len(problems)} problems")
    print(f"  source : {DATASET_URL}")
    print(f"  gz     : {gz_path} (sha256 {DATASET_SHA256})")
    print(f"  jsonl  : {jsonl_path}")
    print(f"  tasks  : {problems[0]['task_id']} .. {problems[-1]['task_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
