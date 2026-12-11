"""Fetch, verify and cache the official BigCodeBench dataset (v0.1.4, 1140 tasks).

The download is idempotent: an existing, hash-valid ``v0.1.4.parquet`` is reused
unless ``--force`` is passed.  Before anything is parsed the file is checked
against the sha256 recorded below, so a corrupted or substituted cache can never
silently feed the benchmark.  Row count (1140), the required columns, the unique
task-id set and the string type of every field are all asserted.

Only the standard library is used to download, hash and validate; ``pyarrow``
ships with the Colab VM and is imported lazily, only when the parquet is read.

Usage::

    python bench/bigcodebench/fetch_dataset.py [--force] [--data-dir DIR]

The canonical files land in ``bench/bigcodebench/data/``::

    v0.1.4.parquet   # downloaded artifact, sha256 verified
    v0.1.4.jsonl     # jsonl cache (1140 lines) used for offline evaluation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DATASET_REPO = "bigcode/bigcodebench"
DATASET_VERSION = "v0.1.4"
DATASET_FILE = "v0.1.4-00000-of-00001.parquet"
DATASET_URL = (
    f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/data/{DATASET_FILE}"
)
# sha256 of the downloaded v0.1.4 parquet (2,362,110 bytes), computed 2026-12-11.
DATASET_SHA256 = "d9a4965821c9507ebdfb551c288656b2d5fe553234f5183044333ca8a4018267"
EXPECTED_ROWS = 1140
REQUIRED_COLUMNS = (
    "task_id",
    "complete_prompt",
    "instruct_prompt",
    "canonical_solution",
    "test",
    "code_prompt",
    "entry_point",
)
EXPECTED_TASK_IDS = frozenset(f"BigCodeBench/{index}" for index in range(EXPECTED_ROWS))

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
PARQUET_NAME = "v0.1.4.parquet"
JSONL_NAME = "v0.1.4.jsonl"


class DatasetValidationError(ValueError):
    """Raised when the cached dataset is not exactly the official 1140 rows."""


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


def download(url: str = DATASET_URL, dest: Path | str | None = None, *, timeout: float = 120.0) -> Path:
    """Download ``url`` to ``dest`` atomically via a ``.part`` sibling."""
    if dest is None:
        dest = DATA_DIR / PARQUET_NAME
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "colab-neon-bigcodebench/1.0"}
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
    return dest


# --------------------------------------------------------------------------- #
# parquet reading (pyarrow is imported lazily)
# --------------------------------------------------------------------------- #


def read_parquet_rows(path: Path | str) -> list[dict[str, Any]]:
    """Read every row of the parquet file as a plain ``dict``."""
    try:
        import pyarrow.parquet as parquet  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - runs only without pyarrow
        raise RuntimeError(
            "pyarrow is required to read the BigCodeBench parquet "
            "(it ships with the Colab VM; pip install pyarrow elsewhere)"
        ) from exc
    table = parquet.read_table(Path(path))
    return table.to_pylist()


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #


def validate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate row count, required columns, string types and the task-id set.

    Raises :class:`DatasetValidationError` with the real counts observed.
    """
    rows = list(rows)
    if len(rows) != EXPECTED_ROWS:
        raise DatasetValidationError(
            f"expected {EXPECTED_ROWS} BigCodeBench rows, found {len(rows)}"
        )

    task_ids: list[str] = []
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise DatasetValidationError(
                f"row #{position} is {type(row).__name__}, expected an object"
            )
        missing = [column for column in REQUIRED_COLUMNS if column not in row]
        if missing:
            raise DatasetValidationError(
                f"row #{position} ({row.get('task_id')!r}) is missing columns {missing}"
            )
        bad = [column for column in REQUIRED_COLUMNS if not isinstance(row[column], str)]
        if bad:
            raise DatasetValidationError(
                f"row #{position} ({row.get('task_id')!r}) has non-string columns {bad}"
            )
        task_ids.append(row["task_id"])

    actual = set(task_ids)
    if len(actual) != len(task_ids):
        duplicates = sorted(
            {task_id for task_id in task_ids if task_ids.count(task_id) > 1}
        )
        raise DatasetValidationError(
            f"expected {EXPECTED_ROWS} unique task ids, found {len(actual)}; "
            f"duplicates={duplicates[:5]}"
        )
    if actual != EXPECTED_TASK_IDS:
        missing = sorted(EXPECTED_TASK_IDS - actual)
        extra = sorted(actual - EXPECTED_TASK_IDS)
        raise DatasetValidationError(
            f"task_id set differs: expected {EXPECTED_ROWS} ids "
            f"(BigCodeBench/0..BigCodeBench/{EXPECTED_ROWS - 1}), found {len(actual)}; "
            f"missing={missing[:5]}{'...' if len(missing) > 5 else ''} "
            f"extra={extra[:5]}{'...' if len(extra) > 5 else ''}"
        )
    return rows


def parse_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate ``rows`` and return them unchanged."""
    validate_rows(rows)
    return rows


# --------------------------------------------------------------------------- #
# jsonl cache (used by ``score_bcb.py`` to evaluate offline on verified data)
# --------------------------------------------------------------------------- #


def write_jsonl_atomic(rows: list[dict[str, Any]], path: Path | str) -> Path:
    """Write ``rows`` as jsonl atomically (one object per line)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)
    return path


def jsonl_path(data_dir: Path | str | None = None) -> Path:
    """Return the jsonl cache path for ``data_dir``."""
    return (Path(data_dir) if data_dir is not None else DATA_DIR) / JSONL_NAME


# --------------------------------------------------------------------------- #
# prepare
# --------------------------------------------------------------------------- #


def prepare(
    data_dir: Path | str | None = None,
    *,
    force: bool = False,
    timeout: float = 120.0,
) -> list[dict[str, Any]]:
    """Ensure the cache exists and is valid, then return the 1140 rows."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    parquet_path = data_dir / PARQUET_NAME
    cache_path = data_dir / JSONL_NAME

    if force or not parquet_path.exists():
        download(DATASET_URL, parquet_path, timeout=timeout)

    verify_sha256(parquet_path)

    rows = validate_rows(read_parquet_rows(parquet_path))

    if (
        force
        or not cache_path.exists()
        or cache_path.stat().st_mtime < parquet_path.stat().st_mtime
    ):
        write_jsonl_atomic(rows, cache_path)
    return rows


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download + validate the official BigCodeBench dataset "
        "(v0.1.4, 1140 tasks)"
    )
    parser.add_argument(
        "--data-dir",
        default=str(DATA_DIR),
        help="cache directory (default: bench/bigcodebench/data)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="redownload and rewrite the cache even when it exists",
    )
    parser.add_argument(
        "--timeout", type=float, default=120.0, help="download timeout in seconds"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_dir = Path(args.data_dir)
    try:
        rows = prepare(data_dir, force=args.force, timeout=args.timeout)
    except DatasetValidationError as exc:
        print(f"[fetch_dataset] validation failed: {exc}", file=sys.stderr)
        return 2
    except (urllib.error.URLError, OSError) as exc:
        print(f"[fetch_dataset] download failed: {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"[fetch_dataset] {exc}", file=sys.stderr)
        return 2

    parquet_path = data_dir / PARQUET_NAME
    cache_path = data_dir / JSONL_NAME
    print(f"[fetch_dataset] ok: {len(rows)} rows")
    print(f"  source : {DATASET_URL}")
    print(f"  parquet: {parquet_path} (sha256 {DATASET_SHA256})")
    print(f"  jsonl  : {cache_path}")
    print(f"  columns: {', '.join(REQUIRED_COLUMNS)}")
    print(f"  tasks  : {rows[0]['task_id']} .. {rows[-1]['task_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
