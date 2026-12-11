"""Compare benchmark arm JSON files produced by ``bench/run_arm.py``.

Usage::

    python bench/score.py /content/bench/*.json
    python bench/score.py qwen.json base.json --json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HEADERS = ("arm", "n", "best passed/total", "mean pass rate", "any all-pass", "mean chars")


def load_arm(path: Path | str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def _mean_characters(samples: list[dict]) -> float:
    if not samples:
        return 0.0
    return sum(int(sample.get("chars") or 0) for sample in samples) / len(samples)


def summarize(data: dict) -> dict[str, object]:
    """Collapse one arm JSON into a single comparison row."""
    samples = [sample for sample in (data.get("samples") or []) if isinstance(sample, dict)]
    best_sample = None
    for sample in samples:
        if best_sample is None or (sample.get("passed") or 0) > (best_sample.get("passed") or 0):
            best_sample = sample
    best_passed = int((best_sample or {}).get("passed") or 0)
    best_total = int((best_sample or {}).get("total") or 0)

    rates = []
    for sample in samples:
        total = int(sample.get("total") or 0)
        rates.append(int(sample.get("passed") or 0) / total if total else 0.0)
    mean_rate = sum(rates) / len(rates) if rates else 0.0

    any_all = any(
        int(sample.get("total") or 0) > 0 and sample.get("passed") == sample.get("total")
        for sample in samples
    )

    return {
        "arm": data.get("arm") or "?",
        "label": data.get("label"),
        "n": data.get("n", len(samples)),
        "samples": len(samples),
        "best_passed": best_passed,
        "best_total": best_total,
        "pass_rate_mean": mean_rate,
        "any_all": any_all,
        "mean_chars": _mean_characters(samples),
    }


def render_table(rows: list[dict]) -> str:
    """Render a fixed-width, human readable comparison table."""
    cells = []
    for row in rows:
        cells.append(
            [
                f"{row['arm']} ({row['label']})" if row.get("label") else str(row["arm"]),
                str(row["n"]),
                f"{row['best_passed']}/{row['best_total']}",
                f"{row['pass_rate_mean']:.1%}",
                "yes" if row["any_all"] else "no",
                f"{row['mean_chars']:.0f}",
            ]
        )
    widths = [
        max(len(HEADERS[column]), max((len(line[column]) for line in cells), default=0))
        for column in range(len(HEADERS))
    ]

    def format_line(values: list[str]) -> str:
        return " | ".join(value.ljust(width) for value, width in zip(values, widths)).rstrip()

    lines = [format_line(list(HEADERS)), "-+-".join("-" * width for width in widths)]
    lines.extend(format_line(line) for line in cells)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare blind benchmark arms")
    parser.add_argument("files", nargs="+", help="arm JSON files or globs")
    parser.add_argument("--json", action="store_true", help="emit machine readable JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = []
    for pattern in args.files:
        paths = sorted(Path().glob(pattern)) if any(char in pattern for char in "*?[") else [Path(pattern)]
        for path in paths:
            rows.append(summarize(load_arm(path)))

    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        print(render_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
