#!/usr/bin/env python3
"""Thin CLI for ``neon.router``: print the exact payload a model would receive.

Examples::

    python agent_router.py --role worker --message "fix the failing test"
    python agent_router.py --role architect --messages-json msgs.json
    python agent_router.py --report capacity.json --role worker --acquire

It never contacts vLLM; wiring the payload to ``/v1/chat/completions`` is the
caller's job (``agent_router.py`` is deliberately stateless).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

# Running from a checkout without ``pip install -e .`` must still work.
_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from neon.capacity import load_report  # noqa: E402
from neon.router import Router  # noqa: E402


def _capacity(report_path: str | None):
    if not report_path:
        return SimpleNamespace(safe_max_concurrent_subagents=4)
    return load_report(report_path)


def _messages(args) -> list[dict]:
    if args.messages_json:
        data = json.loads(Path(args.messages_json).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "messages" in data:
            data = data["messages"]
        if not isinstance(data, list):
            raise SystemExit("--messages-json must contain a list of messages")
        return data
    return [{"role": "user", "content": args.message or ""}]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", default="worker", help="worker | architect | coder | orchestrator")
    parser.add_argument("--message", default="", help="single user message")
    parser.add_argument("--messages-json", default=None, help="path to a JSON message list")
    parser.add_argument("--report", default=None, help="path to capacity.json")
    parser.add_argument("--model", default="Qwen4-35B-A3B")
    parser.add_argument(
        "--acquire",
        action="store_true",
        help="also reserve a capacity slot before printing the payload",
    )
    args = parser.parse_args(argv)

    router = Router(_capacity(args.report), model=args.model)
    messages = _messages(args)

    async def _run() -> dict:
        if args.acquire:
            async with router.acquire(args.role):
                return router.route(args.role, messages)
        return router.route(args.role, messages)

    payload = asyncio.run(_run())
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
