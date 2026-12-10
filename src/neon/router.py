"""Capacity-aware agent router, asymmetric sampling and context compaction.

The router is pure Python + ``asyncio`` and reads a
:class:`neon.capacity.CapacityReport`; it never contacts a model.  The
compactor and tool-output truncator are pure functions so they can be tested
without a GPU, network or vLLM.

Design:

* ``asyncio.Semaphore(safe_max_concurrent_subagents)`` bounds workers; the
  orchestrator has a separate reserved slot so it never queues behind workers.
* Sampling is deliberately asymmetric: cheap workers explore
  (``reasoning_effort=low``/``none``, temperature 0.7, presence penalty 1.5)
  while architects/coders get high-effort, near-greedy-wide sampling.
* Compaction fires at ``0.8 * active_max_model_len``, summarizes the oldest
  65% into a ``<state_checkpoint>`` capped at 15K tokens, keeps the newest
  20% verbatim, and reports how many tokens left the window.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import uuid as uuidlib
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterable, Optional

CHECKPOINT_MAX_TOKENS = 15000
THRESHOLD_FRACTION = 0.8
SUMMARIZE_FRACTION = 0.65
KEEP_FRACTION = 0.2

COMPACTION_PROMPT = """You are compacting an agent transcript before context eviction.

Write a dense, factual continuation note. Preserve:
- the user's goal and every hard constraint
- decisions made and why, including rejected options
- exact file paths, commands, versions and identifiers
- current state: what is done, what is broken, what is next
- open questions and assumptions that still need verification

Do not invent facts. Do not address the user. Do not include filler.
Return exactly one block:
<state_checkpoint>
...your summary here...
</state_checkpoint>

Transcript (oldest 65% of the window):
{transcript}
"""

TOOL_OUTPUT_TEMPLATE = """[tool output truncated: {tokens} tokens, {bytes} bytes]

--- head (first {head_lines} lines) ---
{head}

--- omitted {omitted_lines} lines (full output at {path}) ---

--- tail (last {tail_lines} lines) ---
{tail}
"""


def estimate_tokens(text: str) -> int:
    """Cheap character heuristic shared by compaction and truncation.

    Deliberately conservative (4 chars/token) so budgets are never
    under-counted; callers may inject an exact tokenizer.
    """
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


TokenCounter = Callable[[str], int]


def _capacity_value(capacity: Any, name: str, default: Any = None) -> Any:
    if capacity is None:
        return default
    if isinstance(capacity, dict):
        return capacity.get(name, default)
    return getattr(capacity, name, default)


def safe_slots(capacity: Any) -> int:
    """Read ``safe_max_concurrent_subagents`` from a report or mapping."""
    value = _capacity_value(capacity, "safe_max_concurrent_subagents")
    if value is None:
        # CapacityReport may only expose per-profile measurements.
        profiles = _capacity_value(capacity, "profiles", {}) or {}
        for profile in profiles.values():
            value = _capacity_value(profile, "safe_max_concurrent_subagents")
            if value:
                break
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1


SAMPLING: dict[str, dict[str, Any]] = {
    "worker": {
        "reasoning_effort": "low",
        "reasoning_effort_fallback": "none",
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "presence_penalty": 1.5,
    },
    "architect": {
        "reasoning_effort": "high",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
    },
}
SAMPLING["coder"] = SAMPLING["architect"]
SAMPLING["orchestrator"] = SAMPLING["architect"]


def sampling_for(role: str) -> dict[str, Any]:
    return dict(SAMPLING.get((role or "worker").lower(), SAMPLING["worker"]))


class Router:
    """Capacity-aware routing with a reserved orchestrator slot."""

    def __init__(
        self,
        capacity: Any,
        *,
        model: str = "Qwen4-35B-A3B",
        orchestrator_reserve: int = 1,
    ) -> None:
        self.capacity = capacity
        self.model = model
        self.safe_max_concurrent_subagents = safe_slots(capacity)
        self.worker_slots = max(1, self.safe_max_concurrent_subagents)
        self.orchestrator_reserve = max(1, int(orchestrator_reserve))
        # The exact semaphore the report allows; workers queue here.
        self.semaphore = asyncio.Semaphore(self.worker_slots)
        # Separate reserved capacity: the orchestrator bypasses worker backlog.
        self.orchestrator_semaphore = asyncio.Semaphore(self.orchestrator_reserve)

    def _is_orchestrator(self, role: str) -> bool:
        return (role or "").strip().lower() == "orchestrator"

    @asynccontextmanager
    async def acquire(self, role: str = "worker") -> AsyncIterator[None]:
        semaphore = self.orchestrator_semaphore if self._is_orchestrator(role) else self.semaphore
        async with semaphore:
            yield

    async def run(self, role: str, messages: list[dict], fn: Callable[[dict], Any]):
        """Acquire the right slot, build the payload, then call ``fn``."""
        async with self.acquire(role):
            payload = self.route(role, messages)
            result = fn(payload)
            if asyncio.iscoroutine(result):
                result = await result
            return result

    def route(self, role: str, messages: Iterable[dict]) -> dict[str, Any]:
        """Build the request payload with role-specific sampling."""
        normalized = (role or "worker").strip().lower()
        params = sampling_for(normalized)
        payload: dict[str, Any] = {
            "model": self.model,
            "role": normalized,
            "messages": list(messages),
        }
        payload.update(params)
        return payload


@dataclass(frozen=True)
class Compaction:
    """Optional structured form; :meth:`Compactor.compact` returns a tuple."""

    checkpoint: str
    kept_messages: list[dict]
    dropped_tokens: int


def _content(message: dict) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def _clip_to_tokens(text: str, max_tokens: int, counter: TokenCounter) -> str:
    if max_tokens <= 0 or not text:
        return ""
    if counter(text) <= max_tokens:
        return text
    # Binary search the longest prefix that fits; deterministic and pure.
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if counter(text[:mid]) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    return text[:low]


def _default_summary(transcript: str, max_tokens: int, counter: TokenCounter) -> str:
    """Deterministic, lossless-ish extract: role lines, clipped to budget."""
    lines = []
    for line in transcript.splitlines():
        role, sep, body = line.partition(": ")
        if not sep:
            lines.append(line)
            continue
        # Keep the instruction part; trim long payloads so many messages fit.
        body = body.strip().replace("\n", " ")
        lines.append(f"- {role}: {body[:400]}")
    text = "\n".join(lines) or "(empty transcript)"
    return _clip_to_tokens(text, max_tokens, counter)


class Compactor:
    """Split a window into checkpoint + verbatim tail at 80% capacity."""

    def __init__(
        self,
        active_max_model_len: int,
        *,
        token_counter: TokenCounter = estimate_tokens,
        checkpoint_max_tokens: int = CHECKPOINT_MAX_TOKENS,
        threshold_fraction: float = THRESHOLD_FRACTION,
        summarize_fraction: float = SUMMARIZE_FRACTION,
        keep_fraction: float = KEEP_FRACTION,
        summarizer: Optional[Callable[[str, int], str]] = None,
    ) -> None:
        if int(active_max_model_len) <= 0:
            raise ValueError("active_max_model_len must be positive")
        self.active_max_model_len = int(active_max_model_len)
        self.token_counter = token_counter
        self.checkpoint_max_tokens = int(checkpoint_max_tokens)
        self.threshold_fraction = float(threshold_fraction)
        self.summarize_fraction = float(summarize_fraction)
        self.keep_fraction = float(keep_fraction)
        self.summarizer = summarizer

    @property
    def threshold(self) -> int:
        return int(self.threshold_fraction * self.active_max_model_len)

    def tokens(self, messages: Iterable[dict]) -> int:
        return sum(self.token_counter(_content(message)) for message in messages)

    def should_compact(self, tokens: Optional[int] = None) -> bool:
        if tokens is None:
            return False
        return int(tokens) >= self.threshold

    def compact(
        self,
        messages: Iterable[dict],
        active_max_model_len: Optional[int] = None,
    ) -> tuple[str, list[dict], int]:
        """Return ``(checkpoint, kept_messages, dropped_tokens)``."""
        messages = list(messages)
        limit = int(active_max_model_len or self.active_max_model_len)
        threshold = int(self.threshold_fraction * limit)
        tokens = [self.token_counter(_content(message)) for message in messages]
        total = sum(tokens)

        if total < threshold or self.keep_fraction <= 0:
            return "", list(messages), 0

        keep_target = max(1, math.ceil(total * self.keep_fraction))
        kept_start = len(messages)
        kept_acc = 0
        while kept_start > 0 and kept_acc < keep_target:
            kept_start -= 1
            kept_acc += tokens[kept_start]
        kept_messages = list(messages[kept_start:])
        kept_tokens = sum(tokens[kept_start:])

        summarize_target = max(0, math.floor(total * self.summarize_fraction))
        summarized_end = 0
        summarized_acc = 0
        while summarized_end < kept_start and summarized_acc < summarize_target:
            summarized_acc += tokens[summarized_end]
            summarized_end += 1
        summarized = messages[:summarized_end]

        transcript = "\n".join(
            f"{message.get('role', 'user')}: {_content(message)}"
            for message in summarized
        )
        wrapper_tokens = self.token_counter("<state_checkpoint>\n\n</state_checkpoint>")
        budget = max(0, self.checkpoint_max_tokens - wrapper_tokens)
        if self.summarizer is not None:
            body = self.summarizer(transcript, budget)
            body = _clip_to_tokens(body, budget, self.token_counter)
        else:
            body = _default_summary(transcript, budget, self.token_counter)
        checkpoint = f"<state_checkpoint>\n{body}\n</state_checkpoint>"

        dropped_tokens = max(0, total - kept_tokens)
        return checkpoint, kept_messages, dropped_tokens


_SAFE_UUID = re.compile(r"[^0-9A-Za-z._-]")


def truncate_tool_output(
    text: str,
    max_tokens: int = 4000,
    head_lines: int = 50,
    tail_lines: int = 50,
    uuid: Optional[str] = None,
    *,
    directory: str | os.PathLike = "/tmp",
    token_counter: TokenCounter = estimate_tokens,
) -> dict[str, Any]:
    """Write the full tool output to disk and return a head+tail digest.

    The file name is ``tool_out_<uuid>.txt`` under ``directory`` (``/tmp`` by
    default).  The digest records bytes, estimated tokens, and how many middle
    lines were omitted so a caller can decide whether to fetch the file.
    """
    raw = text or ""
    encoded = raw.encode("utf-8")
    tokens = token_counter(raw)
    lines = raw.splitlines()

    if tokens <= int(max_tokens) or len(lines) <= head_lines + tail_lines:
        return {
            "truncated": False,
            "text": raw,
            "head": raw,
            "tail": "",
            "path": None,
            "bytes": len(encoded),
            "tokens": tokens,
            "omitted_lines": 0,
        }

    uid = _SAFE_UUID.sub("_", str(uuid or uuidlib.uuid4().hex))[:64] or uuidlib.uuid4().hex
    target = Path(directory) / f"tool_out_{uid}.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(raw, encoding="utf-8")

    head = "\n".join(lines[:head_lines])
    tail = "\n".join(lines[-tail_lines:])
    omitted = max(0, len(lines) - head_lines - tail_lines)
    digest = TOOL_OUTPUT_TEMPLATE.format(
        tokens=tokens,
        bytes=len(encoded),
        head_lines=head_lines,
        tail_lines=tail_lines,
        head=head,
        tail=tail,
        omitted_lines=omitted,
        path=target,
    )
    return {
        "truncated": True,
        "text": digest,
        "head": head,
        "tail": tail,
        "path": str(target),
        "bytes": len(encoded),
        "tokens": tokens,
        "omitted_lines": omitted,
    }


__all__ = [
    "CHECKPOINT_MAX_TOKENS",
    "COMPACTION_PROMPT",
    "Compaction",
    "Compactor",
    "Router",
    "TOOL_OUTPUT_TEMPLATE",
    "estimate_tokens",
    "sampling_for",
    "truncate_tool_output",
]
