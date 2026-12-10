"""Router, asymmetric sampling, compaction and tool-output truncation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from neon.router import (
    Compactor,
    Router,
    estimate_tokens,
    truncate_tool_output,
)


def test_semaphore_comes_from_the_capacity_report():
    capacity = SimpleNamespace(safe_max_concurrent_subagents=3)
    router = Router(capacity)
    assert router.safe_max_concurrent_subagents == 3
    assert router.semaphore._value == 3
    assert router.orchestrator_semaphore._value == 1


def test_worker_slots_queue_when_full():
    async def scenario():
        router = Router(SimpleNamespace(safe_max_concurrent_subagents=1))
        await router.semaphore.acquire()
        started = asyncio.Event()
        done = asyncio.Event()

        async def worker():
            started.set()
            async with router.acquire("worker"):
                done.set()

        task = asyncio.create_task(worker())
        await started.wait()
        await asyncio.sleep(0.02)
        assert not done.is_set()
        router.semaphore.release()
        await asyncio.wait_for(done.wait(), timeout=1.0)
        await task

    asyncio.run(scenario())


def test_orchestrator_bypasses_a_full_worker_queue():
    async def scenario():
        router = Router(SimpleNamespace(safe_max_concurrent_subagents=1))
        await router.semaphore.acquire()  # all worker capacity is busy
        cm = router.acquire("orchestrator")
        await asyncio.wait_for(cm.__aenter__(), timeout=0.2)
        try:
            assert router.orchestrator_semaphore._value == 0
        finally:
            await cm.__aexit__(None, None, None)
        router.semaphore.release()

    asyncio.run(scenario())


def test_sampling_is_asymmetric():
    router = Router(SimpleNamespace(safe_max_concurrent_subagents=4))
    worker = router.route("worker", [{"role": "user", "content": "go"}])
    assert worker["reasoning_effort"] == "low"
    assert worker["reasoning_effort_fallback"] == "none"
    assert worker["temperature"] == 0.7
    assert worker["top_p"] == 0.8
    assert worker["top_k"] == 20
    assert worker["presence_penalty"] == 1.5

    architect = router.route("architect", [{"role": "user", "content": "design"}])
    assert architect["reasoning_effort"] == "high"
    assert architect["temperature"] == 1.0
    assert architect["top_p"] == 0.95
    assert architect["top_k"] == 20
    assert architect["min_p"] == 0

    coder = router.route("coder", [{"role": "user", "content": "patch"}])
    assert coder["reasoning_effort"] == "high"
    assert coder["min_p"] == 0


def test_compaction_triggers_at_exactly_80_percent():
    counter = lambda text: len(text)  # noqa: E731 - one token per character
    compactor = Compactor(100, token_counter=counter)
    assert compactor.threshold == 80
    assert compactor.should_compact(80) is True
    assert compactor.should_compact(79) is False

    just_under = [{"role": "user", "content": "x" * 79}]
    checkpoint, kept, dropped = compactor.compact(just_under)
    assert checkpoint == ""
    assert kept == just_under
    assert dropped == 0

    messages = [
        {"role": "system", "content": "x" * 30},
        {"role": "user", "content": "x" * 20},
        {"role": "assistant", "content": "x" * 20},
        {"role": "user", "content": "x" * 10},
    ]
    assert compactor.tokens(messages) == 80
    checkpoint, kept, dropped = compactor.compact(messages)
    assert checkpoint.startswith("<state_checkpoint>")
    assert checkpoint.endswith("</state_checkpoint>")
    assert kept == messages[-2:]  # newest 20% (>= 16 tokens) verbatim
    assert dropped == 80 - sum(counter(m["content"]) for m in kept)
    assert counter(checkpoint) <= compactor.checkpoint_max_tokens


def test_checkpoint_is_capped_at_15k_tokens():
    compactor = Compactor(30_000, token_counter=estimate_tokens)
    messages = [
        {"role": "user", "content": f"{index}: " + "word " * 2000}
        for index in range(20)
    ]
    checkpoint, kept, dropped = compactor.compact(messages)
    assert checkpoint.startswith("<state_checkpoint>")
    assert estimate_tokens(checkpoint) <= 15_000
    assert dropped > 0
    assert len(kept) < len(messages)


def test_truncate_tool_output_writes_head_tail_and_records_bytes(tmp_path):
    lines = [f"line {n}: " + "payload" * 8 for n in range(120)]
    text = "\n".join(lines)
    result = truncate_tool_output(
        text,
        max_tokens=100,
        head_lines=50,
        tail_lines=50,
        uuid="abc-123",
        directory=tmp_path,
    )
    assert result["truncated"] is True
    assert result["path"] is not None
    path = Path(result["path"])
    assert path.name == "tool_out_abc-123.txt"
    assert path.exists()
    assert path.read_text(encoding="utf-8") == text
    assert result["bytes"] == len(text.encode("utf-8")) == path.stat().st_size
    assert result["tokens"] > 100

    head = result["head"].splitlines()
    tail = result["tail"].splitlines()
    assert head[0] == lines[0]
    assert head[-1] == lines[49]
    assert tail[-1] == lines[-1]
    assert len(head) == len(tail) == 50
    assert str(path) in result["text"]
    assert result["omitted_lines"] == 20


def test_truncate_falls_back_to_inline_when_small(tmp_path):
    small = "ok"
    result = truncate_tool_output(small, max_tokens=4000, directory=tmp_path)
    assert result["truncated"] is False
    assert result["path"] is None
    assert result["text"] == small
    assert result["bytes"] == 2
    assert result["tokens"] == 1
