"""Cascade state-machine tests: no GPU, no network, no real CLI."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from neon.provision import (
    Cascade,
    Tier,
    TIERS,
    classify_error,
    mmss,
    read_active_tier,
)


class Proc:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class FakeRunner:
    """Deterministic stand-in for ``subprocess.run``."""

    def __init__(
        self,
        create_results=None,
        *,
        session: str = "qwen4-cascade",
        preexisting: bool = False,
        assign_on_create: bool = False,
        create_delay: float = 0.0,
    ):
        self.create_results = list(create_results or [Proc(0, "created")])
        self.session = session
        self.preexisting = preexisting
        self.assign_on_create = assign_on_create
        self.create_delay = create_delay
        self.created = False
        self.create_count = 0
        self.calls: list[list[str]] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def __call__(self, argv):
        argv = list(argv)
        self.calls.append(argv)
        if len(argv) > 1 and argv[1] == "sessions":
            present = self.preexisting or (self.created and self.assign_on_create)
            return Proc(0, stdout=f"{self.session}\n" if present else "")
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.create_count += 1
        try:
            if self.create_delay:
                time.sleep(self.create_delay)
            result = self.create_results[min(self.create_count - 1, len(self.create_results) - 1)]
            if self.assign_on_create:
                self.created = True
            return result
        finally:
            with self._lock:
                self.active -= 1


def _cascade(tmp_path, runner, **kwargs):
    kwargs.setdefault("clock", lambda: 0.0)
    kwargs.setdefault("sleep", lambda _s: None)
    kwargs.setdefault("jitter", lambda: 0.0)
    kwargs.setdefault("logger", lambda _line: None)
    return Cascade(session="qwen4-cascade", state_dir=tmp_path, runner=runner, **kwargs)


def test_503_is_transient_and_keeps_retrying(tmp_path):
    runner = FakeRunner(
        [Proc(1, stderr="ColabRequestError: POST ... -> 503 Service Unavailable")] * 2
        + [Proc(0, stdout="assigned")]
    )
    cascade = _cascade(tmp_path, runner, tiers=(TIERS[0],))
    result = cascade.run()

    assert result.success is True
    assert result.tier == "G4"
    assert result.created is True
    assert result.attempts == 3
    assert runner.create_count == 3
    assert any("503" in message for message in cascade.messages)
    assert classify_error("503 Service Unavailable") == "transient"
    assert classify_error("429 quota exhausted") == "transient"


def test_permanent_account_error_aborts_that_level_immediately(tmp_path):
    runner = FakeRunner([Proc(1, stderr="not entitled: requires Colab Pro")])
    cascade = _cascade(tmp_path, runner)
    result = cascade.run()

    assert result.success is False
    assert runner.create_count == len(TIERS)  # one attempt per rung, no retries
    assert result.attempts == len(TIERS)
    assert classify_error("permission denied") == "permanent"
    assert classify_error("not available for your account") == "permanent"
    # Every log line names the level and the fixed budget format.
    assert any("[NIVEL 1: G4 | Transcurrido: 00:00 / 60:00 | intento 1" in m for m in cascade.messages)


def test_anti_zombie_adopts_session_after_failed_create(tmp_path):
    runner = FakeRunner(
        [Proc(1, stderr="timeout")],
        assign_on_create=True,  # the VM was assigned despite the client failure
    )
    cascade = _cascade(tmp_path, runner, tiers=(TIERS[0],))
    result = cascade.run()

    assert result.success is True
    assert result.created is False
    assert runner.create_count == 1  # exactly one create, never a second
    state = json.loads((tmp_path / "active_tier.json").read_text())
    assert state["tier"] == "G4"
    assert state["session"] == "qwen4-cascade"


def test_preexisting_session_is_adopted_without_creating(tmp_path):
    runner = FakeRunner(preexisting=True)
    cascade = _cascade(tmp_path, runner)
    result = cascade.run()

    assert result.success is True
    assert result.created is False
    assert runner.create_count == 0


def test_budget_exhaustion_tries_next_tier_then_fails_cleanly(tmp_path):
    clock = [0.0]

    def tick(step: float = 90.0):
        clock[0] += step
        return clock[0]

    runner = FakeRunner([Proc(1, stderr="503 Service Unavailable")])  # always transient
    cascade = _cascade(
        tmp_path,
        runner,
        clock=lambda: tick(),
        max_attempts_per_tier=2,
    )
    result = cascade.run()

    assert result.success is False
    assert result.tier is None
    assert result.attempts == 2 * len(TIERS)
    assert runner.create_count == result.attempts
    state = read_active_tier(tmp_path)
    assert state["success"] is False
    assert state["tier"] is None


def test_jitter_delay_is_always_between_35_and_50_seconds(tmp_path):
    # No injected jitter: exercise the real uniform(5, 15) source.
    cascade = Cascade(
        session="qwen4-cascade",
        state_dir=tmp_path,
        runner=FakeRunner(),
        logger=lambda _line: None,
    )
    samples = [cascade.delay() for _ in range(2000)]
    assert min(samples) >= 35.0
    assert max(samples) <= 50.0
    assert len({round(value, 3) for value in samples[:50]}) > 1  # actual jitter


def test_two_concurrent_attempts_never_create_two_vms(tmp_path):
    runner = FakeRunner(
        [Proc(0, "assigned")],
        assign_on_create=True,
        create_delay=0.05,
    )
    cascade = _cascade(tmp_path, runner, tiers=(TIERS[0],))

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(cascade.attempt_once, TIERS[0]) for _ in range(2)]
        outcomes = [future.result(timeout=5) for future in futures]

    assert runner.max_active == 1
    assert runner.create_count == 1
    created = [o for o in outcomes if o.kind == "created"]
    adopted = [o for o in outcomes if o.kind == "adopted"]
    assert len(created) <= 1
    assert len(created) + len(adopted) == 2
    assert all(outcome.ok for outcome in outcomes)


def test_tier_dataclass_normalizes_argv_and_mmss():
    tier = Tier("X", ["--gpu", "L4"], 3600)
    assert tier.argv == ("--gpu", "L4")
    assert mmss(3600) == "60:00"
    assert mmss(65) == "01:05"
