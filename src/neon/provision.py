"""Idempotent ``colab new`` cascade with an anti-zombie session guard.

Facts this module encodes (verified against ``google-colab-cli`` 0.8.0):

* There is no ``colab list`` and no ``colab --version``; the session list is
  ``colab sessions`` and a VM is created with
  ``colab new -s <name> --gpu <T4|L4|G4|A100|H100> [--high-mem]``.
* Capacity exhaustion surfaces as HTTP **503** (``Failed to issue request POST
  .../tun/m/assign?...``) and creates **no** VM.  ``429``/quota/exhausted are
  transient; entitlement errors are permanent for the account.
* A network timeout can fail *after* the VM was assigned.  Therefore every
  attempt is preceded by ``colab sessions`` (never create over an existing
  VM) and every failed attempt is followed by one more ``colab sessions``
  check that adopts the VM if it appeared.

The state machine is pure: all I/O goes through an injectable ``runner``,
``sleep``, ``clock`` and ``logger`` so tests never touch the CLI or the
network.  ``active_tier.json`` records the winning rung.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from . import home

#: Base retry delay; jitter adds ``uniform(JITTER_MIN, JITTER_MAX)``.
BASE_DELAY_S = 35.0
JITTER_MIN_S = 5.0
JITTER_MAX_S = 15.0

#: Account/entitlement errors cannot be fixed by retrying this level.
PERMANENT_ERROR_RE = re.compile(
    r"not entitled|permission denied|not available for your|requires colab pro|"
    r"please upgrade",
    re.IGNORECASE,
)

#: Capacity / rate-limit errors mean "try again in a few seconds".
TRANSIENT_ERROR_RE = re.compile(
    r"\b503\b|service unavailable|\b429\b|quota|exhausted",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Tier:
    """One cascade rung: the GPU flags plus its own wall-clock budget."""

    name: str
    argv: tuple[str, ...]
    budget_s: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "argv", tuple(self.argv))
        object.__setattr__(self, "budget_s", int(self.budget_s))

    def to_dict(self) -> dict:
        return {"name": self.name, "argv": list(self.argv), "budget_s": self.budget_s}


#: Ordered cascade.  G4 (RTX PRO 6000, 96 GB) is eligible on this account and
#: cheaper per CU than an A100; the 80 GB A100 high-mem rung follows; the
#: 40 GB A100 is the last resort with a shorter budget so a stuck queue does
#: not burn the whole hour.
TIERS: tuple[Tier, ...] = (
    Tier("G4", ("--gpu", "G4"), 3600),
    Tier("A100_80", ("--gpu", "A100", "--high-mem"), 3600),
    Tier("A100_40", ("--gpu", "A100"), 1800),
)

TERMINAL_KINDS = ("created", "adopted")


@dataclass
class Attempt:
    """Outcome of exactly one ``colab new`` (or one adoption check)."""

    ok: bool
    kind: str  # created | adopted | transient | permanent | unknown
    error: str = ""
    session_present: bool = False
    argv: tuple[str, ...] = ()
    returncode: Optional[int] = None


@dataclass
class CascadeResult:
    success: bool
    tier: Optional[str]
    session: str
    attempts: int
    elapsed_s: float
    error: Optional[str] = None
    created: bool = False

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "tier": self.tier,
            "session": self.session,
            "attempts": self.attempts,
            "elapsed_s": round(float(self.elapsed_s), 1),
            "error": self.error,
            "created": self.created,
        }


@dataclass
class _Proc:
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""


def classify_error(text: str) -> str:
    """Map CLI output to ``permanent`` / ``transient`` / ``unknown``."""
    if PERMANENT_ERROR_RE.search(text or ""):
        return "permanent"
    if TRANSIENT_ERROR_RE.search(text or ""):
        return "transient"
    return "unknown"


def _text(proc: object) -> str:
    """Coerce a CompletedProcess, tuple, or plain string to searchable text."""
    if proc is None:
        return ""
    if isinstance(proc, str):
        return proc
    stdout = getattr(proc, "stdout", "") or ""
    stderr = getattr(proc, "stderr", "") or ""
    if not stdout and not stderr and isinstance(proc, (tuple, list)):
        return " ".join(str(part) for part in proc)
    return f"{stdout}\n{stderr}".strip()


def _returncode(proc: object) -> int:
    if proc is None:
        return 1
    rc = getattr(proc, "returncode", None)
    if rc is None and isinstance(proc, (tuple, list)) and proc:
        rc = proc[0]
    try:
        return int(rc)
    except (TypeError, ValueError):
        return 1


def mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def default_runner(argv: Sequence[str], *, timeout: float = 180.0):
    """Run the real CLI (never used by tests)."""
    return subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def read_active_tier(state_dir: Optional[Path] = None) -> dict:
    path = (Path(state_dir) if state_dir else home()) / "active_tier.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class Cascade:
    """Try the tiers in order, never creating two sessions.

    Parameters are injectable on purpose: ``runner(argv)`` must behave like
    ``subprocess.run`` (``returncode``/``stdout``/``stderr``), ``sleep`` and
    ``clock`` let tests run instantly.
    """

    def __init__(
        self,
        session: str = "qwen4-cascade",
        *,
        tiers: Optional[Sequence[Tier]] = None,
        state_dir: Optional[Path] = None,
        cli: str = "colab",
        runner: Optional[Callable[[Sequence[str]], object]] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        jitter: Optional[Callable[[], float]] = None,
        logger: Optional[Callable[[str], None]] = print,
        max_attempts_per_tier: Optional[int] = None,
    ) -> None:
        if not session or not session.strip():
            raise ValueError("session name must be non-empty")
        self.session = session.strip()
        self.tiers = tuple(tiers or TIERS)
        self.state_dir = Path(state_dir) if state_dir else home()
        self.cli = cli
        self._runner = runner or default_runner
        self._sleep = sleep
        self._clock = clock
        self._jitter = jitter or (lambda: random.uniform(JITTER_MIN_S, JITTER_MAX_S))
        self._logger = logger
        self.max_attempts_per_tier = max_attempts_per_tier
        # Serializes create + session re-check so two callers can never both
        # pass the anti-zombie check and issue two ``colab new`` calls.
        self._create_lock = threading.Lock()
        self.messages: list[str] = []
        self.total_attempts = 0

    # -- observable behaviour --------------------------------------------- #
    def delay(self) -> float:
        """Sleep before the next attempt: ``35 + uniform(5, 15)`` -> 35..50 s."""
        return BASE_DELAY_S + float(self._jitter())

    def _log(self, line: str) -> None:
        self.messages.append(line)
        if self._logger:
            self._logger(line)

    def log_attempt(
        self, level: int, tier: Tier, tier_elapsed: float, attempt_no: int, error: str
    ) -> str:
        line = (
            f"[NIVEL {level}: {tier.name} | Transcurrido: {mmss(tier_elapsed)} / "
            f"{mmss(tier.budget_s)} | intento {attempt_no} | Error: {error or '-'}]"
        )
        self._log(line)
        return line

    # -- session discovery ------------------------------------------------- #
    def sessions(self) -> str:
        """``colab sessions`` output; a failure degrades to "unknown"."""
        try:
            return _text(self._runner([self.cli, "sessions"]))
        except Exception:  # noqa: BLE001 - a probe must never abort the cascade
            return ""

    def session_exists(self, text: Optional[str] = None) -> bool:
        if text is None:
            text = self.sessions()
        if not text:
            return False
        pattern = re.compile(
            rf"(?<![\w.-]){re.escape(self.session)}(?![\w.-])"
        )
        return any(pattern.search(line) for line in text.splitlines())

    # -- one attempt ------------------------------------------------------- #
    def create_argv(self, tier: Tier) -> list[str]:
        return [self.cli, "new", "-s", self.session, *tier.argv]

    def attempt_once(self, tier: Tier) -> Attempt:
        """Pre-check sessions, create if absent, re-check after any failure."""
        if self.session_exists():
            return Attempt(
                ok=True,
                kind="adopted",
                session_present=True,
                argv=tuple(self.create_argv(tier)),
            )

        with self._create_lock:
            # Re-check inside the lock: another attempt may have just created
            # (or been assigned) the VM while we waited.
            if self.session_exists():
                return Attempt(
                    ok=True,
                    kind="adopted",
                    session_present=True,
                    argv=tuple(self.create_argv(tier)),
                )

            argv = self.create_argv(tier)
            try:
                proc = self._runner(argv)
            except Exception as exc:  # noqa: BLE001 - timeout/network is transient
                proc = None
                error = f"{type(exc).__name__}: {exc}"
            else:
                error = _text(proc).strip()
            rc = _returncode(proc)

        if rc == 0 and proc is not None:
            return Attempt(
                ok=True,
                kind="created",
                error=error,
                session_present=True,
                argv=tuple(argv),
                returncode=rc,
            )

        # Failure can be a network timeout *after* the VM was assigned.
        if self.session_exists():
            return Attempt(
                ok=True,
                kind="adopted",
                error=error,
                session_present=True,
                argv=tuple(argv),
                returncode=rc,
            )

        kind = classify_error(error)
        return Attempt(
            ok=False,
            kind=kind,
            error=error,
            argv=tuple(argv),
            returncode=rc,
        )

    # -- the loop ---------------------------------------------------------- #
    def run(self) -> CascadeResult:
        started = self._clock()
        self.messages = []
        self.total_attempts = 0

        # Idempotent re-entry: an existing session is success, not a new VM.
        if self.session_exists():
            previous = read_active_tier(self.state_dir)
            tier = previous.get("tier") if previous.get("success") else None
            result = CascadeResult(
                success=True,
                tier=tier or "existing",
                session=self.session,
                attempts=0,
                elapsed_s=max(0.0, self._clock() - started),
                created=False,
            )
            self._write_active(tier=result.tier, created_at=previous.get("created_at"), result=result)
            return result

        last_error = ""
        for level, tier in enumerate(self.tiers, 1):
            tier_start = self._clock()
            attempts_here = 0

            while True:
                if self.max_attempts_per_tier and attempts_here >= self.max_attempts_per_tier:
                    break
                if self._clock() - tier_start >= tier.budget_s:
                    break

                attempts_here += 1
                self.total_attempts += 1
                attempt = self.attempt_once(tier)
                elapsed_here = self._clock() - tier_start
                error = attempt.error
                if attempt.ok:
                    error = ""
                self.log_attempt(level, tier, elapsed_here, attempts_here, error)

                if attempt.ok:
                    result = CascadeResult(
                        success=True,
                        tier=tier.name,
                        session=self.session,
                        attempts=self.total_attempts,
                        elapsed_s=max(0.0, self._clock() - started),
                        error=None,
                        created=(attempt.kind == "created"),
                    )
                    self._write_active(
                        tier=tier.name,
                        created_at=datetime.now(timezone.utc).isoformat(),
                        result=result,
                    )
                    return result

                last_error = error

                # Permanent account problem: stop hammering this rung.
                if attempt.kind == "permanent":
                    break

                delay = self.delay()
                if self.max_attempts_per_tier and attempts_here >= self.max_attempts_per_tier:
                    break
                if self._clock() - tier_start + delay >= tier.budget_s:
                    break
                self._sleep(delay)

        result = CascadeResult(
            success=False,
            tier=None,
            session=self.session,
            attempts=self.total_attempts,
            elapsed_s=max(0.0, self._clock() - started),
            error=last_error or "all tiers exhausted",
            created=False,
        )
        self._write_active(tier=None, created_at=None, result=result)
        return result

    # -- persistence ------------------------------------------------------- #
    def active_path(self) -> Path:
        return self.state_dir / "active_tier.json"

    def _write_active(
        self, *, tier: Optional[str], created_at: Optional[str], result: CascadeResult
    ) -> None:
        payload = {
            "tier": tier,
            "session": self.session,
            "created_at": created_at or datetime.now(timezone.utc).isoformat(),
            "attempts": int(result.attempts),
            "elapsed_s": round(float(result.elapsed_s), 1),
            "success": bool(result.success),
        }
        path = self.active_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            tmp.replace(path)
        except OSError:
            # Persisting state is best-effort; never hide a created VM because
            # the filesystem was read-only.
            pass
