"""Resumable job runner: append-only manifest + atomic completion markers.

Guarantees:
  * a job counts as done only after a marker file is atomically renamed into
    place (temp file + ``os.replace``), so a killed VM never half-completes it;
  * re-running skips completed items and resumes the rest;
  * concurrent workers claim items with ``O_CREAT|O_EXCL`` claim files and
    staleness is bounded by a TTL, so two processes do not both run a slot;
  * one failing item never stops the run.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from . import home as neon_home

DEFAULT_CLAIM_TTL = 6 * 3600  # seconds; rebuilding a 12h Colab VM restarts stale work


@dataclass
class Job:
    id: str
    kind: str
    key: str = ""
    meta: dict = field(default_factory=dict)
    created: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Summary:
    total: int = 0
    done: int = 0
    failed: int = 0
    skipped: int = 0
    pending: int = 0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["seconds"] = round(float(self.seconds), 2)
        return data


class JobRunner:
    """State lives under ``$NEON_HOME/jobs/<name>``."""

    def __init__(
        self,
        home: Optional[Path] = None,
        name: str = "default",
        retries: int = 0,
    ) -> None:
        self.root = Path(home or neon_home()) / "jobs" / name
        self.manifest = self.root / "manifest.jsonl"
        self.markers = self.root / "markers"
        self.claims = self.root / "claims"
        self.work = self.root / "work"
        self.retries = max(0, int(retries))
        for directory in (self.root, self.markers, self.claims, self.work):
            directory.mkdir(parents=True, exist_ok=True)

    # -- manifest --------------------------------------------------------- #
    @contextmanager
    def _lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        lock_path = self.root / "manifest.lock"
        with open(lock_path, "a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def append(self, record: dict) -> None:
        record = dict(record)
        record.setdefault("ts", round(time.time(), 3))
        line = json.dumps(record, sort_keys=True) + "\n"
        with self._lock():
            with open(self.manifest, "a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())

    def records(self) -> list[dict]:
        if not self.manifest.exists():
            return []
        with self._lock():
            try:
                text = self.manifest.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return []
        out: list[dict] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue  # a killed process can leave a torn final line
            if isinstance(parsed, dict):
                out.append(parsed)
        return out

    def load(self) -> dict[str, Job]:
        jobs: dict[str, Job] = {}
        for record in self.records():
            if record.get("event") != "job":
                continue
            stub = record.get("id")
            if not stub:
                continue
            jobs[stub] = Job(
                id=stub,
                kind=record.get("kind", "job"),
                key=record.get("key", ""),
                meta=record.get("meta") or {},
                created=float(record.get("created") or record.get("ts") or 0.0),
            )
        return jobs

    # -- jobs ------------------------------------------------------------- #
    def add(
        self,
        kind: str,
        key: Optional[str] = None,
        *,
        id: Optional[str] = None,
        meta: Optional[dict] = None,
        dedupe: bool = True,
    ) -> Job:
        meta = dict(meta or {})
        if id is None:
            fingerprint = json.dumps(
                {"kind": kind, "key": key, "meta": meta}, sort_keys=True
            )
            digest = hashlib.sha1(fingerprint.encode("utf-8")).hexdigest()[:16]
            id = f"{kind}-{digest}"
        existing = self.load()
        if dedupe and id in existing:
            return existing[id]
        job = Job(id=id, kind=kind, key=key or "", meta=meta)
        self.append(
            {
                "event": "job",
                "id": job.id,
                "kind": job.kind,
                "key": job.key,
                "meta": job.meta,
                "created": job.created,
            }
        )
        return job

    # -- markers ---------------------------------------------------------- #
    def marker(self, job_id: str) -> Path:
        return self.markers / f"{job_id}.done.json"

    def failure_marker(self, job_id: str) -> Path:
        return self.markers / f"{job_id}.failed.json"

    def _atomic_json(self, path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def is_done(self, job_id: str) -> bool:
        path = self.marker(job_id)
        if not path.exists():
            return False
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return True

    def attempts(self, job_id: str) -> int:
        path = self.failure_marker(job_id)
        if not path.exists():
            return 0
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return max(1, int(data.get("attempts", 1)))
        except (OSError, ValueError, TypeError):
            return 1

    def mark_done(self, job: Job, result: Any = None, seconds: Optional[float] = None) -> None:
        payload = {
            "id": job.id,
            "kind": job.kind,
            "key": job.key,
            "result": result,
            "seconds": round(seconds, 3) if seconds is not None else None,
            "ts": round(time.time(), 3),
        }
        self._atomic_json(self.marker(job.id), payload)
        self._unlink(self.failure_marker(job.id))
        self.append(
            {"event": "done", "id": job.id, "result": result, "seconds": seconds}
        )

    def record_failure(self, job: Job, error: BaseException, attempts: int) -> None:
        payload = {
            "id": job.id,
            "kind": job.kind,
            "error": str(error)[:2000],
            "attempts": int(attempts),
            "ts": round(time.time(), 3),
        }
        self._atomic_json(self.failure_marker(job.id), payload)
        self.append(
            {"event": "failed", "id": job.id, "error": str(error)[:2000], "attempts": attempts}
        )

    @staticmethod
    def _unlink(path: Path) -> None:
        try:
            path.unlink()
        except OSError:
            pass

    # -- claims ----------------------------------------------------------- #
    def claim(self, job_id: str, ttl: float = DEFAULT_CLAIM_TTL) -> bool:
        path = self.claims / f"{job_id}.claim"
        for _ in range(2):
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                try:
                    age = time.time() - path.stat().st_mtime
                except OSError:
                    age = ttl + 1
                if age < ttl:
                    return False
                try:
                    path.unlink()
                except OSError:
                    return False
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"pid": os.getpid(), "ts": time.time()}, handle)
            return True
        return False

    def release_claim(self, job_id: str) -> None:
        self._unlink(self.claims / f"{job_id}.claim")

    def is_claimed(self, job_id: str, ttl: float = DEFAULT_CLAIM_TTL) -> bool:
        path = self.claims / f"{job_id}.claim"
        try:
            return path.exists() and (time.time() - path.stat().st_mtime) < ttl
        except OSError:
            return False

    # -- execution -------------------------------------------------------- #
    def pending(self, retries: Optional[int] = None, limit: Optional[int] = None) -> list[Job]:
        retries = self.retries if retries is None else max(0, int(retries))
        out: list[Job] = []
        for job_id, job in sorted(self.load().items(), key=lambda pair: pair[1].created):
            if self.is_done(job_id):
                continue
            if self.attempts(job_id) >= retries + 1:
                continue
            if self.is_claimed(job_id):
                continue
            out.append(job)
            if limit is not None and len(out) >= limit:
                break
        return out

    def run(
        self,
        handler: Callable[[Job], Any],
        *,
        limit: Optional[int] = None,
        retries: Optional[int] = None,
        on_event: Optional[Callable[[str, Job, Any], None]] = None,
    ) -> Summary:
        started = time.time()
        jobs = self.load()
        done = failed = skipped = 0
        for job in self.pending(retries=retries, limit=limit):
            if not self.claim(job.id):
                skipped += 1
                continue
            item_started = time.time()
            try:
                result = handler(job)
                self.mark_done(
                    job,
                    result if isinstance(result, dict) else {"value": result},
                    round(time.time() - item_started, 3),
                )
                done += 1
                if on_event:
                    on_event("done", job, result)
            except Exception as exc:  # noqa: BLE001 - per-item isolation is the point
                attempts = self.attempts(job.id) + 1
                self.record_failure(job, exc, attempts)
                failed += 1
                if on_event:
                    on_event("failed", job, exc)
            finally:
                self.release_claim(job.id)

        remaining = self.pending(retries=retries)
        summary = Summary(
            total=len(jobs),
            done=done,
            failed=failed,
            skipped=skipped,
            pending=len(remaining),
            seconds=round(time.time() - started, 2),
        )
        self.append({"event": "run", "summary": summary.to_dict()})
        return summary

    def summary(self, retries: Optional[int] = None) -> Summary:
        retries = self.retries if retries is None else max(0, int(retries))
        jobs = self.load()
        done = sum(1 for job_id in jobs if self.is_done(job_id))
        failed = sum(
            1
            for job_id in jobs
            if not self.is_done(job_id) and self.attempts(job_id) >= retries + 1
        )
        return Summary(
            total=len(jobs),
            done=done,
            failed=failed,
            pending=len(jobs) - done - failed,
        )

    def reset(self, ids: Optional[list[str]] = None) -> int:
        targets = ids if ids is not None else list(self.load())
        removed = 0
        for job_id in targets:
            for path in (self.marker(job_id), self.failure_marker(job_id)):
                if path.exists():
                    self._unlink(path)
                    removed += 1
            self.release_claim(job_id)
        return removed

    def last_run(self) -> Optional[dict]:
        for record in reversed(self.records()):
            if record.get("event") == "run":
                return record.get("summary")
        return None
