"""Job runner tests: resume, isolation, atomic markers, claims."""

from __future__ import annotations

import json

import pytest

from neon.jobs import Job, JobRunner


def test_run_marks_done_and_isolates_failures(tmp_path):
    runner = JobRunner(tmp_path, "demo")
    jobs = [runner.add("unit", f"k{i}") for i in range(3)]
    calls = []

    def handler(job: Job):
        calls.append(job.id)
        if job.key == "k1":
            raise RuntimeError("boom")
        return {"sum": 1 + 1}

    summary = runner.run(handler)
    assert summary.total == 3
    assert summary.done == 2
    assert summary.failed == 1
    assert summary.pending == 0
    assert len(calls) == 3

    for job in jobs:
        marker = runner.marker(job.id)
        if job.key != "k1":
            assert marker.exists()
            assert json.loads(marker.read_text())["result"] == {"sum": 2}
    assert json.loads(runner.failure_marker(jobs[1].id).read_text())["attempts"] == 1


def test_rerun_skips_everything_after_success(tmp_path):
    runner = JobRunner(tmp_path, "demo")
    runner.add("unit", "a")
    assert runner.run(lambda job: {"ok": True}).done == 1
    second = runner.run(lambda job: pytest.fail("must not run"))
    assert second.done == 0 and second.failed == 0


def test_retries_then_success(tmp_path):
    runner = JobRunner(tmp_path, "demo", retries=1)
    job = runner.add("unit", "flaky")
    state = {"n": 0}

    def handler(_job):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("first attempt fails")
        return {"ok": True}

    first = runner.run(handler)
    assert first.failed == 1
    assert runner.attempts(job.id) == 1

    second = runner.run(handler)
    assert second.done == 1
    assert runner.is_done(job.id)
    # failure marker is cleaned up once the job succeeds
    assert not runner.failure_marker(job.id).exists()


def test_gives_up_after_budget(tmp_path):
    runner = JobRunner(tmp_path, "demo")
    job = runner.add("unit", "always-fails")
    runner.run(lambda _job: (_ for _ in ()).throw(RuntimeError("nope")))
    assert runner.attempts(job.id) == 1
    assert runner.pending() == []  # retries=0 means one attempt is the budget
    assert runner.summary().failed == 1


def test_state_survives_new_instance(tmp_path):
    first = JobRunner(tmp_path, "demo")
    job = first.add("unit", "persisted")
    first.mark_done(job, {"ok": True})
    second = JobRunner(tmp_path, "demo")
    assert job.id in second.load()
    assert second.is_done(job.id)
    assert second.pending() == []
    assert second.summary().done == 1


def test_markers_are_atomic_no_temp_leftovers(tmp_path):
    runner = JobRunner(tmp_path, "demo")
    job = runner.add("unit", "atomic")
    runner.mark_done(job, {"ok": True})
    leftovers = [p.name for p in runner.markers.iterdir() if p.name.startswith(".tmp-")]
    assert leftovers == []
    data = json.loads(runner.marker(job.id).read_text())
    assert data["id"] == job.id
    assert data["result"] == {"ok": True}


def test_corrupt_manifest_line_is_ignored(tmp_path):
    runner = JobRunner(tmp_path, "demo")
    job = runner.add("unit", "k")
    runner.mark_done(job, {"ok": True})
    with open(runner.manifest, "a", encoding="utf-8") as handle:
        handle.write('{"torn": \n')
    assert job.id in runner.load()
    assert runner.summary().done == 1


def test_claim_is_exclusive_then_releasable(tmp_path):
    one = JobRunner(tmp_path, "demo")
    two = JobRunner(tmp_path, "demo")
    job = one.add("unit", "claimed")

    assert one.claim(job.id) is True
    assert two.claim(job.id) is False
    assert one.is_claimed(job.id)

    one.release_claim(job.id)
    assert two.claim(job.id) is True
    two.release_claim(job.id)


def test_claimed_job_is_skipped_by_runner(tmp_path):
    runner = JobRunner(tmp_path, "demo")
    job = runner.add("unit", "busy")
    assert runner.claim(job.id)
    assert runner.pending() == []
    summary = runner.run(lambda _job: {"ok": True})
    assert summary.skipped == 0  # nothing was pending, not even attempted
    assert not runner.is_done(job.id)
    runner.release_claim(job.id)
    assert runner.pending()


def test_reset_clears_markers(tmp_path):
    runner = JobRunner(tmp_path, "demo")
    job = runner.add("unit", "r")
    runner.mark_done(job, {"ok": True})
    assert runner.reset() == 1
    assert not runner.is_done(job.id)
    assert runner.pending()


def test_deterministic_ids_dedupe(tmp_path):
    runner = JobRunner(tmp_path, "demo")
    first = runner.add("image", "slot-01", meta={"prompt": "cat"})
    second = runner.add("image", "slot-01", meta={"prompt": "cat"})
    assert first.id == second.id
    assert len(runner.load()) == 1


def test_manifest_records_every_phase(tmp_path):
    runner = JobRunner(tmp_path, "demo")
    job = runner.add("unit", "phases")
    runner.run(lambda _job: {"ok": True})
    events = [record.get("event") for record in runner.records()]
    assert "job" in events
    assert "done" in events
    assert events[-1] == "run"
    assert runner.last_run()["done"] == 1
