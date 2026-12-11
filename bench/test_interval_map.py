"""Hidden acceptance suite for the `interval_map.py` challenge.

The candidate module is loaded from ``BENCH_MODULE_DIR`` when that environment
variable is set (the runner points it at a fresh temp directory per sample).
Otherwise the directory containing this file is used.

This file contains NO reference implementation on purpose: it only asserts
observable behaviour so that the harness stays blind.
"""

from __future__ import annotations

import importlib.util
import os
import random
import threading
import time
from pathlib import Path

import pytest

_MODULE_DIR = Path(os.environ.get("BENCH_MODULE_DIR") or Path(__file__).resolve().parent)
_MODULE_PATH = _MODULE_DIR / "interval_map.py"

if not _MODULE_PATH.is_file():  # pragma: no cover - only hit on bad invocation
    raise FileNotFoundError(f"interval_map.py not found in {_MODULE_DIR}")

_spec = importlib.util.spec_from_file_location("interval_map_under_test", _MODULE_PATH)
if _spec is None or _spec.loader is None:  # pragma: no cover
    raise ImportError(f"cannot load {_MODULE_PATH}")
interval_map = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(interval_map)

IntervalMap = interval_map.IntervalMap


# --------------------------------------------------------------------------- #
# basic behaviour
# --------------------------------------------------------------------------- #


def test_empty_map_returns_nothing():
    m = IntervalMap()
    assert m.get(0) is None
    assert m.get(-5) is None
    assert m.get(10**9) is None
    assert m.cover(-10, 10) == []
    assert m.cover(0, 0) == []


def test_set_get_half_open_boundaries():
    m = IntervalMap()
    m.set(10, 20, "a")
    assert m.get(10) == "a"
    assert m.get(11) == "a"
    assert m.get(19) == "a"
    assert m.get(20) is None
    assert m.get(9) is None
    assert m.get(10**6) is None


def test_zero_length_set_is_a_noop():
    m = IntervalMap()
    m.set(5, 5, "x")
    assert m.get(4) is None
    assert m.get(5) is None
    assert m.cover(0, 10) == []

    m.set(0, 10, "a")
    m.set(3, 3, "z")
    assert m.get(3) == "a"
    assert m.get(2) == "a"
    assert m.cover(0, 10) == [(0, 10, "a")]


def test_negative_coordinates():
    m = IntervalMap()
    m.set(-50, -10, "neg")
    assert m.get(-50) == "neg"
    assert m.get(-11) == "neg"
    assert m.get(-10) is None
    assert m.get(-51) is None
    assert m.cover(-60, -5) == [(-50, -10, "neg")]

    m.set(-30, -20, "mid")
    assert m.get(-30) == "mid"
    assert m.get(-21) == "mid"
    assert m.get(-31) == "neg"
    assert m.cover(-60, -5) == [
        (-50, -30, "neg"),
        (-30, -20, "mid"),
        (-20, -10, "neg"),
    ]


def test_overwrite_splits_a_run_into_three():
    m = IntervalMap()
    m.set(0, 100, "a")
    m.set(30, 60, "b")

    assert m.cover(0, 100) == [(0, 30, "a"), (30, 60, "b"), (60, 100, "a")]
    for ts, expected in [
        (0, "a"),
        (29, "a"),
        (30, "b"),
        (59, "b"),
        (60, "a"),
        (99, "a"),
        (100, None),
    ]:
        assert m.get(ts) == expected, ts


def test_overwrite_at_exact_edges():
    m = IntervalMap()
    m.set(0, 100, "base")
    m.set(0, 30, "left")
    m.set(70, 100, "right")

    assert m.cover(0, 100) == [
        (0, 30, "left"),
        (30, 70, "base"),
        (70, 100, "right"),
    ]
    assert m.get(0) == "left"
    assert m.get(30) == "base"
    assert m.get(69) == "base"
    assert m.get(70) == "right"

    # Re-setting an already identical middle range must not change anything.
    m.set(30, 70, "base")
    assert m.cover(0, 100) == [
        (0, 30, "left"),
        (30, 70, "base"),
        (70, 100, "right"),
    ]

    m.set(0, 100, "all")
    assert m.cover(0, 100) == [(0, 100, "all")]
    assert m.get(30) == "all"


def test_clear_inside_a_run_leaves_a_gap():
    m = IntervalMap()
    m.set(0, 100, "a")
    m.clear(40, 60)

    assert m.get(39) == "a"
    assert m.get(40) is None
    assert m.get(59) is None
    assert m.get(60) == "a"
    assert m.cover(0, 100) == [(0, 40, "a"), (60, 100, "a")]
    # Nothing outside the cleared window may be affected.
    assert m.cover(0, 40) == [(0, 40, "a")]
    assert m.cover(60, 100) == [(60, 100, "a")]


def test_clear_can_remove_everything():
    m = IntervalMap()
    m.set(-10, 10, "a")
    m.clear(-100, 100)
    assert m.get(-10) is None
    assert m.get(0) is None
    assert m.get(9) is None
    assert m.cover(-100, 100) == []

    # Clearing an empty map is harmless too.
    m2 = IntervalMap()
    m2.clear(0, 50)
    assert m2.cover(0, 50) == []

    m.set(0, 10, "b")
    m.clear(0, 10)
    assert m.cover(0, 10) == []
    assert m.get(0) is None


def test_cover_merges_adjacent_equal_values():
    m = IntervalMap()
    m.set(0, 10, "a")
    m.set(10, 20, "a")
    m.set(20, 30, "a")
    assert m.cover(0, 30) == [(0, 30, "a")]

    # Insertion order must not matter for the merge.
    m2 = IntervalMap()
    m2.set(20, 30, "a")
    m2.set(0, 10, "a")
    m2.set(10, 20, "a")
    assert m2.cover(0, 30) == [(0, 30, "a")]
    assert m2.get(15) == "a"


def test_cover_clips_to_the_requested_window():
    m = IntervalMap()
    m.set(10, 90, "a")
    assert m.cover(0, 100) == [(10, 90, "a")]
    assert m.cover(20, 30) == [(20, 30, "a")]
    assert m.cover(89, 95) == [(89, 90, "a")]
    assert m.cover(0, 10) == []
    assert m.cover(90, 100) == []
    assert m.cover(-100, 5) == []


def test_cover_skips_none_gaps():
    m = IntervalMap()
    m.set(0, 10, "a")
    m.set(20, 30, "b")

    assert m.cover(0, 30) == [(0, 10, "a"), (20, 30, "b")]
    assert m.cover(10, 20) == []
    assert all(entry[2] is not None for entry in m.cover(-100, 100))
    assert m.get(15) is None


def test_set_to_none_clears_its_range():
    m = IntervalMap()
    m.set(0, 30, "a")
    m.set(10, 20, None)

    assert m.get(9) == "a"
    assert m.get(10) is None
    assert m.get(19) is None
    assert m.get(20) == "a"
    assert m.cover(0, 30) == [(0, 10, "a"), (20, 30, "a")]
    # A cleared range must not show up as a `None` valued tuple.
    assert m.cover(10, 20) == []


def test_start_greater_than_end_is_rejected():
    m = IntervalMap()
    m.set(0, 10, "a")
    with pytest.raises(ValueError):
        m.set(10, 5, "bad")
    # A rejected call must not corrupt the map.
    assert m.cover(0, 10) == [(0, 10, "a")]
    assert m.get(10) is None


def test_adjacent_runs_with_different_values_stay_separate():
    m = IntervalMap()
    m.set(0, 10, 1)
    m.set(10, 20, 2)
    assert m.cover(0, 20) == [(0, 10, 1), (10, 20, 2)]

    # A one-unit hole must prevent merging even with the same value.
    m2 = IntervalMap()
    m2.set(0, 10, 1)
    m2.set(11, 20, 1)
    assert m2.cover(0, 20) == [(0, 10, 1), (11, 20, 1)]
    assert m2.get(10) is None
    assert m2.get(11) == 1


def test_large_coordinate_ranges():
    base = 10**12
    m = IntervalMap()
    m.set(base, base + 5, "left")
    m.set(base + 3, base + 100, "right")

    assert m.get(base + 2) == "left"
    assert m.get(base + 3) == "right"
    assert m.get(base + 99) == "right"
    assert m.get(base + 100) is None
    assert m.get(base - 1) is None
    assert m.cover(base - 10, base + 200) == [
        (base, base + 3, "left"),
        (base + 3, base + 100, "right"),
    ]

    m.clear(base + 50, base + 60)
    assert m.cover(base, base + 100) == [
        (base, base + 3, "left"),
        (base + 3, base + 50, "right"),
        (base + 60, base + 100, "right"),
    ]

    huge = 2**40
    m2 = IntervalMap()
    m2.set(huge - 3, huge + 3, "h")
    assert m2.get(huge) == "h"
    assert m2.cover(huge - 10, huge + 10) == [(huge - 3, huge + 3, "h")]


def test_non_integer_coordinates_are_rejected():
    m = IntervalMap()
    with pytest.raises((TypeError, ValueError)):
        m.set(0.5, 3, "x")
    with pytest.raises((TypeError, ValueError)):
        m.set(0, 3.5, "x")
    assert m.cover(0, 10) == []
    assert m.get(0) is None


# --------------------------------------------------------------------------- #
# concurrency
# --------------------------------------------------------------------------- #


def test_concurrent_mixed_writers_keep_map_consistent():
    m = IntervalMap()
    lo, hi = 0, 200
    values = [f"v{i}" for i in range(8)]
    failures: list[str] = []

    def worker(tid: int) -> None:
        rnd = random.Random(1000 + tid)
        val = values[tid]
        try:
            for _ in range(500):
                a = rnd.randrange(lo, hi)
                b = min(hi, a + rnd.randrange(0, 12))
                roll = rnd.random()
                if roll < 0.75:
                    m.set(a, b, val)
                elif roll < 0.9:
                    m.set(a, b, None)
                else:
                    m.clear(a, b)
        except Exception as exc:  # noqa: BLE001 - reported below
            failures.append(f"thread {tid}: {exc!r}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    for thread in threads:
        assert not thread.is_alive(), "worker thread did not finish"

    assert failures == []

    runs = m.cover(lo, hi)
    assert sorted(runs) == runs, "cover() must be sorted ascending"

    previous = None
    for start, end, value in runs:
        assert isinstance(start, int) and isinstance(end, int)
        assert lo <= start < end <= hi, (start, end)
        assert value is not None and value in values
        if previous is not None:
            assert start >= previous[1], "runs must not overlap or nest"
            if previous[2] == value:
                assert start > previous[1], "adjacent equal runs must be merged"
        assert m.get(start) == value
        assert m.get(end - 1) == value
        if end < hi:
            assert m.get(end) != value, "run was not merged with its right neighbour"
        previous = (start, end, value)

    # Spot-check the reported runs directly through get().
    for start, end, value in runs:
        assert m.get((start + end) // 2) == value


def test_concurrent_readers_and_writers_stay_monotone():
    m = IntervalMap()
    monotone_lo, monotone_hi = 0, 50
    churn_lo, churn_hi = 100, 200
    versions = 150
    stop = threading.Event()
    barrier = threading.Barrier(7)
    failures: list[str] = []
    seen = {ts: 0 for ts in range(monotone_lo, monotone_hi)}
    guard = threading.Lock()

    def monotone_writer() -> None:
        try:
            barrier.wait(10)
            for version in range(1, versions + 1):
                m.set(monotone_lo, monotone_hi, version)
                if version % 5 == 0:
                    time.sleep(0.0002)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"writer: {exc!r}")
        finally:
            stop.set()

    def churn() -> None:
        rnd = random.Random(7)
        try:
            barrier.wait(10)
            for step in range(400):
                a = rnd.randrange(churn_lo, churn_hi)
                b = min(churn_hi, a + rnd.randrange(0, 10))
                if rnd.random() < 0.7:
                    m.set(a, b, rnd.choice(["x", "y", "z"]))
                else:
                    m.clear(a, b)
                if step % 20 == 0:
                    time.sleep(0.0002)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"churn: {exc!r}")
            stop.set()

    def reader(tid: int) -> None:
        try:
            barrier.wait(10)
            last = {}
            iterations = 0
            while not stop.is_set() and iterations < 200:
                iterations += 1
                for ts in range(monotone_lo, monotone_hi):
                    value = m.get(ts)
                    if value is None:
                        continue  # a set() may be observed mid-flight
                    assert value >= last.get(ts, 0), (
                        f"value went backwards for ts={ts}: "
                        f"{value} < {last.get(ts, 0)}"
                    )
                    last[ts] = value
                # Structural reads during concurrent writes must not crash.
                for start, end, _value in m.cover(churn_lo, churn_hi):
                    assert start < end
                assert m.get(-1) is None
                assert m.get(churn_hi + 10) is None
            with guard:
                for ts, value in last.items():
                    if value > seen[ts]:
                        seen[ts] = value
        except AssertionError as exc:
            failures.append(f"reader {tid}: {exc}")
            stop.set()
        except Exception as exc:  # noqa: BLE001
            failures.append(f"reader {tid}: {exc!r}")
            stop.set()

    threads = (
        [threading.Thread(target=monotone_writer)]
        + [threading.Thread(target=churn) for _ in range(2)]
        + [threading.Thread(target=reader, args=(i,)) for i in range(4)]
    )
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(90)
    stop.set()
    for thread in threads:
        assert not thread.is_alive(), "reader/writer thread did not finish"

    assert failures == []
    version = m.get(monotone_lo)
    assert version is not None
    # The whole monotone region is one merged run, and no reader ever observed
    # a version newer than the one the map actually holds.
    assert m.cover(monotone_lo, monotone_hi) == [(monotone_lo, monotone_hi, version)]
    assert m.get(monotone_hi - 1) == version
    assert version >= max(seen.values())
