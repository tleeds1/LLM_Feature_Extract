"""Unit tests for RateLimiter, using a fake clock so no test actually sleeps."""

from __future__ import annotations

import json

import pytest

from src.utils.rate_limiter import DailyQuotaExhaustedError, RateLimiter


class _FakeClock:
    """A controllable clock: sleep_fn advances now() by the requested amount,
    simulating real time passing during a blocking sleep.
    """

    def __init__(self):
        self.now = 0.0
        self.sleep_calls: list[float] = []

    def time_fn(self) -> float:
        return self.now

    def sleep_fn(self, seconds: float) -> None:
        self.sleep_calls.append(seconds)
        self.now += seconds


def _make_limiter(tmp_path, clock, rpm=1000, tpm=1_000_000, rpd=1000) -> RateLimiter:
    return RateLimiter(
        requests_per_minute=rpm,
        tokens_per_minute=tpm,
        requests_per_day=rpd,
        state_path=tmp_path / "rate_limit_state.json",
        time_fn=clock.time_fn,
        sleep_fn=clock.sleep_fn,
    )


def test_acquire_does_not_sleep_when_under_all_limits(tmp_path):
    clock = _FakeClock()
    limiter = _make_limiter(tmp_path, clock)

    limiter.acquire(100)
    limiter.record(100)

    assert clock.sleep_calls == []


def test_rpm_limit_blocks_until_window_clears(tmp_path):
    clock = _FakeClock()
    limiter = _make_limiter(tmp_path, clock, rpm=2, tpm=1_000_000, rpd=1000)

    for _ in range(2):
        limiter.acquire(10)
        limiter.record(10)

    limiter.acquire(10)  # third request must wait out the RPM window

    assert clock.sleep_calls, "expected acquire() to sleep once the RPM cap was hit"
    assert clock.now >= 60.0


def test_tpm_limit_blocks_until_window_clears(tmp_path):
    clock = _FakeClock()
    limiter = _make_limiter(tmp_path, clock, rpm=1000, tpm=150, rpd=1000)

    limiter.acquire(100)
    limiter.record(100)

    limiter.acquire(100)  # 100 + 100 > 150 tpm -> must wait

    assert clock.sleep_calls
    assert clock.now >= 60.0


def test_daily_quota_exhausted_raises(tmp_path):
    clock = _FakeClock()
    limiter = _make_limiter(tmp_path, clock, rpd=2)

    for _ in range(2):
        limiter.acquire(10)
        limiter.record(10)

    with pytest.raises(DailyQuotaExhaustedError):
        limiter.acquire(10)


def test_daily_quota_persists_across_instances_same_day(tmp_path):
    """A fresh RateLimiter instance (simulating a re-run of the batch script)
    must pick up today's already-used request count from disk rather than
    resetting to zero.
    """
    clock = _FakeClock()
    state_path = tmp_path / "state.json"

    first = RateLimiter(1000, 1_000_000, 2, state_path, clock.time_fn, clock.sleep_fn)
    first.acquire(10)
    first.record(10)
    first.acquire(10)
    first.record(10)

    second = RateLimiter(1000, 1_000_000, 2, state_path, clock.time_fn, clock.sleep_fn)
    with pytest.raises(DailyQuotaExhaustedError):
        second.acquire(10)


def test_daily_quota_resets_on_a_new_day(tmp_path):
    state_path = tmp_path / "state.json"
    state_path.write_text(
        json.dumps({"day": "2000-01-01", "requests_today": 999}), encoding="utf-8"
    )
    clock = _FakeClock()

    limiter = RateLimiter(1000, 1_000_000, 2, state_path, clock.time_fn, clock.sleep_fn)

    limiter.acquire(10)  # would raise if the stale day's count carried over
