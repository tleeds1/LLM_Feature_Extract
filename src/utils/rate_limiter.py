"""Client-side rate limiting for LLM providers with hard per-minute/per-day
quotas (e.g. the Gemini free tier: 10 RPM / 250k TPM / 250 RPD). Blocks the
caller until a request is safe to send, and persists today's request count
to disk so a multi-day batch survives the script being re-run.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

_WINDOW_SECONDS = 60.0


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when today's requests-per-day quota is already used up.

    Sleeping until midnight isn't practical for a batch script — the caller
    should stop and let the user re-run tomorrow. Cached extractions
    (src/feature_extraction_llm/cache.py) mean no completed work is repeated.
    """


class RateLimiter:
    """Enforces requests-per-minute, tokens-per-minute, and requests-per-day
    ceilings for one provider/tier.

    RPM/TPM are enforced by blocking `acquire()` until there is room in the
    trailing 60-second window. RPD is a hard stop: once exhausted, `acquire()`
    raises `DailyQuotaExhaustedError` instead of sleeping until the next day.
    """

    def __init__(
        self,
        requests_per_minute: int,
        tokens_per_minute: int,
        requests_per_day: int,
        state_path: Path,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self._requests_per_minute = requests_per_minute
        self._tokens_per_minute = tokens_per_minute
        self._requests_per_day = requests_per_day
        self._state_path = state_path
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._request_times: list[float] = []
        self._token_events: list[tuple[float, int]] = []
        self._requests_today = self._load_requests_today()

    @property
    def requests_today(self) -> int:
        """Requests already sent today, including any from a prior run of the
        same script (persisted via state_path).
        """
        return self._requests_today

    def acquire(self, estimated_tokens: int) -> None:
        """Block until a request estimated at `estimated_tokens` tokens is
        safe to send under the RPM/TPM limits.

        Raises DailyQuotaExhaustedError immediately if today's RPD quota is
        already used up — call this before, not after, making the request.
        """
        if self._requests_today >= self._requests_per_day:
            raise DailyQuotaExhaustedError(
                f"Daily quota of {self._requests_per_day} requests already used "
                f"today. Re-run this script tomorrow to continue — cached "
                f"extractions will not be re-requested."
            )
        while True:
            self._prune_expired_events()
            rpm_has_room = len(self._request_times) < self._requests_per_minute
            tpm_has_room = (
                self._tokens_used_in_window() + estimated_tokens <= self._tokens_per_minute
            )
            if rpm_has_room and tpm_has_room:
                return
            self._sleep_until_oldest_event_expires()

    def record(self, actual_tokens: int) -> None:
        """Record a request that was just sent, using its actual token usage."""
        now = self._time_fn()
        self._request_times.append(now)
        self._token_events.append((now, actual_tokens))
        self._requests_today += 1
        self._save_requests_today()

    def _tokens_used_in_window(self) -> int:
        return sum(tokens for _, tokens in self._token_events)

    def _prune_expired_events(self) -> None:
        # Strictly-greater cutoff: an event exactly WINDOW_SECONDS old is fully
        # expired, so a sleep sized to exactly close the window doesn't loop
        # once more before pruning takes effect.
        cutoff = self._time_fn() - _WINDOW_SECONDS
        self._request_times = [t for t in self._request_times if t > cutoff]
        self._token_events = [(t, n) for t, n in self._token_events if t > cutoff]

    def _sleep_until_oldest_event_expires(self) -> None:
        oldest_active_time = min(
            self._request_times[0] if self._request_times else float("inf"),
            self._token_events[0][0] if self._token_events else float("inf"),
        )
        sleep_seconds = max(0.1, _WINDOW_SECONDS - (self._time_fn() - oldest_active_time))
        logger.info(f"Rate limit reached; sleeping {sleep_seconds:.1f}s")
        self._sleep_fn(sleep_seconds)

    def _load_requests_today(self) -> int:
        if not self._state_path.exists():
            return 0
        state = json.loads(self._state_path.read_text(encoding="utf-8"))
        if state.get("day") != date.today().isoformat():
            return 0
        return state.get("requests_today", 0)

    def _save_requests_today(self) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"day": date.today().isoformat(), "requests_today": self._requests_today}
        self._state_path.write_text(json.dumps(payload), encoding="utf-8")
