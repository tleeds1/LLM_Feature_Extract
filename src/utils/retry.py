"""Exponential-backoff retry helper shared by network-calling modules
(yfinance price downloads, transcript scraping, Anthropic API calls).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


def with_backoff(
    fn: Callable[[], T],
    *,
    max_retries: int,
    base_delay_seconds: float,
    retry_on: tuple[type[Exception], ...] = (Exception,),
    on_retry_context: str = "",
) -> T:
    """Call fn(), retrying with exponential backoff on the given exception types.

    Re-raises the last exception once max_retries is exhausted rather than
    silently swallowing it.
    """
    attempt = 0
    while True:
        try:
            return fn()
        except retry_on as exc:
            attempt += 1
            if attempt > max_retries:
                logger.error(f"Exhausted {max_retries} retries for {on_retry_context or fn}: {exc}")
                raise
            delay = base_delay_seconds * (2 ** (attempt - 1))
            logger.warning(
                f"Attempt {attempt}/{max_retries} failed for {on_retry_context or fn}: "
                f"{exc}. Retrying in {delay:.1f}s"
            )
            time.sleep(delay)
