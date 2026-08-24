"""I/O layer for fetching and extracting earnings-call transcript text.

Network access is isolated in scrape_transcript_html so tests can monkeypatch
requests.get without touching the network; extract_main_text is a separate,
network-free step so parsing logic can be tested against saved HTML fixtures.
"""

from __future__ import annotations

import requests
import trafilatura

from src.utils.logging_setup import get_logger
from src.utils.retry import with_backoff

logger = get_logger(__name__)


class TranscriptExtractionError(ValueError):
    """Raised when trafilatura cannot extract usable text from fetched HTML."""


def scrape_transcript_html(
    url: str,
    timeout_seconds: float,
    max_retries: int,
    backoff_base_seconds: float,
) -> str:
    """Fetch a transcript page and return its raw HTML.

    Retries transient failures (timeouts, connection errors, non-2xx status)
    with exponential backoff, then re-raises the underlying requests exception.
    """

    def _fetch() -> str:
        response = requests.get(url, timeout=timeout_seconds)
        response.raise_for_status()
        return response.text

    return with_backoff(
        _fetch,
        max_retries=max_retries,
        base_delay_seconds=backoff_base_seconds,
        retry_on=(requests.RequestException,),
        on_retry_context=f"scrape_transcript_html({url})",
    )


def extract_main_text(html: str) -> str:
    """Extract the main article/transcript text from raw HTML via trafilatura.

    Raises TranscriptExtractionError if extraction yields no usable text.
    """
    extracted = trafilatura.extract(html)
    if not extracted:
        raise TranscriptExtractionError("trafilatura returned no extractable text")
    return extracted
