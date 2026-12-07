"""HTTP client with timeouts, retries, exponential backoff and per-host rate limiting."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx

log = logging.getLogger(__name__)
T = TypeVar("T")

USER_AGENT = "litpipe/0.1 (personal literature tracker)"
RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


class SourceError(Exception):
    """A remote source failed after retries; message is meant for humans."""


def backoff_delay(attempt: int, base: float, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            return min(float(retry_after), 120.0)
        except ValueError:
            pass
    return base * (2**attempt) * (0.75 + random.random() * 0.5)


def retry_call(
    fn: Callable[[], T],
    *,
    what: str,
    retries: int = 4,
    base_delay: float = 2.0,
    is_retryable: Callable[[Exception], bool] = lambda e: True,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``fn`` and retry retryable exceptions with exponential backoff."""
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - re-raised below when not retryable
            if attempt >= retries or not is_retryable(e):
                raise
            delay = backoff_delay(attempt, base_delay)
            log.warning("%s failed (%s: %s); retry %d/%d in %.1fs", what, type(e).__name__, e, attempt + 1, retries, delay)
            sleep(delay)
    raise AssertionError("unreachable")


class HttpClient:
    def __init__(
        self,
        *,
        timeout: float = 30.0,
        retries: int = 4,
        base_delay: float = 2.0,
        min_interval: dict[str, float] | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = httpx.Client(
            timeout=timeout, transport=transport, headers={"User-Agent": USER_AGENT}, follow_redirects=True
        )
        self.retries = retries
        self.base_delay = base_delay
        self.min_interval = min_interval or {}
        self._last: dict[str, float] = {}
        self._sleep = sleep
        self._clock = clock

    def _throttle(self, host: str) -> None:
        interval = self.min_interval.get(host)
        if not interval:
            return
        last = self._last.get(host)
        if last is not None:
            wait = interval - (self._clock() - last)
            if wait > 0:
                self._sleep(wait)
        self._last[host] = self._clock()

    def get(self, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
        host = urlparse(url).netloc
        last_err = ""
        for attempt in range(self.retries + 1):
            self._throttle(host)
            retry_after = None
            try:
                resp = self._client.get(url, params=params)
            except httpx.TransportError as e:  # timeouts, connection errors
                last_err = f"{type(e).__name__}: {e}"
            else:
                if resp.status_code < 400:
                    return resp
                if resp.status_code not in RETRY_STATUS:
                    raise SourceError(f"GET {host} returned HTTP {resp.status_code}: {resp.text[:300]}")
                last_err = f"HTTP {resp.status_code}"
                retry_after = resp.headers.get("Retry-After")
            if attempt < self.retries:
                delay = backoff_delay(attempt, self.base_delay, retry_after)
                log.warning("GET %s failed (%s); retry %d/%d in %.1fs", host, last_err, attempt + 1, self.retries, delay)
                self._sleep(delay)
        raise SourceError(f"GET {host} failed after {self.retries + 1} attempts: {last_err}")

    def close(self) -> None:
        self._client.close()
