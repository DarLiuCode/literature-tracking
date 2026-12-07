from __future__ import annotations

from collections.abc import Callable

import httpx

from litpipe.http import HttpClient


class Recorder:
    """httpx MockTransport handler that records requests and replies via a callback."""

    def __init__(self, reply: Callable[[httpx.Request], httpx.Response]) -> None:
        self.reply = reply
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.reply(request)


def mock_http(reply: Callable[[httpx.Request], httpx.Response], sleeps: list[float] | None = None,
              retries: int = 2) -> tuple[HttpClient, Recorder]:
    rec = Recorder(reply)
    slept = sleeps if sleeps is not None else []
    clock = {"t": 0.0}

    def sleep(s: float) -> None:
        slept.append(s)
        clock["t"] += s

    http = HttpClient(transport=httpx.MockTransport(rec), sleep=sleep, clock=lambda: clock["t"], retries=retries,
                      base_delay=0.01)
    return http, rec
