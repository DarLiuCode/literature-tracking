"""Source protocol. New sources (e.g. Semantic Scholar) implement this and get registered in pipeline.build_sources."""

from __future__ import annotations

from datetime import date
from typing import Protocol

from litpipe.config import Area
from litpipe.models import Candidate


class Source(Protocol):
    name: str

    def fetch(self, area: Area, since: date) -> list[Candidate]:
        """Return candidates published/submitted on or after ``since``. Raise on failure."""
        ...
