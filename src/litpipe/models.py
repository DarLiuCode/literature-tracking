"""Core data types."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime

from litpipe.identity import identity_keys

# Zotero item types we create.
PREPRINT = "preprint"
JOURNAL = "journalArticle"
CONFERENCE = "conferencePaper"


@dataclass
class Candidate:
    title: str
    authors: list[str]
    abstract: str
    year: int | None
    venue: str | None
    doi: str | None
    arxiv_id: str | None
    openalex_id: str | None
    url: str | None
    source: str  # "arxiv", "openalex", or "arxiv+openalex" after merging
    published: date | None = None
    item_type: str = JOURNAL
    # Filled in by scoring / LLM.
    score: float = 0.0
    similarity: float = 0.0
    matched_keywords: list[str] = field(default_factory=list)
    llm_note: str | None = None

    @property
    def text(self) -> str:
        return f"{self.title}. {self.abstract}".strip()

    @property
    def sources(self) -> list[str]:
        return self.source.split("+")

    def identity_keys(self) -> list[str]:
        return identity_keys(self.doi, self.arxiv_id, self.openalex_id, self.title)


@dataclass
class LibraryItem:
    key: str
    version: int
    item_type: str
    title: str
    abstract: str
    date_added: datetime | None
    collections: list[str]
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    tags: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return f"{self.title}. {self.abstract}".strip()

    def identity_keys(self) -> list[str]:
        return identity_keys(self.doi, self.arxiv_id, self.openalex_id, self.title)
