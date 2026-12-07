"""arXiv Atom API source."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone

from litpipe.config import Area
from litpipe.http import HttpClient, SourceError
from litpipe.identity import normalize_arxiv_id, normalize_doi
from litpipe.models import PREPRINT, Candidate

log = logging.getLogger(__name__)

API_URL = "https://export.arxiv.org/api/query"
API_HOST = "export.arxiv.org"
MIN_INTERVAL = 3.0  # arXiv asks for at most one request every 3 seconds
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom",
      "os": "http://a9.com/-/spec/opensearch/1.1/"}


def _clean(s: str | None) -> str:
    return " ".join((s or "").split())


def _term(field: str, phrase: str) -> str:
    phrase = phrase.replace('"', "").strip()
    return f'{field}:"{phrase}"' if " " in phrase or "-" in phrase else f"{field}:{phrase}"


def build_query(area: Area, since: date, until: date) -> str:
    parts: list[str] = []
    if area.arxiv_categories:
        parts.append("(" + " OR ".join(f"cat:{c}" for c in area.arxiv_categories) + ")")
    if area.keywords:
        parts.append("(" + " OR ".join(_term("all", k) for k in area.keywords) + ")")
    parts.append(f"submittedDate:[{since:%Y%m%d}0000 TO {until:%Y%m%d}2359]")
    return " AND ".join(parts)


def parse_feed(xml_text: str) -> tuple[list[Candidate], int]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise SourceError(f"arXiv returned unparseable XML: {e}") from e
    total_el = root.find("os:totalResults", NS)
    total = int(total_el.text) if total_el is not None and total_el.text else 0
    out: list[Candidate] = []
    for entry in root.findall("a:entry", NS):
        entry_id = _clean(entry.findtext("a:id", namespaces=NS))
        if "api/errors" in entry_id:
            raise SourceError(f"arXiv query error: {_clean(entry.findtext('a:summary', namespaces=NS))}")
        arxiv_id = normalize_arxiv_id(entry_id)
        title = _clean(entry.findtext("a:title", namespaces=NS))
        if not arxiv_id or not title:
            continue
        published = None
        pub_text = entry.findtext("a:published", namespaces=NS)
        if pub_text:
            published = datetime.fromisoformat(pub_text.replace("Z", "+00:00")).date()
        journal_ref = _clean(entry.findtext("arxiv:journal_ref", namespaces=NS)) or None
        out.append(
            Candidate(
                title=title,
                authors=[_clean(a.findtext("a:name", namespaces=NS)) for a in entry.findall("a:author", NS)],
                abstract=_clean(entry.findtext("a:summary", namespaces=NS)),
                year=published.year if published else None,
                venue=journal_ref or "arXiv",
                doi=normalize_doi(entry.findtext("arxiv:doi", namespaces=NS)),
                arxiv_id=arxiv_id,
                openalex_id=None,
                url=f"https://arxiv.org/abs/{arxiv_id}",
                source="arxiv",
                published=published,
                item_type=PREPRINT,
            )
        )
    return out, total


class ArxivSource:
    name = "arxiv"

    def __init__(self, http: HttpClient, max_results: int = 500, page_size: int = 100) -> None:
        self.http = http
        self.http.min_interval.setdefault(API_HOST, MIN_INTERVAL)
        self.max_results = max_results
        self.page_size = page_size

    def fetch(self, area: Area, since: date) -> list[Candidate]:
        if not area.arxiv_categories and not area.keywords:
            return []
        until = datetime.now(timezone.utc).date()
        query = build_query(area, since, until)
        log.debug("arXiv query for %s: %s", area.name, query)
        out: list[Candidate] = []
        start = 0
        while start < self.max_results:
            n = min(self.page_size, self.max_results - start)
            resp = self.http.get(API_URL, params={
                "search_query": query, "start": start, "max_results": n,
                "sortBy": "submittedDate", "sortOrder": "descending",
            })
            page, total = parse_feed(resp.text)
            out.extend(page)
            start += n
            if not page or start >= total:
                break
        log.info("arXiv: %d results for %s since %s", len(out), area.name, since)
        return out
