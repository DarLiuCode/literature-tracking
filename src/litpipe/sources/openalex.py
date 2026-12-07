"""OpenAlex works source: keyword search plus works citing seed DOIs."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

from litpipe.config import Area
from litpipe.http import HttpClient, SourceError
from litpipe.identity import arxiv_id_from_doi, extract_arxiv_id, normalize_doi, normalize_openalex_id
from litpipe.models import CONFERENCE, JOURNAL, PREPRINT, Candidate

log = logging.getLogger(__name__)

API_URL = "https://api.openalex.org/works"
SELECT = ",".join([
    "id", "doi", "title", "publication_year", "publication_date", "authorships", "primary_location",
    "locations", "type", "type_crossref", "abstract_inverted_index", "is_paratext",
])
SKIP_TYPES = {"paratext", "erratum", "retraction", "editorial", "letter", "peer-review", "dataset",
              "supplementary-materials", "other"}


def reconstruct_abstract(inverted: dict[str, list[int]] | None) -> str:
    if not inverted:
        return ""
    positions = [(pos, word) for word, poss in inverted.items() for pos in poss]
    return " ".join(word for _, word in sorted(positions))


def _item_type(work: dict[str, Any], source: dict[str, Any]) -> str:
    wtype, ctype, stype = work.get("type"), work.get("type_crossref"), source.get("type")
    if wtype == "preprint" or ctype == "posted-content" or stype == "repository":
        return PREPRINT
    if ctype == "proceedings-article" or stype == "conference":
        return CONFERENCE
    return JOURNAL


def parse_work(work: dict[str, Any]) -> Candidate | None:
    title = " ".join((work.get("title") or "").split())
    if not title or work.get("is_paratext") or work.get("type") in SKIP_TYPES:
        return None
    primary = work.get("primary_location") or {}
    source = primary.get("source") or {}
    doi = normalize_doi(work.get("doi"))
    arxiv_id = arxiv_id_from_doi(doi)
    if not arxiv_id:
        for loc in work.get("locations") or []:
            arxiv_id = extract_arxiv_id(loc.get("landing_page_url") or "")
            if arxiv_id:
                break
    pub = None
    if work.get("publication_date"):
        try:
            pub = date.fromisoformat(work["publication_date"])
        except ValueError:
            pass
    return Candidate(
        title=title,
        authors=[(a.get("author") or {}).get("display_name", "") for a in work.get("authorships") or []],
        abstract=reconstruct_abstract(work.get("abstract_inverted_index")),
        year=work.get("publication_year"),
        venue=source.get("display_name"),
        doi=doi,
        arxiv_id=arxiv_id,
        openalex_id=normalize_openalex_id(work.get("id")),
        url=f"https://doi.org/{doi}" if doi else primary.get("landing_page_url") or work.get("id"),
        source="openalex",
        published=pub,
        item_type=_item_type(work, source),
    )


class OpenAlexSource:
    name = "openalex"

    def __init__(self, http: HttpClient, mailto: str | None = None, api_key: str | None = None,
                 max_results: int = 500, per_page: int = 200) -> None:
        self.http = http
        self.mailto = mailto
        self.api_key = api_key
        self.max_results = max_results
        self.per_page = per_page
        self._seed_ids: dict[str, str | None] = {}

    def _params(self, **extra: Any) -> dict[str, Any]:
        p: dict[str, Any] = dict(extra)
        if self.mailto:
            p["mailto"] = self.mailto
        if self.api_key:
            p["api_key"] = self.api_key
        return p

    def _query(self, filt: str) -> list[Candidate]:
        # OpenAlex only allows cursor paging with an API key; without one, take the first (largest) page.
        out: list[Candidate] = []
        cursor: str | None = "*"
        seen = 0
        while cursor and seen < self.max_results:
            params = self._params(filter=filt, select=SELECT, **{"per-page": min(self.per_page, self.max_results - seen)})
            if self.api_key:
                params["cursor"] = cursor
            resp = self.http.get(API_URL, params=params)
            try:
                body = resp.json()
            except ValueError as e:
                raise SourceError(f"OpenAlex returned invalid JSON: {e}") from e
            results = body.get("results") or []
            seen += len(results)
            out.extend(c for c in (parse_work(w) for w in results) if c)
            meta = body.get("meta") or {}
            if not self.api_key:
                if (meta.get("count") or 0) > len(results):
                    log.info("OpenAlex: %d matches, only the first %d fetched (set OPENALEX_API_KEY to page further)",
                             meta["count"], len(results))
                break
            cursor = meta.get("next_cursor") if results else None
        return out

    def resolve_seed(self, doi: str) -> str | None:
        d = normalize_doi(doi)
        if not d:
            log.warning("ignoring invalid seed DOI %r", doi)
            return None
        if d not in self._seed_ids:
            try:
                resp = self.http.get(f"{API_URL}/doi:{d}", params=self._params(select="id"))
                self._seed_ids[d] = normalize_openalex_id(resp.json().get("id"))
            except SourceError as e:
                log.warning("could not resolve seed DOI %s in OpenAlex: %s", d, e)
                self._seed_ids[d] = None
        return self._seed_ids[d]

    def fetch(self, area: Area, since: date) -> list[Candidate]:
        date_filter = f"from_publication_date:{since.isoformat()}"
        out: list[Candidate] = []
        for kw in area.keywords:
            term = kw.replace(",", " ").replace("|", " ").replace('"', "").strip()
            if " " in term:
                term = f'"{term}"'
            out.extend(self._query(f"{date_filter},title_and_abstract.search:{term}"))
        seed_ids = [i for i in (self.resolve_seed(d) for d in area.seed_dois) if i]
        for start in range(0, len(seed_ids), 50):  # OpenAlex OR-filter limit
            out.extend(self._query(f"{date_filter},cites:{'|'.join(seed_ids[start:start + 50])}"))
        log.info("OpenAlex: %d results for %s since %s", len(out), area.name, since)
        return out
