import json
from datetime import date

import httpx
import pytest

from litpipe.config import Area
from litpipe.http import SourceError
from litpipe.sources.arxiv import API_HOST, ArxivSource, build_query, parse_feed
from litpipe.sources.openalex import OpenAlexSource, parse_work, reconstruct_abstract

from .conftest import FIXTURES
from .helpers import mock_http

AREA = Area(name="NMPC", collection="NMPC", arxiv_categories=["cs.RO", "eess.SY"],
            keywords=["model predictive control", "aerial manipulation"], seed_dois=["10.1000/seed"])


def test_build_query():
    q = build_query(AREA, date(2026, 11, 25), date(2026, 12, 1))
    assert q == ('(cat:cs.RO OR cat:eess.SY) AND (all:"model predictive control" OR all:"aerial manipulation") '
                 "AND submittedDate:[202611250000 TO 202612012359]")


def test_parse_recorded_arxiv_feed():
    cands, total = parse_feed((FIXTURES / "arxiv_page1.xml").read_text())
    assert total == 25 and len(cands) == 3
    c = cands[1]
    assert c.arxiv_id == "2612.02137" and c.source == "arxiv" and c.item_type == "preprint"
    assert c.title == "Model Predictive Control with Spatial Semantic Pointers"
    assert c.url == "https://arxiv.org/abs/2612.02137" and c.published == date(2026, 12, 1)
    assert c.authors[0] == "Jens Egholm Pedersen" and len(c.abstract) > 100 and "\n" not in c.abstract


def test_parse_arxiv_doi_and_journal_ref():
    (c,), _ = parse_feed((FIXTURES / "arxiv_published.xml").read_text())
    assert c.arxiv_id == "2611.04321" and c.doi == "10.1109/lra.2026.1234567"
    assert c.venue == "IEEE RA-L 2026" and c.title == "Contact-Aware Nonlinear MPC for Aerial Manipulation"


def test_arxiv_error_feed():
    with pytest.raises(SourceError, match="incorrect id format"):
        parse_feed((FIXTURES / "arxiv_error.xml").read_text())


def test_arxiv_pagination_and_rate_limit():
    page = (FIXTURES / "arxiv_page1.xml").read_text()
    sleeps: list[float] = []
    http, rec = mock_http(lambda r: httpx.Response(200, text=page), sleeps)
    src = ArxivSource(http, max_results=9, page_size=3)
    out = src.fetch(AREA, date(2026, 11, 25))
    assert len(rec.requests) == 3 and len(out) == 9
    assert [r.url.params["start"] for r in rec.requests] == ["0", "3", "6"]
    assert rec.requests[0].url.host == API_HOST
    assert sleeps == [pytest.approx(3.0)] * 2  # one request per 3 s


def test_arxiv_stops_at_total():
    page = (FIXTURES / "arxiv_published.xml").read_text()
    http, rec = mock_http(lambda r: httpx.Response(200, text=page))
    assert len(ArxivSource(http, page_size=100).fetch(AREA, date(2026, 11, 1))) == 1
    assert len(rec.requests) == 1


def test_http_retries_then_succeeds():
    page = (FIXTURES / "arxiv_published.xml").read_text()
    replies = iter([httpx.Response(503), httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200, text=page)])
    sleeps: list[float] = []
    http, rec = mock_http(lambda r: next(replies), sleeps, retries=3)
    assert len(ArxivSource(http).fetch(AREA, date(2026, 11, 1))) == 1
    assert len(rec.requests) == 3 and 7.0 in sleeps


def test_http_timeout_gives_clear_error():
    def boom(r):
        raise httpx.ReadTimeout("timed out", request=r)

    http, rec = mock_http(boom, retries=2)
    with pytest.raises(SourceError, match=r"export.arxiv.org failed after 3 attempts: ReadTimeout"):
        ArxivSource(http).fetch(AREA, date(2026, 11, 1))


def test_http_client_error_not_retried():
    http, rec = mock_http(lambda r: httpx.Response(400, text="bad query"))
    with pytest.raises(SourceError, match="HTTP 400: bad query"):
        ArxivSource(http).fetch(AREA, date(2026, 11, 1))
    assert len(rec.requests) == 1


def test_reconstruct_abstract():
    assert reconstruct_abstract({"world": [1], "hello": [0, 2]}) == "hello world hello"
    assert reconstruct_abstract(None) == ""


def test_parse_recorded_openalex():
    body = json.loads((FIXTURES / "openalex_aerial_manipulation.json").read_text())
    cands = [parse_work(w) for w in body["results"]]
    assert all(cands)
    first = cands[0]
    assert first.openalex_id.startswith("W") and first.doi and first.abstract.split()[0][0].isupper()
    assert first.url == f"https://doi.org/{first.doi}"
    arx = next(c for c in cands if c.arxiv_id)
    assert arx.arxiv_id == "2601.21602"
    assert {c.item_type for c in cands} <= {"journalArticle", "conferencePaper", "preprint"}
    assert parse_work({"title": "x", "type": "erratum"}) is None
    assert parse_work({"title": "", "type": "article"}) is None


def test_openalex_fetch_keywords_seeds_and_cursor():
    body = json.loads((FIXTURES / "openalex_aerial_manipulation.json").read_text())

    def reply(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/works/doi:10.1000/seed":
            return httpx.Response(200, json={"id": "https://openalex.org/W999"})
        filt = req.url.params["filter"]
        if req.url.params["cursor"] == "*" and "aerial" in filt:
            return httpx.Response(200, json={**body, "meta": {"next_cursor": "c2"}})
        if req.url.params["cursor"] == "c2":
            return httpx.Response(200, json={"meta": {"next_cursor": None}, "results": []})
        return httpx.Response(200, json={"meta": {"next_cursor": None}, "results": body["results"][:1]})

    http, rec = mock_http(reply)
    src = OpenAlexSource(http, mailto="me@example.org", api_key="KEY")
    out = src.fetch(AREA, date(2026, 11, 1))
    filters = [r.url.params.get("filter") for r in rec.requests]
    assert 'from_publication_date:2026-11-01,title_and_abstract.search:"model predictive control"' in filters
    assert "from_publication_date:2026-11-01,cites:W999" in filters
    assert all(r.url.params["mailto"] == "me@example.org" and r.url.params["api_key"] == "KEY" for r in rec.requests)
    assert any(r.url.params.get("cursor") == "c2" for r in rec.requests)
    assert len(out) == len(body["results"]) + 2
    # Seed resolution is cached across areas.
    src.fetch(AREA, date(2026, 11, 1))
    assert sum(r.url.path.startswith("/works/doi:") for r in rec.requests) == 1


def test_openalex_unresolvable_seed_is_skipped():
    def reply(req):
        if req.url.path.startswith("/works/doi:"):
            return httpx.Response(404, text="not found")
        return httpx.Response(200, json={"meta": {}, "results": []})

    http, rec = mock_http(reply)
    area = Area(name="x", collection="x", seed_dois=["10.1/nothing"])
    assert OpenAlexSource(http).fetch(area, date(2026, 1, 1)) == []


def test_openalex_without_key_does_not_page():
    body = json.loads((FIXTURES / "openalex_aerial_manipulation.json").read_text())

    def reply(req):
        assert "cursor" not in req.url.params
        return httpx.Response(200, json={**body, "meta": {"count": 999, "next_cursor": "c2"}})

    http, rec = mock_http(reply)
    area = Area(name="x", collection="x", keywords=["aerial manipulation"])
    out = OpenAlexSource(http).fetch(area, date(2026, 1, 1))
    assert len(rec.requests) == 1 and len(out) == len(body["results"])
    assert rec.requests[0].url.params["per-page"] == "200"
