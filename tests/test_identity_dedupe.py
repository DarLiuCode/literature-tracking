from litpipe.dedupe import dedupe, drop_known
from litpipe.identity import (
    arxiv_id_from_doi, extract_arxiv_id, identity_keys, normalize_arxiv_id, normalize_doi, normalize_title, title_key,
)
from litpipe.models import JOURNAL, PREPRINT, Candidate


def cand(title="A study of contact-aware control", source="arxiv", **kw):
    base = dict(title=title, authors=["X"], abstract="abs", year=2026, venue=None, doi=None, arxiv_id=None,
                openalex_id=None, url=None, source=source)
    base.update(kw)
    return Candidate(**base)


def test_normalizers():
    assert normalize_doi("https://doi.org/10.1109/LRA.2026.1") == "10.1109/lra.2026.1"
    assert normalize_doi("doi: 10.1/X.") == "10.1/x"
    assert normalize_doi("not a doi") is None
    assert normalize_arxiv_id("arXiv:2401.01234v2") == "2401.01234"
    assert normalize_arxiv_id("http://arxiv.org/abs/math.OC/0601001v1") == "math.oc/0601001"
    assert arxiv_id_from_doi("10.48550/arXiv.2401.01234") == "2401.01234"
    assert extract_arxiv_id("Some note\narXiv: 2312.11111") == "2312.11111"
    assert extract_arxiv_id("https://arxiv.org/pdf/2312.11111v3.pdf") == "2312.11111"
    assert normalize_title("Contact-Aware  NMPC: <i>Ãerial</i>") == "contact aware nmpc aerial"
    assert title_key("short") is None
    assert title_key("A Long Enough Title!") == title_key("a long enough title")


def test_identity_keys_include_arxiv_from_doi():
    keys = identity_keys(doi="10.48550/arxiv.2401.01234", title="Some long title here")
    assert "arxiv:2401.01234" in keys and any(k.startswith("title:") for k in keys)


def test_dedupe_by_doi_arxiv_and_title():
    a = cand(arxiv_id="2611.04321", doi="10.1109/LRA.2026.1234567", item_type=PREPRINT, venue="arXiv")
    b = cand(title="Contact-aware control: a study (different)", source="openalex", doi="10.1109/lra.2026.1234567",
             openalex_id="W1", venue="IEEE RA-L", item_type=JOURNAL, abstract="a much longer abstract here")
    c = cand(title="Another Paper Entirely Different", arxiv_id="2611.00001v1")
    d = cand(title="Another paper, entirely different!", source="openalex", openalex_id="W2")
    out = dedupe([a, b, c, d])
    assert len(out) == 2
    merged = next(x for x in out if x.doi)
    assert merged.source == "arxiv+openalex"
    assert merged.venue == "IEEE RA-L" and merged.item_type == JOURNAL
    assert merged.arxiv_id == "2611.04321" and merged.openalex_id == "W1"
    assert merged.abstract == "a much longer abstract here"


def test_dedupe_bridging_groups():
    a = cand(title="First title that is long", doi="10.1/a")
    b = cand(title="Second title that is long", arxiv_id="2401.00001")
    bridge = cand(title="Third title that is long", doi="10.1/a", arxiv_id="2401.00001")
    out = dedupe([a, b, bridge])
    assert len(out) == 1
    # Keys of the absorbed group still route to the merged one.
    again = dedupe([a, b, bridge, cand(title="Second title that is long")])
    assert len(again) == 1


def test_drop_known():
    a = cand(doi="10.1/a")
    b = cand(title="Totally new paper title", arxiv_id="2401.99999")
    known = set(identity_keys(doi="10.1/A"))
    assert drop_known([a, b], known) == [b]
