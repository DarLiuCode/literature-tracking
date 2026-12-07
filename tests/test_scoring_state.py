from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from litpipe.config import Area, RankingSettings
from litpipe.dedupe import drop_known, known_keys
from litpipe.embed import embed_library_items
from litpipe.models import Candidate, LibraryItem
from litpipe.scoring import Profile, match_terms, recency_weights, score_candidates, select, similarity_scores
from litpipe.state import State

NOW = datetime(2026, 12, 7, tzinfo=timezone.utc)


def item(key, title, abstract="", days_old=0, version=1, **kw):
    return LibraryItem(key=key, version=version, item_type="journalArticle", title=title, abstract=abstract,
                       date_added=NOW - timedelta(days=days_old), collections=[], **kw)


def cand(title, abstract="", **kw):
    base = dict(title=title, authors=[], abstract=abstract, year=2026, venue=None, doi=None, arxiv_id=None,
                openalex_id=None, url=None, source="arxiv")
    base.update(kw)
    return Candidate(**base)


def unit(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_recency_weights():
    items = [item("a", "t", days_old=0), item("b", "t", days_old=365), item("c", "t", days_old=730),
             LibraryItem("d", 1, "journalArticle", "t", "", None, [])]
    w = recency_weights(items, 365, now=NOW)
    assert w == pytest.approx([1.0, 0.5, 0.25, 0.5])


def test_similarity_topk_weighted_mean():
    profile = Profile(np.stack([unit(1, 0), unit(0, 1), unit(1, 1)]), np.array([1.0, 1.0, 1.0]))
    c = np.stack([unit(1, 0)])
    # sims: 1, 0, .7071 -> top-2 = (1, .7071)
    assert similarity_scores(c, profile, 2)[0] == pytest.approx((1 + 0.70710677) / 2)
    # recency weighting: the less similar item is newer -> pulls the mean towards it
    weighted = Profile(profile.vectors, np.array([0.25, 1.0, 1.0]))
    assert similarity_scores(c, weighted, 2)[0] == pytest.approx((0.25 * 1 + 0.70710677) / 1.25)
    # k larger than profile is clamped
    assert similarity_scores(c, profile, 50)[0] == pytest.approx((1 + 0 + 0.70710677) / 3)
    assert similarity_scores(c, Profile(np.zeros((0, 2)), np.zeros(0)), 5)[0] == 0


def test_match_terms():
    text = "A contact-aware NMPC for aerial manipulation tasks"
    assert match_terms(text, ["contact aware", "nmpc", "manipulation", "INDI", "aerial-manipulation"]) == [
        "contact aware", "nmpc", "manipulation", "aerial-manipulation"]
    assert match_terms("individual control", ["INDI"]) == []


def test_keyword_boost_capped_and_must_have_filter():
    area = Area(name="a", collection="a", keywords=["x"], must_have_any=["contact", "manipulation", "NMPC", "aerial"])
    ranking = RankingSettings(keyword_boost=0.05, keyword_boost_cap=0.12, top_k=1, threshold=0.5)
    profile = Profile(np.stack([unit(1, 0)]), np.array([1.0]))
    cands = [cand("contact NMPC aerial manipulation"), cand("contact only"), cand("unrelated quadrotor")]
    vecs = np.stack([unit(1, 1), unit(1, 1), unit(1, 0)])
    scored = score_candidates(cands, vecs, profile, area, ranking)
    assert [c.title for c in scored] == ["contact NMPC aerial manipulation", "contact only"]  # hard filter
    assert scored[0].score == pytest.approx(0.70710677 + 0.12)  # 4 matches, capped
    assert scored[1].score == pytest.approx(0.70710677 + 0.05)
    assert scored[0].similarity == pytest.approx(0.70710677)


def test_boost_falls_back_to_keywords_without_must_have():
    area = Area(name="a", collection="a", keywords=["INDI", "quadrotor control"])
    ranking = RankingSettings(keyword_boost=0.05, top_k=1)
    profile = Profile(np.stack([unit(1, 0)]), np.array([1.0]))
    (c,) = score_candidates([cand("INDI for quadrotor control")], np.stack([unit(1, 0)]), profile, area, ranking)
    assert c.matched_keywords == ["INDI", "quadrotor control"] and c.score == pytest.approx(1.1)


def test_select_threshold_and_cap():
    ranking = RankingSettings(threshold=0.5, max_per_area_per_run=2)
    cs = [cand(f"t{i}") for i in range(4)]
    for c, s in zip(cs, [0.9, 0.8, 0.6, 0.4]):
        c.score = s
    assert [c.score for c in select(cs, ranking)] == [0.9, 0.8]


def test_ranking_end_to_end_with_fake_embedder(embedder):
    lib = [item("a", "Contact-aware nonlinear model predictive control for aerial manipulators"),
           item("b", "Aerial manipulation with contact force control")]
    profile = Profile(embed_library_items(lib, embedder, None), np.ones(2))
    cands = [cand("Nonlinear model predictive control for aerial manipulation with contact"),
             cand("Large language models for legal document summarization")]
    area = Area(name="a", collection="a", keywords=["x"])
    scored = score_candidates(cands, embedder.embed([c.text for c in cands]), profile, area, RankingSettings())
    assert scored[0].title.startswith("Nonlinear") and scored[0].score > scored[1].score + 0.3


def test_embedding_cache_by_key_and_version(tmp_path, embedder):
    state = State(tmp_path / "s.db")
    items = [item("a", "alpha paper"), item("b", "beta paper")]
    v1 = embed_library_items(items, embedder, state)
    assert embedder.texts_embedded == 2
    v2 = embed_library_items(items, embedder, state)
    assert embedder.texts_embedded == 2 and np.allclose(v1, v2)
    # Version bump (item edited) re-embeds just that item.
    items[1] = item("b", "beta paper revised", version=2)
    embed_library_items(items, embedder, state)
    assert embedder.texts_embedded == 3
    # Persisted across connections.
    state.close()
    embed_library_items(items, embedder, State(tmp_path / "s.db"))
    assert embedder.texts_embedded == 3


def test_drop_known_against_library_trash_and_seen(tmp_path):
    state = State(tmp_path / "s.db")
    library = [item("a", "Paper in my library somewhere", doi="10.1/lib")]
    trash = [item("t", "A trashed paper about something", arxiv_id="2401.00001")]
    surfaced = cand("A paper surfaced in an earlier run", openalex_id="W5")
    rid = state.start_run("area", None)
    state.record_surfaced("area", rid, surfaced, "ZKEY")
    keys = known_keys(library, trash, state.seen_keys())
    cands = [
        cand("Different title, same DOI", doi="https://doi.org/10.1/LIB"),
        cand("Trashed one, new version", arxiv_id="2401.00001v3"),
        cand("A Paper Surfaced in an Earlier Run!"),  # title match against seen state
        cand("Genuinely new paper on INDI control"),
    ]
    assert [c.title for c in drop_known(cands, keys)] == ["Genuinely new paper on INDI control"]


def test_runs_last_success(tmp_path):
    state = State(tmp_path / "s.db")
    assert state.last_success("a") is None
    r1 = state.start_run("a", "2026-12-01")
    state.finish_run(r1, "ok", n_written=3)
    r2 = state.start_run("a", "2026-12-02")
    state.finish_run(r2, "error", message="boom")
    last = state.last_runs()["a"]
    assert last.status == "error" and last.message == "boom"
    assert state.last_success("a") is not None
    assert state.prune_embeddings("m", set()) == 0
