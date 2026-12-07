from datetime import date, datetime, timedelta, timezone

import pytest

from litpipe.config import Config
from litpipe.http import SourceError
from litpipe.models import CONFERENCE, JOURNAL, PREPRINT, Candidate
from litpipe.pipeline import Pipeline
from litpipe.state import State
from litpipe.zotero_client import ZoteroClient

TODAY = date(2026, 12, 7)


def mkcand(title, abstract, source="arxiv", **kw):
    base = dict(title=title, authors=["Jane Doe", "Smith, John"], abstract=abstract, year=2026, venue=None, doi=None,
                arxiv_id=None, openalex_id=None, url=None, source=source, published=date(2026, 12, 3),
                item_type=PREPRINT if source == "arxiv" else JOURNAL)
    base.update(kw)
    return Candidate(**base)


class StaticSource:
    def __init__(self, name, cands, fail=False):
        self.name = name
        self.cands = cands
        self.fail = fail
        self.calls = []

    def fetch(self, area, since):
        self.calls.append((area.name, since))
        if self.fail:
            raise SourceError("GET export.arxiv.org failed after 5 attempts: ReadTimeout")
        return [Candidate(**{**c.__dict__, "authors": list(c.authors)}) for c in self.cands]


def make_cfg(tmp_path, **ranking):
    return Config.model_validate({
        "ranking": {"threshold": 0.3, "top_k": 2, **ranking},
        "state_path": str(tmp_path / "state.db"),
        "areas": [
            {"name": "Contact-aware NMPC", "collection": "Robotics/NMPC", "keywords": ["model predictive control"],
             "must_have_any": ["contact", "manipulation", "NMPC"]},
            {"name": "INDI control", "collection": "INDI", "keywords": ["incremental nonlinear dynamic inversion"]},
        ],
    })


@pytest.fixture
def library(fake_zot):
    robo = fake_zot.add_collection("Robotics")
    nmpc = fake_zot.add_collection("NMPC", robo)
    sub = fake_zot.add_collection("Older", nmpc)
    indi = fake_zot.add_collection("INDI")
    fake_zot.add_item("Contact-aware nonlinear model predictive control for aerial manipulation",
                      "We propose NMPC with contact dynamics for aerial manipulators.", [nmpc])
    fake_zot.add_item("Whole-body MPC for contact-rich manipulation with legged robots",
                      "Model predictive control through contact.", [sub])
    fake_zot.add_item("Incremental nonlinear dynamic inversion for quadrotor control",
                      "INDI attitude control robust to model uncertainty.", [indi])
    fake_zot.add_item("Already have this aerial contact NMPC paper", "dup", [indi], DOI="10.1/have")
    fake_zot.trash_data.append({"key": "TR", "data": {"key": "TR", "itemType": "preprint",
                                "title": "A trashed paper on NMPC contact manipulation", "archiveID": "arXiv:2612.00009"}})
    return {"nmpc": nmpc, "indi": indi}


def sources():
    arxiv = StaticSource("arxiv", [
        mkcand("Nonlinear model predictive control for aerial manipulation with contact", "NMPC contact aerial manipulator",
               arxiv_id="2612.00001", url="https://arxiv.org/abs/2612.00001"),
        mkcand("Incremental nonlinear dynamic inversion for fixed-wing aircraft", "INDI control of aircraft",
               arxiv_id="2612.00002", url="https://arxiv.org/abs/2612.00002"),
        mkcand("Diffusion models for image generation", "images", arxiv_id="2612.00003"),
        mkcand("Trashed again: NMPC contact manipulation", "contact", arxiv_id="2612.00009v2"),
    ])
    openalex = StaticSource("openalex", [
        mkcand("Nonlinear Model Predictive Control for Aerial Manipulation with Contact", "NMPC contact aerial manipulator, journal version",
               source="openalex", doi="10.1109/lra.2026.1", openalex_id="W1", arxiv_id="2612.00001", venue="IEEE RA-L"),
        mkcand("Contact NMPC in the library already", "x", source="openalex", doi="10.1/HAVE", openalex_id="W2"),
        mkcand("Incremental nonlinear dynamic inversion with contact for aerial manipulation", "INDI contact NMPC manipulation",
               source="openalex", openalex_id="W3", item_type=CONFERENCE, venue="ICRA 2026", doi="10.1109/icra.2026.3"),
    ])
    return [arxiv, openalex]


def make_pipe(cfg, fake_zot, embedder, srcs=None, dry_run=False, noter=None):
    state = State(cfg.state_path)
    zc = ZoteroClient(fake_zot, sleep=lambda s: None)
    return Pipeline(cfg, zc, state, embedder, srcs or sources(), noter, dry_run=dry_run, today=TODAY), state


def inbox_items(fake_zot):
    inbox_keys = {c["key"] for c in fake_zot.collections_data if c["data"]["name"] in ("Contact-aware NMPC", "INDI control")}
    return [i for i in fake_zot.top_level_items() if set(i["collections"]) & inbox_keys]


def test_dry_run_writes_nothing(tmp_path, fake_zot, library, embedder):
    cfg = make_cfg(tmp_path)
    pipe, state = make_pipe(cfg, fake_zot, embedder, dry_run=True)
    n_coll, n_items = len(fake_zot.collections_data), len(fake_zot.items_data)
    report = pipe.run()
    nmpc, indi = report.results
    assert nmpc.status == "ok" and nmpc.profile_size == 2
    titles = [c.title for c in nmpc.scored]
    assert "Diffusion models for image generation" not in titles  # must_have filter
    assert not any("library already" in t or "Trashed" in t for t in titles)  # library + trash dedupe
    merged = next(c for c in nmpc.selected if c.doi == "10.1109/lra.2026.1")
    assert merged.source == "arxiv+openalex" and merged.venue == "IEEE RA-L"
    # The same paper is not offered again by the second area.
    assert all(c.identity_keys()[0] not in {k for s in nmpc.selected for k in s.identity_keys()} for c in indi.selected)
    assert (len(fake_zot.collections_data), len(fake_zot.items_data)) == (n_coll, n_items)
    assert state.seen_keys() == set() and state.last_runs() == {}


def test_real_run_then_second_run_is_idempotent(tmp_path, fake_zot, library, embedder):
    cfg = make_cfg(tmp_path)
    pipe, state = make_pipe(cfg, fake_zot, embedder)
    report = pipe.run()
    written = sum(r.written for r in report.results)
    assert written >= 2 and all(r.status == "ok" for r in report.results)

    items = inbox_items(fake_zot)
    assert len(items) == written
    coll_paths = {pipe.zc.path(c["key"]) for c in fake_zot.collections_data}
    assert {"Inbox", "Inbox/Contact-aware NMPC", "Inbox/INDI control"} <= coll_paths

    rl = next(i for i in items if i.get("DOI") == "10.1109/lra.2026.1")
    assert rl["itemType"] == "journalArticle" and rl["publicationTitle"] == "IEEE RA-L"
    tags = {t["tag"] for t in rl["tags"]}
    assert "auto" in tags and "auto:source=arxiv" in tags and "auto:source=openalex" in tags
    assert any(t.startswith("auto:score=0.") for t in tags)
    assert "arXiv: 2612.00001" in rl["extra"] and "OpenAlex: W1" in rl["extra"]
    assert rl["creators"][1] == {"creatorType": "author", "firstName": "John", "lastName": "Smith"}
    conf = next((i for i in items if i["itemType"] == "conferencePaper"), None)
    if conf:
        assert conf["proceedingsTitle"] == "ICRA 2026"
    links = [i["data"] for i in fake_zot.items_data if i["data"].get("linkMode") == "linked_url"]
    assert {l["parentItem"] for l in links} <= {i["key"] for i in items} and links

    # Second run with a fresh client: everything is now in the library and in state.
    state.close()
    pipe2, state2 = make_pipe(cfg, fake_zot, embedder)
    before = len(fake_zot.items_data)
    report2 = pipe2.run()
    assert sum(r.written for r in report2.results) == 0
    assert len(fake_zot.items_data) == before
    assert all(r.status == "ok" for r in report2.results)


def test_deleted_items_never_resurface(tmp_path, fake_zot, library, embedder):
    cfg = make_cfg(tmp_path)
    pipe, state = make_pipe(cfg, fake_zot, embedder)
    pipe.run()
    # User deletes everything from the inbox (permanently, not via trash).
    inbox = {i["key"] for i in inbox_items(fake_zot)}
    fake_zot.items_data = [i for i in fake_zot.items_data if i["key"] not in inbox and i["data"].get("parentItem") not in inbox]
    pipe2, _ = make_pipe(cfg, fake_zot, embedder)
    assert sum(r.written for r in pipe2.run().results) == 0


def test_failing_source_does_not_abort_run(tmp_path, fake_zot, library, embedder):
    cfg = make_cfg(tmp_path)
    arxiv, openalex = sources()
    arxiv.fail = True
    pipe, state = make_pipe(cfg, fake_zot, embedder, [arxiv, openalex])
    report = pipe.run()
    assert all(r.status == "partial" for r in report.results)
    assert any("arxiv failed" in w for w in report.results[0].warnings)
    assert sum(r.written for r in report.results) >= 1  # OpenAlex results still written
    # A partial run does not advance the window: the next run re-covers it.
    assert state.last_success("Contact-aware NMPC") is None


def test_failing_area_does_not_abort_others(tmp_path, fake_zot, library, embedder):
    cfg = make_cfg(tmp_path)
    cfg.areas[0].collection = "Does not exist"
    pipe, state = make_pipe(cfg, fake_zot, embedder)
    report = pipe.run()
    assert report.results[0].status == "error" and "not found" in report.results[0].error
    assert report.results[1].status == "ok" and not report.all_failed
    assert state.last_runs()["Contact-aware NMPC"].status == "error"


def test_since_window(tmp_path, fake_zot, library, embedder):
    cfg = make_cfg(tmp_path)
    srcs = sources()
    pipe, state = make_pipe(cfg, fake_zot, embedder, srcs, dry_run=True)
    pipe.run(cfg.areas[:1])
    arxiv_since = srcs[0].calls[0][1]
    openalex_since = srcs[1].calls[0][1]
    assert arxiv_since == TODAY - timedelta(days=7)
    assert openalex_since == TODAY - timedelta(days=30)
    # After a successful run, the window starts at the last run minus the overlap.
    rid = state.start_run("Contact-aware NMPC", None)
    state.finish_run(rid, "ok")
    pipe.run(cfg.areas[:1])
    assert srcs[0].calls[1][1] == datetime.now(timezone.utc).date() - timedelta(days=3)
    # --since overrides everything, for all sources.
    pipe.run(cfg.areas[:1], since=date(2026, 1, 1))
    assert srcs[0].calls[2][1] == srcs[1].calls[2][1] == date(2026, 1, 1)


def test_inbox_items_excluded_until_triaged(tmp_path, fake_zot, library, embedder):
    cfg = make_cfg(tmp_path)
    pipe, state = make_pipe(cfg, fake_zot, embedder)
    pipe.run()
    pipe2, _ = make_pipe(cfg, fake_zot, embedder, dry_run=True)
    assert pipe2.run().results[0].profile_size == 2  # Inbox items don't count
    # Triage: move one surfaced item into the real collection -> it joins the profile.
    item = next(i for i in fake_zot.items_data if i["data"].get("DOI") == "10.1109/lra.2026.1")
    item["data"]["collections"] = [library["nmpc"]]
    pipe3, _ = make_pipe(cfg, fake_zot, embedder, dry_run=True)
    assert pipe3.run().results[0].profile_size == 3


def test_empty_collection_uses_keyword_profile(tmp_path, fake_zot, embedder):
    fake_zot.add_collection("Robotics")
    fake_zot.add_collection("INDI")
    r = fake_zot.collections_data[0]["key"]
    fake_zot.add_collection("NMPC", r)
    cfg = make_cfg(tmp_path)
    pipe, _ = make_pipe(cfg, fake_zot, embedder, dry_run=True)
    report = pipe.run()
    assert report.results[0].profile_size == 0 and report.results[0].scored


def test_write_failure_is_not_recorded(tmp_path, fake_zot, library, embedder):
    class TooManyRequestsError(Exception):
        pass

    cfg = make_cfg(tmp_path)
    pipe, state = make_pipe(cfg, fake_zot, embedder)
    pipe.zc.retries = 0
    orig = fake_zot.create_items
    calls = {"n": 0}

    def flaky(payload, parentid=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TooManyRequestsError("429")
        return orig(payload)

    fake_zot.create_items = flaky
    report = pipe.run(cfg.areas[:1])
    assert report.results[0].written == 0 and report.results[0].status == "partial"
    assert state.seen_keys() == set()


def test_llm_notes_attached(tmp_path, fake_zot, library, embedder):
    class Noter:
        def note(self, area, cand):
            return f"Relevant to {area.name} <because>."

    cfg = make_cfg(tmp_path)
    pipe, state = make_pipe(cfg, fake_zot, embedder, noter=Noter())
    pipe.run(cfg.areas[:1])
    notes = [i["data"] for i in fake_zot.items_data if i["data"]["itemType"] == "note"]
    assert notes and "Relevant to Contact-aware NMPC &lt;because&gt;." in notes[0]["note"]
    row = state.surfaced_since(datetime(2000, 1, 1, tzinfo=timezone.utc))[0]
    assert row["llm_note"].startswith("Relevant to")
