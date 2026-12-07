from datetime import date, datetime, timedelta, timezone

import yaml
from typer.testing import CliRunner

from litpipe import cli
from litpipe.digest import render_digest
from litpipe.state import State
from litpipe.zotero_client import ZoteroClient

from .test_pipeline import sources

runner = CliRunner()


def setup(tmp_path, monkeypatch, fake_zot, embedder, llm=False):
    monkeypatch.chdir(tmp_path)
    from rich.console import Console

    monkeypatch.setattr(cli, "console", Console(width=250))
    robo = fake_zot.add_collection("NMPC")
    fake_zot.add_item("Contact-aware nonlinear model predictive control for aerial manipulation",
                      "NMPC contact aerial manipulator", [robo])
    cfg = {"ranking": {"threshold": 0.3}, "llm": {"enabled": llm},
           "areas": [{"name": "NMPC", "collection": "NMPC", "keywords": ["model predictive control"]}]}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / ".env").write_text("ZOTERO_LIBRARY_ID=42\nZOTERO_API_KEY=k\n")
    monkeypatch.setattr(cli, "make_zotero", lambda env_file: ZoteroClient(fake_zot))
    monkeypatch.setattr(cli, "make_embedder", lambda cfg: embedder)
    monkeypatch.setattr(cli, "make_sources", lambda cfg, env: sources())


def test_run_dry_run_prints_table(tmp_path, monkeypatch, fake_zot, embedder):
    setup(tmp_path, monkeypatch, fake_zot, embedder)
    res = runner.invoke(cli.app, ["run", "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "score" in res.output and "would add" in res.output and "nonlinear model" in res.output.lower()
    assert not State(tmp_path / "state.db").seen_keys()


def test_run_status_digest_flow(tmp_path, monkeypatch, fake_zot, embedder):
    setup(tmp_path, monkeypatch, fake_zot, embedder, llm=True)

    class Noter:
        def note(self, area, cand):
            return "Directly about contact-aware NMPC."

    monkeypatch.setattr(cli, "make_noter", lambda cfg, env: Noter())
    res = runner.invoke(cli.app, ["run", "--area", "nmpc"])
    assert res.exit_code == 0, res.output
    assert "NMPC: added" in res.output
    res = runner.invoke(cli.app, ["run"])
    assert "added 0" in res.output  # idempotent

    res = runner.invoke(cli.app, ["status"])
    assert res.exit_code == 0 and "ok" in res.output and "threshold 0.3" in res.output

    res = runner.invoke(cli.app, ["digest", "--days", "2"])
    assert res.exit_code == 0, res.output
    files = list((tmp_path / "digests").glob("*.md"))
    assert len(files) == 1
    text = files[0].read_text()
    assert "## NMPC" in text and "zotero://select/library/items/" in text
    assert "> Directly about contact-aware NMPC." in text and "IEEE RA-L" in text


def test_run_no_llm_flag(tmp_path, monkeypatch, fake_zot, embedder):
    setup(tmp_path, monkeypatch, fake_zot, embedder, llm=True)

    def boom(cfg, env):
        raise AssertionError("noter should not be built with --no-llm")

    monkeypatch.setattr(cli, "make_noter", boom)
    assert runner.invoke(cli.app, ["run", "--no-llm"]).exit_code == 0


def test_run_bad_area_and_bad_since(tmp_path, monkeypatch, fake_zot, embedder):
    setup(tmp_path, monkeypatch, fake_zot, embedder)
    assert "unknown area" in runner.invoke(cli.app, ["run", "--area", "nope"]).output
    assert runner.invoke(cli.app, ["run", "--since", "12/01/2026"]).exit_code != 0


def test_run_all_areas_failing_exits_nonzero(tmp_path, monkeypatch, fake_zot, embedder):
    setup(tmp_path, monkeypatch, fake_zot, embedder)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(
        {"areas": [{"name": "X", "collection": "Missing", "keywords": ["x"]}]}))
    res = runner.invoke(cli.app, ["run"])
    assert res.exit_code == 1 and "failed" in res.output


def test_digest_empty(tmp_path):
    state = State(tmp_path / "s.db")
    text = render_digest(state, 1)
    assert "0 new item(s)" in text and "Nothing new." in text


def test_group_library_links(tmp_path):
    from litpipe.digest import zotero_link

    assert zotero_link("ABC", "group", "99") == "zotero://select/groups/99/items/ABC"
