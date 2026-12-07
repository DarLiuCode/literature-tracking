from typer.testing import CliRunner

from litpipe import cli
from litpipe.zotero_client import ZoteroClient

runner = CliRunner()


def test_init_creates_files_and_verifies(tmp_path, monkeypatch, fake_zot):
    monkeypatch.chdir(tmp_path)
    for k in ("ZOTERO_LIBRARY_ID", "ZOTERO_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    res = runner.invoke(cli.app, ["init"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "config.yaml").exists() and (tmp_path / ".env").exists()
    assert "Fill in" in res.output

    (tmp_path / ".env").write_text("ZOTERO_LIBRARY_ID=1\nZOTERO_API_KEY=k\nOPENALEX_MAILTO=a@b.c\n")
    monkeypatch.setattr(cli, "make_zotero", lambda env_file: ZoteroClient(fake_zot))
    res = runner.invoke(cli.app, ["init"])
    assert res.exit_code == 0, res.output
    assert "Zotero key OK" in res.output and "exists" in res.output


def test_collections_prints_tree(monkeypatch, fake_zot):
    p = fake_zot.add_collection("Robotics")
    fake_zot.add_collection("INDI control", p)
    monkeypatch.setattr(cli, "make_zotero", lambda env_file: ZoteroClient(fake_zot))
    res = runner.invoke(cli.app, ["collections"])
    assert res.exit_code == 0, res.output
    assert "Robotics/INDI control" in res.output
