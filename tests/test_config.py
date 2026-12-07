from pathlib import Path

import pytest

from litpipe.config import ConfigError, load_config, load_env

TEMPLATE = Path(__file__).parents[1] / "src/litpipe/templates/config.yaml"


def test_template_config_is_valid():
    cfg = load_config(TEMPLATE)
    assert [a.name for a in cfg.areas] == ["Contact-aware NMPC", "INDI control"]
    assert cfg.ranking.top_k == 5
    assert cfg.llm.enabled is False
    assert cfg.areas[1].must_have_any == []
    assert cfg.area("indi control").collection == "INDI control"


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


@pytest.mark.parametrize(
    "body,msg",
    [
        ("areas: []", "areas"),
        ("ranking: {top_k: 0}\nareas: [{name: a, collection: a, keywords: [x]}]", "top_k"),
        ("areas: [{name: a, collection: a}]", "needs at least one"),
        ("areas: [{name: a/b, collection: a, keywords: [x]}]", "must not contain"),
        ("areas: [{name: a, collection: a, keywords: [x], typo_field: 1}]", "typo_field"),
        ("areas: [{name: a, collection: a, keywords: [x]}, {name: a, collection: b, keywords: [y]}]", "duplicate"),
        ("areas: [\n  - {name: a", "invalid YAML"),
    ],
)
def test_invalid_configs(tmp_path, body, msg):
    p = tmp_path / "c.yaml"
    p.write_text(body)
    with pytest.raises(ConfigError, match=msg):
        load_config(p)


def test_unknown_area(tmp_path):
    cfg = load_config(TEMPLATE)
    with pytest.raises(ConfigError, match="unknown area"):
        cfg.area("nope")


def test_env(tmp_path, monkeypatch):
    for k in ("ZOTERO_LIBRARY_ID", "ZOTERO_API_KEY", "ZOTERO_LIBRARY_TYPE", "OPENALEX_MAILTO"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(ConfigError):
        load_env(tmp_path / "missing.env")
    f = tmp_path / ".env"
    f.write_text("ZOTERO_LIBRARY_ID=123\nZOTERO_API_KEY=abc\nOPENALEX_MAILTO=me@example.org\n")
    env = load_env(f)
    assert env.zotero_library_id == "123" and env.zotero_library_type == "user"
    assert env.openalex_mailto == "me@example.org"
    monkeypatch.setenv("ZOTERO_LIBRARY_TYPE", "team")
    with pytest.raises(ConfigError, match="user"):
        load_env(f)
