import pytest

from litpipe.zotero_client import ZoteroClient, ZoteroError, parse_item


@pytest.fixture
def zc(fake_zot):
    return ZoteroClient(fake_zot, sleep=lambda s: None)


def test_tree_and_resolve(fake_zot, zc):
    robo = fake_zot.add_collection("Robotics")
    nmpc = fake_zot.add_collection("NMPC", robo)
    fake_zot.add_collection("Old", nmpc)
    other = fake_zot.add_collection("Control")
    fake_zot.add_collection("NMPC", other)
    lines = zc.tree_lines()
    assert lines[0].startswith("Control")
    assert any("Robotics/NMPC/Old" in l for l in lines)
    assert zc.resolve_collection("Robotics/NMPC") == nmpc
    assert zc.resolve_collection("robotics") == robo
    with pytest.raises(ZoteroError, match="ambiguous"):
        zc.resolve_collection("NMPC")
    with pytest.raises(ZoteroError, match="not found"):
        zc.resolve_collection("Nope")


def test_descendants_excludes_subtree(fake_zot, zc):
    root = fake_zot.add_collection("Root")
    a = fake_zot.add_collection("A", root)
    inbox = fake_zot.add_collection("Inbox", root)
    deep = fake_zot.add_collection("Deep", inbox)
    assert zc.descendants(root) == {root, a, inbox, deep}
    assert zc.descendants(root, exclude=[inbox]) == {root, a}


def test_ensure_inbox_area_idempotent(fake_zot, zc):
    k1 = zc.ensure_inbox_area("Inbox", "INDI control")
    k2 = zc.ensure_inbox_area("Inbox", "INDI control")
    assert k1 == k2
    assert len(fake_zot.collections_data) == 2
    assert zc.path(k1) == "Inbox/INDI control"
    # A fresh client sees the persisted tree too.
    assert ZoteroClient(fake_zot).ensure_inbox_area("Inbox", "INDI control") == k1


def test_parse_item_identities():
    raw = {"key": "A", "version": 3, "data": {
        "key": "A", "version": 3, "itemType": "preprint", "title": "T", "abstractNote": "abs",
        "dateAdded": "2025-02-01T10:00:00Z", "collections": ["C"], "archiveID": "arXiv:2401.01234",
        "extra": "OpenAlex: W123\nDOI: 10.1000/XYZ", "tags": [{"tag": "rejected"}]}}
    it = parse_item(raw)
    assert it.arxiv_id == "2401.01234" and it.doi == "10.1000/xyz" and it.openalex_id == "W123"
    assert it.tags == ["rejected"] and it.date_added.year == 2025
    assert parse_item({"data": {"key": "n", "itemType": "note"}}) is None
    url_item = parse_item({"data": {"key": "B", "itemType": "journalArticle", "url": "https://arxiv.org/abs/2312.00001v2"}})
    assert url_item.arxiv_id == "2312.00001"


def test_create_items_batches_of_50(fake_zot, zc):
    keys = zc.create_items([{"itemType": "journalArticle", "title": f"t{i}"} for i in range(120)])
    assert fake_zot.create_batches == [50, 50, 20]
    assert len(keys) == 120 and all(keys)


def test_create_items_failure_is_contained(fake_zot, zc):
    class InvalidItemFieldsError(Exception):
        pass

    fake_zot.fail_next_create = InvalidItemFieldsError("bad field")
    keys = zc.create_items([{"title": f"t{i}"} for i in range(60)])
    assert keys[:50] == [None] * 50 and all(keys[50:])


def test_reads_retry_transient(fake_zot):
    calls = {"n": 0}
    orig = fake_zot.top

    def flaky(**kw):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("boom")
        return orig()

    fake_zot.top = flaky
    fake_zot.add_item("Paper one about things")
    zc = ZoteroClient(fake_zot, sleep=lambda s: None)
    assert len(zc.library_items()) == 1 and calls["n"] == 3


def test_auth_error_not_retried(fake_zot):
    class UserNotAuthorisedError(Exception):
        pass

    def bad():
        raise UserNotAuthorisedError("403")

    fake_zot.key_info = bad
    with pytest.raises(ZoteroError, match="403"):
        ZoteroClient(fake_zot, sleep=lambda s: None).verify()


def test_write_access():
    info = {"access": {"user": {"write": True}, "groups": {"all": {"write": False}}}}
    assert ZoteroClient.has_write_access(info, "user", "1")
    assert not ZoteroClient.has_write_access(info, "group", "9")


def test_resolve_ignores_inbox_tree(fake_zot, zc):
    real = fake_zot.add_collection("INDI control")
    inbox_area = zc.ensure_inbox_area("Inbox", "INDI control")
    with pytest.raises(ZoteroError, match="ambiguous"):
        zc.resolve_collection("INDI control")
    inbox_tree = zc.descendants(zc.inbox_key("Inbox", create=False))
    assert inbox_area in inbox_tree
    assert zc.resolve_collection("INDI control", exclude=inbox_tree) == real
