from __future__ import annotations

import copy
import hashlib
import itertools
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


class FakeZotero:
    """In-memory stand-in for pyzotero.zotero.Zotero covering the calls litpipe makes."""

    def __init__(self) -> None:
        self.collections_data: list[dict[str, Any]] = []
        self.items_data: list[dict[str, Any]] = []
        self.trash_data: list[dict[str, Any]] = []
        self.calls: list[str] = []
        self.create_batches: list[int] = []
        self.fail_next_create: Exception | None = None
        self.key_info_result: dict[str, Any] = {"access": {"user": {"library": True, "write": True}}}
        self._ids = itertools.count(1)

    def _key(self) -> str:
        return f"K{next(self._ids):07d}"

    # read
    def key_info(self) -> dict[str, Any]:
        self.calls.append("key_info")
        return self.key_info_result

    def everything(self, x: Any) -> Any:
        return x

    def collections(self, **kw: Any) -> list[dict[str, Any]]:
        self.calls.append("collections")
        return copy.deepcopy(self.collections_data)

    def top(self, **kw: Any) -> list[dict[str, Any]]:
        self.calls.append("top")
        return [copy.deepcopy(i) for i in self.items_data if not i["data"].get("parentItem")]

    def trash(self, **kw: Any) -> list[dict[str, Any]]:
        self.calls.append("trash")
        return copy.deepcopy(self.trash_data)

    def item_template(self, itemtype: str, linkmode: str | None = None) -> dict[str, Any]:
        base = {"itemType": itemtype, "title": "", "creators": [], "abstractNote": "", "date": "", "url": "",
                "extra": "", "tags": [], "collections": [], "relations": {}}
        if itemtype == "preprint":
            base.update({"repository": "", "archiveID": "", "DOI": ""})
        elif itemtype == "journalArticle":
            base.update({"publicationTitle": "", "DOI": ""})
        elif itemtype == "conferencePaper":
            base.update({"proceedingsTitle": "", "conferenceName": "", "DOI": ""})
        elif itemtype == "note":
            base = {"itemType": "note", "note": "", "tags": [], "collections": [], "relations": {}}
        elif itemtype == "attachment":
            base = {"itemType": "attachment", "linkMode": linkmode, "title": "", "url": "", "tags": [],
                    "relations": {}, "contentType": "", "charset": ""}
        return base

    # write
    def create_collections(self, payload: list[dict[str, Any]]) -> dict[str, Any]:
        out = {}
        for i, p in enumerate(payload):
            key = self._key()
            self.collections_data.append(
                {"key": key, "data": {"key": key, "name": p["name"], "parentCollection": p["parentCollection"]}}
            )
            out[str(i)] = key
        return {"success": out, "failed": {}}

    def create_items(self, payload: list[dict[str, Any]], parentid: str | None = None) -> dict[str, Any]:
        assert len(payload) <= 50, "Zotero allows at most 50 items per request"
        if self.fail_next_create:
            e, self.fail_next_create = self.fail_next_create, None
            raise e
        self.create_batches.append(len(payload))
        out = {}
        for i, p in enumerate(payload):
            key = self._key()
            data = dict(p, key=key, version=1, dateAdded="2026-12-07T00:00:00Z")
            self.items_data.append({"key": key, "data": data})
            out[str(i)] = key
        return {"success": out, "failed": {}}

    # helpers for tests
    def add_collection(self, name: str, parent: str | None = None) -> str:
        key = self._key()
        self.collections_data.append({"key": key, "data": {"key": key, "name": name, "parentCollection": parent or False}})
        return key

    def add_item(self, title: str, abstract: str = "", collections: list[str] | None = None, **fields: Any) -> str:
        key = self._key()
        data = {"key": key, "version": 1, "itemType": fields.pop("itemType", "journalArticle"), "title": title,
                "abstractNote": abstract, "collections": collections or [], "dateAdded": fields.pop("dateAdded", "2026-01-01T00:00:00Z"),
                "tags": [], **fields}
        self.items_data.append({"key": key, "data": data})
        return key

    def top_level_items(self) -> list[dict[str, Any]]:
        return [i["data"] for i in self.items_data if i["data"]["itemType"] not in ("note", "attachment")]


class HashEmbedder:
    """Deterministic bag-of-words embedder: texts sharing words are similar."""

    model_name = "fake-hash"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.calls = 0
        self.texts_embedded = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        self.texts_embedded += len(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                if len(w) < 3:
                    continue
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


@pytest.fixture
def fake_zot() -> FakeZotero:
    return FakeZotero()


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if anything tries a real socket connection."""
    import socket

    def guard(*a: Any, **k: Any) -> None:
        raise RuntimeError("network access attempted in tests")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
