"""Thin wrapper around pyzotero: library snapshot, collection tree, Inbox creation, batched writes."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from litpipe.config import Env
from litpipe.http import retry_call
from litpipe.identity import arxiv_id_from_doi, extract_arxiv_id, normalize_arxiv_id, normalize_doi, normalize_openalex_id
from litpipe.models import LibraryItem

log = logging.getLogger(__name__)

BATCH_SIZE = 50  # Zotero write limit per request
SKIP_TYPES = {"attachment", "note", "annotation"}
_NO_RETRY = {"UserNotAuthorisedError", "ResourceNotFoundError", "InvalidItemFieldsError", "UnsupportedParamsError",
             "MissingCredentialsError", "TooManyItemsError", "ConflictError", "PreConditionFailedError"}
# For writes only retry errors where the request certainly did not take effect.
_WRITE_RETRY = {"TooManyRequestsError", "ConnectError", "ConnectTimeout", "PoolTimeout"}


class ZoteroError(Exception):
    pass


@dataclass(frozen=True)
class Collection:
    key: str
    name: str
    parent: str | None


def _read_retryable(e: Exception) -> bool:
    return type(e).__name__ not in _NO_RETRY


def _write_retryable(e: Exception) -> bool:
    return type(e).__name__ in _WRITE_RETRY


def _parse_date(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_item(raw: dict[str, Any]) -> LibraryItem | None:
    d = raw.get("data", raw)
    if d.get("itemType") in SKIP_TYPES or d.get("parentItem"):
        return None
    extra = d.get("extra", "") or ""
    doi = normalize_doi(d.get("DOI"))
    if not doi:
        m = re.search(r"^DOI:\s*(\S+)", extra, re.I | re.M)
        doi = normalize_doi(m.group(1)) if m else None
    arxiv = (
        normalize_arxiv_id(d.get("archiveID"))
        if "arxiv" in (d.get("archiveID") or "").lower()
        else None
    ) or extract_arxiv_id(extra) or extract_arxiv_id(d.get("url")) or arxiv_id_from_doi(doi)
    m = re.search(r"^OpenAlex:\s*(\S+)", extra, re.I | re.M)
    return LibraryItem(
        key=d["key"],
        version=int(d.get("version", raw.get("version", 0)) or 0),
        item_type=d.get("itemType", ""),
        title=(d.get("title") or "").strip(),
        abstract=(d.get("abstractNote") or "").strip(),
        date_added=_parse_date(d.get("dateAdded")),
        collections=list(d.get("collections") or []),
        doi=doi,
        arxiv_id=arxiv,
        openalex_id=normalize_openalex_id(m.group(1)) if m else None,
        tags=[t.get("tag", "") for t in d.get("tags") or []],
    )


class ZoteroClient:
    def __init__(self, zot: Any, *, retries: int = 4, sleep: Callable[[float], None] = time.sleep) -> None:
        self.zot = zot
        self.retries = retries
        self._sleep = sleep
        self._collections: list[Collection] | None = None
        self._templates: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_env(cls, env: Env) -> "ZoteroClient":
        from pyzotero import zotero

        return cls(zotero.Zotero(env.zotero_library_id, env.zotero_library_type, env.zotero_api_key))

    # -- low level -------------------------------------------------------
    def _read(self, what: str, fn: Callable[[], Any]) -> Any:
        try:
            return retry_call(fn, what=f"Zotero {what}", retries=self.retries, is_retryable=_read_retryable, sleep=self._sleep)
        except Exception as e:
            raise ZoteroError(f"Zotero {what} failed: {type(e).__name__}: {e}") from e

    def _write(self, what: str, fn: Callable[[], Any]) -> Any:
        try:
            return retry_call(fn, what=f"Zotero {what}", retries=self.retries, is_retryable=_write_retryable, sleep=self._sleep)
        except Exception as e:
            raise ZoteroError(f"Zotero {what} failed: {type(e).__name__}: {e}") from e

    # -- credentials -----------------------------------------------------
    def verify(self) -> dict[str, Any]:
        """Return key info; raise ZoteroError when the key is invalid."""
        info = self._read("key check", lambda: self.zot.key_info())
        return info if isinstance(info, dict) else {}

    @staticmethod
    def has_write_access(info: dict[str, Any], library_type: str, library_id: str) -> bool:
        access = info.get("access", {})
        if library_type == "user":
            return bool(access.get("user", {}).get("write"))
        groups = access.get("groups", {})
        g = groups.get(str(library_id)) or groups.get("all") or {}
        return bool(g.get("write"))

    # -- collections -----------------------------------------------------
    def collections(self, refresh: bool = False) -> list[Collection]:
        if self._collections is None or refresh:
            raw = self._read("list collections", lambda: self.zot.everything(self.zot.collections()))
            self._collections = [
                Collection(c["data"]["key"], c["data"]["name"], c["data"].get("parentCollection") or None)
                for c in raw
            ]
        return self._collections

    def children(self, key: str | None) -> list[Collection]:
        return sorted((c for c in self.collections() if c.parent == key), key=lambda c: c.name.lower())

    def path(self, key: str) -> str:
        by_key = {c.key: c for c in self.collections()}
        parts: list[str] = []
        cur = by_key.get(key)
        while cur:
            parts.append(cur.name)
            cur = by_key.get(cur.parent) if cur.parent else None
        return "/".join(reversed(parts))

    def tree_lines(self) -> list[str]:
        lines: list[str] = []

        def walk(parent: str | None, depth: int) -> None:
            for c in self.children(parent):
                lines.append(f"{'  ' * depth}{c.name}    [{self.path(c.key)}]")
                walk(c.key, depth + 1)

        walk(None, 0)
        return lines

    def resolve_collection(self, name_or_path: str, exclude: Iterable[str] = ()) -> str:
        """Resolve 'Name' or 'Parent/Child' to a collection key, ignoring collections in ``exclude``."""
        target = name_or_path.strip().strip("/")
        excluded = set(exclude)
        pool = [c for c in self.collections() if c.key not in excluded]
        if "/" in target:
            matches = [c.key for c in pool if self.path(c.key).lower() == target.lower()]
        else:
            matches = [c.key for c in pool if c.name.lower() == target.lower()]
        if not matches:
            raise ZoteroError(f"collection {name_or_path!r} not found (see `litpipe collections`)")
        if len(matches) > 1:
            paths = [self.path(k) for k in matches]
            raise ZoteroError(f"collection name {name_or_path!r} is ambiguous; use a full path: {paths}")
        return matches[0]

    def descendants(self, key: str, exclude: Iterable[str] = ()) -> set[str]:
        """Key plus all subcollection keys, skipping excluded subtrees."""
        excluded = set(exclude)
        out: set[str] = set()
        stack = [key]
        while stack:
            k = stack.pop()
            if k in excluded or k in out:
                continue
            out.add(k)
            stack.extend(c.key for c in self.collections() if c.parent == k)
        return out

    def find_child(self, parent: str | None, name: str) -> str | None:
        for c in self.collections():
            if c.parent == parent and c.name == name:
                return c.key
        return None

    def ensure_collection(self, name: str, parent: str | None = None) -> str:
        existing = self.find_child(parent, name)
        if existing:
            return existing
        payload = {"name": name, "parentCollection": parent or False}
        resp = self._write(f"create collection {name!r}", lambda: self.zot.create_collections([payload]))
        key = (resp.get("success") or {}).get("0")
        if not key:
            raise ZoteroError(f"could not create collection {name!r}: {resp.get('failed')}")
        log.info("created Zotero collection %s", name if not parent else f"{self.path(parent)}/{name}")
        assert self._collections is not None
        self._collections.append(Collection(key, name, parent))
        return key

    def inbox_key(self, inbox_name: str, create: bool) -> str | None:
        return self.ensure_collection(inbox_name) if create else self.find_child(None, inbox_name)

    def ensure_inbox_area(self, inbox_name: str, area_name: str) -> str:
        return self.ensure_collection(area_name, self.ensure_collection(inbox_name))

    # -- items -----------------------------------------------------------
    def library_items(self) -> list[LibraryItem]:
        raw = self._read("list library items", lambda: self.zot.everything(self.zot.top()))
        return [i for i in (parse_item(r) for r in raw) if i]

    def trash_items(self) -> list[LibraryItem]:
        raw = self._read("list trash", lambda: self.zot.everything(self.zot.trash()))
        return [i for i in (parse_item(r) for r in raw) if i]

    def item_template(self, item_type: str, linkmode: str | None = None) -> dict[str, Any]:
        cache_key = f"{item_type}:{linkmode}"
        if cache_key not in self._templates:
            self._templates[cache_key] = self._read(
                f"item template {item_type}", lambda: self.zot.item_template(item_type, linkmode) if linkmode
                else self.zot.item_template(item_type)
            )
        return dict(self._templates[cache_key])

    def create_items(self, payloads: list[dict[str, Any]]) -> list[str | None]:
        """Create items in batches of 50. Returns the new key per payload, None where it failed."""
        keys: list[str | None] = []
        for start in range(0, len(payloads), BATCH_SIZE):
            batch = payloads[start : start + BATCH_SIZE]
            try:
                resp = self._write("create items", lambda b=batch: self.zot.create_items(b))
            except ZoteroError as e:
                log.error("%s", e)
                keys.extend([None] * len(batch))
                continue
            success = resp.get("success") or {}
            for idx, err in (resp.get("failed") or {}).items():
                log.error("Zotero rejected item %r: %s", batch[int(idx)].get("title", "?"), err)
            keys.extend(success.get(str(i)) for i in range(len(batch)))
        return keys
