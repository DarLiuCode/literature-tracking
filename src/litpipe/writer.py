"""Build Zotero item payloads for candidates and write them (parents, then link/note children)."""

from __future__ import annotations

import html
import logging
from typing import Any

from litpipe.models import CONFERENCE, JOURNAL, PREPRINT, Candidate
from litpipe.zotero_client import ZoteroClient

log = logging.getLogger(__name__)

TAG_AUTO = "auto"


def split_name(name: str) -> dict[str, str]:
    name = " ".join(name.split())
    if "," in name:
        last, first = (p.strip() for p in name.split(",", 1))
        return {"creatorType": "author", "firstName": first, "lastName": last}
    parts = name.rsplit(" ", 1)
    if len(parts) == 1:
        return {"creatorType": "author", "name": name}
    return {"creatorType": "author", "firstName": parts[0], "lastName": parts[1]}


def tags_for(cand: Candidate) -> list[dict[str, str]]:
    tags = [TAG_AUTO, f"auto:score={cand.score:.2f}"] + [f"auto:source={s}" for s in cand.sources]
    return [{"tag": t} for t in tags]


def extra_for(cand: Candidate) -> str:
    lines = []
    if cand.arxiv_id:
        lines.append(f"arXiv: {cand.arxiv_id}")
    if cand.openalex_id:
        lines.append(f"OpenAlex: {cand.openalex_id}")
    if cand.doi and cand.item_type not in (PREPRINT, JOURNAL, CONFERENCE):
        lines.append(f"DOI: {cand.doi}")
    return "\n".join(lines)


def build_item(template: dict[str, Any], cand: Candidate, collection_key: str) -> dict[str, Any]:
    item = dict(template)

    def put(field: str, value: Any) -> None:
        if value and field in item:
            item[field] = value

    put("title", cand.title)
    item["creators"] = [split_name(a) for a in cand.authors if a.strip()]
    put("abstractNote", cand.abstract)
    put("date", cand.published.isoformat() if cand.published else (str(cand.year) if cand.year else ""))
    put("url", cand.url)
    put("DOI", cand.doi)
    put("extra", extra_for(cand))
    if cand.item_type == PREPRINT:
        put("repository", "arXiv" if cand.arxiv_id else cand.venue)
        put("archiveID", f"arXiv:{cand.arxiv_id}" if cand.arxiv_id else "")
    elif cand.item_type == CONFERENCE:
        put("proceedingsTitle", cand.venue)
    else:
        put("publicationTitle", cand.venue)
    item["collections"] = [collection_key]
    item["tags"] = tags_for(cand)
    return item


def build_children(zc: ZoteroClient, cand: Candidate, parent_key: str) -> list[dict[str, Any]]:
    children: list[dict[str, Any]] = []
    if cand.url:
        link = zc.item_template("attachment", "linked_url")
        link.update({"title": "arXiv page" if "arxiv.org" in cand.url else "Publisher page", "url": cand.url,
                     "parentItem": parent_key})
        link.pop("collections", None)
        children.append(link)
    if cand.llm_note:
        note = zc.item_template("note")
        note.update({"note": f"<p><b>litpipe relevance:</b> {html.escape(cand.llm_note)}</p>",
                     "parentItem": parent_key, "tags": [{"tag": TAG_AUTO}]})
        note.pop("collections", None)
        children.append(note)
    return children


def write_candidates(zc: ZoteroClient, cands: list[Candidate], collection_key: str) -> list[str | None]:
    """Create parent items (batched) and their children. Returns each candidate's new key or None on failure."""
    payloads = [build_item(zc.item_template(c.item_type), c, collection_key) for c in cands]
    keys = zc.create_items(payloads)
    children = [ch for c, k in zip(cands, keys) if k for ch in build_children(zc, c, k)]
    if children:
        child_keys = zc.create_items(children)
        failed = sum(1 for k in child_keys if not k)
        if failed:
            log.warning("%d link/note attachments could not be created (parent items were written)", failed)
    return keys
