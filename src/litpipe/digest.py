"""Markdown digest of recently surfaced items."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from litpipe.state import State


def zotero_link(key: str | None, library_type: str, library_id: str) -> str | None:
    if not key:
        return None
    if library_type == "group" and library_id:
        return f"zotero://select/groups/{library_id}/items/{key}"
    return f"zotero://select/library/items/{key}"


def _authors(raw: str | None) -> str:
    names = json.loads(raw) if raw else []
    if not names:
        return ""
    return names[0] + (" et al." if len(names) > 1 else "")


def render_digest(state: State, days: int, now: datetime | None = None, library_type: str = "user",
                  library_id: str = "", area_order: list[str] | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    rows = state.surfaced_since(now - timedelta(days=days))
    by_area: dict[str, list] = defaultdict(list)
    for r in rows:
        by_area[r["area"]].append(r)
    order = [a for a in (area_order or []) if a in by_area] + sorted(a for a in by_area if a not in (area_order or []))
    span = "last 24 hours" if days == 1 else f"last {days} days"
    out = [f"# Literature digest {now:%Y-%m-%d}", "", f"{len(rows)} new item(s) in the {span}.", ""]
    for area in order:
        items = by_area[area]
        out += [f"## {area} ({len(items)})", ""]
        for r in items:
            link = r["url"] or (f"https://doi.org/{r['doi']}" if r["doi"] else None)
            title = f"[{r['title']}]({link})" if link else r["title"]
            meta = " · ".join(x for x in [_authors(r["authors"]), r["venue"], str(r["year"] or "")] if x)
            zlink = zotero_link(r["zotero_key"], library_type, library_id)
            line = f"- **{r['score']:.2f}** {title}"
            if meta:
                line += f"  \n  {meta}"
            line += f"  \n  source: {r['source']}" + (f" · [open in Zotero]({zlink})" if zlink else "")
            if r["llm_note"]:
                line += f"  \n  > {r['llm_note']}"
            out.append(line)
        out.append("")
    if not rows:
        out.append("Nothing new.")
    return "\n".join(out).rstrip() + "\n"


def write_digest(text: str, digest_dir: str | Path, now: datetime | None = None) -> Path:
    now = now or datetime.now(timezone.utc)
    d = Path(digest_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{now.astimezone():%Y-%m-%d}.md"
    path.write_text(text)
    return path
