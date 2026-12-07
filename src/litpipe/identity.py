"""Identifier normalization and identity keys used for deduplication."""

from __future__ import annotations

import hashlib
import re
import unicodedata

_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.I)
_ARXIV_NEW = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(?:v\d+)?(?![\d])")
_ARXIV_OLD = re.compile(r"\b([a-z][a-z\-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?\b", re.I)
_ARXIV_DOI = re.compile(r"^10\.48550/arxiv\.(.+)$", re.I)


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    d = _DOI_PREFIX.sub("", doi.strip()).strip().lower().rstrip(".")
    return d if d.startswith("10.") and "/" in d else None


def normalize_arxiv_id(value: str | None) -> str | None:
    """Return a bare arXiv identifier without version, or None."""
    if not value:
        return None
    v = value.strip()
    v = re.sub(r"^arxiv:\s*", "", v, flags=re.I)
    m = _ARXIV_NEW.search(v)
    if m:
        return m.group(1)
    m = _ARXIV_OLD.search(v)
    if m:
        return m.group(1).lower()
    return None


def arxiv_id_from_doi(doi: str | None) -> str | None:
    d = normalize_doi(doi)
    if not d:
        return None
    m = _ARXIV_DOI.match(d)
    return normalize_arxiv_id(m.group(1)) if m else None


def extract_arxiv_id(text: str | None) -> str | None:
    """Find an arXiv ID inside free text such as a URL or a Zotero Extra field."""
    if not text:
        return None
    m = re.search(r"arxiv(?:\.org/(?:abs|pdf)/|:\s*|\.)(\S+)", text, re.I)
    if m:
        return normalize_arxiv_id(m.group(1))
    return None


def normalize_title(title: str | None) -> str:
    if not title:
        return ""
    t = unicodedata.normalize("NFKD", title)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"<[^>]+>", " ", t)  # stray markup such as <i>
    t = re.sub(r"[^0-9a-z]+", " ", t.lower())
    return " ".join(t.split())


def title_key(title: str | None) -> str | None:
    t = normalize_title(title)
    if len(t) < 12:  # too short to be a reliable identity
        return None
    return hashlib.sha1(t.encode()).hexdigest()[:16]


def normalize_openalex_id(value: str | None) -> str | None:
    if not value:
        return None
    m = re.search(r"(W\d+)", value, re.I)
    return m.group(1).upper() if m else None


def identity_keys(
    doi: str | None = None,
    arxiv_id: str | None = None,
    openalex_id: str | None = None,
    title: str | None = None,
) -> list[str]:
    keys: list[str] = []
    d = normalize_doi(doi)
    a = normalize_arxiv_id(arxiv_id) or arxiv_id_from_doi(d)
    if d:
        keys.append(f"doi:{d}")
    if a:
        keys.append(f"arxiv:{a}")
    o = normalize_openalex_id(openalex_id)
    if o:
        keys.append(f"openalex:{o}")
    t = title_key(title)
    if t:
        keys.append(f"title:{t}")
    return keys
