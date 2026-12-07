"""Merge duplicate candidates across sources and drop already-known papers."""

from __future__ import annotations

from collections.abc import Iterable

from litpipe.models import PREPRINT, Candidate, LibraryItem


def merge(a: Candidate, b: Candidate) -> Candidate:
    """Combine two records of the same paper, preferring the published (non-preprint) metadata."""
    primary, other = (b, a) if a.item_type == PREPRINT and b.item_type != PREPRINT else (a, b)
    sources = sorted(set(a.sources) | set(b.sources))
    return Candidate(
        title=primary.title or other.title,
        authors=primary.authors or other.authors,
        abstract=max(primary.abstract, other.abstract, key=len),
        year=primary.year or other.year,
        venue=primary.venue if primary.venue and primary.venue != "arXiv" else (other.venue or primary.venue),
        doi=primary.doi or other.doi,
        arxiv_id=primary.arxiv_id or other.arxiv_id,
        openalex_id=primary.openalex_id or other.openalex_id,
        url=primary.url or other.url,
        source="+".join(sources),
        published=primary.published or other.published,
        item_type=primary.item_type,
    )


def dedupe(candidates: Iterable[Candidate]) -> list[Candidate]:
    """Collapse candidates sharing any identity key (DOI, arXiv ID, OpenAlex ID, title hash)."""
    groups: list[Candidate | None] = []
    owner: dict[str, int] = {}
    for cand in candidates:
        keys = cand.identity_keys()
        hits = sorted({owner[k] for k in keys if k in owner})
        if not hits:
            idx = len(groups)
            groups.append(cand)
        else:
            idx = hits[0]
            merged = groups[idx]
            assert merged is not None
            for other in hits[1:]:  # candidate bridges two groups
                o = groups[other]
                assert o is not None
                merged = merge(merged, o)
                groups[other] = None
                for k, v in owner.items():
                    if v == other:
                        owner[k] = idx
            merged = merge(merged, cand)
            groups[idx] = merged
        group = groups[idx]
        assert group is not None
        for k in group.identity_keys():
            owner[k] = idx
    return [g for g in groups if g is not None]


def drop_known(candidates: Iterable[Candidate], known_keys: set[str]) -> list[Candidate]:
    return [c for c in candidates if not any(k in known_keys for k in c.identity_keys())]


def known_keys(library: Iterable[LibraryItem], trash: Iterable[LibraryItem], seen: set[str]) -> set[str]:
    """Identity keys of everything in the library (any collection), in the trash, or surfaced before."""
    keys = set(seen)
    for item in (*library, *trash):
        keys.update(item.identity_keys())
    return keys
