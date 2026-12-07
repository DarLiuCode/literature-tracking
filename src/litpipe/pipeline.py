"""Per-area orchestration: profile -> fetch -> dedupe -> score -> (note) -> write -> record."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import numpy as np

from litpipe.config import Area, Config, Env
from litpipe.dedupe import dedupe, drop_known, known_keys
from litpipe.embed import Embedder, embed_library_items
from litpipe.http import HttpClient
from litpipe.llm import Noter
from litpipe.models import Candidate, LibraryItem
from litpipe.scoring import Profile, recency_weights, score_candidates, select
from litpipe.sources.arxiv import ArxivSource
from litpipe.sources.base import Source
from litpipe.sources.openalex import OpenAlexSource
from litpipe.state import State
from litpipe.writer import write_candidates
from litpipe.zotero_client import ZoteroClient

log = logging.getLogger(__name__)

# Re-scan a little before the last successful run: arXiv announces papers a day or more after submission.
OVERLAP_DAYS = 3


@dataclass
class AreaResult:
    area: str
    status: str = "ok"  # ok | partial (a source failed) | error
    since: date | None = None
    profile_size: int = 0
    fetched: int = 0
    new: int = 0
    scored: list[Candidate] = field(default_factory=list)  # all candidates passing filters, best first
    selected: list[Candidate] = field(default_factory=list)
    written: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class RunReport:
    dry_run: bool
    results: list[AreaResult] = field(default_factory=list)

    @property
    def all_failed(self) -> bool:
        return bool(self.results) and all(r.status == "error" for r in self.results)


def build_sources(cfg: Config, env: Env, http: HttpClient) -> list[Source]:
    """Registry of enabled sources; add new ones (e.g. Semantic Scholar) here."""
    sources: list[Source] = []
    if cfg.sources.arxiv.enabled:
        sources.append(ArxivSource(http, max_results=cfg.sources.arxiv.max_results))
    if cfg.sources.openalex.enabled:
        sources.append(OpenAlexSource(http, mailto=env.openalex_mailto, api_key=env.openalex_api_key,
                                      max_results=cfg.sources.openalex.max_results))
    return sources


class Pipeline:
    def __init__(self, cfg: Config, zc: ZoteroClient, state: State, embedder: Embedder, sources: list[Source],
                 noter: Noter | None = None, *, dry_run: bool = False, today: date | None = None) -> None:
        self.cfg = cfg
        self.zc = zc
        self.state = state
        self.embedder = embedder
        self.sources = sources
        self.noter = noter
        self.dry_run = dry_run
        self.today = today or datetime.now(timezone.utc).date()

    # -- whole run -------------------------------------------------------
    def run(self, areas: list[Area] | None = None, since: date | None = None) -> RunReport:
        report = RunReport(self.dry_run)
        library = self.zc.library_items()
        trash = self.zc.trash_items()
        inbox = self.zc.inbox_key(self.cfg.zotero.inbox_collection, create=False)
        self._inbox_tree = self.zc.descendants(inbox) if inbox else set()
        known = known_keys(library, trash, self.state.seen_keys())
        log.info("library: %d items, trash: %d, known identities: %d", len(library), len(trash), len(known))
        for area in areas or self.cfg.areas:
            res = AreaResult(area.name)
            run_id = None if self.dry_run else self.state.start_run(area.name, None)
            try:
                self._run_area(area, library, known, since, res, run_id)
            except Exception as e:  # noqa: BLE001 - one area must not abort the others
                log.exception("area %r failed", area.name)
                res.status, res.error = "error", f"{type(e).__name__}: {e}"
            if run_id is not None:
                self.state.finish_run(run_id, res.status, n_fetched=res.fetched, n_new=res.new,
                                      n_above=len(res.selected), n_written=res.written,
                                      message=res.error or "; ".join(res.warnings) or None)
            report.results.append(res)
        if not self.dry_run:
            self.state.prune_embeddings(self.embedder.model_name, {i.key for i in library})
        return report

    # -- per area --------------------------------------------------------
    def _since(self, area: Area, override: date | None) -> date:
        if override:
            return override
        last = self.state.last_success(area.name)
        if last:
            return min(last.date() - timedelta(days=OVERLAP_DAYS), self.today)
        return self.today - timedelta(days=area.lookback_days)

    def _source_since(self, src: Source, area: Area, base: date, override: date | None) -> date:
        # Journal/conference records often reach OpenAlex weeks after their publication date.
        if src.name == "openalex" and not override:
            return min(base, self.today - timedelta(days=area.openalex_lookback_days))
        return base

    def profile_items(self, area: Area, library: list[LibraryItem]) -> list[LibraryItem]:
        root = self.zc.resolve_collection(area.collection, exclude=self._inbox_tree)
        keys = self.zc.descendants(root, exclude=self._inbox_tree)
        return [i for i in library if i.title and keys.intersection(i.collections)]

    def build_profile(self, area: Area, items: list[LibraryItem]) -> Profile:
        if not items:
            log.warning("area %r: collection has no items; using keywords as a stand-in profile", area.name)
            texts = [area.description or area.name, *area.keywords]
            return Profile(self.embedder.embed(texts), np.ones(len(texts)))
        vecs = embed_library_items(items, self.embedder, self.state)
        return Profile(vecs, recency_weights(items, self.cfg.embedding.recency_half_life_days))

    def _run_area(self, area: Area, library: list[LibraryItem], known: set[str], since_override: date | None,
                  res: AreaResult, run_id: int | None) -> None:
        items = self.profile_items(area, library)
        res.profile_size = len(items)
        profile = self.build_profile(area, items)
        res.since = self._since(area, since_override)

        fetched: list[Candidate] = []
        for src in self.sources:
            src_since = self._source_since(src, area, res.since, since_override)
            try:
                got = src.fetch(area, src_since)
            except Exception as e:  # noqa: BLE001 - one failing source must not abort the area
                msg = f"{src.name} failed: {e}"
                log.warning("area %r: %s", area.name, msg)
                res.warnings.append(msg)
                res.status = "partial"
                continue
            fetched.extend(got)
        res.fetched = len(fetched)
        cands = drop_known(dedupe(fetched), known)
        res.new = len(cands)
        if not cands:
            log.info("area %r: nothing new (%d fetched)", area.name, res.fetched)
            return

        vecs = self.embedder.embed([c.text for c in cands])
        res.scored = score_candidates(cands, vecs, profile, area, self.cfg.ranking)
        res.selected = select(res.scored, self.cfg.ranking)
        log.info("area %r: %d fetched, %d new, %d above threshold %.2f", area.name, res.fetched, res.new,
                 len(res.selected), self.cfg.ranking.threshold)
        # Later areas in this run must not surface the same paper again.
        for c in res.selected:
            known.update(c.identity_keys())
        if self.dry_run or not res.selected:
            return

        if self.noter:
            for c in res.selected:
                c.llm_note = self.noter.note(area, c)
        coll = self.zc.ensure_inbox_area(self.cfg.zotero.inbox_collection, area.name)
        keys = write_candidates(self.zc, res.selected, coll)
        for c, k in zip(res.selected, keys):
            if k:  # record only what actually landed in Zotero
                self.state.record_surfaced(area.name, run_id, c, k)
                res.written += 1
        if res.written < len(res.selected):
            res.status = "partial"
            res.warnings.append(f"{len(res.selected) - res.written} items failed to write")
