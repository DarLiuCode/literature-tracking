"""Ranking: recency-weighted top-k cosine similarity to the area profile plus a capped keyword boost."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from litpipe.config import Area, RankingSettings
from litpipe.models import Candidate, LibraryItem


@dataclass
class Profile:
    vectors: np.ndarray  # (n, d), L2-normalized
    weights: np.ndarray  # (n,), > 0

    def __len__(self) -> int:
        return len(self.weights)


def recency_weights(items: list[LibraryItem], half_life_days: float, now: datetime | None = None) -> np.ndarray:
    """0.5 ** (age / half_life) by date added; items with unknown date get the weight of a half-life-old item."""
    now = now or datetime.now(timezone.utc)
    ages = np.array([
        max((now - i.date_added).total_seconds() / 86400, 0.0) if i.date_added else half_life_days for i in items
    ], dtype=np.float64)
    return np.power(0.5, ages / half_life_days)


def _term_regex(term: str) -> re.Pattern[str]:
    escaped = r"[\s\-]+".join(re.escape(p) for p in re.split(r"[\s\-]+", term.strip()) if p)
    return re.compile(rf"(?<![0-9a-z]){escaped}(?![0-9a-z])", re.I)


def match_terms(text: str, terms: list[str]) -> list[str]:
    """Terms appearing in text (case-insensitive, whole words; spaces/hyphens interchangeable)."""
    return [t for t in terms if _term_regex(t).search(text)]


def boost_terms(area: Area) -> list[str]:
    return area.must_have_any or area.keywords


def similarity_scores(cand_vecs: np.ndarray, profile: Profile, top_k: int) -> np.ndarray:
    """Weighted mean of each candidate's top-k cosine similarities to profile items."""
    if len(profile) == 0 or len(cand_vecs) == 0:
        return np.zeros(len(cand_vecs))
    sims = cand_vecs @ profile.vectors.T  # (m, n)
    k = min(top_k, sims.shape[1])
    idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    top = np.take_along_axis(sims, idx, axis=1)
    w = profile.weights[idx]
    return (top * w).sum(axis=1) / w.sum(axis=1)


def score_candidates(
    cands: list[Candidate], cand_vecs: np.ndarray, profile: Profile, area: Area, ranking: RankingSettings
) -> list[Candidate]:
    """Set score fields on every candidate that passes the must-have filter; return all of them, best first."""
    sims = similarity_scores(cand_vecs, profile, ranking.top_k)
    out: list[Candidate] = []
    for c, sim in zip(cands, sims):
        if area.must_have_any and not match_terms(c.text, area.must_have_any):
            continue
        c.matched_keywords = match_terms(c.text, boost_terms(area))
        c.similarity = float(sim)
        c.score = float(sim) + min(ranking.keyword_boost * len(c.matched_keywords), ranking.keyword_boost_cap)
        out.append(c)
    out.sort(key=lambda c: c.score, reverse=True)
    return out


def select(scored: list[Candidate], ranking: RankingSettings) -> list[Candidate]:
    return [c for c in scored if c.score >= ranking.threshold][: ranking.max_per_area_per_run]
