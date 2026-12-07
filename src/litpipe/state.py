"""SQLite state: surfaced candidates (never resurface), embedding cache, run history."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from litpipe.models import Candidate

SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    item_key TEXT NOT NULL, model TEXT NOT NULL, version INTEGER NOT NULL, vec BLOB NOT NULL,
    PRIMARY KEY (item_key, model)
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, area TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
    status TEXT NOT NULL DEFAULT 'running', since TEXT,
    n_fetched INTEGER DEFAULT 0, n_new INTEGER DEFAULT 0, n_above INTEGER DEFAULT 0, n_written INTEGER DEFAULT 0,
    message TEXT
);
CREATE TABLE IF NOT EXISTS surfaced (
    id INTEGER PRIMARY KEY, area TEXT NOT NULL, run_id INTEGER, surfaced_at TEXT NOT NULL,
    zotero_key TEXT, score REAL, source TEXT, title TEXT, authors TEXT, year INTEGER, venue TEXT,
    doi TEXT, arxiv_id TEXT, openalex_id TEXT, url TEXT, item_type TEXT, llm_note TEXT
);
CREATE TABLE IF NOT EXISTS seen_keys (key TEXT PRIMARY KEY, surfaced_id INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS surfaced_at_idx ON surfaced (surfaced_at);
"""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class RunRow:
    id: int
    area: str
    started_at: datetime
    finished_at: datetime | None
    status: str
    since: str | None
    n_fetched: int
    n_new: int
    n_above: int
    n_written: int
    message: str | None


class State:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    # -- embeddings ------------------------------------------------------
    def get_embeddings(self, model: str, items: dict[str, int]) -> dict[str, np.ndarray]:
        """Cached vectors for item keys whose stored version matches ``items[key]``."""
        out: dict[str, np.ndarray] = {}
        keys = list(items)
        for i in range(0, len(keys), 500):
            chunk = keys[i : i + 500]
            rows = self.db.execute(
                f"SELECT item_key, version, vec FROM embeddings WHERE model=? AND item_key IN ({','.join('?' * len(chunk))})",
                [model, *chunk],
            )
            for r in rows:
                if r["version"] == items[r["item_key"]]:
                    out[r["item_key"]] = np.frombuffer(r["vec"], dtype=np.float32)
        return out

    def put_embeddings(self, model: str, rows: Iterable[tuple[str, int, np.ndarray]]) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO embeddings (item_key, model, version, vec) VALUES (?, ?, ?, ?)",
            [(k, model, v, np.asarray(vec, dtype=np.float32).tobytes()) for k, v, vec in rows],
        )
        self.db.commit()

    def prune_embeddings(self, model: str, keep: set[str]) -> int:
        stale = [r[0] for r in self.db.execute("SELECT item_key FROM embeddings WHERE model=?", [model]) if r[0] not in keep]
        self.db.executemany("DELETE FROM embeddings WHERE model=? AND item_key=?", [(model, k) for k in stale])
        self.db.commit()
        return len(stale)

    # -- seen / surfaced -------------------------------------------------
    def seen_keys(self) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT key FROM seen_keys")}

    def record_surfaced(self, area: str, run_id: int | None, cand: Candidate, zotero_key: str | None) -> int:
        cur = self.db.execute(
            """INSERT INTO surfaced (area, run_id, surfaced_at, zotero_key, score, source, title, authors, year, venue,
               doi, arxiv_id, openalex_id, url, item_type, llm_note) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (area, run_id, utcnow().isoformat(), zotero_key, round(cand.score, 4), cand.source, cand.title,
             json.dumps(cand.authors), cand.year, cand.venue, cand.doi, cand.arxiv_id, cand.openalex_id, cand.url,
             cand.item_type, cand.llm_note),
        )
        sid = cur.lastrowid
        assert sid is not None
        self.db.executemany("INSERT OR IGNORE INTO seen_keys (key, surfaced_id) VALUES (?, ?)",
                            [(k, sid) for k in cand.identity_keys()])
        self.db.commit()
        return sid

    def surfaced_since(self, since: datetime) -> list[sqlite3.Row]:
        return list(self.db.execute(
            "SELECT * FROM surfaced WHERE surfaced_at >= ? ORDER BY area, score DESC", [since.isoformat()]
        ))

    def surfaced_counts(self) -> dict[str, int]:
        return {r[0]: r[1] for r in self.db.execute("SELECT area, COUNT(*) FROM surfaced GROUP BY area")}

    # -- runs ------------------------------------------------------------
    def start_run(self, area: str, since: str | None) -> int:
        cur = self.db.execute("INSERT INTO runs (area, started_at, since) VALUES (?, ?, ?)",
                              (area, utcnow().isoformat(), since))
        self.db.commit()
        assert cur.lastrowid is not None
        return cur.lastrowid

    def finish_run(self, run_id: int, status: str, *, n_fetched: int = 0, n_new: int = 0, n_above: int = 0,
                   n_written: int = 0, message: str | None = None) -> None:
        self.db.execute(
            """UPDATE runs SET finished_at=?, status=?, n_fetched=?, n_new=?, n_above=?, n_written=?, message=?
               WHERE id=?""",
            (utcnow().isoformat(), status, n_fetched, n_new, n_above, n_written, message, run_id),
        )
        self.db.commit()

    def last_success(self, area: str) -> datetime | None:
        """Start time of the last run that fully succeeded (status 'ok') for an area."""
        row = self.db.execute(
            "SELECT MAX(started_at) FROM runs WHERE area=? AND status='ok'", [area]
        ).fetchone()
        return datetime.fromisoformat(row[0]) if row and row[0] else None

    def last_runs(self) -> dict[str, RunRow]:
        rows = self.db.execute(
            "SELECT * FROM runs WHERE id IN (SELECT MAX(id) FROM runs GROUP BY area)"
        )
        out = {}
        for r in rows:
            out[r["area"]] = RunRow(
                id=r["id"], area=r["area"], started_at=datetime.fromisoformat(r["started_at"]),
                finished_at=datetime.fromisoformat(r["finished_at"]) if r["finished_at"] else None,
                status=r["status"], since=r["since"], n_fetched=r["n_fetched"], n_new=r["n_new"],
                n_above=r["n_above"], n_written=r["n_written"], message=r["message"],
            )
        return out
