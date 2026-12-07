"""Local sentence embeddings and the cached area profile."""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from litpipe.models import LibraryItem
from litpipe.state import State

log = logging.getLogger(__name__)


class Embedder(Protocol):
    model_name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 vectors, one row per text."""
        ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load(self):  # type: ignore[no-untyped-def]
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info("loading embedding model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vecs = self._load().encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        )
        return np.asarray(vecs, dtype=np.float32)


def embed_library_items(items: list[LibraryItem], embedder: Embedder, state: State | None) -> np.ndarray:
    """Embed ``title + abstract`` for each item, reusing cached vectors keyed by (item key, version, model)."""
    if not items:
        return np.zeros((0, 0), dtype=np.float32)
    cached = state.get_embeddings(embedder.model_name, {i.key: i.version for i in items}) if state else {}
    missing = [i for i in items if i.key not in cached]
    if missing:
        log.info("embedding %d library items (%d cached)", len(missing), len(cached))
        vecs = embedder.embed([i.text for i in missing])
        fresh = {i.key: v for i, v in zip(missing, vecs)}
        if state:
            state.put_embeddings(embedder.model_name, [(i.key, i.version, fresh[i.key]) for i in missing])
        cached.update(fresh)
    return np.stack([cached[i.key] for i in items])
