"""
Memory store with embedding-based retrieval.

Supports TF-IDF embeddings (zero extra dependencies) with cosine similarity.
Tracks token cost for each entry so the RL objective can penalise storage.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Memory entry
# ---------------------------------------------------------------------------

@dataclass
class MemoryEntry:
    """A single memory item."""
    text: str
    embedding: Optional[np.ndarray] = None
    token_cost: int = 0  # approximate token count
    step: int = 0  # study step when stored
    metadata: dict = field(default_factory=dict)


def _approx_tokens(text: str) -> int:
    """Cheap token-count proxy: ceil(len / 4)."""
    return max(1, math.ceil(len(text) / 4))


# ---------------------------------------------------------------------------
# Simple TF-IDF embedder (no external deps beyond numpy)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9']+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


class TFIDFEmbedder:
    """
    Incremental TF-IDF vectoriser.

    Maintains a growing vocabulary; re-embeds on request so all vectors
    are in the same space.  Lightweight and dependency-free.
    """

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self._idf_dirty = True
        self._doc_freq: Counter = Counter()
        self._n_docs: int = 0

    def _ensure_vocab(self, words: list[str]) -> None:
        for w in words:
            if w not in self.vocab:
                self.vocab[w] = len(self.vocab)

    def embed(self, text: str) -> np.ndarray:
        """Return a TF-IDF vector for *text*."""
        words = _tokenize(text)
        self._ensure_vocab(words)
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        tf = Counter(words)
        for w, c in tf.items():
            idx = self.vocab[w]
            idf = math.log(1 + (self._n_docs + 1) / (self._doc_freq.get(w, 0) + 1))
            vec[idx] = c * idf
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def update_corpus(self, text: str) -> None:
        """Register a document for IDF computation."""
        words = set(_tokenize(text))
        self._ensure_vocab(list(words))
        self._doc_freq.update(words)
        self._n_docs += 1


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity, handling size mismatches by zero-padding."""
    if a.shape != b.shape:
        size = max(a.shape[0], b.shape[0])
        a2 = np.zeros(size, dtype=np.float32)
        b2 = np.zeros(size, dtype=np.float32)
        a2[: a.shape[0]] = a
        b2[: b.shape[0]] = b
        a, b = a2, b2
    dot = float(np.dot(a, b))
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ---------------------------------------------------------------------------
# Memory store
# ---------------------------------------------------------------------------

class MemoryStore:
    """
    Explicit, costed memory store with similarity retrieval.

    Parameters
    ----------
    budget : int or None
        Optional hard cap on total token cost. ``None`` = unlimited.
    """

    def __init__(self, budget: Optional[int] = None) -> None:
        self.entries: list[MemoryEntry] = []
        self.budget = budget
        self.embedder = TFIDFEmbedder()
        self._total_cost: int = 0

    # -- public API --

    def reset(self) -> None:
        """Clear all memory for a new episode."""
        self.entries.clear()
        self.embedder = TFIDFEmbedder()
        self._total_cost = 0

    def add(self, text: str, step: int = 0, metadata: dict | None = None) -> bool:
        """
        Store *text* in memory.

        Returns True if the item was stored, False if budget was exceeded.
        """
        cost = _approx_tokens(text)
        if self.budget is not None and self._total_cost + cost > self.budget:
            return False

        self.embedder.update_corpus(text)
        emb = self.embedder.embed(text)
        entry = MemoryEntry(
            text=text,
            embedding=emb,
            token_cost=cost,
            step=step,
            metadata=metadata or {},
        )
        self.entries.append(entry)
        self._total_cost += cost
        return True

    def retrieve(self, query: str, k: int = 5) -> list[MemoryEntry]:
        """Return top-*k* entries most similar to *query*."""
        if not self.entries:
            return []
        q_emb = self.embedder.embed(query)
        scored = [
            (cosine_similarity(q_emb, e.embedding), e) for e in self.entries
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:k]]

    def novelty(self, text: str) -> float:
        """
        Novelty of *text* w.r.t. current memory.

        Returns 1.0 if memory is empty (maximally novel),
        otherwise ``1 - max_cosine_similarity``.
        """
        if not self.entries:
            return 1.0
        emb = self.embedder.embed(text)
        max_sim = max(cosine_similarity(emb, e.embedding) for e in self.entries)
        return 1.0 - max_sim

    @property
    def total_cost(self) -> int:
        return self._total_cost

    @property
    def size(self) -> int:
        return len(self.entries)
