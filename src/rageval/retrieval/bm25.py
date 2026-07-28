"""BM25 sparse keyword retrieval, held in process.

Dense retrieval is strong on paraphrase but can miss exact terms — model names,
symbols, acronyms — that a lexical scorer nails. BM25 supplies that lexical signal;
fusing the two (see fusion.py) is the point of hybrid retrieval. The index is
small and rebuilt from the chunk table at startup, so it needs no separate store.
"""

from __future__ import annotations

import re

from rageval.types import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenisation. Deterministic and dependency-free."""
    return _TOKEN.findall(text.lower())


class BM25Index:
    """A BM25-Okapi index over chunk texts."""

    def __init__(self, chunks: list[Chunk]) -> None:
        from rank_bm25 import BM25Okapi  # light, but keep import local to the module

        self._chunks = chunks
        self._chunk_ids = [c.chunk_id for c in chunks]
        corpus = [tokenize(c.text) for c in chunks]
        # BM25Okapi cannot be built on an empty corpus; guard so an empty store
        # yields no results rather than raising.
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Return up to k (chunk_id, score) pairs, best first."""
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(
            zip(self._chunk_ids, scores, strict=True),
            key=lambda kv: (-kv[1], kv[0]),
        )
        return [(cid, float(s)) for cid, s in ranked[:k]]
