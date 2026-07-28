"""Cross-encoder reranking of fused candidates.

Bi-encoder retrieval (dense) and BM25 score a query and a chunk independently. A
cross-encoder instead reads the query and chunk *together*, which is more accurate
but too slow to run over the whole corpus — so it is applied only to the shortlist
that fusion produced. Whether that extra stage actually helps on a given corpus is
an empirical question the evaluation harness answers rather than assumes.
"""

from __future__ import annotations

from rageval.types import Chunk


class CrossEncoderReranker:
    """Reorders candidate chunks by a cross-encoder relevance score."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder  # heavy, lazy

        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[Chunk]) -> list[tuple[str, float]]:
        """Return (chunk_id, score) pairs reordered best-first by the cross-encoder."""
        if not candidates:
            return []
        pairs = [(query, c.text) for c in candidates]
        scores = self._model.predict(pairs)
        ranked = sorted(
            zip((c.chunk_id for c in candidates), (float(s) for s in scores), strict=True),
            key=lambda kv: (-kv[1], kv[0]),
        )
        return ranked
