"""The retriever: turns a query into ranked context chunks.

Three strategies share one code path so a comparison is apples-to-apples:

* ``dense``          — vector nearest-neighbour only.
* ``hybrid``         — dense + BM25, fused with reciprocal rank fusion.
* ``hybrid_rerank``  — hybrid, then a cross-encoder reorders the shortlist.

Each stage is timed so the harness can report latency per stage, and the retriever
returns the fused/reranked score alongside every chunk for inspection.
"""

from __future__ import annotations

import time

from rageval.config import RunConfig
from rageval.embeddings import Embedder
from rageval.retrieval.bm25 import BM25Index
from rageval.retrieval.fusion import reciprocal_rank_fusion
from rageval.retrieval.rerank import CrossEncoderReranker
from rageval.store.pgvector_store import PgVectorStore
from rageval.types import Chunk, ScoredChunk, StageTiming


class Retriever:
    """Orchestrates dense, sparse, fusion, and rerank stages per the run config."""

    def __init__(
        self,
        cfg: RunConfig,
        store: PgVectorStore,
        embedder: Embedder,
        bm25: BM25Index,
        chunks_by_id: dict[str, Chunk],
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self._cfg = cfg
        self._store = store
        self._embedder = embedder
        self._bm25 = bm25
        self._chunks = chunks_by_id
        self._reranker = reranker

    def retrieve(self, query: str) -> tuple[list[ScoredChunk], list[StageTiming]]:
        """Return a ranked candidate list (up to ``candidate_k``) and per-stage timings.

        The retriever ranks; deciding how many chunks to feed the generator is the
        caller's concern (``top_k``). Returning the longer candidate list is what
        lets the evaluation harness measure recall@10 even when only five chunks are
        passed to generation.
        """
        cfg = self._cfg
        timings: list[StageTiming] = []

        t0 = time.perf_counter()
        query_vec = self._embedder.encode([query])[0]
        timings.append(StageTiming("embed", (time.perf_counter() - t0) * 1000))

        t0 = time.perf_counter()
        dense_hits = self._store.dense_search(query_vec, cfg.candidate_k)
        timings.append(StageTiming("dense", (time.perf_counter() - t0) * 1000))
        dense_ids = [h.chunk_id for h in dense_hits]

        if cfg.strategy == "dense":
            scored = [
                ScoredChunk(self._chunks[h.chunk_id], h.score, "dense")
                for h in dense_hits
                if h.chunk_id in self._chunks
            ]
            return scored, timings

        t0 = time.perf_counter()
        bm25_hits = self._bm25.search(query, cfg.candidate_k)
        timings.append(StageTiming("bm25", (time.perf_counter() - t0) * 1000))
        bm25_ids = [cid for cid, _ in bm25_hits]

        t0 = time.perf_counter()
        fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=cfg.rrf_k)
        timings.append(StageTiming("fusion", (time.perf_counter() - t0) * 1000))

        if cfg.strategy == "hybrid":
            scored = [
                ScoredChunk(self._chunks[cid], score, "fusion")
                for cid, score in fused[: cfg.candidate_k]
                if cid in self._chunks
            ]
            return scored, timings

        if cfg.strategy == "hybrid_rerank":
            if self._reranker is None:
                raise RuntimeError("hybrid_rerank requires a reranker")
            shortlist = [self._chunks[cid] for cid, _ in fused if cid in self._chunks]
            shortlist = shortlist[: cfg.candidate_k]
            t0 = time.perf_counter()
            reranked = self._reranker.rerank(query, shortlist)
            timings.append(StageTiming("rerank", (time.perf_counter() - t0) * 1000))
            scored = [
                ScoredChunk(self._chunks[cid], score, "rerank")
                for cid, score in reranked
                if cid in self._chunks
            ]
            return scored, timings

        raise ValueError(f"unknown strategy: {cfg.strategy!r}")
