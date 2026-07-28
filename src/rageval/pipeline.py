"""The end-to-end query pipeline: retrieve, generate, and account for cost.

This ties retrieval and generation together and records everything a downstream
evaluation needs — the contexts, the citations, per-stage latency, token usage,
and dollar cost — into a single ``QueryResult``. Building the pipeline (loading
models and the BM25 index) is separated from answering queries so the expensive
setup happens once per run, not once per question.
"""

from __future__ import annotations

import time

from rageval.config import RunConfig, Settings
from rageval.embeddings import Embedder
from rageval.generation import generate_answer
from rageval.llm.base import LLMClient
from rageval.pricing import usd_cost
from rageval.retrieval.bm25 import BM25Index
from rageval.retrieval.rerank import CrossEncoderReranker
from rageval.retrieval.retriever import Retriever
from rageval.store.pgvector_store import PgVectorStore
from rageval.types import QueryResult, StageTiming


class RagPipeline:
    """A configured, ready-to-query RAG pipeline."""

    def __init__(
        self,
        cfg: RunConfig,
        settings: Settings,
        store: PgVectorStore,
        embedder: Embedder,
        llm: LLMClient,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self._cfg = cfg
        self._settings = settings
        self._store = store
        self._llm = llm
        chunks = store.all_chunks()
        chunks_by_id = {c.chunk_id: c for c in chunks}
        bm25 = BM25Index(chunks)
        self._retriever = Retriever(cfg, store, embedder, bm25, chunks_by_id, reranker)

    def answer(self, question: str) -> QueryResult:
        ranked, timings = self._retriever.retrieve(question)
        # The retriever ranks a candidate list; only the top_k are grounded into
        # the generation prompt.
        contexts = ranked[: self._cfg.top_k]

        t0 = time.perf_counter()
        answer, citations, usage = generate_answer(self._llm, question, contexts)
        timings.append(StageTiming("generation", (time.perf_counter() - t0) * 1000))

        return QueryResult(
            question=question,
            answer=answer,
            contexts=contexts,
            citations=citations,
            usage=usage,
            timings=timings,
            usd_cost=usd_cost(self._llm.model_name, usage),
        )
