"""Construction helpers that wire configuration to concrete components.

These functions are where the heavy models are actually loaded. Keeping them in one
place means the CLI, the single-query pipeline, and the evaluation harness all build
their retrievers and stores identically, so a benchmark and a live query exercise
the same code.
"""

from __future__ import annotations

from rageval.chunking import TiktokenTokenizer, chunk_documents
from rageval.config import RunConfig, Settings
from rageval.embeddings import Embedder
from rageval.retrieval.bm25 import BM25Index
from rageval.retrieval.rerank import CrossEncoderReranker
from rageval.retrieval.retriever import Retriever
from rageval.store.pgvector_store import PgVectorStore
from rageval.types import Document


def make_embedder(settings: Settings) -> Embedder:
    return Embedder(settings.embedding_model)


def make_store(settings: Settings, embedder: Embedder) -> PgVectorStore:
    return PgVectorStore(settings, dimension=embedder.dimension)


def make_reranker(settings: Settings) -> CrossEncoderReranker:
    return CrossEncoderReranker(settings.rerank_model)


def ingest_corpus(
    docs: list[Document],
    cfg: RunConfig,
    store: PgVectorStore,
    embedder: Embedder,
) -> int:
    """Chunk, embed, and load a corpus into the store. Returns the chunk count.

    Ingestion is chunking-configuration specific: comparing two chunk sizes means
    re-ingesting, because the chunks — and therefore their embeddings and BM25
    index — differ. The store is reset first so a run never mixes chunkings.
    """
    tokenizer = TiktokenTokenizer()
    chunks = chunk_documents(docs, cfg, tokenizer)
    if not chunks:
        raise ValueError("no chunks produced from corpus; check the corpus and chunk config")
    embeddings = embedder.encode([c.text for c in chunks])
    store.reset()
    store.add(chunks, embeddings)
    store.build_index()
    return len(chunks)


def make_retriever(
    cfg: RunConfig,
    store: PgVectorStore,
    embedder: Embedder,
    reranker: CrossEncoderReranker | None,
) -> Retriever:
    """Build a retriever over the chunks currently in the store."""
    chunks = store.all_chunks()
    chunks_by_id = {c.chunk_id: c for c in chunks}
    bm25 = BM25Index(chunks)
    need_reranker = cfg.strategy == "hybrid_rerank"
    return Retriever(
        cfg=cfg,
        store=store,
        embedder=embedder,
        bm25=bm25,
        chunks_by_id=chunks_by_id,
        reranker=reranker if need_reranker else None,
    )
