"""Tests for the in-process BM25 keyword index."""

from __future__ import annotations

from rageval.retrieval.bm25 import BM25Index, tokenize
from rageval.types import Chunk


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(chunk_id=cid, doc_id=cid, title="t", text=text, ordinal=0)


def test_tokenize_is_lowercase_alphanumeric():
    assert tokenize("Hybrid-Retrieval, BM25!") == ["hybrid", "retrieval", "bm25"]


def test_bm25_ranks_keyword_match_first():
    chunks = [
        _chunk("c0", "dense vector embeddings for semantic search"),
        _chunk("c1", "reciprocal rank fusion combines rankings"),
        _chunk("c2", "the quick brown fox jumps"),
    ]
    index = BM25Index(chunks)
    results = index.search("reciprocal rank fusion", k=3)
    assert results[0][0] == "c1"


def test_bm25_empty_corpus_returns_nothing():
    assert BM25Index([]).search("anything", k=5) == []
