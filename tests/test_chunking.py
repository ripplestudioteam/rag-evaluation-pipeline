"""Tests for the chunking windowing logic (deterministic, tokenizer injected)."""

from __future__ import annotations

import pytest

from conftest import WordTokenizer
from rageval.chunking import _window, chunk_document
from rageval.config import RunConfig
from rageval.types import Document


def test_window_spans_with_overlap():
    # 12 tokens, size 5, overlap 2 -> step 3 -> starts at 0,3,6,9.
    spans = _window(list(range(12)), size=5, overlap=2)
    assert spans == [(0, 5), (3, 8), (6, 11), (9, 12)]


def test_window_exact_multiple_does_not_emit_empty_tail():
    spans = _window(list(range(10)), size=5, overlap=0)
    assert spans == [(0, 5), (5, 10)]


def test_window_rejects_bad_overlap():
    with pytest.raises(ValueError):
        _window([1, 2, 3], size=3, overlap=3)
    with pytest.raises(ValueError):
        _window([1, 2, 3], size=0, overlap=0)


def test_token_chunking_counts_and_ids():
    text = " ".join(f"w{i}" for i in range(10))
    doc = Document(doc_id="doc1", title="T", text=text)
    cfg = RunConfig(chunk_size=4, chunk_overlap=1, chunk_strategy="token")
    chunks = chunk_document(doc, cfg, WordTokenizer())

    # 10 tokens, size 4, overlap 1 -> step 3 -> starts 0,3,6 (start 6 spans to the
    # end and stops) -> 3 chunks.
    assert [c.chunk_id for c in chunks] == ["doc1::0", "doc1::1", "doc1::2"]
    assert chunks[0].text == "w0 w1 w2 w3"
    # Overlap: last token of chunk 0 reappears as first of chunk 1.
    assert chunks[0].text.split()[-1] == chunks[1].text.split()[0]
    assert all(c.doc_id == "doc1" for c in chunks)


def test_empty_document_yields_no_chunks():
    doc = Document(doc_id="d", title="T", text="   ")
    cfg = RunConfig(chunk_size=4, chunk_overlap=1)
    assert chunk_document(doc, cfg, WordTokenizer()) == []


def test_sentence_chunking_packs_whole_sentences():
    text = "Alpha beta gamma. Delta epsilon. Zeta eta theta iota."
    doc = Document(doc_id="d", title="T", text=text)
    cfg = RunConfig(chunk_size=5, chunk_overlap=1, chunk_strategy="sentence")
    chunks = chunk_document(doc, cfg, WordTokenizer())

    assert chunks, "expected at least one chunk"
    # No chunk should split a sentence: every chunk ends at a sentence boundary
    # (the source sentences all end with a period).
    for c in chunks:
        assert c.text.endswith(".")


def test_unknown_strategy_raises():
    doc = Document(doc_id="d", title="T", text="a b c")
    cfg = RunConfig(chunk_strategy="nonsense")
    with pytest.raises(ValueError):
        chunk_document(doc, cfg, WordTokenizer())
