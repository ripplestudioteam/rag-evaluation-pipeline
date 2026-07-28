"""Document chunking.

The chunking *strategy* is configurable because chunk size is one of the levers
the evaluation harness sweeps: too small and a chunk lacks the context to answer;
too large and retrieval precision drops and token cost climbs. The windowing
logic here is pure and deterministic — the tokenizer is injected — so it can be
unit-tested without loading a real tokenizer or hitting a network.
"""

from __future__ import annotations

import re
from typing import Protocol

from rageval.config import RunConfig
from rageval.types import Chunk, Document


class Tokenizer(Protocol):
    """Minimal tokenizer contract. Real runs use tiktoken; tests inject a fake."""

    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: list[int]) -> str: ...


class TiktokenTokenizer:
    """A real subword tokenizer, so chunk sizes and token costs are meaningful.

    Imported lazily and wrapped so that importing this module never requires
    tiktoken to be installed (the pure windowing logic below does not need it).
    """

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        import tiktoken  # local import: keeps the module import light

        self._enc = tiktoken.get_encoding(encoding_name)

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text)

    def decode(self, tokens: list[int]) -> str:
        return self._enc.decode(tokens)


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def _window(
    tokens: list[int],
    size: int,
    overlap: int,
) -> list[tuple[int, int]]:
    """Return (start, end) token spans for a sliding window.

    The step is ``size - overlap``. A non-positive step would loop forever, so it
    is clamped to at least one token of forward progress — the caller's config is
    validated, but defence here keeps the invariant local and obvious.
    """
    if size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")

    step = size - overlap
    spans: list[tuple[int, int]] = []
    start = 0
    n = len(tokens)
    while start < n:
        end = min(start + size, n)
        spans.append((start, end))
        if end == n:
            break
        start += step
    return spans


def _chunk_by_tokens(doc: Document, cfg: RunConfig, tok: Tokenizer) -> list[Chunk]:
    tokens = tok.encode(doc.text)
    if not tokens:
        return []
    chunks: list[Chunk] = []
    for ordinal, (start, end) in enumerate(_window(tokens, cfg.chunk_size, cfg.chunk_overlap)):
        text = tok.decode(tokens[start:end]).strip()
        if not text:
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::{ordinal}",
                doc_id=doc.doc_id,
                title=doc.title,
                text=text,
                ordinal=ordinal,
            )
        )
    return chunks


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_BOUNDARY.split(text.strip()) if s.strip()]


def _chunk_by_sentences(doc: Document, cfg: RunConfig, tok: Tokenizer) -> list[Chunk]:
    """Greedily pack whole sentences up to the token budget.

    Sentence-aware chunking avoids cutting mid-thought, which can help faithfulness
    at the cost of uneven chunk sizes. Overlap is realised by carrying trailing
    sentences into the next chunk until roughly `chunk_overlap` tokens are re-used.
    """
    sentences = _split_sentences(doc.text)
    if not sentences:
        return []
    lengths = [len(tok.encode(s)) for s in sentences]

    chunks: list[Chunk] = []
    ordinal = 0
    i = 0
    n = len(sentences)
    while i < n:
        budget = cfg.chunk_size
        j = i
        used = 0
        while j < n and (used + lengths[j] <= budget or j == i):
            used += lengths[j]
            j += 1
        text = " ".join(sentences[i:j]).strip()
        if text:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::{ordinal}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=text,
                    ordinal=ordinal,
                )
            )
            ordinal += 1
        if j >= n:
            break
        # Step back far enough to reuse ~chunk_overlap tokens of context.
        back = 0
        k = j
        while k > i + 1 and back < cfg.chunk_overlap:
            k -= 1
            back += lengths[k]
        i = k
    return chunks


def chunk_document(doc: Document, cfg: RunConfig, tok: Tokenizer) -> list[Chunk]:
    """Split a single document into chunks according to the run configuration."""
    if cfg.chunk_strategy == "token":
        return _chunk_by_tokens(doc, cfg, tok)
    if cfg.chunk_strategy == "sentence":
        return _chunk_by_sentences(doc, cfg, tok)
    raise ValueError(f"unknown chunk_strategy: {cfg.chunk_strategy!r}")


def chunk_documents(docs: list[Document], cfg: RunConfig, tok: Tokenizer) -> list[Chunk]:
    """Chunk a whole corpus, preserving document order."""
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, cfg, tok))
    return out
