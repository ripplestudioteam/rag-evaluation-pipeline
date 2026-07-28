"""Shared test fixtures and lightweight fakes.

The fakes here let the deterministic suite exercise real logic (chunking, fusion,
metrics, generation) without loading a tokenizer, a model, or a database.
"""

from __future__ import annotations

from rageval.types import Chunk, ScoredChunk


class WordTokenizer:
    """A deterministic whitespace tokenizer standing in for a real subword one.

    Words map to stable integer ids; decoding reverses the mapping. This is all the
    chunking windowing logic needs, and it keeps chunking tests free of tiktoken.
    """

    def __init__(self) -> None:
        self._w2id: dict[str, int] = {}
        self._id2w: dict[int, str] = {}

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            if word not in self._w2id:
                idx = len(self._w2id)
                self._w2id[word] = idx
                self._id2w[idx] = word
            ids.append(self._w2id[word])
        return ids

    def decode(self, tokens: list[int]) -> str:
        return " ".join(self._id2w[t] for t in tokens)


def make_scored(chunk_id: str, doc_id: str = "d", text: str = "text") -> ScoredChunk:
    return ScoredChunk(
        chunk=Chunk(chunk_id=chunk_id, doc_id=doc_id, title="t", text=text, ordinal=0),
        score=1.0,
    )
