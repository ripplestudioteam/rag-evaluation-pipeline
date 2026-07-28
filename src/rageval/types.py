"""Shared, dependency-light data types used across the pipeline.

Plain dataclasses (not pydantic models) because these are hot-path, internal
structures; validation happens at the boundaries (config, test-set loading).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """A source document before chunking."""

    doc_id: str
    title: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of text with a stable id derived from its position."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    ordinal: int  # position of this chunk within its document


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk paired with a retrieval score and the stage that produced it."""

    chunk: Chunk
    score: float
    stage: str = "retrieval"


@dataclass
class StageTiming:
    """Wall-clock duration of one pipeline stage, in milliseconds."""

    stage: str
    ms: float


@dataclass
class TokenUsage:
    """Token accounting for a single LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


@dataclass
class QueryResult:
    """The full, inspectable output of answering one query.

    Carries not just the answer but everything the evaluation harness needs:
    the retrieved context, the citations, per-stage latency, and token usage.
    """

    question: str
    answer: str
    contexts: list[ScoredChunk]
    citations: list[str]  # chunk_ids the answer cites
    usage: TokenUsage
    timings: list[StageTiming]
    usd_cost: float = 0.0

    def latency_ms(self) -> float:
        return sum(t.ms for t in self.timings)

    def stage_ms(self, stage: str) -> float:
        return sum(t.ms for t in self.timings if t.stage == stage)
