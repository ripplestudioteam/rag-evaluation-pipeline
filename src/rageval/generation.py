"""Answer generation with grounded citations.

The generator is given the retrieved chunks as a numbered list and instructed to
answer only from them and to cite the numbers it used. Those numbers are mapped
back to chunk ids after generation, so every answer carries machine-checkable
provenance — which is what the faithfulness judge later scrutinises.
"""

from __future__ import annotations

import re

from rageval.llm.base import LLMClient, Message
from rageval.types import ScoredChunk, TokenUsage

_CITATION = re.compile(r"\[(\d+)\]")

_SYSTEM = (
    "You are a precise assistant. Answer the question using ONLY the numbered "
    "context passages provided. Cite the passages you rely on inline using their "
    "number in square brackets, e.g. [1] or [2]. If the context does not contain "
    "the answer, say you cannot answer from the provided context. Be concise."
)


def build_prompt(question: str, contexts: list[ScoredChunk]) -> list[Message]:
    """Assemble the chat prompt for grounded generation."""
    lines = []
    for i, sc in enumerate(contexts, start=1):
        lines.append(f"[{i}] {sc.chunk.title}: {sc.chunk.text}")
    context_block = "\n\n".join(lines) if lines else "(no context retrieved)"
    user = f"Context:\n{context_block}\n\nQuestion: {question}\n\nAnswer with citations:"
    return [Message("system", _SYSTEM), Message("user", user)]


def extract_citations(answer: str, contexts: list[ScoredChunk]) -> list[str]:
    """Map the [n] markers in an answer back to chunk ids, order-preserving.

    Out-of-range markers (a model citing [9] when five passages were given) are
    ignored rather than trusted — a small but real guard against hallucinated
    provenance.
    """
    seen: list[str] = []
    for match in _CITATION.finditer(answer):
        idx = int(match.group(1))
        if 1 <= idx <= len(contexts):
            chunk_id = contexts[idx - 1].chunk.chunk_id
            if chunk_id not in seen:
                seen.append(chunk_id)
    return seen


def generate_answer(
    llm: LLMClient,
    question: str,
    contexts: list[ScoredChunk],
    *,
    max_tokens: int = 256,
) -> tuple[str, list[str], TokenUsage]:
    """Generate an answer and resolve its citations to chunk ids."""
    messages = build_prompt(question, contexts)
    response = llm.complete(messages, max_tokens=max_tokens, temperature=0.0)
    citations = extract_citations(response.text, contexts)
    return response.text, citations, response.usage
