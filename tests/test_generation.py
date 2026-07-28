"""Tests for citation extraction and grounded generation with the mock model."""

from __future__ import annotations

from conftest import make_scored
from rageval.generation import build_prompt, extract_citations, generate_answer
from rageval.llm.mock import MockLLM


def test_extract_citations_maps_and_dedupes():
    contexts = [make_scored("c0"), make_scored("c1")]
    cites = extract_citations("Claim one [1]. Claim two [2]. Again [1].", contexts)
    assert cites == ["c0", "c1"]


def test_extract_citations_ignores_out_of_range():
    contexts = [make_scored("c0")]
    # [2] is out of range for a single-context prompt and must be dropped.
    assert extract_citations("supported [1], hallucinated [2]", contexts) == ["c0"]


def test_build_prompt_numbers_contexts():
    contexts = [make_scored("c0", text="first"), make_scored("c1", text="second")]
    messages = build_prompt("q?", contexts)
    user = messages[-1].content
    assert "[1]" in user and "[2]" in user
    assert "first" in user and "second" in user


def test_generate_answer_with_mock_is_grounded():
    contexts = [make_scored("c0", text="Retrieval augmented generation grounds answers")]
    answer, citations, usage = generate_answer(MockLLM(), "what is rag?", contexts)
    assert "[1]" in answer
    assert citations == ["c0"]
    assert usage.total_tokens > 0
