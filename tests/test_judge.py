"""Tests for judge verdict parsing (the fragile part of LLM-as-judge)."""

from __future__ import annotations

from conftest import make_scored
from rageval.eval.judge import Judge, parse_verdict
from rageval.llm.mock import MockLLM


def test_parse_clean_json():
    v = parse_verdict('{"faithfulness": 4, "relevance": 5, "reason": "ok"}')
    assert v.parsed and v.faithfulness == 4 and v.relevance == 5


def test_parse_json_embedded_in_prose():
    text = 'Here is my verdict: {"faithfulness": 2, "relevance": 3, "reason": "weak"} done.'
    v = parse_verdict(text)
    assert v.parsed and v.faithfulness == 2 and v.relevance == 3


def test_parse_recovers_from_unstructured_text():
    v = parse_verdict("faithfulness: 3 and relevance: 2 overall")
    assert v.parsed and v.faithfulness == 3 and v.relevance == 2


def test_parse_marks_unparseable():
    v = parse_verdict("I think it was quite good, honestly.")
    assert not v.parsed and v.faithfulness is None and v.relevance is None


def test_parse_rejects_out_of_range_scores():
    # 9 is not a valid 1-5 score; parsing must not silently accept it.
    v = parse_verdict('{"faithfulness": 9, "relevance": 2, "reason": "x"}')
    assert not v.parsed


def test_judge_with_mock_returns_scored_verdict():
    contexts = [make_scored("c0", text="grounded context")]
    verdict = Judge(MockLLM()).score("q?", "an answer [1]", contexts)
    assert verdict.parsed
    assert 1 <= verdict.faithfulness <= 5
    assert 1 <= verdict.relevance <= 5
