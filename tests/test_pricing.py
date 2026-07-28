"""Tests for token cost accounting."""

from __future__ import annotations

import pytest

from rageval.pricing import usd_cost
from rageval.types import TokenUsage


def test_usd_cost_uses_published_rates():
    usage = TokenUsage(prompt_tokens=1000, completion_tokens=1000)
    # gpt-4o-mini: 0.00015 prompt + 0.0006 completion per 1k tokens.
    assert usd_cost("gpt-4o-mini", usage) == pytest.approx(0.00075)


def test_local_and_unknown_models_are_free():
    usage = TokenUsage(prompt_tokens=500, completion_tokens=500)
    assert usd_cost("mock", usage) == 0.0
    assert usd_cost("some-local-model", usage) == 0.0


def test_token_usage_addition():
    total = TokenUsage(1, 2) + TokenUsage(3, 4)
    assert (total.prompt_tokens, total.completion_tokens, total.total_tokens) == (4, 6, 10)
