"""Tests for the retrieval metrics and small statistics helpers."""

from __future__ import annotations

import pytest

from rageval.eval.metrics import mean, percentile, recall_at_k, reciprocal_rank


def test_recall_at_k_basic():
    retrieved = ["d1", "d2", "d3", "d4"]
    assert recall_at_k(retrieved, {"d2"}, 1) == 0.0
    assert recall_at_k(retrieved, {"d2"}, 2) == 1.0


def test_recall_at_k_partial_with_multiple_relevant():
    retrieved = ["d1", "d2", "d3"]
    # Two relevant docs, one of them in the top-2.
    assert recall_at_k(retrieved, {"d2", "d9"}, 2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, {"d2", "d3"}, 3) == pytest.approx(1.0)


def test_recall_at_k_edge_cases():
    assert recall_at_k(["a"], set(), 5) == 0.0  # no relevant -> undefined -> 0
    assert recall_at_k(["a"], {"a"}, 0) == 0.0  # k=0 -> nothing retrieved


def test_reciprocal_rank():
    assert reciprocal_rank(["d3", "d2", "d1"], {"d2"}) == pytest.approx(0.5)
    assert reciprocal_rank(["d1", "d2"], {"d1"}) == 1.0
    assert reciprocal_rank(["d1", "d2"], {"zzz"}) == 0.0


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([1, 2, 3, 4], 75) == pytest.approx(3.25)
    assert percentile([10, 20, 30], 50) == pytest.approx(20.0)
    assert percentile([42], 95) == 42.0
    assert percentile([], 50) == 0.0


def test_percentile_rejects_bad_q():
    with pytest.raises(ValueError):
        percentile([1, 2], 150)


def test_mean():
    assert mean([2.0, 4.0]) == 3.0
    assert mean([]) == 0.0
