"""Tests for reciprocal rank fusion."""

from __future__ import annotations

import pytest

from rageval.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_combines_and_orders():
    dense = ["a", "b", "c"]
    sparse = ["b", "d"]
    fused = dict(reciprocal_rank_fusion([dense, sparse], k=60))

    # b appears at rank 1 (dense=2 in sparse) -> two contributions, so it wins.
    assert max(fused, key=fused.get) == "b"
    # a (dense rank 1) beats d (sparse rank 2) beats c (dense rank 3).
    order = [item for item, _ in reciprocal_rank_fusion([dense, sparse], k=60)]
    assert order == ["b", "a", "d", "c"]


def test_rrf_exact_scores():
    fused = dict(reciprocal_rank_fusion([["x"], ["x"]], k=60))
    # x is rank 1 in both lists: 2 * 1/(60+1).
    assert fused["x"] == pytest.approx(2.0 / 61.0)


def test_rrf_tie_break_is_deterministic_by_id():
    # Two ids each appear once at rank 1 in separate lists -> equal scores.
    order = [i for i, _ in reciprocal_rank_fusion([["b"], ["a"]], k=60)]
    assert order == ["a", "b"]  # lexicographic tie-break


def test_rrf_rejects_nonpositive_k():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)
