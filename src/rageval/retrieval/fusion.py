"""Reciprocal Rank Fusion (RRF).

RRF combines several ranked lists into one without needing their scores to be
comparable — it uses only the rank of each item in each list. That property is
exactly what a hybrid retriever needs: cosine similarities and BM25 scores live
on different scales, so fusing by rank is more robust than fusing by score.

The formula (Cormack et al., 2009) for an item d is:

    RRF(d) = sum over lists L of  1 / (k + rank_L(d))

where rank is 1-based and k is a damping constant (60 is the common default).
This module is pure and deterministic so it is unit-tested directly.
"""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse ranked lists of ids into one, highest fused score first.

    Args:
        ranked_lists: each inner sequence is a list of ids ordered best-first.
        k: damping constant; larger k flattens the contribution of top ranks.

    Returns:
        (id, fused_score) pairs sorted by descending score. Ties are broken by
        id so the output is fully deterministic.
    """
    if k <= 0:
        raise ValueError("rrf k must be positive")

    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
