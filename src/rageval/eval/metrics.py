"""Retrieval quality metrics: recall@k and Mean Reciprocal Rank (MRR).

Both are computed against a gold set of relevant chunk ids per question. These
functions are pure and deterministic — the heart of what the deterministic test
suite verifies, because a metric implementation that is subtly wrong invalidates
every conclusion drawn from the comparison tables.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the relevant items that appear in the top-k retrieved.

    With an empty relevant set the metric is undefined; we return 0.0 so such a
    question contributes nothing rather than raising mid-sweep. The harness filters
    these out before averaging, but the guard keeps the function total.
    """
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    hits = sum(1 for item in relevant_set if item in top)
    return hits / len(relevant_set)


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """Reciprocal of the rank (1-based) of the first relevant item, else 0.0."""
    relevant_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean, returning 0.0 for an empty sequence."""
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 100]).

    Implemented directly rather than pulled from numpy so the metrics module has
    no heavy dependency and can be imported and tested in isolation. Matches
    numpy's default ("linear") interpolation for the values used in the harness.
    """
    if not values:
        return 0.0
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac
