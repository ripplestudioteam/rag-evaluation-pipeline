"""Render evaluation results to disk as JSON (full detail) and Markdown (tables).

The Markdown tables are written verbatim into the README and the results/ folder,
so the numbers in the documentation are generated, never typed by hand.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from rageval.eval.harness import EvalReport


def write_json(report: EvalReport, out_dir: Path) -> Path:
    """Persist the full report, including every per-item record, as JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"eval_{report.config_label}.json"
    path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return path


def _fmt(x: float | None, places: int = 3) -> str:
    return "—" if x is None else f"{x:.{places}f}"


def render_retrieval_table(report: EvalReport) -> str:
    """A recall@k / MRR@k table for a single configuration."""
    ks = report.ks
    header = "| metric | " + " | ".join(f"k={k}" for k in ks) + " |"
    sep = "|" + "---|" * (len(ks) + 1)
    recall = "| recall@k | " + " | ".join(_fmt(report.recall_at_k[k]) for k in ks) + " |"
    mrr = "| MRR@k | " + " | ".join(_fmt(report.mrr_at_k[k]) for k in ks) + " |"
    return "\n".join([header, sep, recall, mrr])


def render_comparison_table(reports: list[EvalReport]) -> str:
    """One row per configuration: retrieval, answer quality, cost, and latency.

    Column choice is deliberate: recall@5 and MRR@10 summarise retrieval, the judge
    scores summarise answer quality, and p50/p95 plus mean USD summarise the
    operational cost of each configuration.
    """
    cols = [
        "chunk",
        "strategy",
        "top_k",
        "recall@5",
        "MRR@10",
        "faith",
        "rel",
        "tok",
        "USD",
        "p50 ms",
        "p95 ms",
    ]
    header = "| " + " | ".join(cols) + " |"
    sep = "|" + "---|" * len(cols)
    rows = [header, sep]
    for r in reports:
        cfg = r.config
        rows.append(
            "| "
            + " | ".join(
                [
                    str(cfg["chunk_size"]),
                    cfg["strategy"],
                    str(cfg["top_k"]),
                    _fmt(r.recall_at_k.get(5)),
                    _fmt(r.mrr_at_k.get(10)),
                    _fmt(r.mean_faithfulness, 2),
                    _fmt(r.mean_relevance, 2),
                    _fmt(r.mean_total_tokens, 0),
                    _fmt(r.mean_usd_cost, 5),
                    _fmt(r.latency_p50_ms, 1),
                    _fmt(r.latency_p95_ms, 1),
                ]
            )
            + " |"
        )
    return "\n".join(rows)


def render_stage_latency_table(report: EvalReport) -> str:
    """Per-stage p50/p95 latency for one configuration."""
    stages = list(report.stage_latency_p50_ms.keys())
    header = "| stage | p50 ms | p95 ms |"
    sep = "|---|---|---|"
    rows = [header, sep]
    for s in stages:
        rows.append(
            f"| {s} | {_fmt(report.stage_latency_p50_ms[s], 1)} "
            f"| {_fmt(report.stage_latency_p95_ms[s], 1)} |"
        )
    return "\n".join(rows)
