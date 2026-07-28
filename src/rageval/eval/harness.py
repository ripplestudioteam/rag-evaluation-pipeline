"""The evaluation harness: run the pipeline over the test set and produce numbers.

For each labelled question it retrieves, (optionally) generates and judges, and
records retrieval quality (recall@k, MRR@k), answer quality (faithfulness,
relevance), cost (tokens, USD), and latency per stage. Answer-quality judging is
optional because it is the expensive part: the configuration sweep runs
retrieval-only across the full grid and turns judging on for the headline
configurations, which keeps a CPU-only run tractable while still reporting real
generated numbers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from rageval.config import RunConfig
from rageval.eval import metrics
from rageval.eval.dataset import QAItem
from rageval.eval.judge import Judge
from rageval.generation import generate_answer
from rageval.llm.base import LLMClient
from rageval.pricing import usd_cost
from rageval.retrieval.retriever import Retriever

DEFAULT_KS = (1, 3, 5, 10)


@dataclass
class ItemResult:
    """Everything measured for a single question — the raw record written to disk."""

    id: str
    question: str
    retrieved_doc_ids: list[str]
    gold_doc_ids: list[str]
    recall_at_k: dict[int, float]
    mrr_at_k: dict[int, float]
    answer: str | None = None
    citations: list[str] = field(default_factory=list)
    faithfulness: int | None = None
    relevance: int | None = None
    judge_parsed: bool | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usd_cost: float = 0.0
    stage_ms: dict[str, float] = field(default_factory=dict)
    total_ms: float = 0.0


@dataclass
class EvalReport:
    """Aggregated metrics for one configuration over the whole test set."""

    config_label: str
    config: dict
    n_items: int
    n_judged: int
    ks: list[int]
    recall_at_k: dict[int, float]
    mrr_at_k: dict[int, float]
    judged: bool
    mean_faithfulness: float | None
    mean_relevance: float | None
    judge_parse_rate: float | None
    citation_coverage: float | None  # fraction of generated answers with >=1 valid citation
    mean_prompt_tokens: float
    mean_completion_tokens: float
    mean_total_tokens: float
    mean_usd_cost: float
    latency_p50_ms: float
    latency_p95_ms: float
    stage_latency_p50_ms: dict[str, float]
    stage_latency_p95_ms: dict[str, float]
    generator_model: str | None
    judge_model: str | None
    items: list[dict] = field(default_factory=list)


def run_eval(
    testset: list[QAItem],
    retriever: Retriever,
    cfg: RunConfig,
    *,
    generator: LLMClient | None = None,
    judge: Judge | None = None,
    ks: tuple[int, ...] = DEFAULT_KS,
    judge_limit: int | None = None,
    gen_max_tokens: int = 160,
) -> EvalReport:
    """Evaluate one configuration over the test set and aggregate the results.

    Retrieval, cost, and latency are always measured on every item. Generation and
    judging are the expensive stages; ``judge_limit`` caps how many items are
    generated and judged (the first N), so answer quality can be measured on a
    representative subset when a CPU-only local model would make judging the whole
    set impractical. ``gen_max_tokens`` bounds answer length, the dominant cost on
    CPU inference.
    """
    import time

    items: list[ItemResult] = []
    for idx, item in enumerate(testset):
        ranked, timings = retriever.retrieve(item.question)
        retrieved_doc_ids = [sc.chunk.doc_id for sc in ranked]
        recall = {k: metrics.recall_at_k(retrieved_doc_ids, item.gold_doc_ids, k) for k in ks}
        mrr = {k: metrics.reciprocal_rank(retrieved_doc_ids[:k], item.gold_doc_ids) for k in ks}
        stage_ms = {t.stage: t.ms for t in timings}

        rec = ItemResult(
            id=item.id,
            question=item.question,
            retrieved_doc_ids=retrieved_doc_ids[: max(ks)],
            gold_doc_ids=item.gold_doc_ids,
            recall_at_k=recall,
            mrr_at_k=mrr,
            stage_ms=stage_ms,
        )

        do_generate = generator is not None and (judge_limit is None or idx < judge_limit)
        if do_generate:
            contexts = ranked[: cfg.top_k]
            t0 = time.perf_counter()
            answer, citations, usage = generate_answer(
                generator, item.question, contexts, max_tokens=gen_max_tokens
            )
            rec.stage_ms["generation"] = (time.perf_counter() - t0) * 1000
            rec.answer = answer
            rec.citations = citations
            rec.prompt_tokens = usage.prompt_tokens
            rec.completion_tokens = usage.completion_tokens
            rec.usd_cost = usd_cost(generator.model_name, usage)

            if judge is not None:
                verdict = judge.score(item.question, answer, contexts)
                rec.faithfulness = verdict.faithfulness
                rec.relevance = verdict.relevance
                rec.judge_parsed = verdict.parsed

        rec.total_ms = sum(rec.stage_ms.values())
        items.append(rec)

    return _aggregate(items, cfg, ks, generator, judge)


def _aggregate(
    items: list[ItemResult],
    cfg: RunConfig,
    ks: tuple[int, ...],
    generator: LLMClient | None,
    judge: Judge | None,
) -> EvalReport:
    n = len(items)
    recall_mean = {k: metrics.mean([it.recall_at_k[k] for it in items]) for k in ks}
    mrr_mean = {k: metrics.mean([it.mrr_at_k[k] for it in items]) for k in ks}

    judged = judge is not None and any(it.faithfulness is not None for it in items)
    faith_scores = [it.faithfulness for it in items if it.faithfulness is not None]
    rel_scores = [it.relevance for it in items if it.relevance is not None]
    parsed_flags = [it.judge_parsed for it in items if it.judge_parsed is not None]

    generated = [it for it in items if it.answer is not None]
    citation_coverage = (
        metrics.mean([1.0 if it.citations else 0.0 for it in generated]) if generated else None
    )

    # The comparison table's latency is retrieval-only (every stage except
    # generation), so it is comparable across all configurations — including those
    # that do not generate at all. Generation latency, which dwarfs retrieval on a
    # CPU model, is reported separately in the per-stage table.
    retrieval_latency = [
        sum(ms for stage, ms in it.stage_ms.items() if stage != "generation") for it in items
    ]
    all_stages = sorted({s for it in items for s in it.stage_ms})
    stage_p50 = {
        s: metrics.percentile([it.stage_ms[s] for it in items if s in it.stage_ms], 50)
        for s in all_stages
    }
    stage_p95 = {
        s: metrics.percentile([it.stage_ms[s] for it in items if s in it.stage_ms], 95)
        for s in all_stages
    }

    # Cost is per-generated-query; averaging over non-generated items would dilute it.
    cost_items = generated if generated else []
    return EvalReport(
        config_label=cfg.label(),
        config=cfg.model_dump(),
        n_items=n,
        n_judged=len(faith_scores),
        ks=list(ks),
        recall_at_k=recall_mean,
        mrr_at_k=mrr_mean,
        judged=judged,
        mean_faithfulness=metrics.mean([float(s) for s in faith_scores]) if judged else None,
        mean_relevance=metrics.mean([float(s) for s in rel_scores]) if judged else None,
        judge_parse_rate=(sum(parsed_flags) / len(parsed_flags)) if parsed_flags else None,
        citation_coverage=citation_coverage,
        mean_prompt_tokens=metrics.mean([float(it.prompt_tokens) for it in cost_items]),
        mean_completion_tokens=metrics.mean([float(it.completion_tokens) for it in cost_items]),
        mean_total_tokens=metrics.mean(
            [float(it.prompt_tokens + it.completion_tokens) for it in cost_items]
        ),
        mean_usd_cost=metrics.mean([it.usd_cost for it in cost_items]),
        latency_p50_ms=metrics.percentile(retrieval_latency, 50),
        latency_p95_ms=metrics.percentile(retrieval_latency, 95),
        stage_latency_p50_ms=stage_p50,
        stage_latency_p95_ms=stage_p95,
        generator_model=generator.model_name if generator else None,
        judge_model=judge.model_name if judge else None,
        items=[asdict(it) for it in items],
    )
