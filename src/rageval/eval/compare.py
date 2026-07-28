"""Sweep configurations and produce the comparison the README draws conclusions from.

Three parameters are varied — chunk size, retrieval strategy, and top-k — and each
resulting configuration is evaluated over the whole test set. Because chunking
changes the chunks (and thus their embeddings and the BM25 index), configurations
are grouped by chunking and the corpus is re-ingested once per group rather than
once per configuration.

Retrieval, cost, and latency are measured for every configuration. Answer-quality
judging is the expensive stage, so it is enabled only for a headline subset; which
configurations are judged is explicit and reported, never hidden.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from rageval.assembly import ingest_corpus, make_embedder, make_reranker, make_retriever, make_store
from rageval.config import RunConfig, Settings
from rageval.eval.dataset import QAItem
from rageval.eval.harness import EvalReport, run_eval
from rageval.eval.judge import Judge
from rageval.llm.factory import build_llm
from rageval.types import Document

# Answer quality is judged on the first N test-set questions (retrieval, cost, and
# latency always use all questions). The cap keeps a CPU-only local judge tractable;
# it is reported in every judged result so the sample size is never hidden.
JUDGE_LIMIT = 12
GEN_MAX_TOKENS = 96


@dataclass(frozen=True)
class SweepPlan:
    """A grid of configurations plus which of them to judge for answer quality."""

    configs: list[RunConfig]
    judged_labels: set[str]


def default_plan() -> SweepPlan:
    """The default 3x3x3 grid over chunk size, strategy, and top-k.

    Answer-quality judging is limited to the three strategies at the middle chunk
    size and top_k=5 — enough to compare how the retrieval strategy affects answer
    quality without judging all 27 cells on CPU.
    """
    chunk_sizes = [(128, 16), (256, 32), (512, 64)]
    strategies = ["dense", "hybrid", "hybrid_rerank"]
    top_ks = [3, 5, 10]

    configs: list[RunConfig] = []
    for chunk_size, overlap in chunk_sizes:
        for strategy in strategies:
            for top_k in top_ks:
                configs.append(
                    RunConfig(
                        chunk_size=chunk_size,
                        chunk_overlap=overlap,
                        chunk_strategy="token",
                        strategy=strategy,
                        top_k=top_k,
                        candidate_k=30,
                        rrf_k=60,
                    )
                )

    judged = {
        RunConfig(
            chunk_size=256,
            chunk_overlap=32,
            chunk_strategy="token",
            strategy=s,
            top_k=5,
            candidate_k=30,
            rrf_k=60,
        ).label()
        for s in strategies
    }
    return SweepPlan(configs=configs, judged_labels=judged)


def _chunking_key(cfg: RunConfig) -> tuple[int, int, str]:
    return (cfg.chunk_size, cfg.chunk_overlap, cfg.chunk_strategy)


def run_comparison(
    settings: Settings,
    docs: list[Document],
    testset: list[QAItem],
    plan: SweepPlan | None = None,
    *,
    progress=None,
) -> list[EvalReport]:
    """Execute the sweep and return one report per configuration, grid order preserved."""
    plan = plan or default_plan()

    embedder = make_embedder(settings)
    store = make_store(settings, embedder)

    # A reranker is needed if any configuration uses it; build it once and reuse.
    reranker = None
    if any(c.strategy == "hybrid_rerank" for c in plan.configs):
        reranker = make_reranker(settings)

    # Build the generator and judge once if anything is to be judged. The same
    # model instance backs both — which is realistic and is exactly the shared-family
    # bias the README's limitations section calls out.
    generator = judge = None
    if plan.judged_labels:
        generator = build_llm(settings)
        judge = Judge(generator)

    # Group configurations by chunking so we re-ingest only when the chunks change.
    groups: OrderedDict[tuple[int, int, str], list[RunConfig]] = OrderedDict()
    for cfg in plan.configs:
        groups.setdefault(_chunking_key(cfg), []).append(cfg)

    reports_by_label: dict[str, EvalReport] = {}
    for key, cfgs in groups.items():
        n_chunks = ingest_corpus(docs, cfgs[0], store, embedder)
        if progress:
            progress(f"ingested {n_chunks} chunks for chunking {key}")
        for cfg in cfgs:
            retriever = make_retriever(cfg, store, embedder, reranker)
            is_judged = cfg.label() in plan.judged_labels
            report = run_eval(
                testset,
                retriever,
                cfg,
                generator=generator if is_judged else None,
                judge=judge if is_judged else None,
                judge_limit=JUDGE_LIMIT if is_judged else None,
                gen_max_tokens=GEN_MAX_TOKENS,
            )
            reports_by_label[cfg.label()] = report
            if progress:
                progress(f"evaluated {cfg.label()} (judged={is_judged})")

    store.close()
    # Return in the original grid order for a stable, readable table.
    return [reports_by_label[c.label()] for c in plan.configs]
