"""Command-line interface: ingest, query, evaluate, compare.

Thin orchestration only — every command delegates to the library so the same code
paths are exercised by the CLI, the tests, and any programmatic use. Heavy work
(model loading, database access) happens inside the library modules, imported lazily
by the assembly helpers.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from rageval.config import RESULTS_DIR, TESTSET_PATH, RunConfig, get_settings

app = typer.Typer(add_completion=False, help="RAG pipeline with a real evaluation harness.")
console = Console()


@app.command()
def ingest() -> None:
    """Chunk, embed, and load the corpus into pgvector using the default config."""
    from rageval.assembly import ingest_corpus, make_embedder, make_store
    from rageval.corpus.loader import load_corpus

    settings = get_settings()
    cfg = RunConfig()
    docs = load_corpus()
    console.print(f"Loaded [bold]{len(docs)}[/bold] documents.")
    embedder = make_embedder(settings)
    store = make_store(settings, embedder)
    n = ingest_corpus(docs, cfg, store, embedder)
    store.close()
    console.print(f"Ingested [bold]{n}[/bold] chunks with config [cyan]{cfg.label()}[/cyan].")


@app.command()
def query(question: str) -> None:
    """Answer a single question against the ingested corpus."""
    from rageval.assembly import make_embedder, make_reranker, make_store
    from rageval.llm.factory import build_llm
    from rageval.pipeline import RagPipeline

    settings = get_settings()
    cfg = RunConfig()
    embedder = make_embedder(settings)
    store = make_store(settings, embedder)
    if store.count() == 0:
        console.print("[red]No chunks in the store. Run `rageval ingest` first.[/red]")
        raise typer.Exit(code=1)
    reranker = make_reranker(settings) if cfg.strategy == "hybrid_rerank" else None
    llm = build_llm(settings)
    pipeline = RagPipeline(cfg, settings, store, embedder, llm, reranker)
    result = pipeline.answer(question)
    store.close()

    console.print(f"\n[bold]Answer[/bold]: {result.answer}\n")
    console.print(f"[dim]Citations[/dim]: {', '.join(result.citations) or '(none)'}")
    console.print(
        f"[dim]Tokens[/dim]: {result.usage.total_tokens} "
        f"| [dim]USD[/dim]: {result.usd_cost:.5f} "
        f"| [dim]Latency[/dim]: {result.latency_ms():.0f} ms"
    )


@app.command()
def evaluate() -> None:
    """Evaluate the default configuration end to end and write a report."""
    from rageval.assembly import (
        ingest_corpus,
        make_embedder,
        make_reranker,
        make_retriever,
        make_store,
    )
    from rageval.corpus.loader import load_corpus
    from rageval.eval.dataset import load_testset
    from rageval.eval.harness import run_eval
    from rageval.eval.judge import Judge
    from rageval.eval.report import render_retrieval_table, render_stage_latency_table, write_json
    from rageval.llm.factory import build_llm

    settings = get_settings()
    cfg = RunConfig()
    docs = load_corpus()
    testset = load_testset(Path(TESTSET_PATH))
    console.print(f"Corpus: {len(docs)} docs | Test set: {len(testset)} questions")

    embedder = make_embedder(settings)
    store = make_store(settings, embedder)
    n = ingest_corpus(docs, cfg, store, embedder)
    console.print(f"Ingested {n} chunks ({cfg.label()}). Provider: {settings.llm_provider}")

    reranker = make_reranker(settings) if cfg.strategy == "hybrid_rerank" else None
    retriever = make_retriever(cfg, store, embedder, reranker)
    generator = build_llm(settings)
    judge = Judge(generator)  # same instance backs generation and judging
    report = run_eval(testset, retriever, cfg, generator=generator, judge=judge)
    store.close()

    path = write_json(report, Path(RESULTS_DIR))
    console.print("\n[bold]Retrieval[/bold]")
    console.print(render_retrieval_table(report))
    console.print("\n[bold]Stage latency[/bold]")
    console.print(render_stage_latency_table(report))
    console.print(
        f"\nFaithfulness: {report.mean_faithfulness} | Relevance: {report.mean_relevance} "
        f"| judge parse rate: {report.judge_parse_rate}"
    )
    console.print(f"Report written to [cyan]{path}[/cyan]")


@app.command()
def compare() -> None:
    """Run the full configuration sweep and write the comparison tables."""
    from rageval.corpus.loader import load_corpus
    from rageval.eval.compare import run_comparison
    from rageval.eval.dataset import load_testset
    from rageval.eval.report import render_comparison_table, write_json

    settings = get_settings()
    docs = load_corpus()
    testset = load_testset(Path(TESTSET_PATH))
    console.print(f"Corpus: {len(docs)} docs | Test set: {len(testset)} questions")

    reports = run_comparison(
        settings, docs, testset, progress=lambda m: console.print(f"[dim]{m}[/dim]")
    )

    results_dir = Path(RESULTS_DIR)
    for r in reports:
        write_json(r, results_dir)

    table = render_comparison_table(reports)
    (results_dir / "comparison.md").write_text(table + "\n", encoding="utf-8")
    console.print("\n[bold]Comparison[/bold]")
    console.print(table)
    console.print(f"\nComparison written to [cyan]{results_dir / 'comparison.md'}[/cyan]")


if __name__ == "__main__":
    app()
