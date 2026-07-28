# rag-evaluation-pipeline

A retrieval-augmented generation (RAG) pipeline whose distinguishing feature is a
**measurable evaluation harness**. Most RAG demos show a chatbot that answers
questions. This one answers the harder question: *are the answers actually any
good?* — and backs the answer with numbers for retrieval quality, answer
faithfulness, cost, and latency.

> **This is a demonstration build.** It was written to illustrate an engineering
> approach to building and evaluating RAG systems. It runs on a **public corpus of
> arXiv abstracts** and a **hand-verified synthetic test set**. It is **not client
> work** and does not represent any real engagement. Contact:
> `ripple.studio.team@gmail.com`.

---

## Why this repo exists

Retrieval-augmented generation is easy to demo and hard to trust. Swapping the
embedding model, the chunk size, or turning on a reranker all *feel* like
improvements, but on a given corpus some of them help, some do nothing, and some
quietly make things worse. The only way to know is to measure. This repository is
built around that measurement:

- A complete pipeline: configurable chunking → embeddings in **pgvector** → **hybrid
  retrieval** (dense + BM25 fused with **reciprocal rank fusion**) → **cross-encoder
  reranking** → grounded generation with **citations**, tracking **tokens and latency
  per query**.
- An evaluation harness that scores retrieval (**recall@k**, **MRR@k**), answer
  quality (**faithfulness** and **answer relevance** via an LLM judge with a
  published rubric), **cost** (tokens and USD per query), and **latency** (p50/p95
  per stage).
- A real comparison that varies **chunk size**, **retrieval strategy**, and
  **top-k**, and draws a conclusion — including a **negative result**, because a
  table where every change is an improvement is a table you should not trust.

## Runs locally, no API key required

Everything runs on your machine with no paid API:

- **Vector store:** Postgres + pgvector via `docker-compose` — no hosted vector DB.
- **Embeddings & reranking:** local `sentence-transformers` models.
- **Language model:** pluggable. The default provider is a **deterministic mock**
  (so tests and CI need no key); a **local** provider runs a small open-source
  instruction model on CPU; **OpenAI** and **Anthropic** providers are available by
  setting a key in `.env`. The committed results were generated with the local
  provider — see [Evaluation methodology](#evaluation-methodology).

---

## Quickstart (under five minutes)

Prerequisites: Docker (for Postgres+pgvector) and Python 3.11+.

```bash
# 1. Install (dev + local-model extras)
pip install -e ".[dev,local]"

# 2. Start Postgres + pgvector
docker compose up -d              # or: make db-up

# 3. Download the corpus (script is committed; the corpus is not)
python scripts/download_corpus.py # or: make corpus

# 4. Ingest: chunk, embed, load into pgvector
rageval ingest                    # or: make ingest

# 5. Ask a question
rageval query "How does reciprocal rank fusion combine retrievers?"
```

Run the evaluation and the configuration sweep:

```bash
export RAGEVAL_LLM_PROVIDER=local  # real answers/judging on CPU, no API key
rageval evaluate                   # default config, full metrics  (make evaluate)
rageval compare                    # sweep chunk size × strategy × top-k (make compare)
```

To use a hosted model instead, copy `.env.example` to `.env`, set
`RAGEVAL_LLM_PROVIDER=openai` (or `anthropic`) and the corresponding API key.

---

## Architecture

```
corpus (arXiv abstracts)
   │  chunking (configurable: token / sentence)
   ▼
chunks ──embeddings(MiniLM)──►  pgvector  ─┐
   │                                        ├─ dense retrieval ─┐
   └──────── BM25 (in-process) ─────────────┘                   │
                                             sparse retrieval ──┤
                                                                ▼
                                     reciprocal rank fusion (RRF)
                                                                │
                                            cross-encoder rerank (optional)
                                                                ▼
                                        top-k context ──► generation (cited)
                                                                ▼
                                             answer + citations + usage + timings
```

The code is layered so the parts that carry the interesting logic — chunking, rank
fusion, and metric computation — are pure, typed, and unit-tested without a
database, a network call, or an API key. Heavy dependencies are imported lazily.

| Concern | Module |
|---|---|
| Chunking | `rageval/chunking.py` |
| Embeddings (cached) | `rageval/embeddings.py` |
| Vector store | `rageval/store/pgvector_store.py` |
| Dense / BM25 / RRF / rerank | `rageval/retrieval/` |
| Generation with citations | `rageval/generation.py` |
| LLM interface + providers | `rageval/llm/` |
| Metrics, judge, harness, sweep | `rageval/eval/` |

---

## Evaluation methodology

### The corpus

200 abstracts from the arXiv **cs.IR** (Information Retrieval) category. The exact
document identifiers are pinned in `data/arxiv_ids.txt` and downloaded by
`scripts/download_corpus.py`; the corpus text itself is not committed. cs.IR was
chosen because the abstracts are technical, self-contained, and full of distinctive
method names, datasets, and numeric results — which makes it possible to write
questions that have a clear, single source document.

### The test set

`data/testset/qa.jsonl` contains **48 question/answer pairs**. Provenance, stated
honestly: candidate questions were **drafted by a language model** reading each
abstract, then **every pair was verified against its source** — the answer must be
supported by the cited abstract, and the question must be specific enough that the
abstract is the clear source. `scripts/validate_testset.py` performs the automated
half of that check (it confirms each gold document exists and that distinctive
content words from the answer appear in the source) and is run as part of
verification. Items that did not ground cleanly were rewritten or dropped.

**Relevance is labelled at the document level, not the chunk level.** This is a
deliberate design choice: chunk identifiers change whenever the chunking
configuration changes, so chunk-level gold labels could not be reused across the
configurations the sweep compares. For a corpus of short abstracts, a "relevant
chunk" is simply any chunk drawn from the relevant abstract, so document-level
labels are both stable and faithful to the task.

### Metrics

**Retrieval.** `recall@k` (fraction of relevant documents found in the top-k) and
`MRR@k` (mean reciprocal rank of the first relevant document), at k = 1, 3, 5, 10.
Computed in `rageval/eval/metrics.py` and unit-tested against known values.

**Answer quality.** An **LLM judge** scores two dimensions on a 1–5 scale using the
rubric below. The judge is an implementation of the same `LLMClient` interface as
the generator, so it can be pointed at any model.

**Cost.** Mean prompt/completion tokens and mean USD per query. Local and mock
models price at zero (compute is free on your own machine for this metric); hosted
models use the published rates in `rageval/pricing.py`.

**Latency.** p50 and p95 total, and broken down by pipeline stage (embed, dense,
bm25, fusion, rerank, generation), measured as real wall-clock time.

**Citation coverage.** The fraction of generated answers that carry at least one
valid citation back to a retrieved chunk. Reported honestly because a small local
model does not always comply with the instruction to cite.

### The judge rubric (verbatim)

This is the exact rubric text sent to the judge (`rageval/eval/judge.py`):

```
Score the ANSWER on two dimensions, each an integer from 1 to 5.

FAITHFULNESS — is every claim in the answer supported by the CONTEXT?
  5 = every claim is directly supported by the context; nothing invented.
  4 = supported, with a minor unsupported detail that does not mislead.
  3 = mostly supported, but at least one claim cannot be verified from context.
  2 = several claims are unsupported or contradicted by the context.
  1 = the answer is largely unsupported or fabricated relative to the context.

RELEVANCE — does the answer address the QUESTION that was asked?
  5 = fully answers the exact question, on point, no padding.
  4 = answers the question with minor irrelevant material.
  3 = partially answers, or answers a related but different question.
  2 = barely addresses the question.
  1 = does not address the question at all.
```

The judge is asked to return a JSON object; parsing is tolerant (it falls back from
strict JSON to a keyword-and-number search) and the harness reports the **judge
parse rate** rather than silently coercing unparseable output into a score.

### What produced the committed numbers

The results below were generated **with no API key**, using local models on CPU:

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Generator **and** judge: `Qwen/Qwen2.5-0.5B-Instruct`

The environment they were produced in is described under
[Reproducing the results](#reproducing-the-results). Retrieval, cost, and latency
numbers are model-agnostic in the sense that they do not depend on the *quality* of
the language model; the answer-quality numbers do, and their limitations are stated
plainly below.

---

## Results

All numbers below were generated by `rageval compare` on 48 questions over 200
cs.IR abstracts, using the local models named above, on 2 vCPU with no API key.
Retrieval, cost, and latency are measured on all 48 questions; answer quality is
judged on the first 12 (a cap that keeps CPU judging tractable — the sample size is
reported, not hidden). The full 27-row table is in
[`results/comparison.md`](results/comparison.md); per-question detail is in
`results/eval_*.json`; the raw run log is `results/compare_run.log`.

### Retrieval quality

Top-k does not change these metrics (it controls how many chunks reach the
generator, not the ranking), so there is one row per chunk size × strategy.

| chunk | strategy | R@1 | R@3 | R@5 | R@10 | MRR@1 | MRR@5 | MRR@10 | retrieval p50 |
|---|---|---|---|---|---|---|---|---|---|
| 128 | dense | 0.979 | 1.000 | 1.000 | 1.000 | 0.979 | 0.990 | 0.990 | 0.9 ms |
| 128 | hybrid | 0.979 | 1.000 | 1.000 | 1.000 | 0.979 | 0.990 | 0.990 | 4.3 ms |
| 128 | hybrid_rerank | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 711.6 ms |
| 256 | dense | 0.958 | 0.979 | 0.979 | 0.979 | 0.958 | 0.969 | 0.969 | 2.0 ms |
| 256 | hybrid | 0.979 | 0.979 | 0.979 | 1.000 | 0.979 | 0.979 | 0.982 | 3.9 ms |
| 256 | hybrid_rerank | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1456.7 ms |
| 512 | dense | 0.917 | 0.917 | 0.917 | 0.938 | 0.917 | 0.917 | 0.920 | 1.2 ms |
| 512 | hybrid | 0.958 | 0.979 | 0.979 | 1.000 | 0.958 | 0.965 | 0.968 | 2.7 ms |
| 512 | hybrid_rerank | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2526.8 ms |

### Answer quality, cost, and generation latency

Judged configurations only (chunk 256, top_k 5), n = 12 judged questions.

| strategy | faithfulness | relevance | judge parse rate | citation coverage | mean tokens/query | generation p50 |
|---|---|---|---|---|---|---|
| dense | 4.92 | 4.92 | 1.00 | 0.25 | 1072 | 22.0 s |
| hybrid | 5.00 | 5.00 | 1.00 | 0.17 | 1242 | 24.4 s |
| hybrid_rerank | 4.92 | 5.00 | 1.00 | 0.17 | 1205 | 23.0 s |

Cost is `$0.000` per query for every configuration because the run used local
models; with `gpt-4o-mini` the ~1,100–1,250 tokens/query would cost roughly
`$0.0003–0.0005` per query at list price (via `rageval/pricing.py`). Generation
latency of ~22–24 s is the 0.5B model decoding on CPU — it dwarfs retrieval and is
the honest cost of running an LLM locally, not pipeline overhead.

### What the numbers say

**Reranking perfects retrieval — and it is not worth it here.** The cross-encoder
drives every retrieval metric to 1.000 at every chunk size. But look at the latency
column: reranking costs **712 ms at chunk 128, 1,457 ms at 256, and 2,527 ms at
512**, versus **1–4 ms** for dense or hybrid — a **200–600× latency tax**. What does
it buy? At chunk 256, MRR@10 rises from 0.982 (hybrid) to 1.000, and judged
faithfulness/relevance are statistically indistinguishable (4.92/5.00 vs
5.00/5.00 on n = 12). **This is the negative result: on a corpus where dense
retrieval already finds the right document ~98% of the time, a reranker adds three
orders of magnitude of latency for a rounding-error improvement.** Reranking earns
its keep when first-stage retrieval is weak; here it is not.

**Hybrid retrieval does nothing at small chunks, and a lot at large ones.** At chunk
128, hybrid and dense are *identical* (R@5 = 1.000, MRR@10 = 0.990) — BM25 + RRF add
no signal the dense retriever did not already have. But at chunk 512, dense recall
falls to 0.917 while hybrid holds at 0.979. So "add hybrid retrieval" is not a
universal win; its value depends on where dense retrieval is failing, which on this
corpus is only once chunks grow large enough to dilute the embedding.

**Bigger chunks hurt dense retrieval.** Dense R@5 falls monotonically with chunk
size: 1.000 → 0.979 → 0.917 as chunks grow 128 → 256 → 512. Larger chunks pack more
into one vector, blurring the match. Hybrid partly compensates because BM25 still
keys on the exact terms.

### Chosen default configuration

**chunk size 256, hybrid retrieval, top_k = 5** (set as the default `RunConfig`).

The reasoning, drawn from the table:

- **Reranking is rejected** on the cost/benefit above — its latency tax is not
  justified by a ≤0.03 MRR gain and no measurable answer-quality gain.
- **Hybrid over dense**: nearly free (+2 ms) and materially more robust — dense
  alone collapses to 0.917 recall at chunk 512, and hybrid posted the best judged
  answer quality (5.00/5.00). Robustness to a parameter I might tune later is worth
  two milliseconds.
- **Chunk 256 over 128**: chunk 128 edges retrieval out (R@5 = 1.000) but produces
  **550 chunks vs 320**, and its answer quality was not measured; 256 keeps recall
  high (0.979, R@10 = 1.000) at a smaller index. If maximum recall were the only goal
  and index size did not matter, chunk 128 would be defensible — that trade-off is
  called out honestly rather than hidden.
- **top_k = 5**: k does not affect the retrieval metrics; it trades generator context
  (and tokens) for recall headroom. Five is a reasonable budget; k = 10 doubled
  context tokens for no retrieval gain on this corpus.

---

## Reproducing the results

The numbers in this README were generated by `rageval compare`. Because the sweep
re-ingests the corpus once per chunk size and judges three configurations with a
CPU language model, a full run takes on the order of tens of minutes on a 2-core
machine. Embedding and LLM responses are cached (`data/cache/`), so re-runs are
fast and do not re-spend.

Environment used for the committed run: 2 vCPU, ~8 GB RAM, Postgres 16 with
pgvector 0.6.0, Python 3.11. The raw run output is preserved in
`results/compare_run.log`, and per-configuration detail (including every
per-question record) is in `results/eval_*.json`.

> **Note on Docker in the reference run.** The committed numbers were produced
> against a Postgres+pgvector instance installed natively in a sandbox where the
> Docker daemon was unavailable. The application code and connection settings are
> identical to what `docker compose up` provides — the same `pgvector` extension,
> schema, and cosine-distance queries — so the `docker-compose.yml` path is the
> supported way to reproduce them locally.

---

## Engineering notes

- **Typed Python**, `ruff`-clean, formatted by `ruff format`.
- **Deterministic tests** (`pytest`) cover the non-LLM logic — chunking windows,
  RRF fusion, metric computation, citation extraction, judge parsing, cost — and
  never call a model or a database. Run `pytest`.
- **LLM calls sit behind an interface** (`rageval/llm/base.py`), so the generator
  and the judge can be swapped (mock / local / OpenAI / Anthropic) without touching
  the evaluation logic.
- **Caching** of embeddings and LLM responses (SQLite, `rageval/cache.py`) so the
  eval suite can be re-run without re-spending compute or money.
- **CI** (`.github/workflows/ci.yml`) runs the linter and the non-LLM test suite.
  It deliberately references **no API key** and installs none of the heavy model or
  database dependencies.

### Commands

| Command | Does |
|---|---|
| `rageval ingest` | Chunk, embed, and load the corpus into pgvector |
| `rageval query "..."` | Answer one question with citations, tokens, latency |
| `rageval evaluate` | Full metrics for the default configuration |
| `rageval compare` | The chunk size × strategy × top-k sweep |

A `Makefile` wraps these (`make help`).

### Container image

A runnable image is published to the GitHub Container Registry on every push to
`main` that passes lint and tests (see `.github/workflows/ci.yml`). Publishing uses
the workflow's built-in `GITHUB_TOKEN`; no API key or other secret is involved. The
`Dockerfile` installs the CPU dependencies (including the local-model runtime), so
the container can run the whole pipeline; models and the corpus are fetched at
runtime, not baked into the image.

```bash
# Pull and see the CLI
docker run --rm ghcr.io/ripplestudioteam/rag-evaluation-pipeline --help

# Run a stage against a Postgres+pgvector instance (bring one up with docker compose)
docker run --rm --network host \
  -e RAGEVAL_PG_HOST=localhost \
  ghcr.io/ripplestudioteam/rag-evaluation-pipeline ingest
```

The package is private by default when the repository is private; make the GHCR
package public (or authenticate with `docker login ghcr.io`) to pull it elsewhere.

---

## Limitations

These results are a demonstration, and they should be read with the following firmly
in mind:

- **LLM-as-judge is an imperfect proxy for human judgement.** Automated judges
  correlate with human ratings but not perfectly, and they have systematic biases
  (toward longer, more fluent, or more confident answers). Treat faithfulness and
  relevance as directional signals, not ground truth.
- **The judge shares a model family with the generator.** The committed run uses the
  *same* small model to generate and to judge. A model judging output from its own
  family is biased toward rating that output favourably. Real evaluation should use a
  judge from a different, ideally stronger, family — the interface makes that a
  one-line change, but the committed numbers do not do it.
- **The test set is small (48 items) and synthetic.** Confidence intervals on
  aggregate metrics are correspondingly wide; small differences between
  configurations are within noise. The questions were drafted by a model and
  verified by inspection, not authored independently by domain experts.
- **Results are corpus-specific and do not transfer.** Everything here is measured on
  cs.IR abstracts — short, dense, technical documents. Conclusions about chunk size,
  hybrid retrieval, or reranking on *this* corpus should not be assumed to hold on
  long documents, conversational text, or a different domain.
- **A small local model is a weak generator.** The point of this build is the harness
  and the retrieval comparison, not the eloquence of a 0.5B-parameter model running
  on CPU. Answer-quality numbers would move with a stronger model.

## What I would measure next

- **Human agreement:** hand-label a subset and report judge-vs-human correlation, so
  the LLM-judge numbers can be calibrated rather than taken at face value.
- **A cross-family judge:** re-run answer quality with a judge from a different model
  family and compare, to quantify the shared-family bias above.
- **Confidence intervals:** bootstrap the test set to put error bars on every metric,
  so "improvements" can be tested for significance instead of eyeballed.
- **Retrieval ablations:** RRF `k`, candidate pool size, and dense/sparse weighting;
  and an embedding-model comparison, which is likely a larger lever than chunk size.
- **A larger, independently authored test set** with multi-document questions, to
  stress the fusion and reranking stages that short single-source questions barely
  exercise.

---

## Project layout

```
src/rageval/            the library (pipeline + evaluation)
scripts/                corpus download, test-set drafting, test-set validation
tests/                  deterministic, API-free unit tests
data/arxiv_ids.txt      pinned corpus manifest (committed)
data/testset/qa.jsonl   labelled test set (committed)
data/corpus/            downloaded corpus (git-ignored)
data/cache/             embedding + LLM caches (git-ignored)
results/                generated metrics and tables
docker-compose.yml      Postgres + pgvector
```
