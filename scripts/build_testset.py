#!/usr/bin/env python3
"""Draft candidate question/answer pairs from the corpus with a language model.

This is the *candidate-generation* half of building the test set. It samples
abstracts and asks the configured LLM to draft a grounded question and answer for
each, writing them to ``data/testset/candidates.jsonl`` for human review. The
committed test set (``data/testset/qa.jsonl``) was produced this way and then each
pair was checked against its source abstract — see ``scripts/validate_testset.py``
for the grounding check and the README for the honest provenance note.

Candidates are drafts, not gold. Never commit this file's output directly as the
test set without reviewing every pair.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from rageval.config import get_settings
from rageval.corpus.loader import load_corpus
from rageval.llm.base import Message
from rageval.llm.factory import build_llm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "testset" / "candidates.jsonl"

_PROMPT = (
    "Read the abstract below and write ONE specific question that can be answered "
    "using only this abstract, plus a concise 1-2 sentence answer grounded in it. "
    "Prefer questions that name a distinctive method, system, dataset, or number so "
    "the question clearly points to this abstract.\n\n"
    'Return JSON: {{"question": "...", "answer": "..."}}\n\n'
    "TITLE: {title}\nABSTRACT: {text}"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=50, help="number of abstracts to draft from")
    parser.add_argument("--seed", type=int, default=13, help="sampling seed for reproducibility")
    args = parser.parse_args()

    settings = get_settings()
    docs = load_corpus()
    rng = random.Random(args.seed)
    sample = rng.sample(docs, min(args.limit, len(docs)))

    llm = build_llm(settings)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with OUT.open("w", encoding="utf-8") as fh:
        for i, doc in enumerate(sample, start=1):
            prompt = _PROMPT.format(title=doc.title, text=doc.text)
            resp = llm.complete([Message("user", prompt)], max_tokens=200)
            fh.write(
                json.dumps(
                    {
                        "candidate_id": f"c{i:03d}",
                        "gold_doc_ids": [doc.doc_id],
                        "raw_model_output": resp.text,
                        "source": f"drafted by {llm.model_name}; REVIEW BEFORE USE",
                    }
                )
                + "\n"
            )
            written += 1
    print(f"Wrote {written} candidate drafts to {OUT} (provider={settings.llm_provider}).")
    print("These are drafts. Review and verify each against its source before using as gold.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
