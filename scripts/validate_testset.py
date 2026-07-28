#!/usr/bin/env python3
"""Validate the labelled test set against the corpus.

Checks that every question's gold document exists in the corpus and that the
reference answer is actually grounded in that document — i.e. that several
distinctive content words from the answer appear in the source abstract. This is
the automated half of the "hand-checked" process: it cannot judge nuance, but it
catches gold labels that point at the wrong document or answers that drifted from
their source. Exits non-zero if any item fails, so it can gate CI or a pre-commit.
"""

from __future__ import annotations

import re
from pathlib import Path

from rageval.config import TESTSET_PATH
from rageval.corpus.loader import load_corpus
from rageval.eval.dataset import load_testset

# Content words worth checking for overlap: reasonably long, or containing digits
# (numbers and metric names are exactly the distinctive tokens we want grounded).
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-./%]+")
MIN_OVERLAP = 3


def distinctive_words(text: str) -> set[str]:
    words = {w.lower() for w in _WORD.findall(text)}
    return {w for w in words if len(w) >= 5 or any(c.isdigit() for c in w)}


def main() -> int:
    docs = {d.doc_id: d for d in load_corpus()}
    testset = load_testset(Path(TESTSET_PATH))

    failures: list[str] = []
    for item in testset:
        for gold in item.gold_doc_ids:
            if gold not in docs:
                failures.append(f"{item.id}: gold doc {gold!r} not in corpus")
                continue
            source_words = distinctive_words(docs[gold].text + " " + docs[gold].title)
            answer_words = distinctive_words(item.reference_answer)
            overlap = answer_words & source_words
            if len(overlap) < MIN_OVERLAP:
                failures.append(
                    f"{item.id}: only {len(overlap)} distinctive answer words found in gold "
                    f"doc {gold} (need >= {MIN_OVERLAP})"
                )

    print(f"Validated {len(testset)} items against {len(docs)} corpus documents.")
    distinct_docs = {d for it in testset for d in it.gold_doc_ids}
    print(f"Distinct gold documents: {len(distinct_docs)}")
    if failures:
        print(f"\nFAILED ({len(failures)}):")
        for f in failures:
            print("  -", f)
        return 1
    print("All items grounded in their source document. OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
