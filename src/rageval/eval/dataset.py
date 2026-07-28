"""The labelled evaluation test set.

Relevance is labelled at the **document** level, not the chunk level, on purpose:
chunk ids change whenever the chunking configuration changes, so chunk-level gold
labels could not be reused across the configurations the harness compares.
Document-level gold labels are stable, and for a corpus of short arXiv abstracts a
"relevant chunk" is simply any chunk drawn from the relevant abstract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class QAItem:
    """One labelled question with its gold source document(s) and reference answer."""

    id: str
    question: str
    reference_answer: str
    gold_doc_ids: list[str]
    source: str  # provenance note: how this item was produced/verified


def load_testset(path: Path) -> list[QAItem]:
    """Load a JSONL test set, validating the required fields on each row."""
    items: list[QAItem] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            missing = {"id", "question", "reference_answer", "gold_doc_ids"} - obj.keys()
            if missing:
                raise ValueError(f"{path}:{lineno} missing fields: {sorted(missing)}")
            items.append(
                QAItem(
                    id=str(obj["id"]),
                    question=obj["question"],
                    reference_answer=obj["reference_answer"],
                    gold_doc_ids=list(obj["gold_doc_ids"]),
                    source=obj.get("source", "unspecified"),
                )
            )
    return items
