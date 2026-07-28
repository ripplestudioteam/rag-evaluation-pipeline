"""Load the downloaded corpus into ``Document`` objects.

The on-disk format is JSON Lines with one object per document, produced by
``scripts/download_corpus.py``. Keeping the loader separate from the downloader
means ingestion does not depend on network access — the corpus is a local file by
the time anything is embedded.
"""

from __future__ import annotations

import json
from pathlib import Path

from rageval.config import CORPUS_DIR
from rageval.types import Document

CORPUS_FILE = "arxiv.jsonl"


def corpus_path() -> Path:
    return Path(CORPUS_DIR) / CORPUS_FILE


def load_corpus(path: Path | None = None) -> list[Document]:
    """Read the corpus JSONL into documents, or raise a helpful error if absent."""
    p = path or corpus_path()
    if not p.exists():
        raise FileNotFoundError(
            f"Corpus not found at {p}. Run `python scripts/download_corpus.py` first "
            "(the corpus is intentionally not committed)."
        )
    docs: list[Document] = []
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            docs.append(
                Document(
                    doc_id=str(obj["doc_id"]),
                    title=obj.get("title", ""),
                    text=obj["text"],
                    metadata={k: str(v) for k, v in obj.get("metadata", {}).items()},
                )
            )
    return docs
