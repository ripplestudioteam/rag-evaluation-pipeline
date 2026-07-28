#!/usr/bin/env python3
"""Download the demonstration corpus from the public arXiv API.

The corpus is a set of cs.IR (information retrieval) abstracts. Only this script
and a pinned list of arXiv identifiers (``data/arxiv_ids.txt``) are committed; the
abstracts themselves are downloaded on demand and are git-ignored. Pinning the
identifiers makes the corpus reproducible, which matters because the labelled test
set references specific documents by id.

arXiv abstracts are made available for reuse; this script fetches them politely
(batched, with a delay) via the official API. Run:

    python scripts/download_corpus.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDS_FILE = ROOT / "data" / "arxiv_ids.txt"
OUT_FILE = ROOT / "data" / "corpus" / "arxiv.jsonl"

API = "http://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
BATCH = 100
DELAY_SECONDS = 3.0  # arXiv asks callers to wait a few seconds between requests


def read_ids(path: Path) -> list[str]:
    ids: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(line)
    return ids


def fetch_batch(ids: list[str]) -> bytes:
    query = urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": len(ids)})
    url = f"{API}?{query}"
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001 - retry any transient network error
            last_error = exc
            time.sleep(DELAY_SECONDS * (attempt + 1))
    raise RuntimeError(f"failed to fetch batch after retries: {last_error}")


def parse_entries(raw: bytes) -> list[dict]:
    root = ET.fromstring(raw)
    docs: list[dict] = []
    for entry in root.findall("a:entry", NS):
        raw_id = entry.find("a:id", NS).text.strip()
        # URLs look like http://arxiv.org/abs/2401.01234v1 — strip prefix and version.
        arxiv_id = raw_id.rsplit("/", 1)[-1]
        if "v" in arxiv_id:
            arxiv_id = arxiv_id.split("v")[0]
        title = " ".join(entry.find("a:title", NS).text.split())
        summary = " ".join(entry.find("a:summary", NS).text.split())
        categories = [c.attrib.get("term", "") for c in entry.findall("a:category", NS)]
        docs.append(
            {
                "doc_id": arxiv_id,
                "title": title,
                "text": summary,
                "metadata": {"categories": ",".join(c for c in categories if c)},
            }
        )
    return docs


def main() -> int:
    if not IDS_FILE.exists():
        print(f"missing id manifest: {IDS_FILE}", file=sys.stderr)
        return 1
    ids = read_ids(IDS_FILE)
    print(f"Downloading {len(ids)} abstracts in batches of {BATCH}...")

    by_id: dict[str, dict] = {}
    for start in range(0, len(ids), BATCH):
        batch = ids[start : start + BATCH]
        for doc in parse_entries(fetch_batch(batch)):
            by_id[doc["doc_id"]] = doc
        print(f"  fetched {min(start + BATCH, len(ids))}/{len(ids)}")
        time.sleep(DELAY_SECONDS)

    # Preserve manifest order so the corpus is byte-stable across runs.
    ordered = [by_id[i] for i in ids if i in by_id]
    missing = [i for i in ids if i not in by_id]
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as fh:
        for doc in ordered:
            fh.write(json.dumps(doc) + "\n")

    print(f"Wrote {len(ordered)} documents to {OUT_FILE}")
    if missing:
        print(f"warning: {len(missing)} ids returned nothing (e.g. withdrawn): {missing[:5]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
