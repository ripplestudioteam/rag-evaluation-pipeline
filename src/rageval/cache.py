"""A small on-disk key/value cache backed by SQLite.

Re-running the evaluation suite must be cheap: embeddings are deterministic given
(model, text), and LLM responses are cached given (model, prompt, params) so a
re-run does not re-spend tokens or re-do CPU-bound inference. SQLite is used
instead of a directory of files because a 40-question sweep produces thousands of
tiny entries, and one file with an index is faster and tidier than thousands.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


def make_key(*parts: Any) -> str:
    """Stable cache key from arbitrary JSON-serialisable parts."""
    payload = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class KVCache:
    """A namespaced string→JSON cache. Safe for single-process concurrent use."""

    def __init__(self, path: Path, namespace: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._namespace = namespace
        self._lock = threading.Lock()
        # check_same_thread=False + our own lock keeps it simple and correct here.
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS kv ("
            "  ns TEXT NOT NULL, k TEXT NOT NULL, v TEXT NOT NULL,"
            "  PRIMARY KEY (ns, k))"
        )
        self._conn.commit()

    def get(self, key: str) -> Any | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT v FROM kv WHERE ns = ? AND k = ?", (self._namespace, key)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value: Any) -> None:
        blob = json.dumps(value)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO kv (ns, k, v) VALUES (?, ?, ?)",
                (self._namespace, key, blob),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
