"""Postgres + pgvector as the vector store.

Chunks and their embeddings live in one table; dense retrieval is an indexed
nearest-neighbour query using the cosine distance operator. A local Postgres with
the pgvector extension (see docker-compose.yml) keeps the whole pipeline runnable
with no hosted service. psycopg and pgvector are imported lazily so the light
modules and the test suite do not require a database driver.
"""

from __future__ import annotations

from dataclasses import dataclass

from rageval.config import Settings
from rageval.types import Chunk


@dataclass(frozen=True)
class DenseHit:
    chunk_id: str
    score: float  # cosine similarity in [-1, 1]; higher is better


class PgVectorStore:
    """Thin, typed wrapper over the chunk table and its vector index."""

    def __init__(self, settings: Settings, dimension: int) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self._settings = settings
        self._dimension = dimension
        self._conn = psycopg.connect(settings.dsn(), autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)

    def reset(self) -> None:
        """Drop and recreate the chunk table. Ingestion starts from a clean slate."""
        self._conn.execute("DROP TABLE IF EXISTS chunks")
        self._conn.execute(
            f"""
            CREATE TABLE chunks (
                chunk_id  TEXT PRIMARY KEY,
                doc_id    TEXT NOT NULL,
                title     TEXT NOT NULL,
                ordinal   INTEGER NOT NULL,
                text      TEXT NOT NULL,
                embedding vector({self._dimension}) NOT NULL
            )
            """
        )

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Insert chunks with their embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length")
        import numpy as np

        with self._conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (chunk_id, doc_id, title, ordinal, text, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (chunk_id) DO NOTHING",
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.title,
                        c.ordinal,
                        c.text,
                        np.asarray(e, dtype=np.float32),
                    )
                    for c, e in zip(chunks, embeddings, strict=True)
                ],
            )

    def build_index(self) -> None:
        """Create an HNSW index for cosine distance after bulk loading.

        Building the index once, after inserts, is faster than maintaining it per
        row. HNSW is chosen over IVFFlat because it needs no training step and gives
        strong recall at this corpus size.
        """
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
            "ON chunks USING hnsw (embedding vector_cosine_ops)"
        )

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row else 0

    def dense_search(self, query_embedding: list[float], k: int) -> list[DenseHit]:
        """Return the k nearest chunks by cosine similarity."""
        import numpy as np

        vec = np.asarray(query_embedding, dtype=np.float32)
        rows = self._conn.execute(
            # `<=>` is cosine distance in pgvector; similarity = 1 - distance.
            "SELECT chunk_id, 1 - (embedding <=> %s) AS score "
            "FROM chunks ORDER BY embedding <=> %s LIMIT %s",
            (vec, vec, k),
        ).fetchall()
        return [DenseHit(chunk_id=r[0], score=float(r[1])) for r in rows]

    def all_chunks(self) -> list[Chunk]:
        """Load every chunk (without embeddings) for building the BM25 index."""
        rows = self._conn.execute(
            "SELECT chunk_id, doc_id, title, ordinal, text FROM chunks ORDER BY doc_id, ordinal"
        ).fetchall()
        return [
            Chunk(chunk_id=r[0], doc_id=r[1], title=r[2], ordinal=int(r[3]), text=r[4])
            for r in rows
        ]

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        """Fetch specific chunks by id, returned as a lookup map."""
        if not chunk_ids:
            return {}
        rows = self._conn.execute(
            "SELECT chunk_id, doc_id, title, ordinal, text FROM chunks WHERE chunk_id = ANY(%s)",
            (chunk_ids,),
        ).fetchall()
        return {
            r[0]: Chunk(chunk_id=r[0], doc_id=r[1], title=r[2], ordinal=int(r[3]), text=r[4])
            for r in rows
        }

    def close(self) -> None:
        self._conn.close()
