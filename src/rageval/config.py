"""Typed configuration, loaded from the environment (and an optional .env file).

Every knob that affects a run lives here so that a configuration can be captured,
logged, and compared. The evaluation harness relies on this: a comparison run is
nothing more than the same pipeline executed under a set of `RunConfig` values.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root, resolved relative to this file so paths work regardless of the
# current working directory when the CLI is invoked.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
CACHE_DIR = DATA_DIR / "cache"
TESTSET_PATH = DATA_DIR / "testset" / "qa.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"


class Settings(BaseSettings):
    """Process-level settings sourced from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_prefix="RAGEVAL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Vector store connection.
    pg_host: str = "localhost"
    pg_port: int = 5432
    pg_db: str = "rageval"
    pg_user: str = "rageval"
    pg_password: str = "rageval"

    # Models.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # LLM provider: mock | local | openai | anthropic.
    llm_provider: str = "mock"
    local_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    openai_model: str = "gpt-4o-mini"
    anthropic_model: str = "claude-3-5-haiku-latest"

    def dsn(self) -> str:
        """libpq connection string for psycopg."""
        return (
            f"host={self.pg_host} port={self.pg_port} dbname={self.pg_db} "
            f"user={self.pg_user} password={self.pg_password}"
        )


class RunConfig(BaseSettings):
    """The parameters a single pipeline run is defined by.

    These are the dimensions the comparison sweep varies. Keeping them in one
    frozen-ish object means a result row can be labelled unambiguously by the
    configuration that produced it.
    """

    model_config = SettingsConfigDict(env_prefix="RAGEVAL_RUN_", extra="ignore")

    chunk_size: int = Field(default=256, description="Target chunk length in tokens.")
    chunk_overlap: int = Field(default=32, description="Token overlap between adjacent chunks.")
    chunk_strategy: str = Field(default="token", description="token | sentence")
    # Default chosen from the comparison sweep (see README "Results"): hybrid gives
    # strong retrieval and the best judged answer quality without reranking's large
    # latency cost, which the sweep showed was not justified on this corpus.
    strategy: str = Field(default="hybrid", description="dense | hybrid | hybrid_rerank")
    top_k: int = Field(default=5, description="Chunks passed to the generator.")
    candidate_k: int = Field(
        default=30, description="Candidates fetched per retriever before fusion."
    )
    rrf_k: int = Field(default=60, description="Reciprocal-rank-fusion damping constant.")

    def label(self) -> str:
        """Compact, filename-safe identifier for this configuration."""
        return f"cs{self.chunk_size}_ov{self.chunk_overlap}_{self.strategy}_k{self.top_k}"


def get_settings() -> Settings:
    """Return process settings. Kept as a function so tests can construct their own."""
    return Settings()
