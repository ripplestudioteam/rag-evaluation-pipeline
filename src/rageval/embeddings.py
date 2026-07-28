"""Dense text embeddings via sentence-transformers, with on-disk caching.

Embeddings are deterministic given (model, text), so they are cached: re-ingesting
the same corpus or re-embedding the same queries is free after the first run. The
model is loaded lazily so importing this module does not pull in torch.
"""

from __future__ import annotations

from pathlib import Path

from rageval.cache import KVCache, make_key
from rageval.config import CACHE_DIR


class Embedder:
    """Wraps a sentence-transformers model behind a cached ``encode`` method."""

    def __init__(self, model_name: str, *, use_cache: bool = True) -> None:
        self.model_name = model_name
        self._model = None  # lazily constructed on first use
        self._cache = (
            KVCache(Path(CACHE_DIR) / "embeddings.sqlite", namespace=model_name)
            if use_cache
            else None
        )

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # heavy, lazy

            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def dimension(self) -> int:
        model = self._ensure_model()
        # The accessor was renamed across sentence-transformers versions; prefer the
        # current name and fall back so both new and old installs work quietly.
        for name in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
            accessor = getattr(model, name, None)
            if callable(accessor):
                return int(accessor())
        raise AttributeError("could not determine embedding dimension from the model")

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, serving cache hits and computing only the misses."""
        results: list[list[float] | None] = [None] * len(texts)
        misses: list[int] = []

        if self._cache is not None:
            for i, text in enumerate(texts):
                cached = self._cache.get(make_key("emb", self.model_name, text))
                if cached is not None:
                    results[i] = cached
                else:
                    misses.append(i)
        else:
            misses = list(range(len(texts)))

        if misses:
            model = self._ensure_model()
            vectors = model.encode(
                [texts[i] for i in misses],
                normalize_embeddings=True,  # cosine similarity via inner product
                show_progress_bar=False,
            )
            for j, i in enumerate(misses):
                vec = [float(x) for x in vectors[j]]
                results[i] = vec
                if self._cache is not None:
                    self._cache.set(make_key("emb", self.model_name, texts[i]), vec)

        return [r for r in results if r is not None]
