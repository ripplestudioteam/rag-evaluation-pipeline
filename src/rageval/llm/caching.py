"""A caching decorator for any ``LLMClient``.

Wraps a provider so identical calls return a stored response instead of re-running
inference or re-spending on an API. The cache key includes the model name and all
generation parameters, so changing the model or temperature correctly misses the
cache. Cached responses report their real token counts, so cost accounting stays
accurate on a cache hit.
"""

from __future__ import annotations

from rageval.cache import KVCache, make_key
from rageval.llm.base import LLMClient, LLMResponse, Message
from rageval.types import TokenUsage


class CachingLLM:
    """Implements ``LLMClient`` by delegating to an inner client with a disk cache."""

    def __init__(self, inner: LLMClient, cache: KVCache) -> None:
        self._inner = inner
        self._cache = cache
        self.model_name = inner.model_name

    def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        key = make_key(
            "llm",
            self.model_name,
            [(m.role, m.content) for m in messages],
            max_tokens,
            temperature,
        )
        cached = self._cache.get(key)
        if cached is not None:
            return LLMResponse(
                text=cached["text"],
                usage=TokenUsage(**cached["usage"]),
                model=cached["model"],
            )
        resp = self._inner.complete(messages, max_tokens=max_tokens, temperature=temperature)
        self._cache.set(
            key,
            {
                "text": resp.text,
                "usage": {
                    "prompt_tokens": resp.usage.prompt_tokens,
                    "completion_tokens": resp.usage.completion_tokens,
                },
                "model": resp.model,
            },
        )
        return resp
