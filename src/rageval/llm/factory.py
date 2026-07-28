"""Construct the configured ``LLMClient``, optionally wrapped in a cache.

Centralising construction keeps provider-selection logic in one place and means
the rest of the codebase only ever depends on the ``LLMClient`` interface.
"""

from __future__ import annotations

from pathlib import Path

from rageval.config import CACHE_DIR, Settings
from rageval.llm.base import LLMClient


def build_llm(settings: Settings, *, use_cache: bool = True) -> LLMClient:
    """Build the LLM client named by ``settings.llm_provider``.

    Providers other than ``mock`` are imported lazily so their (optional)
    dependencies are only required when actually selected.
    """
    provider = settings.llm_provider.lower()

    client: LLMClient
    if provider == "mock":
        from rageval.llm.mock import MockLLM

        client = MockLLM()
    elif provider == "local":
        from rageval.llm.local import LocalLLM

        client = LocalLLM(settings.local_model)
    elif provider == "openai":
        from rageval.llm.openai_client import OpenAILLM

        client = OpenAILLM(settings.openai_model)
    elif provider == "anthropic":
        from rageval.llm.anthropic_client import AnthropicLLM

        client = AnthropicLLM(settings.anthropic_model)
    else:
        raise ValueError(f"unknown RAGEVAL_LLM_PROVIDER: {settings.llm_provider!r}")

    if use_cache:
        from rageval.cache import KVCache
        from rageval.llm.caching import CachingLLM

        cache = KVCache(Path(CACHE_DIR) / "llm.sqlite", namespace="llm")
        client = CachingLLM(client, cache)
    return client
