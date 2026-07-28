"""OpenAI-backed language model (optional).

Only imported when ``RAGEVAL_LLM_PROVIDER=openai``. The API key is read from the
environment and never logged or committed. Retries handle transient errors so a
long evaluation run does not abort on a single blip.
"""

from __future__ import annotations

import os

from tenacity import retry, stop_after_attempt, wait_exponential

from rageval.llm.base import LLMResponse, Message
from rageval.types import TokenUsage


class OpenAILLM:
    """Implements ``LLMClient`` against the OpenAI Chat Completions API."""

    def __init__(self, model_name: str) -> None:
        from openai import OpenAI  # local import: optional dependency

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to your environment or .env "
                "(never commit it), or use RAGEVAL_LLM_PROVIDER=mock/local."
            )
        self.model_name = model_name
        self._client = OpenAI(api_key=api_key)

    @retry(wait=wait_exponential(multiplier=1, max=30), stop=stop_after_attempt(4))
    def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        resp = self._client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        choice = resp.choices[0].message.content or ""
        usage = TokenUsage(
            prompt_tokens=resp.usage.prompt_tokens if resp.usage else 0,
            completion_tokens=resp.usage.completion_tokens if resp.usage else 0,
        )
        return LLMResponse(text=choice.strip(), usage=usage, model=self.model_name)
