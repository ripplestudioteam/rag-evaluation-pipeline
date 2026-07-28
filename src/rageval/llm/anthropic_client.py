"""Anthropic-backed language model (optional).

Only imported when ``RAGEVAL_LLM_PROVIDER=anthropic``. The API key comes from the
environment and is never logged or committed. Anthropic takes the system prompt as
a separate argument, so system messages are split out here.
"""

from __future__ import annotations

import os

from tenacity import retry, stop_after_attempt, wait_exponential

from rageval.llm.base import LLMResponse, Message
from rageval.types import TokenUsage


class AnthropicLLM:
    """Implements ``LLMClient`` against the Anthropic Messages API."""

    def __init__(self, model_name: str) -> None:
        from anthropic import Anthropic  # local import: optional dependency

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to your environment or .env "
                "(never commit it), or use RAGEVAL_LLM_PROVIDER=mock/local."
            )
        self.model_name = model_name
        self._client = Anthropic(api_key=api_key)

    @retry(wait=wait_exponential(multiplier=1, max=30), stop=stop_after_attempt(4))
    def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role in ("user", "assistant")
        ]
        resp = self._client.messages.create(
            model=self.model_name,
            system=system or None,
            messages=turns,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        usage = TokenUsage(
            prompt_tokens=resp.usage.input_tokens,
            completion_tokens=resp.usage.output_tokens,
        )
        return LLMResponse(text=text.strip(), usage=usage, model=self.model_name)
