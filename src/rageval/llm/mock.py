"""A deterministic, offline mock language model.

This is the *default* provider. It exists so the entire system — pipeline, judge,
CLI, and tests — runs with no API key and no model download, and so unit tests are
fully deterministic. It is explicitly **not** a source of meaningful answer
quality: it echoes retrieved context for generation and derives judge scores from
a hash of its input. The committed evaluation numbers are produced with a real
model (see the README); the mock is plumbing, and the code labels it as such.
"""

from __future__ import annotations

import hashlib
import json
import re

from rageval.llm.base import LLMResponse, Message
from rageval.types import TokenUsage


def _approx_tokens(text: str) -> int:
    # Whitespace count is a stand-in for real subword tokens; adequate for a mock.
    return len(text.split())


def _looks_like_judge_prompt(content: str) -> bool:
    lowered = content.lower()
    return "json" in lowered and "faithfulness" in lowered and "relevance" in lowered


def _stable_unit(seed: str) -> float:
    """A deterministic float in [0, 1) derived from a string."""
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


class MockLLM:
    """Implements the ``LLMClient`` protocol with deterministic behaviour."""

    model_name = "mock"

    def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        prompt = "\n".join(m.content for m in messages)
        user = next((m.content for m in reversed(messages) if m.role == "user"), prompt)

        if _looks_like_judge_prompt(prompt):
            text = self._mock_verdict(user)
        else:
            text = self._mock_answer(user)

        usage = TokenUsage(
            prompt_tokens=_approx_tokens(prompt),
            completion_tokens=_approx_tokens(text),
        )
        return LLMResponse(text=text, usage=usage, model=self.model_name)

    def _mock_answer(self, user: str) -> str:
        """Echo the first cited context span and attach citation [1] if present."""
        # Generation prompts label contexts as "[1] ...". Grab the first one so the
        # citation-extraction path in the pipeline has something real to parse.
        match = re.search(r"\[1\]\s*(.+)", user)
        snippet = match.group(1).strip() if match else "No context was provided."
        snippet = snippet.split(". ")[0].strip()
        return f"{snippet} [1]"

    def _mock_verdict(self, user: str) -> str:
        """Return a deterministic JSON verdict. Scores are a hash, not a judgement."""
        faith = 1 + int(_stable_unit(user + "|f") * 5)  # 1..5
        rel = 1 + int(_stable_unit(user + "|r") * 5)
        faith = min(faith, 5)
        rel = min(rel, 5)
        verdict = {
            "faithfulness": faith,
            "relevance": rel,
            "reason": "deterministic mock verdict (not a real judgement)",
        }
        return json.dumps(verdict)
