"""The language-model interface shared by every provider.

Keeping this tiny and provider-agnostic is deliberate: the evaluation harness must
be able to swap the model used for generation or judging without any other code
changing. Token usage is part of the response because cost is a first-class
metric in this project, not an afterthought.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from rageval.types import TokenUsage


@dataclass(frozen=True)
class Message:
    """A single chat message. ``role`` is one of system | user | assistant."""

    role: str
    content: str


@dataclass(frozen=True)
class LLMResponse:
    """A completion plus the accounting needed to price it."""

    text: str
    usage: TokenUsage
    model: str


@runtime_checkable
class LLMClient(Protocol):
    """Everything the pipeline needs from a language model."""

    #: Stable identifier used in cache keys and cost lookups.
    model_name: str

    def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Return a completion for a chat-style prompt."""
        ...
