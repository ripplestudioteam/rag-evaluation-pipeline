"""Pluggable language-model clients behind one interface.

The generator and the judge both talk to an ``LLMClient``. Swapping the mock for
a local model or a hosted API is a one-line configuration change, which is what
makes the harness honest: the same judge code can be pointed at a stronger model
without touching the evaluation logic.
"""

from rageval.llm.base import LLMClient, LLMResponse, Message
from rageval.llm.factory import build_llm

__all__ = ["LLMClient", "LLMResponse", "Message", "build_llm"]
