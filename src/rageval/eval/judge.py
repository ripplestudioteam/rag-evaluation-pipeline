"""LLM-as-judge scoring of answer quality against a published rubric.

Two dimensions are scored on a 1-5 scale:

* **Faithfulness** — is every factual claim in the answer supported by the
  retrieved context? This is the anti-hallucination metric: an answer can be
  fluent and even correct in general, yet unfaithful to the passages it was given.
* **Answer relevance** — does the answer actually address the question asked?

The rubric below is the exact text sent to the judge and reproduced in the README,
so the scoring criteria are inspectable rather than a black box. The judge is an
``LLMClient``, so it can be pointed at a stronger model than the generator; the
limitations section is candid that a small local judge sharing a family with the
generator is a biased, imperfect proxy for human judgement.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from rageval.llm.base import LLMClient, Message
from rageval.types import ScoredChunk

RUBRIC = """\
Score the ANSWER on two dimensions, each an integer from 1 to 5.

FAITHFULNESS — is every claim in the answer supported by the CONTEXT?
  5 = every claim is directly supported by the context; nothing invented.
  4 = supported, with a minor unsupported detail that does not mislead.
  3 = mostly supported, but at least one claim cannot be verified from context.
  2 = several claims are unsupported or contradicted by the context.
  1 = the answer is largely unsupported or fabricated relative to the context.

RELEVANCE — does the answer address the QUESTION that was asked?
  5 = fully answers the exact question, on point, no padding.
  4 = answers the question with minor irrelevant material.
  3 = partially answers, or answers a related but different question.
  2 = barely addresses the question.
  1 = does not address the question at all.
"""

_JUDGE_SYSTEM = (
    "You are a strict evaluation judge. Apply the rubric exactly and do not reward "
    "fluency that is not grounded in the context."
)


@dataclass(frozen=True)
class Verdict:
    faithfulness: int | None
    relevance: int | None
    reason: str
    parsed: bool  # False when the judge output could not be parsed into scores


def build_judge_prompt(question: str, answer: str, contexts: list[ScoredChunk]) -> list[Message]:
    context_block = "\n\n".join(f"[{i}] {sc.chunk.text}" for i, sc in enumerate(contexts, start=1))
    user = (
        f"{RUBRIC}\n\n"
        f"CONTEXT:\n{context_block}\n\n"
        f"QUESTION: {question}\n\n"
        f"ANSWER: {answer}\n\n"
        "Respond with ONLY a JSON object of the form "
        '{"faithfulness": <1-5>, "relevance": <1-5>, "reason": "<short reason>"}.'
    )
    return [Message("system", _JUDGE_SYSTEM), Message("user", user)]


def _clamp_score(value: int) -> int | None:
    return value if 1 <= value <= 5 else None


def parse_verdict(text: str) -> Verdict:
    """Parse a judge completion tolerantly.

    Small models rarely emit clean JSON, so parsing falls back from a strict JSON
    object to a keyword-and-number search. When neither yields two valid scores the
    verdict is marked unparsed, and the harness reports the unparsed rate instead
    of silently coercing garbage into a number.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            faith = _clamp_score(int(obj["faithfulness"]))
            rel = _clamp_score(int(obj["relevance"]))
            if faith is not None and rel is not None:
                reason = str(obj.get("reason", ""))[:280]
                return Verdict(faith, rel, reason, parsed=True)
        except (ValueError, KeyError, TypeError):
            pass

    faith = _search_score(text, "faith")
    rel = _search_score(text, "relevance")
    if faith is not None and rel is not None:
        return Verdict(faith, rel, "recovered from unstructured output", parsed=True)

    return Verdict(None, None, f"unparseable: {text[:120]}", parsed=False)


def _search_score(text: str, keyword: str) -> int | None:
    m = re.search(rf"{keyword}\w*\D{{0,10}}([1-5])", text, re.IGNORECASE)
    return int(m.group(1)) if m else None


class Judge:
    """Scores an answer with an ``LLMClient`` and the published rubric."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm
        self.model_name = llm.model_name

    def score(self, question: str, answer: str, contexts: list[ScoredChunk]) -> Verdict:
        messages = build_judge_prompt(question, answer, contexts)
        # The verdict is a small JSON object; a tight token budget keeps CPU judging
        # fast without truncating a well-formed response.
        response = self._llm.complete(messages, max_tokens=64, temperature=0.0)
        return parse_verdict(response.text)
