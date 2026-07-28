"""A local, open-source language model via Hugging Face transformers.

This provider lets the pipeline produce *real* generated answers and *real* judge
verdicts on a machine with no API key — it runs a small instruction-tuned model on
CPU. It is what generated the answer-quality numbers committed to this repository.
The trade-off is honest and documented: a small local model is a weaker generator
and judge than a frontier model, which the README's limitations section addresses.

Two model families are supported transparently, chosen by the model's own config:

* **causal chat** models (e.g. Qwen2.5-Instruct) — messages are rendered through
  the tokenizer's chat template; only the newly generated tokens are decoded.
* **seq2seq** models (e.g. FLAN-T5) — messages are flattened to one instruction.

Causal instruction models follow the JSON rubric the judge asks for, which is why
the default is a small Qwen2.5-Instruct rather than a seq2seq model.
"""

from __future__ import annotations

from rageval.llm.base import LLMResponse, Message
from rageval.types import TokenUsage


def _flatten(messages: list[Message]) -> str:
    """Render chat messages into a single instruction string for a seq2seq model."""
    return "\n\n".join(m.content for m in messages if m.role in ("system", "user")).strip()


class LocalLLM:
    """Implements ``LLMClient`` with an on-device transformers model."""

    def __init__(self, model_name: str, *, num_threads: int | None = None) -> None:
        # Heavy imports are local so the package imports without transformers/torch.
        import torch
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )

        if num_threads:
            torch.set_num_threads(num_threads)

        self.model_name = model_name
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)

        config = AutoConfig.from_pretrained(model_name)
        self._is_seq2seq = bool(getattr(config, "is_encoder_decoder", False))
        if self._is_seq2seq:
            self._model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        else:
            self._model = AutoModelForCausalLM.from_pretrained(model_name)
        self._model.eval()

    def _generate(self, input_ids, max_tokens: int, temperature: float):
        gen_kwargs: dict = {"max_new_tokens": max_tokens}
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False)
        with self._torch.no_grad():
            return self._model.generate(**input_ids, **gen_kwargs)

    def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        if self._is_seq2seq:
            return self._complete_seq2seq(messages, max_tokens, temperature)
        return self._complete_causal(messages, max_tokens, temperature)

    def _complete_causal(
        self, messages: list[Message], max_tokens: int, temperature: float
    ) -> LLMResponse:
        chat = [{"role": m.role, "content": m.content} for m in messages]
        text = self._tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=4096)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        output_ids = self._generate(inputs, max_tokens, temperature)
        # Decode only the continuation, not the echoed prompt.
        new_ids = output_ids[0][prompt_tokens:]
        completion = self._tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        usage = TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=int(new_ids.shape[0]))
        return LLMResponse(text=completion, usage=usage, model=self.model_name)

    def _complete_seq2seq(
        self, messages: list[Message], max_tokens: int, temperature: float
    ) -> LLMResponse:
        prompt = _flatten(messages)
        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        output_ids = self._generate(inputs, max_tokens, temperature)
        completion = self._tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        usage = TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=int(output_ids.shape[1]))
        return LLMResponse(text=completion, usage=usage, model=self.model_name)
