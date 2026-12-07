"""Strict <think>...</think> vLLM Reasoning Parser Plugin for Olmicro-2.7B-Zorai-1M.

Works identically for BOTH streaming and non-streaming across all 4 generation patterns:
  A) Model emits `<think>...</think>` then answer/tool_call -> encapsulated in `reasoning`, answer in `content`/`tool_calls`
  B) Model emits plain text `"Hi! What do you need?"` (no `<think>`) -> 100% `content`, `reasoning=None`
  C) Model emits `<tool_call>...</tool_call>` directly (no `<think>`) -> transitions immediately to `hermes` tool parser
  D) Request sets `enable_thinking=False` (prompt ends with `<think>\n\n</think>\n\n`) -> skips reasoning phase

Usage:
  vllm serve ... --reasoning-parser-plugin vllm_olmicro_reasoning.py --reasoning-parser olmicro_think
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.basic_parsers import BaseThinkingReasoningParser

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest


@ReasoningParserManager.register_module("olmicro_think")
class OlmicroThinkReasoningParser(BaseThinkingReasoningParser):
    """Strict <think>...</think> parser that encapsulates thinking AND never swallows plain replies."""

    @property
    def start_token(self) -> str:
        return "<think>"

    @property
    def end_token(self) -> str:
        return "</think>"

    def adjust_request(
        self,
        request: "ChatCompletionRequest | ResponsesRequest",
    ) -> "ChatCompletionRequest | ResponsesRequest":
        """Preserve <think> and </think> special tokens before extract_reasoning() runs!"""
        request.skip_special_tokens = False
        if hasattr(request, "spaces_between_special_tokens"):
            request.spaces_between_special_tokens = False
        return request

    @staticmethod
    def _strip_eos_tokens(text: str | None) -> str | None:
        if not text:
            return None
        for tok in ("<|im_end|>", "<|endoftext|>", "<|pad|>"):
            if tok in text:
                text = text.replace(tok, "")
        return text or None

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        """Called by vLLM on `prompt_token_ids` BEFORE token 0.

        Must return False unless the prompt itself ends with a closed `<think>...</think>`
        (i.e. `enable_thinking=False`), otherwise vLLM disables reasoning parsing permanently!
        """
        # Only check the tail of prompt (last 16 tokens) so prior turns' </think> don't disable thinking!
        tail = input_ids[-16:] if len(input_ids) > 16 else input_ids
        for i in range(len(tail) - 1, -1, -1):
            if tail[i] == self.start_token_id:
                return False
            if tail[i] == self.end_token_id:
                return True
        return False

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        """Called on generated `current_token_ids` + `delta_token_ids` while in reasoning phase."""
        delta_tuple = tuple(delta_ids)
        if self.end_token_id in delta_tuple:
            return True
        # If <think> was opened, stay in reasoning phase until </think> arrives
        if self.start_token_id in input_ids or self.start_token_id in delta_tuple:
            return False
        # Allow up to 2 leading whitespace tokens before deciding model skipped <think>
        if len(input_ids) <= 2:
            txt = self.model_tokenizer.decode(list(input_ids), skip_special_tokens=False)
            if not txt.strip():
                return False
        # Model emitted non-whitespace content/tool_call without <think> -> exit reasoning phase!
        return True

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        """Extract content token IDs from `delta_token_ids` at the reasoning->content transition."""
        if self.end_token_id in input_ids:
            idx = len(input_ids) - 1 - list(reversed(input_ids)).index(self.end_token_id)
            return input_ids[idx + 1 :]
        if self.start_token_id in input_ids:
            return []
        return list(input_ids)

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ):
        for tok in ("<|im_end|>", "<|endoftext|>", "<|pad|>"):
            if tok in delta_text:
                delta_text = delta_text.replace(tok, "")
        if not delta_text and len(delta_token_ids) == 1 and delta_token_ids[0] not in (self.start_token_id, self.end_token_id):
            return None
        return super().extract_reasoning_streaming(
            previous_text, current_text, delta_text,
            previous_token_ids, current_token_ids, delta_token_ids,
        )

    def extract_reasoning(
        self,
        model_output: str,
        request: "ChatCompletionRequest | ResponsesRequest",
    ) -> tuple[str | None, str | None]:
        if not model_output:
            return None, None
        has_start = self.start_token in model_output
        has_end = self.end_token in model_output

        if has_start:
            _, _, after_start = model_output.partition(self.start_token)
            if has_end:
                reasoning, _, content = after_start.partition(self.end_token)
                r = self._strip_eos_tokens(reasoning.strip())
                c = self._strip_eos_tokens(content.lstrip("\n"))
                return r, c
            return self._strip_eos_tokens(after_start.strip()), None

        if has_end:
            reasoning, _, content = model_output.partition(self.end_token)
            r = self._strip_eos_tokens(reasoning.strip())
            c = self._strip_eos_tokens(content.lstrip("\n"))
            return r, c

        return None, self._strip_eos_tokens(model_output)
