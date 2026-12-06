# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Model-local generation prefixes, completion parsing, and capture checks."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from examples.specforge.data.regen.config import GenerationConfig, fingerprint
from examples.specforge.relax_adapter.corpus import validate_canonical_row
from examples.specforge.relax_adapter.rendering import (
    DeepSeekV4Encoder,
    HFJinjaRenderer,
    RenderedSample,
    _prepare_capture_row,
    tokenize_rendered,
)
from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample


class RejectedCompletion(ValueError):
    """A completed request that cannot enter the training corpus."""


class ModelAdapter:
    def __init__(self, config: GenerationConfig, tokenizer: Any, encoding_path: str | None = None) -> None:
        self.config = config
        self.tokenizer = tokenizer
        if not tokenizer.is_fast:
            raise ValueError("Regeneration requires a fast tokenizer for capture validation")
        self.template_kwargs = {
            "enable_thinking": config.reasoning == "save",
            "preserve_thinking": not config.drop_history_reasoning,
        }
        if config.profile == "deepseek-v4-dspark":
            self.renderer = DeepSeekV4Encoder(
                encoding_path or str(Path(config.target_model_path) / "encoding" / "encoding_dsv4.py"),
                thinking_mode="thinking" if config.reasoning == "save" else "chat",
                # History is explicitly normalized in events; never drop the current target.
                drop_thinking=False,
                reasoning_effort=config.reasoning_effort,
            )
            if not callable(getattr(self.renderer.module, "parse_message_from_completion_text", None)):
                raise ValueError("DSv4 encoding must expose parse_message_from_completion_text")
            self.eos = self.renderer.module.eos_token
        else:
            self.renderer = HFJinjaRenderer(tokenizer, self.template_kwargs)
            self.eos = "<|im_end|>"
        self.eos_id = tokenizer.convert_tokens_to_ids(self.eos)
        if self.eos_id is None or self.eos_id == tokenizer.unk_token_id:
            raise ValueError(f"Tokenizer does not contain the required end-of-turn token {self.eos}")
        self.identity = {
            "renderer": self.renderer.identity,
            "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
            "special_tokens": tokenizer.special_tokens_map,
            "eos_id": self.eos_id,
        }

    def prepare_event(self, event: dict) -> dict:
        event = copy.deepcopy(event)
        if self.config.profile == "qwen-dflash":
            kwargs = event["metadata"].get("apply_chat_template_kwargs") or {}
            if not isinstance(kwargs, dict) or any(
                key not in self.template_kwargs or value != self.template_kwargs[key] for key, value in kwargs.items()
            ):
                raise ValueError("Per-row template overrides conflict with the regeneration profile")
            event["metadata"]["apply_chat_template_kwargs"] = dict(self.template_kwargs)
        elif event["metadata"].get("apply_chat_template_kwargs"):
            raise ValueError("DSv4 regeneration uses the reference encoder, not per-row Jinja overrides")
        return event

    def prompt(self, event: dict) -> tuple[str, list[int]]:
        if self.config.profile == "deepseek-v4-dspark":
            messages = self.renderer.prepare_messages(event)
            text = self.renderer.module.encode_messages(
                messages,
                thinking_mode=self.renderer.thinking_mode,
                drop_thinking=False,
                add_default_bos_token=True,
                reasoning_effort=self.config.reasoning_effort,
            )
        else:
            from relax.engine.sft.dataset.chat_template import render_to_text

            row = _prepare_capture_row(event)
            for message in row["messages"]:
                for call in message.get("tool_calls") or []:
                    function = call["function"]
                    if isinstance(function.get("arguments"), str):
                        function["arguments"] = json.loads(function["arguments"])
            sample = CanonicalSample(
                messages=[CanonicalMessage(**message) for message in row["messages"]],
                metadata=row["metadata"],
                tools=row.get("tools"),
            )
            text = render_to_text(
                sample,
                tokenizer=self.tokenizer,
                apply_chat_template_kwargs={**self.template_kwargs, "add_generation_prompt": True},
            )
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        try:
            self.config.generation_budget(len(ids))
        except ValueError as error:
            raise RejectedCompletion(str(error)) from error
        return text, ids

    def parse(self, prompt: str, text: str) -> dict:
        if not text.endswith(self.eos):
            raise RejectedCompletion("missing_eos: server must preserve special tokens and stop text")
        if self.config.profile == "deepseek-v4-dspark":
            try:
                message = self.renderer.module.parse_message_from_completion_text(
                    text, thinking_mode=self.renderer.thinking_mode
                )
            except (AssertionError, ValueError, IndexError) as error:
                raise RejectedCompletion(f"invalid_dspark_completion: {error}") from error
        else:
            body = text[: -len(self.eos)]
            if "<tool_call>" in body or "</tool_call>" in body:
                raise RejectedCompletion("generated_tool_call: only text responses are supported")
            message = {"role": "assistant", "content": body}
            if self.config.reasoning == "save":
                scaffold = prompt.rsplit("<|im_start|>assistant", 1)[-1]
                if scaffold.rfind("<think>") <= scaffold.rfind("</think>"):
                    if not body.startswith("<think>"):
                        raise RejectedCompletion("missing_reasoning: expected a thinking block")
                    body = body[len("<think>") :]
                if "</think>" not in body:
                    raise RejectedCompletion("missing_reasoning: thinking block was not closed")
                reasoning, answer = body.split("</think>", 1)
                message.update(reasoning_content=reasoning.strip("\n"), content=answer.lstrip("\n"))
        if message.get("tool_calls"):
            raise RejectedCompletion("generated_tool_call: only text responses are supported")
        content, reasoning = message.get("content"), message.get("reasoning_content")
        if not isinstance(content, str) or not content.strip():
            raise RejectedCompletion("empty_answer: expected nonempty text")
        if self.config.reasoning == "save" and (not isinstance(reasoning, str) or not reasoning.strip()):
            raise RejectedCompletion("missing_reasoning: expected nonempty reasoning_content")
        if self.config.reasoning == "disable" and reasoning:
            raise RejectedCompletion("unexpected_reasoning: thinking is disabled")
        if any(marker in value for value in (content, reasoning or "") for marker in ("<think>", "</think>")):
            raise RejectedCompletion("residual_think_marker: invalid structured reasoning")
        return {
            "role": "assistant",
            "content": content,
            "learn": True,
            **({"reasoning_content": reasoning} if reasoning else {}),
        }

    def complete(self, event: dict, prompt: str, input_ids: list[int], response: dict) -> tuple[dict, dict]:
        if not isinstance(response, dict) or not isinstance(response.get("meta_info"), dict):
            raise RejectedCompletion("invalid_response: expected native generation metadata")
        meta = response.get("meta_info", {})
        if type(meta.get("prompt_tokens")) is not int or meta["prompt_tokens"] != len(input_ids):
            raise RejectedCompletion("server_prompt_mismatch: target did not process the complete input prefix")
        finish = meta.get("finish_reason", {})
        if not isinstance(finish, dict) or finish.get("type") not in ("stop", "length"):
            raise RejectedCompletion(f"incomplete_generation: finish_reason={finish!r}")
        text = response.get("text")
        if not isinstance(text, str):
            raise RejectedCompletion("invalid_response: missing text")
        row = copy.deepcopy(event)
        truncated = finish["type"] == "length"
        if truncated:
            if not text.strip():
                raise RejectedCompletion("empty_answer: expected nonempty text")
            # Audit the raw partial reply; capture consumes the exact preformatted text.
            row["messages"].append({"role": "assistant", "content": text, "learn": True})
            rendered = RenderedSample(prompt + text, [[len(prompt), len(prompt) + len(text)]])
        else:
            row["messages"].append(self.parse(prompt, text))
            rendered = self.renderer.render(row)
            # Qwen's chat template adds a newline after the end-of-turn token.
            if rendered.text.rstrip("\n") != (prompt + text).rstrip("\n"):
                raise RejectedCompletion("template_mismatch: capture text differs from the actual generated sequence")
        # Only generated tokens are targets. In non-thinking Qwen the prompt
        # already contains the empty think block; template-only post-EOS
        # whitespace is also excluded. Preserve this exact mask via --preformatted.
        start, end = len(prompt), len(prompt) + len(text)
        rendered = RenderedSample(
            rendered.text,
            [
                [max(left, start), min(right, end)]
                for left, right in rendered.loss_spans
                if max(left, start) < min(right, end)
            ],
        )
        ids, mask = tokenize_rendered(rendered, self.tokenizer)
        if ids[: len(input_ids)] != input_ids:
            raise RejectedCompletion("token_prefix_mismatch: capture tokenization changed the generation context")
        if self.config.max_length is not None and len(ids) > self.config.max_length:
            raise RejectedCompletion("capture_length: complete sample exceeds max_length")
        if not any(a and b for a, b in zip(mask, mask[1:])):
            raise RejectedCompletion("empty_mask: no consecutive supervised tokens")
        row["metadata"]["specforge_regen"].update(
            finish_reason=finish,
            truncated=truncated,
            prompt_tokens=len(input_ids),
            captured_tokens=len(ids),
            completion_tokens=meta.get("completion_tokens"),
            prompt_sha256=fingerprint(input_ids),
        )
        validate_canonical_row(row)
        return row, {
            "id": row["id"],
            "text": rendered.text,
            "loss_spans": rendered.loss_spans,
            "tokens": len(ids),
            "supervised_tokens": sum(mask),
        }
