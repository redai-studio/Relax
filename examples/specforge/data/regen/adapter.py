# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Model-local generation prefixes, completion parsing, and capture checks."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from examples.specforge.data.io import fingerprint
from examples.specforge.data.regen.config import GenerationConfig
from examples.specforge.relax_adapter.corpus import validate_canonical_row
from examples.specforge.relax_adapter.deepseek_v4 import DeepSeekV4Encoder
from examples.specforge.relax_adapter.rendering import (
    HFJinjaRenderer,
    RenderedSample,
    prepare_chat_sample,
    tokenize_rendered,
    tokenizer_digest,
)
from relax.utils.data.kimi_k3 import is_kimi_k3_tokenizer, make_kimi_k3_sft_request


class RejectedCompletion(ValueError):
    """A completed request that cannot enter the training corpus."""


class ModelAdapter:
    def __init__(self, config: GenerationConfig, tokenizer: Any, encoding_path: str | None = None) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.kimi = config.profile == "kimi-k3-dflash"
        if self.kimi != is_kimi_k3_tokenizer(tokenizer):
            raise ValueError("Kimi K3 regeneration requires the matching checkpoint segment tokenizer and profile")
        if not self.kimi and not tokenizer.is_fast:
            raise ValueError("Regeneration requires a fast tokenizer for capture validation")
        if self.kimi:
            self.template_kwargs = {"thinking": config.reasoning == "save", "thinking_effort": config.reasoning_effort}
            self.eos = "<|end_of_msg|>"
        elif config.profile == "deepseek-v4-dspark":
            self.renderer = DeepSeekV4Encoder(
                encoding_path or str(Path(config.target_model_path) / "encoding" / "encoding_dsv4.py"),
                thinking_mode="thinking" if config.reasoning == "save" else "chat",
                reasoning_effort=config.reasoning_effort,
            )
            self.eos = self.renderer.module.eos_token
        else:
            self.template_kwargs = {
                "enable_thinking": config.reasoning == "save",
                "preserve_thinking": not config.drop_history_reasoning,
            }
            self.renderer = HFJinjaRenderer(tokenizer, self.template_kwargs)
            self.eos = "<|im_end|>"
        self.eos_id = tokenizer.convert_tokens_to_ids(self.eos)
        if self.eos_id is None or self.eos_id == tokenizer.unk_token_id:
            raise ValueError(f"Tokenizer does not contain the required end-of-turn token {self.eos}")
        self.identity = {
            "renderer": {"renderer": "kimi-k3-xtml", **self.template_kwargs} if self.kimi else self.renderer.identity,
            "tokenizer_sha256": tokenizer_digest(tokenizer, config.target_model_path),
            "special_tokens": tokenizer.special_tokens_map,
            "eos_id": self.eos_id,
        }

    def prepare_event(self, event: dict) -> dict:
        event = copy.deepcopy(event)
        if self.config.profile != "deepseek-v4-dspark":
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
        if self.kimi:
            request = make_kimi_k3_sft_request(prepare_chat_sample(event), self.template_kwargs)
            ids = self.tokenizer.apply_chat_template(
                request["messages"],
                tools=request["tools"],
                tokenize=True,
                add_generation_prompt=True,
                **self.template_kwargs,
            )
            # Only the native IDs retain the distinction between XTML tags and literal user text.
            text = ""
        elif self.config.profile == "deepseek-v4-dspark":
            text = self.renderer.encode(event)
        else:
            text = self.renderer.render_prompt(event)
        if not self.kimi:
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
        row = copy.deepcopy(event)
        truncated = finish["type"] == "length"
        if self.kimi:
            output = response.get("output_ids")
            if (
                not isinstance(output, list)
                or not output
                or any(type(token) is not int or not 0 <= token < self.tokenizer.vocab_size for token in output)
                or meta.get("completion_tokens") != len(output)
            ):
                raise RejectedCompletion("invalid_response: missing or inconsistent Kimi K3 output_ids")
            row["messages"].append(self._kimi_message(output, truncated, event))
            ids = input_ids + output
            mask = [0] * len(input_ids) + [1] * len(output)
            record = {"input_ids": ids, "loss_mask": mask}
        else:
            rendered = self._render_completion(row, prompt, response.get("text"), truncated)
            ids, mask = tokenize_rendered(rendered, self.tokenizer)
            if ids[: len(input_ids)] != input_ids:
                raise RejectedCompletion("token_prefix_mismatch: capture tokenization changed the generation context")
            record = {"text": rendered.text, "loss_spans": rendered.loss_spans}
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
            **record,
            "tokens": len(ids),
            "supervised_tokens": sum(mask),
        }

    def _render_completion(self, row: dict, prompt: str, text: str, truncated: bool) -> RenderedSample:
        if not isinstance(text, str):
            raise RejectedCompletion("invalid_response: missing text")
        start, end = len(prompt), len(prompt) + len(text)
        if truncated:
            if not text.strip():
                raise RejectedCompletion("empty_answer: expected nonempty text")
            row["messages"].append({"role": "assistant", "content": text, "learn": True})
            return RenderedSample(prompt + text, [[start, end]])

        row["messages"].append(self.parse(prompt, text))
        if self.config.profile == "deepseek-v4-dspark":
            # DSML puts the assistant scaffold in the prompt. The single new
            # completion owns the answer, reasoning (if enabled) and EOS.
            if self.renderer.encode(row) != prompt + text:
                raise RejectedCompletion("template_mismatch: DSv4 encoding differs from the generated sequence")
            return RenderedSample(prompt + text, [[start, end]])

        rendered = self.renderer.render(row)
        # Exclude template-only whitespace and the empty thinking scaffold in the prompt.
        if rendered.text.rstrip("\n") != (prompt + text).rstrip("\n"):
            raise RejectedCompletion("template_mismatch: capture text differs from the actual generated sequence")
        return RenderedSample(
            rendered.text,
            [
                [max(left, start), min(right, end)]
                for left, right in rendered.loss_spans
                if max(left, start) < min(right, end)
            ],
        )

    def _kimi_message(self, output: list[int], truncated: bool, event: dict) -> dict:
        # Parse only structural IDs. A literal "<|close|>" inside a reply is ordinary BPE.
        decode = self.tokenizer.decode
        agent = self.config.agentspark is not None
        if truncated and agent:
            raise RejectedCompletion("incomplete_agent_turn: cannot execute a truncated Kimi response")
        if truncated:
            partial = decode(output)
            if not partial.strip():
                raise RejectedCompletion("empty_answer: expected nonempty text")
            return {"role": "assistant", "learn": True, "content": partial}
        if output[-1] != self.eos_id:
            raise RejectedCompletion("missing_eos: expected Kimi K3 end_of_msg")
        close = self.tokenizer.convert_tokens_to_ids("<|close|>")
        message = {"role": "assistant", "learn": True}
        start = 0
        if self.config.reasoning == "save":
            transition = self.tokenizer._encode_text_piece("<|close|>think<|sep|><|open|>response<|sep|>")
            if close not in output:
                raise RejectedCompletion("missing_reasoning: expected a closed Kimi K3 think channel")
            end = output.index(close)
            reasoning = decode(output[:end])
            if output[end : end + len(transition)] != transition or (not agent and not reasoning.strip()):
                raise RejectedCompletion("missing_reasoning: invalid Kimi K3 think channel")
            message["reasoning_content"] = reasoning
            start = end + len(transition)
        response_end = self.tokenizer._encode_text_piece("<|close|>response<|sep|>")
        suffix = self.tokenizer._encode_text_piece("<|close|>message<|sep|>" + self.eos)
        if output[-len(suffix) :] != suffix or close not in output[start : -len(suffix)]:
            raise RejectedCompletion("invalid_kimi_completion: incomplete response")
        end = output.index(close, start)
        if output[end : end + len(response_end)] != response_end:
            raise RejectedCompletion("invalid_kimi_completion: missing response boundary")
        content = decode(output[start:end])
        extra = output[end + len(response_end) : -len(suffix)]
        if extra and agent:
            from examples.specforge.data.regen.kimi_tools import parse_tool_calls

            try:
                message["tool_calls"] = parse_tool_calls(self.tokenizer, extra, event.get("tools") or [], event["id"])
            except (ValueError, KeyError, TypeError) as error:
                raise RejectedCompletion("invalid_kimi_tool_call") from error
        elif extra or not content.strip():
            raise RejectedCompletion("invalid_kimi_completion: expected one nonempty text response")
        message["content"] = content
        return message
