# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Behavioral tests for model-asset-driven Agentic dispatch."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from relax.agentic.pipeline.runtime import SGLangMessageCompiler
from relax.agentic.session.service import _decode_response_payload
from relax.agentic.session.state import SessionForest, _multimodal_inputs_from_messages
from relax.backends.sglang import model_launch_adapters
from relax.backends.sglang.glm53_flash import launch as glm53_launch
from relax.models.glm53_flash import limit_indexer_workspace
from relax.utils.data import glm53, kimi_k3, mimo, minimax
from relax.utils.data.processing_utils import extract_processor_input_ids, order_tool_result_messages
from relax.utils.model_assets import get_model_assets


def _png_data_url(color: tuple[int, int, int]) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (28, 28), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _make_word_tokenizer(words: list[str], *, specials: list[str], eos_token: str) -> PreTrainedTokenizerFast:
    vocab = {word: idx for idx, word in enumerate(words)}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab)), eos_token=eos_token)
    if specials:
        tok.add_tokens(specials, special_tokens=True)
    return tok


def test_model_assets_dispatch_registry() -> None:
    for model_type in ("kimi_k3", "kimi_k31"):
        assets = get_model_assets(model_type)
        assert assets is not None
        assert assets.AGENTIC_CHAT_TEMPLATE is kimi_k3
        assert assets.AGENTIC_DEFAULT_CHAT_TEMPLATE_KWARGS == {"thinking": True}
        assert assets.AGENTIC_DEFAULT_REASONING_PARSER == "kimi_k3"
        assert assets.AGENTIC_DEFAULT_TOOL_CALL_PARSER == "kimi_k3"

    glm_assets = get_model_assets("glm5_next")
    assert glm_assets is not None
    assert glm_assets.AGENTIC_CHAT_TEMPLATE is glm53
    assert glm_assets.SGLANG_LAUNCH_ADAPTER == "relax.backends.sglang.glm53_flash.launch"
    assert glm_assets.AGENTIC_DEFAULT_CHAT_TEMPLATE_KWARGS == {"reasoning_effort": "low"}
    assert glm_assets.AGENTIC_DEFAULT_REASONING_PARSER == "glm45"
    assert glm_assets.AGENTIC_DEFAULT_TOOL_CALL_PARSER == "glm47"

    mimo_assets = get_model_assets("mimo_v2")
    assert mimo_assets is not None and mimo_assets.AGENTIC_CHAT_TEMPLATE is mimo

    minimax_assets = get_model_assets("minimax_m3_vl")
    assert minimax_assets is not None and minimax_assets.AGENTIC_CHAT_TEMPLATE is minimax


def build_chat_segments(*_args, **_kwargs):
    """Sentinel matching Kimi K3's Python XTML tokenizer global lookup."""
    return []


class _FakeK3Tokenizer:
    _SPECIALS = {
        "<|media_pad|>": 100,
        "<|end_of_msg|>": 101,
        "<|open|>": 102,
        "<|close|>": 103,
        "<|sep|>": 104,
    }

    def __init__(self, model_dir: Path) -> None:
        self.name_or_path = str(model_dir)
        self._vocab = dict(self._SPECIALS)
        self._next_id = 200
        self.pad_token_id = 99
        self.eos_token_id = 101

    def _encode_text_piece(self, text: str, *, allow_special_tokens: bool = False) -> list[int]:
        del allow_special_tokens
        return self(text)["input_ids"]

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._SPECIALS.get(token)

    def _token_id(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = self._next_id
            self._next_id += 1
        return self._vocab[piece]

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
        del add_special_tokens
        tokens: list[int] = []
        for piece in text.split():
            if piece in self._SPECIALS:
                tokens.append(self._SPECIALS[piece])
            else:
                tokens.append(self._token_id(piece))
        return {"input_ids": tokens}

    def decode(self, ids: list[int], **_kwargs) -> str:
        inv = {value: key for key, value in self._vocab.items()}
        return " ".join(inv.get(item, f"<{item}>") for item in ids)

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tools=None,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **_kwargs,
    ) -> str:
        del tools, tokenize
        parts: list[str] = []
        call_names: dict[str, str] = {}
        for message in messages:
            role = message["role"]
            if role == "assistant":
                for call in message.get("tool_calls") or ():
                    fn = call["function"]
                    if not isinstance(fn["arguments"], dict):
                        raise ValueError("K3 XTML expects parsed arguments")
                    call_names[call["id"]] = fn["name"]
                parts.append("assistant_turn <|end_of_msg|>")
            elif role == "tool":
                name = message.get("name") or call_names.get(message.get("tool_call_id", ""))
                if not name:
                    raise ValueError("Kimi K3 tool messages need a resolvable tool name")
                content = message.get("content", "")
                if isinstance(content, list):
                    rendered = " ".join(
                        "<|kimi_image_placeholder|>" if item.get("type") == "image_url" else item.get("text", "")
                        for item in content
                    )
                else:
                    rendered = str(content)
                parts.append(f"tool:{name} {rendered} <|end_of_msg|>")
            else:
                content = message.get("content", "")
                if isinstance(content, list):
                    rendered = " ".join(
                        "<|kimi_image_placeholder|>" if item.get("type") == "image_url" else item.get("text", "")
                        for item in content
                    )
                else:
                    rendered = str(content)
                parts.append(f"{role}: {rendered} <|end_of_msg|>")
        if add_generation_prompt:
            parts.append("gen_open")
        return " ".join(parts)


class _FakeK3Processor:
    def __init__(self, tokenizer: _FakeK3Tokenizer) -> None:
        self.tokenizer = tokenizer
        self.image_processor = None

    def __call__(self, *, text: str, images: list[Image.Image], **_kwargs) -> dict[str, torch.Tensor]:
        assert text.count("<|kimi_image_placeholder|>") == len(images)
        expanded = text.replace("<|kimi_image_placeholder|>", "<|media_pad|> <|media_pad|>")
        ids = torch.tensor([self.tokenizer(expanded)["input_ids"]], dtype=torch.long)
        return {"input_ids": ids, "pixel_values": torch.zeros((len(images), 1))}


def test_kimi_k3_compiler_encoding_and_tool_deltas(tmp_path: Path) -> None:
    assert extract_processor_input_ids({"input_ids": torch.tensor([[1, 2, 3]])}) == [1, 2, 3]
    assert all(type(x) is int for x in extract_processor_input_ids({"input_ids": torch.tensor([[4, 5]])}))

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "kimi_k31"}))
    tokenizer = _FakeK3Tokenizer(tmp_path)
    processor = _FakeK3Processor(tokenizer)
    red, blue = _png_data_url((255, 0, 0)), _png_data_url((0, 0, 255))

    with ThreadPoolExecutor(max_workers=2) as executor:
        compiler = SGLangMessageCompiler(tokenizer=tokenizer, processor=processor, cpu_executor=executor)
        assert compiler.template_adapter is kimi_k3

        turn1 = [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": red}}, {"type": "text", "text": "hi"}],
            }
        ]
        encoded1 = asyncio.run(
            compiler.encode_messages(turn1, tools=None, multimodal_inputs=_multimodal_inputs_from_messages(turn1))
        )
        assert encoded1.backend_prompt_ids.count(100) == 1
        assert encoded1.train_prompt_ids.count(100) == 2
        assert all(type(tok) is int for tok in encoded1.train_prompt_ids)

        previous = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "first", "arguments": "{bad-json"}},
                {"id": "c2", "type": "function", "function": {"name": "second", "arguments": "{also-bad"}},
            ],
        }
        delta = [
            {"role": "tool", "tool_call_id": "c2", "content": [{"type": "image_url", "image_url": {"url": blue}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": red}}]},
        ]
        delta_snapshot = json.dumps(delta)
        encoded2 = asyncio.run(
            compiler.encode_observation_delta(
                delta,
                tools=None,
                multimodal_inputs=_multimodal_inputs_from_messages(delta),
                previous_message=previous,
                previous_token=101,
            )
        )
        assert json.dumps(delta) == delta_snapshot
        assert encoded2.backend_prompt_ids[0] != 101
        assert encoded2.backend_prompt_ids.count(100) == 2
        assert encoded2.train_prompt_ids.count(100) == 4
        colors = [
            Image.open(io.BytesIO(base64.b64decode(item.split(",")[-1]))).convert("RGB").getpixel((0, 0))
            for item in encoded2.backend_image_data
        ]
        assert colors == [(255, 0, 0), (0, 0, 255)]

        truncated = asyncio.run(
            compiler.encode_observation_delta(
                delta,
                tools=None,
                multimodal_inputs=_multimodal_inputs_from_messages(delta),
                previous_message=previous,
                previous_token=999,
            )
        )
        assert truncated.backend_prompt_ids[0] == 101
        assert truncated.train_prompt_ids[0] == 101


def test_order_tool_result_messages_and_glm53_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    tok = _make_word_tokenizer(
        ["hi", "bye"],
        specials=["<|user|>", "<|observation|>", "</think>", "<tool_call>"],
        eos_token="<|endoftext|>",
    )
    eos, user, obs, hi = tok.convert_tokens_to_ids(["<|endoftext|>", "<|user|>", "<|observation|>", "hi"])
    assert glm53.response_token_ids(tok, [hi, obs, eos]) == [hi]
    assert glm53.response_token_ids(tok, [eos]) == [eos]

    assert glm53.trim_observation_boundary(tok, obs, [obs, hi], [obs, hi]) == ([hi], [hi])
    assert glm53.trim_observation_boundary(tok, user, [obs, hi], [obs, hi]) == ([obs, hi], [obs, hi])
    assert glm53.trim_observation_boundary(tok, obs, [obs, hi], [hi]) == ([obs, hi], [hi])

    prev = {"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]}
    reversed_tools = [{"role": "tool", "tool_call_id": "b"}, {"role": "tool", "tool_call_id": "a"}]
    assert [m["tool_call_id"] for m in order_tool_result_messages(reversed_tools, prev)] == ["a", "b"]
    assert [m["tool_call_id"] for m in reversed_tools] == ["b", "a"]
    unknown = [{"role": "tool", "tool_call_id": "b"}, {"role": "tool", "tool_call_id": "z"}]
    assert order_tool_result_messages(unknown, prev) == unknown
    duplicate = [{"role": "tool", "tool_call_id": "a"}, {"role": "tool", "tool_call_id": "a"}]
    assert order_tool_result_messages(duplicate, prev) == duplicate

    seen_kwargs: list[dict] = []

    class _LegacyReasoningParser:
        def __init__(self, **kwargs) -> None:
            seen_kwargs.append(kwargs)

        def parse_non_stream(self, text: str) -> tuple[str, str]:
            return ("r", text)

    fake_mod = ModuleType("sglang.srt.parser.reasoning_parser")
    monkeypatch.setattr(fake_mod, "ReasoningParser", _LegacyReasoningParser, raising=False)
    monkeypatch.setitem(sys.modules, "sglang.srt.parser.reasoning_parser", fake_mod)
    args = SimpleNamespace(agentic_reasoning_parser="glm45", agentic_tool_call_parser=None)
    _decode_response_payload(
        args=args,
        tokenizer=tok,
        generation_prompt=None,
        chat_template_kwargs={},
        token_ids=[hi, user],
        tools=[],
        parent_state_hash="p",
        template_adapter=glm53,
    )
    _decode_response_payload(
        args=args,
        tokenizer=tok,
        generation_prompt=None,
        chat_template_kwargs={},
        token_ids=[hi],
        tools=[],
        parent_state_hash="p",
        template_adapter=None,
    )
    assert seen_kwargs[0]["force_reasoning"] is True
    assert "force_reasoning" not in seen_kwargs[1]


def test_glm53_sglang_launch_adapter_and_kpool_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "glm5_next"}))
    assert model_launch_adapters(str(tmp_path), hook="configure_policy") == (glm53_launch,)
    assert isinstance(glm53_launch.POLICY_ENV_VARS, tuple)
    assert isinstance(glm53_launch.MODEL_CONFIG_FIELDS, tuple)

    monkeypatch.delenv("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", raising=False)
    args = SimpleNamespace(sglang_external_model_package=None)
    glm53_launch.configure_policy(args, {})
    assert os.environ["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"] == glm53_launch.PROCESSOR_PACKAGE
    env = {"SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE": glm53_launch.PROCESSOR_PACKAGE}
    glm53_launch.clear_policy_settings(args, env, keep_model_package=True)
    assert "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE" in env
    glm53_launch.clear_policy_settings(args, env, keep_model_package=False)
    assert "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE" not in env

    custom_env = {"SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE": "custom.pkg"}
    glm53_launch.clear_policy_settings(args, custom_env, keep_model_package=False)
    assert custom_env["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"] == "custom.pkg"

    monkeypatch.delenv("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", raising=False)
    glm53_launch.configure_policy(SimpleNamespace(sglang_external_model_package="user.ext"), {})
    assert "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE" not in os.environ

    monkeypatch.setenv("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", "user.mm.pkg")
    glm53_launch.configure_policy(args, {})
    assert os.environ["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"] == "user.mm.pkg"

    dsa = ModuleType("megatron.core.transformer.experimental_attention_variant.dsa")
    monkeypatch.setattr(dsa, "_KPOOL_SCORE_CHUNK_BYTES", 2 * 1024**3, raising=False)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.experimental_attention_variant.dsa", dsa)
    parent = sys.modules.get("megatron.core.transformer.experimental_attention_variant")
    if parent is not None:
        monkeypatch.setattr(parent, "dsa", dsa, raising=False)
    limit_indexer_workspace()
    assert getattr(dsa, "_KPOOL_SCORE_CHUNK_BYTES") == 128 * 1024**2
    monkeypatch.setattr(dsa, "_KPOOL_SCORE_CHUNK_BYTES", 16 * 1024**2, raising=False)
    limit_indexer_workspace()
    assert getattr(dsa, "_KPOOL_SCORE_CHUNK_BYTES") == 16 * 1024**2


def test_glm53_vision_checkpointing_preserves_gradients() -> None:
    cfg_mod = pytest.importorskip("transformers.models.glm5_next.configuration_glm5_next")
    mod = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    from relax.models.glm53_flash import enable_vision_gradient_checkpointing

    torch.manual_seed(53)
    config = cfg_mod.Glm5NextVisionConfig(
        depth=2,
        num_heads=4,
        hidden_size=64,
        intermediate_size=128,
        out_hidden_size=64,
        projection_intermediate_size=128,
        spatial_merge_size=2,
        image_size=8,
        patch_size=2,
        temporal_patch_size=2,
        attention_dropout=0.0,
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )
    tower = mod.Glm5NextVisionModel(config).train()
    grid = torch.tensor([[1, 4, 4]])
    pixels = torch.randn(16, 3 * 2 * 2 * 2)
    ref = tower(pixels, grid_thw=grid).pooler_output
    ref.square().sum().backward()
    baseline = {name: param.grad.clone() for name, param in tower.named_parameters() if param.grad is not None}
    tower.zero_grad(set_to_none=True)

    enable_vision_gradient_checkpointing(tower)
    assert tower.is_gradient_checkpointing
    actual = tower(pixels, grid_thw=grid).pooler_output
    actual.square().sum().backward()
    torch.testing.assert_close(actual, ref)
    for name, grad in baseline.items():
        actual_grad = dict(tower.named_parameters())[name].grad
        assert actual_grad is not None
        torch.testing.assert_close(actual_grad, grad)


@pytest.mark.parametrize("length_offset", [-1, 0, 1])
def test_glm53_sglang_processor_aligns_attention_mask(monkeypatch: pytest.MonkeyPatch, length_offset: int) -> None:
    glm5_next_mod = pytest.importorskip("sglang.srt.models.glm5_next")
    target_model = glm5_next_mod.Glm5NextForConditionalGeneration
    from sglang.srt.managers import multimodal_processor as registry
    from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor
    from transformers.feature_extraction_utils import BatchFeature

    from relax.backends.sglang.glm53_flash.processors.glm53 import Glm53ImageProcessor

    monkeypatch.setattr(
        registry, "PROCESSOR_MAPPING", {model: Glm4vImageProcessor for model in Glm4vImageProcessor.models}
    )
    registry.import_processors(glm53_launch.PROCESSOR_PACKAGE, overwrite=True)
    assert registry.PROCESSOR_MAPPING[target_model] is Glm53ImageProcessor
    for model in Glm4vImageProcessor.models:
        expected = Glm53ImageProcessor if model is target_model else Glm4vImageProcessor
        assert registry.PROCESSOR_MAPPING[model] is expected

    monkeypatch.setenv("SGLANG_MM_AVOID_RETOKENIZE", "1")
    ids = torch.tensor([5, 99, 99, 99, 99, 6])
    mask = torch.ones(1, ids.numel() + length_offset, dtype=torch.long)
    features = BatchFeature({"attention_mask": mask})
    items = [object()]
    monkeypatch.setattr(
        Glm4vImageProcessor,
        "process_and_combine_mm_data_async",
        AsyncMock(return_value=(items, ids, features)),
    )
    base = SimpleNamespace(input_ids=[5, 99, 6], images=[object()], videos=[], audios=[])
    processor = Glm53ImageProcessor.__new__(Glm53ImageProcessor)
    processor.preserve_processor_input_ids = False
    actual_items, actual_ids, actual_features = asyncio.run(processor.process_and_combine_mm_data_async(base, None))
    assert actual_items is items and actual_ids is ids
    assert tuple(actual_features.attention_mask.shape) == (1, ids.numel())
    if length_offset:
        mask[0, 0] = 0
        features["attention_mask"] = mask
        with pytest.raises(ValueError, match="misaligned padded"):
            asyncio.run(processor.process_and_combine_mm_data_async(base, None))


def test_visible_content_token_spans_and_trace_export() -> None:
    k3_tok = _make_word_tokenizer(
        ["think", "response", "tools", "plan", "answer", "call", "<|close|>think<|sep|>"],
        specials=["<|open|>", "<|close|>", "<|sep|>"],
        eos_token="<|end_of_msg|>",
    )
    ids = k3_tok.convert_tokens_to_ids(
        [
            "plan",
            "<|close|>think<|sep|>",
            "<|close|>",
            "think",
            "<|sep|>",
            "<|open|>",
            "response",
            "<|sep|>",
            "answer",
            "<|open|>",
            "tools",
            "<|sep|>",
            "call",
            "<|end_of_msg|>",
        ]
    )
    assert kimi_k3.visible_content_token_spans(k3_tok, ids, chat_template_kwargs={"thinking": True}) == [(8, 9)]
    assert kimi_k3.visible_content_token_spans(k3_tok, ids[:4], chat_template_kwargs={"thinking": True}) == []
    assert kimi_k3.visible_content_token_spans(k3_tok, ids[8:], chat_template_kwargs={"thinking": False}) == [(0, 1)]
    assert kimi_k3.visible_content_token_spans(k3_tok, ids, chat_template_kwargs={}) is None
    skipped_think_ids = k3_tok.convert_tokens_to_ids(["answer", "<|close|>", "response", "<|sep|>", "<|end_of_msg|>"])
    assert kimi_k3.visible_content_token_spans(k3_tok, skipped_think_ids, chat_template_kwargs={"thinking": True}) == [
        (0, 1)
    ]
    assert (
        kimi_k3.visible_content_token_spans(k3_tok, skipped_think_ids[1:], chat_template_kwargs={"thinking": True})
        == []
    )
    missing_sep_tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0, "answer": 1}, unk_token="<unk>")),
        unk_token="<unk>",
    )
    missing_sep_tok.add_tokens(["<|open|>", "<|close|>", "<|end_of_msg|>"], special_tokens=True)
    with pytest.raises(ValueError, match="Kimi K3 structural token vocabulary is missing"):
        kimi_k3.visible_content_token_spans(missing_sep_tok, [1], chat_template_kwargs={"thinking": True})

    glm_tok = _make_word_tokenizer(
        ["why", "answer", "call"],
        specials=["</think>", "<tool_call>", "<|user|>", "<|observation|>"],
        eos_token="<|endoftext|>",
    )
    g_ids = glm_tok.convert_tokens_to_ids(["why", "</think>", "answer", "<tool_call>", "call", "<|observation|>"])
    assert glm53.visible_content_token_spans(glm_tok, g_ids) == [(2, 3)]
    assert glm53.visible_content_token_spans(glm_tok, g_ids[:1]) == []
    assert glm53.visible_content_token_spans(glm_tok, glm_tok.convert_tokens_to_ids(["</think>", "<tool_call>"])) == []
    assert glm53.visible_content_token_spans(
        glm_tok,
        glm_tok.convert_tokens_to_ids(["answer", "<|endoftext|>"]),
        generation_prompt="<|assistant|></think>",
    ) == [(0, 1)]
    assert glm53.visible_content_token_spans(
        glm_tok,
        glm_tok.convert_tokens_to_ids(["answer", "<tool_call>", "call"]),
        generation_prompt="<|assistant|><think></think>",
    ) == [(0, 1)]
    assert glm53.visible_content_token_spans(
        glm_tok,
        glm_tok.convert_tokens_to_ids(["answer", "<|endoftext|>"]),
        chat_template_kwargs={"enable_thinking": False},
    ) == [(0, 1)]
    assert (
        glm53.visible_content_token_spans(
            glm_tok,
            glm_tok.convert_tokens_to_ids(["why"]),
            generation_prompt="<|assistant|><think>",
            chat_template_kwargs={"enable_thinking": False},
        )
        == []
    )
    glm_with_think_tok = _make_word_tokenizer(
        ["why", "answer", "call"],
        specials=["<think>", "</think>", "<tool_call>", "<|user|>", "<|observation|>"],
        eos_token="<|endoftext|>",
    )
    assert glm53.visible_content_token_spans(
        glm_with_think_tok,
        glm_with_think_tok.convert_tokens_to_ids(["<think>", "why", "</think>", "answer", "<|endoftext|>"]),
        generation_prompt="<|assistant|></think>",
        chat_template_kwargs={"enable_thinking": False},
    ) == [(3, 4)]
    assert (
        glm53.visible_content_token_spans(
            glm_with_think_tok,
            glm_with_think_tok.convert_tokens_to_ids(["<think>", "why", "<|endoftext|>"]),
            generation_prompt="<|assistant|></think>",
            chat_template_kwargs={"enable_thinking": False},
        )
        == []
    )
    assert glm53.visible_content_token_spans(
        glm_with_think_tok,
        glm_with_think_tok.convert_tokens_to_ids(["answer", "<tool_call>", "<think>", "call"]),
        generation_prompt="<|assistant|></think>",
        chat_template_kwargs={"enable_thinking": False},
    ) == [(0, 1)]

    mimo_tok = _make_word_tokenizer(
        ["same", "answer", "tool"],
        specials=["<think>", "</think>", "<tool_call>", "</tool_call>"],
        eos_token="<|im_end|>",
    )
    for pieces, expected in (
        ([], []),
        (["<think>", "same", "</think>", "answer", "<|im_end|>"], [(3, 4)]),
        (["same", "</think>", "answer"], [(2, 3)]),
        (["</think>", "answer", "<tool_call>", "tool", "</tool_call>"], [(1, 2)]),
        (["</think>", "<tool_call>", "tool"], []),
        (["</think>", "<|im_end|>"], []),
        (["<think>", "same"], []),
    ):
        assert mimo.visible_content_token_spans(mimo_tok, mimo_tok.convert_tokens_to_ids(pieces)) == expected
    assert mimo.visible_content_token_spans(
        mimo_tok,
        mimo_tok.convert_tokens_to_ids(["answer", "<|im_end|>"]),
        chat_template_kwargs={"enable_thinking": False},
    ) == [(0, 1)]
    assert mimo.visible_content_token_spans(
        mimo_tok,
        mimo_tok.convert_tokens_to_ids(["answer", "<tool_call>", "tool"]),
        generation_prompt="assistant\n<think></think>\n",
    ) == [(0, 1)]
    assert mimo.visible_content_token_spans(
        mimo_tok,
        mimo_tok.convert_tokens_to_ids(["answer"]),
        generation_prompt="assistant\n",
    ) == [(0, 1)]
    assert (
        mimo.visible_content_token_spans(
            mimo_tok,
            mimo_tok.convert_tokens_to_ids(["same"]),
            generation_prompt="assistant\n<think>\n",
        )
        == []
    )
    assert (
        mimo.visible_content_token_spans(
            mimo_tok,
            mimo_tok.convert_tokens_to_ids(["<think>", "same"]),
            generation_prompt="assistant\n",
        )
        == []
    )

    mm_tok = _make_word_tokenizer(
        ["prefix", "answer", "tool", "after", " "],
        specials=["<mm:think>", "</mm:think>", "]<]minimax[>[", "<tool_call>", "</tool_call>"],
        eos_token="[e~[",
    )
    mm_ids = mm_tok.convert_tokens_to_ids(
        [
            "<mm:think>",
            "prefix",
            "</mm:think>",
            "answer",
            "]<]minimax[>[",
            " ",
            "<tool_call>",
            "tool",
            "]<]minimax[>[",
            "</tool_call>",
            "after",
            "[e~[",
            "prefix",
        ]
    )
    assert minimax.visible_content_token_spans(mm_tok, mm_ids) == [(3, 4), (10, 11)]
    assert minimax.visible_content_token_spans(mm_tok, mm_tok.convert_tokens_to_ids(["answer"])) == [(0, 1)]
    assert minimax.visible_content_token_spans(
        mm_tok, mm_tok.convert_tokens_to_ids([" ", "</mm:think>", "answer"])
    ) == [(2, 3)]
    assert minimax.visible_content_token_spans(mm_tok, mm_tok.convert_tokens_to_ids(["<mm:think>", "prefix"])) == []
    assert minimax.visible_content_token_spans(
        mm_tok,
        mm_tok.convert_tokens_to_ids(["prefix", "</mm:think>", "answer"]),
        chat_template_kwargs={"thinking_mode": "enabled"},
    ) == [(2, 3)]
    assert (
        minimax.visible_content_token_spans(
            mm_tok,
            mm_tok.convert_tokens_to_ids(["prefix"]),
            chat_template_kwargs={"thinking_mode": "enabled"},
        )
        == []
    )
    assert minimax.visible_content_token_spans(
        mm_tok,
        mm_tok.convert_tokens_to_ids(["prefix", "</mm:think>", "answer"]),
        generation_prompt="assistant\n<mm:think>",
    ) == [(2, 3)]
    assert minimax.visible_content_token_spans(
        mm_tok,
        mm_tok.convert_tokens_to_ids(["answer"]),
        generation_prompt="assistant\n</mm:think>",
    ) == [(0, 1)]

    forest = SessionForest.create_empty(session_id="s1", index=0, group_index=0)
    obs = forest.append_obs(
        parent_state_hash=forest.root_state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=[{"role": "user", "content": "q"}],
        tools=[],
        chat_template_kwargs={"thinking": True},
        train_token_delta=[1, 2],
        rollout_token_delta=[1, 2],
    )
    resp = forest.append_resp(
        parent_state_hash=obs.state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=[{"role": "assistant", "content": "answer"}],
        token_delta=ids,
        logprob_delta=[-0.1] * len(ids),
        export_metadata_patch={"visible_content_token_spans": [[8, 9]]},
    )
    sample = forest.build_sample(leaf_state_hash=resp.state_hash, tokenizer=k3_tok)
    assert sample.metadata["agentic_trace"]["turns"][0]["visible_content_token_spans"] == [[8, 9]]


def test_compiler_captures_generation_prompt_without_reasoning_parser(tmp_path: Path) -> None:
    """SGLangMessageCompiler captures generation_prompt for template adapters
    providing visible_content_token_spans even when reasoning_parser is
    unset."""
    from tokenizers import pre_tokenizers

    model_dir = tmp_path / "mimo"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "mimo_v2"}))
    mimo_tok = _make_word_tokenizer(
        ["hello", "answer", "user", "assistant"],
        specials=["<think>", "</think>", "<tool_call>", "</tool_call>"],
        eos_token="<|im_end|>",
    )
    mimo_tok.backend_tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    mimo_tok.name_or_path = str(model_dir)
    mimo_tok.chat_template = (
        "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}assistant <think></think>{% endif %}"
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        compiler = SGLangMessageCompiler(
            tokenizer=mimo_tok,
            processor=None,
            reasoning_parser=None,
            cpu_executor=executor,
        )
        _, _, _, _, generation_prompt = compiler._build_prompt_sync(
            messages=[{"role": "user", "content": "hello"}],
            tools=None,
            chat_template_kwargs={},
        )
    assert generation_prompt == "assistant <think></think>"
    assert mimo.visible_content_token_spans(
        mimo_tok,
        mimo_tok.convert_tokens_to_ids(["answer", "<|im_end|>"]),
        generation_prompt=generation_prompt,
    ) == [(0, 1)]


def test_glm53_legacy_reasoning_parser_respects_closed_generation_prompt(monkeypatch) -> None:
    """Without ReasoningParser.for_generation, GLM-5.3 only forces reasoning
    when the prompt enters an unclosed think block."""
    seen_kwargs: list[dict] = []

    class LegacyReasoningParser:
        def __init__(self, **kwargs):
            seen_kwargs.append(kwargs)

        def parse_non_stream(self, text: str):
            return (text, "") if seen_kwargs[-1].get("force_reasoning") else ("", text)

    fake_parser_mod = ModuleType("sglang.srt.parser.reasoning_parser")
    monkeypatch.setattr(fake_parser_mod, "ReasoningParser", LegacyReasoningParser, raising=False)
    monkeypatch.setitem(sys.modules, "sglang.srt.parser.reasoning_parser", fake_parser_mod)

    glm_tok = _make_word_tokenizer(
        ["answer"],
        specials=["</think>", "<tool_call>", "<|user|>", "<|observation|>"],
        eos_token="<|endoftext|>",
    )
    args = SimpleNamespace(agentic_reasoning_parser="glm45", agentic_tool_call_parser=None)
    answer_ids = glm_tok.convert_tokens_to_ids(["answer", "<|endoftext|>"])

    non_thinking_msgs, _ = _decode_response_payload(
        args=args,
        tokenizer=glm_tok,
        generation_prompt="<|assistant|></think>",
        chat_template_kwargs={"enable_thinking": False},
        token_ids=answer_ids,
        tools=[],
        parent_state_hash="h0",
        template_adapter=glm53,
    )
    assert seen_kwargs[-1].get("force_reasoning") is None
    assert non_thinking_msgs[0]["content"] == "answer"
    assert "reasoning_content" not in non_thinking_msgs[0]

    thinking_msgs, _ = _decode_response_payload(
        args=args,
        tokenizer=glm_tok,
        generation_prompt="<|assistant|><think>",
        chat_template_kwargs={},
        token_ids=answer_ids,
        tools=[],
        parent_state_hash="h0",
        template_adapter=glm53,
    )
    assert seen_kwargs[-1].get("force_reasoning") is True
    assert thinking_msgs[0]["reasoning_content"] == "answer"
