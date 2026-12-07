# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Runtime hot-patch for Qwen4-35B-A3B (`qwen4_moe`) in SGLang."""

from __future__ import annotations

import functools
import json
from pathlib import Path


_DUMMY_FREQS = {}


def is_qwen4_moe_model(model_path: str | None) -> bool:
    """Return True if ``model_path`` is a local ``qwen4_moe`` checkpoint."""
    if not model_path:
        return False
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return False
    return json.loads(cfg_path.read_text(encoding="utf-8")).get("model_type") == "qwen4_moe"


def _normalize_qwen4_moe(config_dict: dict, exp_cls, exp_text_cls, exp_vision_cls) -> dict:
    if config_dict.get("model_type") != "qwen4_moe":
        return config_dict
    return {
        **config_dict,
        "model_type": exp_cls.model_type,
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": {
            **config_dict["text_config"],
            "model_type": exp_text_cls.model_type,
            "source_model_type": "qwen4_moe",
        },
        "vision_config": {
            **config_dict["vision_config"],
            "model_type": exp_vision_cls.model_type,
        },
    }


def apply_patch() -> None:
    """Install Qwen4-35B-A3B SGLang runtime hooks (idempotent)."""
    import torch
    from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import rope_tail_fake_quant_fp4
    from sglang.srt.configs import qwen4_exp as qwen4_exp_cfg
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration
    from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer, Qwen4ExpForConditionalGeneration
    from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
    from sglang.srt.utils.hf_transformers.common import _CONFIG_REGISTRY
    from transformers import AutoConfig

    if getattr(qwen4_exp_cfg, "_relax_qwen4_patched", False):
        return

    exp_cls = qwen4_exp_cfg.Qwen4ExpConfig
    exp_text_cls = qwen4_exp_cfg.Qwen4ExpTextConfig
    exp_vision_cls = qwen4_exp_cfg.Qwen4ExpVisionConfig

    # 1. Config registry & normalization (qwen4_moe -> qwen4_exp, keep source_model_type)
    orig_from_dict = exp_cls.from_dict.__func__

    @classmethod
    def _patched_from_dict(cls, config_dict, **kwargs):
        return orig_from_dict(cls, _normalize_qwen4_moe(config_dict, exp_cls, exp_text_cls, exp_vision_cls), **kwargs)

    exp_cls.from_dict = _patched_from_dict

    class Qwen4MoeConfig(exp_cls):
        model_type = "qwen4_moe"

    qwen4_exp_cfg.Qwen4MoeConfig = Qwen4MoeConfig
    _CONFIG_REGISTRY["qwen4_moe"] = Qwen4MoeConfig
    AutoConfig.register("qwen4_moe", Qwen4MoeConfig, exist_ok=True)

    # The language model already implements Qwen3.5's gated QKV, GDN and
    # MoE LoRA geometry. Expose it on the VLM wrapper for the adapter pool.
    Qwen4ExpForConditionalGeneration.supported_lora_modules = Qwen3_5ForConditionalGeneration.supported_lora_modules
    Qwen4ExpForConditionalGeneration.get_hidden_dim = Qwen3_5ForConditionalGeneration.get_hidden_dim

    # 2. QSA FP4 K/V fake-quantization for published qwen4_moe checkpoints
    orig_layer_init = Qwen4ExpAttentionDecoderLayer.__init__
    orig_prepare = Qwen4ExpAttentionDecoderLayer._prepare_qkv_gate

    @functools.wraps(orig_layer_init)
    def _patched_layer_init(self, config, *args, **kwargs):
        orig_layer_init(self, config, *args, **kwargs)
        self.qwen4_fp4_kv = getattr(config, "source_model_type", None) == "qwen4_moe"

    @functools.wraps(orig_prepare)
    def _patched_prepare(self, *args, **kwargs):
        q, k, v, gate = orig_prepare(self, *args, **kwargs)
        if self.qwen4_fp4_kv:
            freqs = _DUMMY_FREQS.setdefault(k.device, torch.empty((1, 1), dtype=torch.complex64, device=k.device))
            k = rope_tail_fake_quant_fp4(k.reshape(-1, self.head_dim), freqs, 0, compressed_kv=True).reshape_as(k)
            v = rope_tail_fake_quant_fp4(v.reshape(-1, self.head_dim), freqs, 0, compressed_kv=True).reshape_as(v)
        return q, k, v, gate

    Qwen4ExpAttentionDecoderLayer.__init__ = _patched_layer_init
    Qwen4ExpAttentionDecoderLayer._prepare_qkv_gate = _patched_prepare

    # 3. Forward pre-tokenized input_ids for Qwen4VLProcessor.
    # Preserve chat control-token boundaries when the processor expands vision pads.
    orig_combine = QwenVLImageProcessor.process_and_combine_mm_data_async

    @functools.wraps(orig_combine)
    async def _patched_combine(self, base_output, mm_tokens, **processor_kwargs):
        if type(self._processor).__name__ == "Qwen4VLProcessor" and isinstance(base_output.input_ids, list):
            processor_kwargs.setdefault("input_ids", base_output.input_ids)
        return await orig_combine(self, base_output, mm_tokens, **processor_kwargs)

    QwenVLImageProcessor.process_and_combine_mm_data_async = _patched_combine

    # 4. Preserve native chat-template IDs for Qwen4Tokenizer in OpenAI serving
    orig_chat_init = OpenAIServingChat.__init__
    orig_engine_prompt = OpenAIServingChat._engine_prompt

    @functools.wraps(orig_chat_init)
    def _patched_chat_init(self, *args, **kwargs):
        orig_chat_init(self, *args, **kwargs)
        if type(self.tokenizer_manager.tokenizer).__name__ == "Qwen4Tokenizer":
            self._qwen4_tokenizer = True
            self._prompt_text_round_trip_is_lossy = True
            self.template_manager._jinja_template_content_format = "openai"

    @functools.wraps(orig_engine_prompt)
    def _patched_engine_prompt(self, processed_messages, is_multimodal):
        if getattr(self, "_qwen4_tokenizer", False):
            if isinstance(processed_messages.prompt_ids, str):
                return "text", processed_messages.prompt_ids
            return "input_ids", processed_messages.prompt_ids
        return orig_engine_prompt(self, processed_messages, is_multimodal)

    OpenAIServingChat.__init__ = _patched_chat_init
    OpenAIServingChat._engine_prompt = _patched_engine_prompt
    qwen4_exp_cfg._relax_qwen4_patched = True
