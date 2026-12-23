# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU unit tests for Meta Muse Glimmer 1.0/1.5 integration in Relax."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from relax.engine.sft.dataset.chat_template import (
    _is_muse_glimmer_chat_template,
    _normalize_muse_glimmer_messages,
)
from relax.engine.sft.dataset.streaming import (
    _expand_loss_mask_via_alignment,
    _muse_glimmer_media_token_wrappers,
)
from relax.models.muse_glimmer.config import MuseGlimmerVisionConfig
from relax.models.muse_glimmer.flops import estimate_muse_glimmer_flops
from relax.models.muse_glimmer.model import (
    MuseGlimmerVisionRotaryEmbedding,
    bilinear_indices_and_weights,
)


def _make_muse_15_hf_config():
    from transformers.models.muse_glimmer.configuration_muse_glimmer import (
        MuseGlimmerConfig,
        MuseGlimmerTextConfig,
        MuseGlimmerVisionConfig,
    )

    text_layer_types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 13
    text_rope_theta = [500000.0, 500000.0, 500000.0, 0] * 13
    vision_layer_types = ["window_attention", "window_attention", "window_attention", "full_attention"] * 12 + [
        "window_attention",
        "full_attention",
    ]
    text_cfg = MuseGlimmerTextConfig(
        vocab_size=202048,
        hidden_size=6656,
        intermediate_size=19968,
        num_hidden_layers=52,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=1048576,
        sliding_window=2048,
        layer_types=text_layer_types,
        layer_rope_theta=text_rope_theta,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        qk_scale_factor=3.87,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
    )
    vision_cfg = MuseGlimmerVisionConfig(
        hidden_size=1536,
        intermediate_size=8960,
        num_hidden_layers=50,
        num_attention_heads=16,
        patch_size=14,
        patch_temporal=2,
        merge_size=2,
        pos_emb_height=32,
        pos_emb_width=32,
        max_position_embeddings=1024,
        layer_norm_eps=1e-5,
        hidden_act="gelu",
        layer_types=vision_layer_types,
    )
    vision_cfg.use_ij_pos_encoding = True
    vision_cfg.video_compression_ratio = 4
    return MuseGlimmerConfig(
        text_config=text_cfg,
        vision_config=vision_cfg,
        image_token_id=200092,
        video_token_id=200091,
        out_hidden_size=6144,
        projector_hidden_size=4096,
        projector_hidden_act="gelu",
        tie_word_embeddings=False,
    )


def test_bridge_config_roundtrip_preserves_muse_15_fields():
    from relax.models.muse_glimmer.bridge import MuseGlimmerBridge

    hf_cfg = _make_muse_15_hf_config()
    bridge = MuseGlimmerBridge()
    model_cfg = bridge.hf_config_to_model_config(hf_cfg)

    assert model_cfg.vision.use_ij_pos_encoding is True
    assert model_cfg.vision.video_compression_ratio == 4
    assert model_cfg.transformer.num_layers == 52
    assert model_cfg.transformer.num_query_groups == 2
    assert model_cfg.transformer.attention_output_gate is True
    assert model_cfg.transformer.qk_layernorm is True
    assert model_cfg.transformer.window_size == (2047, 0)
    assert sum(model_cfg.transformer.no_rope_freq) == 13
    assert sum(model_cfg.transformer.window_attn_skip_freq) == 39

    exported = bridge.megatron_to_hf_config(model_cfg)
    assert exported["vision_config"]["use_ij_pos_encoding"] is True
    assert exported["vision_config"]["video_compression_ratio"] == 4
    assert exported["text_config"]["sliding_window"] == 2048
    assert exported["text_config"]["final_logit_softcapping"] == pytest.approx(20.0)


def test_provider_bridge_and_runtime_guards():
    from relax.models.muse_glimmer.bridge import MuseGlimmerBridge

    hf_cfg = _make_muse_15_hf_config()
    bridge = MuseGlimmerBridge()
    provider = bridge.provider_bridge(SimpleNamespace(config=hf_cfg))
    assert provider.relax_is_multimodal is True
    assert "num_query_groups" in provider.relax_architecture_keys
    assert "window_size" in provider.relax_architecture_keys
    assert provider.vision.use_ij_pos_encoding is True

    args = SimpleNamespace(
        freeze_language_model=False,
        freeze_vision_model=True,
        freeze_vision_projection=False,
        recompute_granularity="full",
    )
    provider.tensor_model_parallel_size = 2
    provider.configure_runtime(args)
    assert provider.transformer_impl == "transformer_engine"
    assert provider.freeze_vision_model is True
    assert provider.recompute_vision_layers is False

    provider.tensor_model_parallel_size = 4
    with pytest.raises(ValueError, match="num_query_groups=2"):
        provider.configure_runtime(args)


def test_bilinear_pos_encoding_ij_vs_xy():
    grid_thw = torch.tensor([[1, 4, 8]], dtype=torch.long)
    idx_ij, w_ij = bilinear_indices_and_weights(grid_thw, 32, use_ij_pos_encoding=True)
    idx_xy, w_xy = bilinear_indices_and_weights(grid_thw, 32, use_ij_pos_encoding=False)
    assert idx_ij.shape == (4, 32)
    assert w_ij.shape == (4, 32)
    # Non-square grid must differ between 1.5 (ij) and 1.0 (xy) order.
    assert not torch.equal(idx_ij, idx_xy)
    # Swapping H and W on xy reproduces ij identically.
    idx_xy_swapped, w_xy_swapped = bilinear_indices_and_weights(
        torch.tensor([[1, 8, 4]], dtype=torch.long), 32, use_ij_pos_encoding=False
    )
    assert torch.equal(idx_ij, idx_xy_swapped)
    assert torch.allclose(w_ij, w_xy_swapped)


def test_vision_rope_keeps_fp32_inv_freq_after_bf16_cast():
    cfg = MuseGlimmerVisionConfig(hidden_size=128, num_attention_heads=4, use_ij_pos_encoding=True)
    rope = MuseGlimmerVisionRotaryEmbedding(cfg)
    rope.to(dtype=torch.bfloat16)
    assert rope.inv_freq.dtype == torch.float32


def test_atem_chat_template_normalization():
    assert _is_muse_glimmer_chat_template("<|start|>assistant to=self<|message|>")
    assert _is_muse_glimmer_chat_template("<atem:function_calls>")
    assert not _is_muse_glimmer_chat_template("<|im_start|>assistant\n")

    msgs = [
        {"role": "user", "content": "Find the text"},
        {
            "role": "assistant",
            "content": '<think>Need to zoom in.</think><tool_call>{"name":"crop","arguments":{"image":"img_1","x":10,"y":20,"width":30,"height":40}}</tool_call>',
        },
        {"role": "tool", "content": "<observation>Cropped ok</observation>"},
        {"role": "assistant", "content": "<think>Now I see it.</think><response>A</response>"},
    ]
    norm = _normalize_muse_glimmer_messages(msgs)
    assert norm[1]["reasoning_content"] == "Need to zoom in."
    assert norm[1]["content"] == ""
    assert norm[1]["tool_calls"] == [
        {
            "type": "function",
            "function": {"name": "crop", "arguments": {"image": "img_1", "x": 10, "y": 20, "width": 30, "height": 40}},
        }
    ]
    assert norm[2]["name"] == "crop"
    assert norm[3]["reasoning_content"] == "Now I see it."
    assert norm[3]["content"] == "<response>A</response>"


def test_muse_glimmer_media_token_wrapper_alignment():
    class DummyTok:
        unk_token_id = 0
        vocab = {"<|patch|>": 200092, "<|image_start|>": 200093, "<|image_end|>": 200094}

        def convert_tokens_to_ids(self, tok: str):
            return self.vocab.get(tok)

    tok = DummyTok()
    pad_ids = frozenset({200092})
    wrappers = _muse_glimmer_media_token_wrappers(tok, pad_ids)
    assert wrappers == {200092: (200093, 200094)}

    short_ids = torch.tensor([1, 200092, 2, 3, 4], dtype=torch.long)
    short_mask = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
    expanded_ids = torch.tensor([1, 200093, 200092, 200092, 200092, 200094, 2, 3, 4], dtype=torch.long)
    expanded_mask = _expand_loss_mask_via_alignment(
        short_ids=short_ids,
        short_mask=short_mask,
        expanded_ids=expanded_ids,
        pad_token_ids=pad_ids,
        media_token_wrappers=wrappers,
    )
    assert expanded_mask.tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1]


def test_muse_glimmer_flops_estimator():
    hf_cfg = _make_muse_15_hf_config()
    tflops_train = estimate_muse_glimmer_flops(hf_cfg, tokens_sum=4096, batch_seqlens=[4096], delta_time=1.0)
    tflops_fwd = estimate_muse_glimmer_flops(
        hf_cfg, tokens_sum=4096, batch_seqlens=[4096], delta_time=1.0, forward_only=True
    )
    assert tflops_train > 500.0
    assert math.isclose(tflops_train, 3.0 * tflops_fwd, rel_tol=1e-6)


def test_vision_rotary_inv_freq_exact_fp32_after_bf16_cast():
    import torch

    from relax.models.muse_glimmer.config import MuseGlimmerVisionConfig
    from relax.models.muse_glimmer.model import MuseGlimmerVisionRotaryEmbedding

    rotary = MuseGlimmerVisionRotaryEmbedding(MuseGlimmerVisionConfig())
    orig = rotary.inv_freq.clone()
    rotary.to(dtype=torch.bfloat16)
    assert rotary.inv_freq.dtype == torch.float32
    assert torch.equal(orig, rotary.inv_freq)


def test_provider_uneven_pp_layout_and_pipeline_dtype():
    import torch

    from relax.models.muse_glimmer.provider import MuseGlimmerModelProvider, _format_hybrid_pp_pattern

    assert _format_hybrid_pp_pattern("*" * 52, 2, 23, 29) == "*" * 23 + "|" + "*" * 29
    assert (
        _format_hybrid_pp_pattern("*" * 52, 4, 10, 14) == "*" * 10 + "|" + "*" * 14 + "|" + "*" * 14 + "|" + "*" * 14
    )

    provider = MuseGlimmerModelProvider(
        num_layers=52,
        hidden_size=256,
        ffn_hidden_size=512,
        num_attention_heads=4,
        num_query_groups=2,
        pipeline_model_parallel_size=2,
        num_layers_in_first_pipeline_stage=23,
        num_layers_in_last_pipeline_stage=29,
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    provider.finalize()
    assert provider.pipeline_dtype == torch.bfloat16
    assert provider.hybrid_layer_pattern == "*" * 23 + "|" + "*" * 29
    assert provider.num_layers_in_first_pipeline_stage is None
    assert provider.num_layers_in_last_pipeline_stage is None
    mc = provider.to_model_config()
    assert mc.transformer.pipeline_dtype == torch.bfloat16
    assert mc.hybrid_layer_pattern == "*" * 23 + "|" + "*" * 29


def test_muse_glimmer_video_alignment_with_timestamps():
    from relax.engine.sft.dataset.streaming import (
        _expand_loss_mask_via_alignment,
        _muse_glimmer_media_token_wrappers,
    )

    class _DummyTok:
        unk_token_id = 0
        _map = {
            "<|patch|>": 200080,
            "<|image_start|>": 200084,
            "<|image_end|>": 200085,
            "<|video|>": 200091,
            "<|vid_start|>": 200082,
            "<|vid_end|>": 200083,
        }

        def convert_tokens_to_ids(self, tok: str):
            return self._map.get(tok, 0)

    pad_ids = frozenset({200080, 200091})
    wrappers = _muse_glimmer_media_token_wrappers(_DummyTok(), pad_ids)
    assert wrappers == {200080: (200084, 200085), 200091: (200082, 200083)}

    # short: [10, <|video|>, 20, 30, 40]  (mask: [0, 0, 0, 1, 1])
    short_ids = torch.tensor([10, 200091, 20, 30, 40])
    short_mask = torch.tensor([0, 0, 0, 1, 1])
    # expanded: [10, <|vid_start|>, 2256, 28, <|video|>, <|video|>, 2256, 29, <|video|>, <|vid_end|>, 20, 30, 40]
    expanded_ids = torch.tensor([10, 200082, 2256, 28, 200091, 200091, 2256, 29, 200091, 200083, 20, 30, 40])
    mask = _expand_loss_mask_via_alignment(
        short_ids=short_ids,
        short_mask=short_mask,
        expanded_ids=expanded_ids,
        pad_token_ids=pad_ids,
        media_token_wrappers=wrappers,
    )
    assert mask.tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
