# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU unit tests for Meta Muse Glimmer 1.0/1.5 integration in Relax."""

from __future__ import annotations

import math
from pathlib import Path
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
    # Hand-calculated first patch (h_grid[0]=3.5, w_grid[0]=1.5) on side=32:
    # ij top-left = 3 * 32 + 1 = 97; xy top-left = 1 * 32 + 3 = 35.
    assert idx_ij[0, 0].item() == 97
    assert idx_xy[0, 0].item() == 35
    # Non-square grid must differ between 1.5 (ij) and 1.0 (xy) order.
    assert not torch.equal(idx_ij, idx_xy)
    # Swapping H and W on xy reproduces ij identically.
    idx_xy_swapped, w_xy_swapped = bilinear_indices_and_weights(
        torch.tensor([[1, 8, 4]], dtype=torch.long), 32, use_ij_pos_encoding=False
    )
    assert torch.equal(idx_ij, idx_xy_swapped)
    assert torch.allclose(w_ij, w_xy_swapped)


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
        chat_template = "<|start|>assistant to=self<|message|>"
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
    tflops_frozen = estimate_muse_glimmer_flops(
        hf_cfg, tokens_sum=4096, batch_seqlens=[4096], delta_time=1.0, freeze_language_model=True
    )
    # Exact hand calculation for _make_muse_15_hf_config (52L = 39 SWA + 13 full, H=6656, I=19968, V=202048)
    tc = hf_cfg.text_config
    q_dim, kv_dim = tc.num_attention_heads * tc.head_dim, tc.num_key_value_heads * tc.head_dim
    layer_params = tc.hidden_size * (3 * q_dim + 2 * kv_dim + 3 * tc.intermediate_size)
    dense = 6 * 4096 * (tc.num_hidden_layers * layer_params + tc.hidden_size * tc.vocab_size)
    swa_pairs = 2048 * 2048 + (4096 - 2048) * 2 * 2048
    attn = 6 * q_dim * (13 * 4096 * 4096 + 39 * swa_pairs)
    expected_tflops = (dense + attn) / 1e12
    assert math.isclose(tflops_train, expected_tflops, rel_tol=1e-9)
    assert math.isclose(tflops_train, 3.0 * tflops_fwd, rel_tol=1e-9)
    assert math.isclose(tflops_frozen, tflops_fwd, rel_tol=1e-9)

    # Selective lm_head_tokens reduces LM-head FLOPs and head_dim=None falls back cleanly.
    tflops_sel = estimate_muse_glimmer_flops(
        hf_cfg, tokens_sum=4096, batch_seqlens=[4096], delta_time=1.0, lm_head_tokens=256
    )
    assert tflops_sel < tflops_train
    cfg_no_hd = SimpleNamespace(
        hidden_size=tc.hidden_size,
        intermediate_size=tc.intermediate_size,
        num_hidden_layers=tc.num_hidden_layers,
        num_attention_heads=tc.num_attention_heads,
        num_key_value_heads=tc.num_key_value_heads,
        head_dim=None,
        vocab_size=tc.vocab_size,
        sliding_window=tc.sliding_window,
        layer_types=tc.layer_types,
    )
    assert estimate_muse_glimmer_flops(cfg_no_hd, tokens_sum=1024, batch_seqlens=[1024], delta_time=1.0) > 0.0


def test_vision_rotary_inv_freq_exact_fp32_after_bf16_cast():
    import torch

    rotary = MuseGlimmerVisionRotaryEmbedding(MuseGlimmerVisionConfig(use_ij_pos_encoding=True))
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
        chat_template = "<|start|>assistant to=self<|message|>"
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
    assert wrappers == {200080: (200084, 200085), 200091: (200082, 200083, True)}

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


def test_flops_counter_independent_of_megatron_bridge():
    """FlopsCounter must import cleanly without Megatron-Bridge installed."""
    import subprocess
    import sys

    code = (
        "import sys; "
        "sys.modules['megatron'] = None; "
        "sys.modules['megatron.bridge'] = None; "
        "from relax.utils.training.flops_counter import FlopsCounter; "
        "from relax.utils.training.muse_glimmer_flops import estimate_muse_glimmer_flops; "
        "assert FlopsCounter is not None and callable(estimate_muse_glimmer_flops)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_weight_update_recognizes_muse_vision_modules():
    """Megatron weight-update gather must treat Muse vision modules as non-TP multimodal."""
    src_common = Path("relax/backends/megatron/weight_update/common.py").read_text()
    for part in ('".vision_tower."', '".vision_adapter."', '".vision_projection."'):
        assert part in src_common


def test_muse_glimmer_vision_attention_precomputed_max_seqlen():
    """MuseGlimmerVisionModel._forward_chunk precomputes max_seqlen once outside the layer loop."""
    src_model = Path("relax/models/muse_glimmer/model.py").read_text()
    assert "full_max_seqlen = int((full_cu_seqlens_cpu[1:] - full_cu_seqlens_cpu[:-1]).max().item())" in src_model
    assert (
        "window_max_seqlen = int((window_cu_seqlens_cpu[1:] - window_cu_seqlens_cpu[:-1]).max().item())" in src_model
    )
    assert "max_seqlen: int | None = None" in src_model


def test_atem_chat_template_normalization_multimodal_list_content():
    """Multimodal list[dict] assistant content must still extract <think> and <tool_call>."""
    msgs = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Inspect"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": '<think>Zoom in.</think><tool_call>{"name":"crop","arguments":{"x":1}}</tool_call>',
                }
            ],
        },
        {"role": "tool", "content": [{"type": "image"}, {"type": "text", "text": "ok"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "<think>Done.</think><response>B</response>"}]},
    ]
    norm = _normalize_muse_glimmer_messages(msgs)
    assert norm[1]["reasoning_content"] == "Zoom in."
    assert norm[1]["tool_calls"] == [{"type": "function", "function": {"name": "crop", "arguments": {"x": 1}}}]
    assert norm[2]["name"] == "crop"
    assert norm[3]["reasoning_content"] == "Done."
    assert norm[3]["content"] == [{"type": "text", "text": "<response>B</response>"}]


def test_muse_glimmer_media_wrappers_gated_by_chat_template():
    class _NonMuseTok:
        chat_template = "<|im_start|>user\n"
        unk_token_id = 0

        def convert_tokens_to_ids(self, tok: str):
            return {"<|patch|>": 10, "<|image_start|>": 11, "<|image_end|>": 12}.get(tok)

    assert _muse_glimmer_media_token_wrappers(_NonMuseTok(), frozenset({10})) == {}


def test_opensearch_extract_calls_rejects_malformed_atem_and_to_tool_call():
    import importlib.util

    spec = importlib.util.spec_from_file_location("osvl_common", "examples/opensearch_vl/tools/common.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Valid ATEM call succeeds
    ok = mod.extract_calls(
        '<atem:function_calls><atem:invoke name="crop"><atem:parameter name="x">5</atem:parameter></atem:invoke></atem:function_calls>'
    )
    assert ok == [{"name": "crop", "arguments": {"x": 5}}]

    # Malformed / unclosed ATEM raises ValueError instead of silently returning []
    with pytest.raises(ValueError, match="ATEM"):
        mod.extract_calls('<atem:function_calls><atem:invoke name="crop"><response>A</response>')

    # Malformed assistant to=tool_call raises ValueError
    with pytest.raises(ValueError):
        mod.extract_calls("<|start|>assistant to=tool_call<|message|>not-json<response>A</response>")
