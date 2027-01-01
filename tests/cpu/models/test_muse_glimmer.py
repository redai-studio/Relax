# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU unit tests for Meta Muse Glimmer 1.0/1.5 integration in Relax."""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.engine.sft.dataset.streaming import _expand_loss_mask_via_alignment
from relax.models.muse_glimmer.config import MuseGlimmerVisionConfig
from relax.models.muse_glimmer.flops import estimate_muse_glimmer_flops
from relax.models.muse_glimmer.model import (
    MuseGlimmerVisionRotaryEmbedding,
    bilinear_indices_and_weights,
)
from relax.utils.data.muse_glimmer import (
    extract_muse_user_response,
    is_muse_glimmer_chat_template,
    muse_glimmer_media_token_wrappers,
    muse_openr1mm_reward_func,
    normalize_muse_glimmer_messages,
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
    import torch.nn.functional as F

    grid_thw = torch.tensor([[1, 4, 8]], dtype=torch.long)
    idx_ij, w_ij = bilinear_indices_and_weights(grid_thw, 32, use_ij_pos_encoding=True)
    idx_xy, w_xy = bilinear_indices_and_weights(grid_thw, 32, use_ij_pos_encoding=False)
    assert idx_ij.shape == (4, 32)
    assert w_ij.shape == (4, 32)
    # Hand-calculated first patch (h_grid[0]=3.5, w_grid[0]=1.5) on side=32:
    # ij top-left = 3 * 32 + 1 = 97; xy top-left = 1 * 32 + 3 = 35.
    assert idx_ij[0, 0].item() == 97
    assert idx_xy[0, 0].item() == 35

    # Non-square grid exceeding table size (16x64 on 32x32) must match F.grid_sample zero-padding.
    # For an all-ones table, h_grid[0]=0.5 (in-bounds) and w_grid[0]=-0.25 (zero-padded left),
    # yielding exact weight sum 0.75 at patch 0 (not 1.0 as border padding would give).
    ones_table = torch.ones((32 * 32, 4), dtype=torch.float32)
    oversize_grid = torch.tensor([[1, 16, 64]], dtype=torch.long)
    idx_os, w_os = bilinear_indices_and_weights(oversize_grid, 32, use_ij_pos_encoding=True, device="cpu")
    out = (ones_table[idx_os] * w_os[:, :, None]).sum(dim=0)
    assert torch.allclose(out[0], torch.full((4,), 0.75))

    # Independent cross-check against torch.nn.functional.grid_sample(padding_mode="zeros")
    rand_table = torch.randn((32 * 32, 6), dtype=torch.float32)
    table_4d = rand_table.view(32, 32, 6).permute(2, 0, 1).unsqueeze(0)
    h_coords = torch.linspace(-1 + 1 / 16, 1 - 1 / 16, 16)
    w_coords = torch.linspace(-1 + 1 / 64, 1 - 1 / 64, 64)
    yy, xx = torch.meshgrid(h_coords, w_coords, indexing="ij")
    sample_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0)
    ref = F.grid_sample(table_4d, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    ref = ref.squeeze(0).permute(1, 2, 0).reshape(-1, 6)
    got = (rand_table[idx_os] * w_os[:, :, None]).sum(dim=0)
    assert torch.allclose(got, ref, atol=1e-5)

    # Passing Python sequence grid metadata with explicit device avoids Tensor.tolist() on GPU tensors
    idx_seq, w_seq = bilinear_indices_and_weights([[1, 16, 64]], 32, use_ij_pos_encoding=True, device="cpu")
    assert torch.equal(idx_seq, idx_os)
    assert torch.allclose(w_seq, w_os)
    # Non-square grid must differ between 1.5 (ij) and 1.0 (xy) order.
    assert not torch.equal(idx_ij, idx_xy)
    # Swapping H and W on xy reproduces ij identically.
    idx_xy_swapped, w_xy_swapped = bilinear_indices_and_weights(
        torch.tensor([[1, 8, 4]], dtype=torch.long), 32, use_ij_pos_encoding=False
    )
    assert torch.equal(idx_ij, idx_xy_swapped)
    assert torch.allclose(w_ij, w_xy_swapped)


def test_atem_chat_template_normalization():
    assert is_muse_glimmer_chat_template("<|start|>assistant to=self<|message|>")
    assert is_muse_glimmer_chat_template("<atem:function_calls>")
    assert not is_muse_glimmer_chat_template("<|im_start|>assistant\n")

    msgs = [
        {"role": "user", "content": "Find the text"},
        {
            "role": "assistant",
            "content": (
                '<think>Need to zoom in.</think><tool_call>{"name":"crop","arguments":'
                '{"image":"img_1","x":10,"y":20,"width":30,"height":40}}</tool_call>'
            ),
        },
        {"role": "tool", "content": "<observation>Cropped ok</observation>"},
        {"role": "assistant", "content": "<think>Now I see it.</think><response>A</response>"},
    ]
    norm = normalize_muse_glimmer_messages(msgs)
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
    wrappers = muse_glimmer_media_token_wrappers(tok, pad_ids)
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
    from relax.engine.sft.dataset.streaming import _expand_loss_mask_via_alignment
    from relax.utils.data.muse_glimmer import muse_glimmer_media_token_wrappers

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
    wrappers = muse_glimmer_media_token_wrappers(_DummyTok(), pad_ids)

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
    """FlopsCounter must auto-register Muse FLOPs via assets.py without Megatron-Bridge installed."""
    import subprocess
    import sys

    code = (
        "import sys; "
        "sys.modules['megatron'] = None; "
        "sys.modules['megatron.bridge'] = None; "
        "from relax.utils.training.flops_counter import _ESTIMATE_FUNC, FlopsCounter; "
        "from relax.models.muse_glimmer.flops import estimate_flops, estimate_muse_glimmer_flops; "
        "assert FlopsCounter is not None and callable(estimate_muse_glimmer_flops); "
        "from relax.utils.model_assets import get_model_assets; "
        "assert _ESTIMATE_FUNC['muse_glimmer'].__name__ == estimate_flops.__name__; "
        "assert _ESTIMATE_FUNC['muse_glimmer_text'].__name__ == estimate_flops.__name__; "
        "assert get_model_assets('muse_glimmer').REQUIRES_BRIDGE_WEIGHT_SYNC is True"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_weight_update_recognizes_muse_vision_modules(monkeypatch):
    """Megatron weight-update gather accepts Muse vision parameters lacking TP metadata."""
    from relax.backends.megatron.weight_update import common as wu_common

    monkeypatch.setattr(wu_common, "fsdp_gather_local_param", lambda param, _name: param)
    monkeypatch.setattr(wu_common, "is_mindspeed_ple_table", lambda _name: False)

    named_params = [
        ("module.vision_tower.patch_embedder.weight", torch.nn.Parameter(torch.randn(4, 4))),
        ("module.vision_adapter.fc1.weight", torch.nn.Parameter(torch.randn(4, 4))),
        ("module.vision_projection.weight", torch.nn.Parameter(torch.randn(4, 4))),
    ]
    gathered = wu_common._gather_tp_weights(named_params, split_sizes={}, async_op=False)
    assert len(gathered) == len(named_params)
    for out_t, (_, src_p) in zip(gathered, named_params, strict=True):
        assert torch.equal(out_t, src_p)


def test_muse_glimmer_vision_attention_precomputed_max_seqlen():
    """MuseGlimmerVisionModel._forward_chunk passes precomputed integer max_seqlen to each layer."""
    from types import SimpleNamespace

    from relax.models.muse_glimmer.config import MuseGlimmerVisionConfig
    from relax.models.muse_glimmer.model import MuseGlimmerVisionModel

    vcfg = MuseGlimmerVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        patch_size=2,
        patch_temporal=1,
        merge_size=2,
        pos_emb_height=4,
        pos_emb_width=4,
        max_position_embeddings=16,
        layer_types=["window_attention", "full_attention"],
        use_ij_pos_encoding=True,
    )
    tcfg = SimpleNamespace(
        params_dtype=torch.float32,
        perform_initialization=False,
        use_cpu_initialization=True,
        init_method=lambda w: w,
    )
    model = MuseGlimmerVisionModel(vcfg, tcfg)

    seen_max_seqlens: list[tuple[int, int | None]] = []

    # Keep test strictly CPU-compatible when TransformerEngine ops are present.
    model.ln_pre = torch.nn.Identity()
    model.ln_post = torch.nn.Identity()

    def _make_spy(idx: int):
        def _spy(hidden_states, cu_seqlens, position_embeddings, max_seqlen=None):
            seen_max_seqlens.append((idx, max_seqlen))
            return hidden_states

        return _spy

    for idx, layer in enumerate(model.layers):
        layer.forward = _make_spy(idx)

    pixel_values = torch.randn(16, 3 * 2 * 2)
    grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)
    out = model(pixel_values, grid_thw)
    assert out.shape == (4, 64)
    assert seen_max_seqlens == [(0, 16), (1, 16)]
    assert all(isinstance(ms, int) for _, ms in seen_max_seqlens)


def test_shard_p2p_rejects_muse_offset_norms_and_maps_output_gate():
    """Shard P2P keeps Muse offset RMSNorms on native load_weights (+1.0) and maps self_attn.gate_proj."""
    from relax.backends.sglang.tp_shard_adapters import needs_native_refresh, target_parameter

    class _DummyMapper:
        def apply_list(self, names):
            out = []
            for n in names:
                if n.startswith("model.language_model."):
                    n = "model." + n[len("model.language_model.") :]
                elif n.startswith("model.vision_"):
                    n = "vision_" + n[len("model.vision_") :]
                for a, b in (
                    ("post_attention_layernorm", "post_attn_norm"),
                    ("pre_feedforward_layernorm", "post_attention_layernorm"),
                    ("post_feedforward_layernorm", "post_ffn_norm"),
                    ("self_attn.gate_proj", "self_attn.output_gate_proj"),
                ):
                    if a in n:
                        n = n.replace(a, b, 1)
                        break
                out.append(n)
            return out

    class _DummyNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(8))

    class _DummyAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_gate_proj = torch.nn.Linear(8, 8, bias=False)
            self.output_gate_proj.weight.output_dim = 0
            self.output_gate_proj.quant_method = object()
            self.o_proj = torch.nn.Linear(8, 8, bias=False)

    class _DummyMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.nn.Linear(8, 16, bias=False)

    class _DummyLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = _DummyNorm()
            self.post_attn_norm = _DummyNorm()
            self.post_attention_layernorm = _DummyNorm()
            self.post_ffn_norm = _DummyNorm()
            self.self_attn = _DummyAttn()
            self.mlp = _DummyMLP()

    class _DummyInner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_DummyLayer()])
            self.norm = _DummyNorm()

    MuseGlimmerForConditionalGeneration = type(
        "MuseGlimmerForConditionalGeneration",
        (torch.nn.Module,),
        {
            "__module__": "sglang.srt.models.muse_glimmer",
            "hf_to_sglang_mapper": _DummyMapper(),
            "packed_modules_mapping": {"gate_up_proj": ["gate_proj", "up_proj"]},
        },
    )

    model = MuseGlimmerForConditionalGeneration()
    torch.nn.Module.__init__(model)
    model.model = _DummyInner()
    model.checkpoint_norms_are_absolute = False

    for hf_norm in (
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.0.post_attention_layernorm.weight",
        "model.language_model.layers.0.pre_feedforward_layernorm.weight",
        "model.language_model.layers.0.post_feedforward_layernorm.weight",
    ):
        assert target_parameter(model, hf_norm) is None

    assert target_parameter(model, "model.language_model.norm.weight") == ("model.norm.weight", None)
    assert target_parameter(model, "model.language_model.layers.0.self_attn.gate_proj.weight") == (
        "model.layers.0.self_attn.output_gate_proj.weight",
        None,
    )
    assert target_parameter(model, "model.language_model.layers.0.mlp.gate_proj.weight") == (
        "model.layers.0.mlp.gate_up_proj.weight",
        0,
    )

    model.checkpoint_norms_are_absolute = True
    assert target_parameter(model, "model.language_model.layers.0.input_layernorm.weight") == (
        "model.layers.0.input_layernorm.weight",
        None,
    )
    assert needs_native_refresh(model) is True


def test_muse_glimmer_flops_accounts_for_vision_and_frozen_decoder_backward():
    """Exact hand-calculated FLOPs checks for 2D-windowed ViT, multi-frame video, and frozen-decoder backward."""
    from types import SimpleNamespace

    from relax.models.muse_glimmer.flops import estimate_muse_glimmer_flops

    cfg = SimpleNamespace(
        text_config=SimpleNamespace(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=256,
            sliding_window=32,
            layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        ),
        vision_config=SimpleNamespace(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            patch_size=14,
            patch_temporal=1,
            num_channels=3,
            merge_size=2,
            pos_emb_height=32,
            pos_emb_width=32,
            layer_types=["window_attention", "full_attention"],
        ),
        projector_hidden_size=64,
    )

    def _expected_decoder_flops(linear_passes: int, attn_passes: int) -> int:
        # q_dim=64, kv_dim=32 => attn_proj=64*(128+64+64)=16384; mlp=3*64*128=24576; per_layer=40960
        backbone = linear_passes * 2 * 128 * 4 * 40960
        lm_head = linear_passes * 2 * 128 * 64 * 256
        # seq=128, swa=32 => full_pairs=16384, swa_pairs=32*32 + 96*64 = 7168
        attn = attn_passes * 2 * 64 * (1 * 16384 + 3 * 7168)
        return backbone + lm_head + attn

    def _expected_vision_flops(patches: int, merged: int, full_pairs: int, win_pairs: int, tb: bool, pb: bool) -> int:
        patch_emb = 2 * patches * 3 * 1 * (14**2) * 32
        tower_lin = 2 * patches * 2 * (4 * 32 * 32 + 2 * 32 * 64)
        tower_attn = 4 * 32 * (1 * full_pairs + 1 * win_pairs)
        tower = (1 + int(tb)) * patch_emb + (1 + 2 * int(tb)) * tower_lin + (3 if tb else 1) * tower_attn
        proj_in = 2 * merged * (32 * 4) * 64
        proj_rest = 2 * merged * (64 * 64 + 64 * 64)
        return tower + (1 + int(tb) + int(pb)) * proj_in + (1 + int(tb or pb) + int(pb)) * proj_rest

    # 1. [1, 32, 32] image: single 32x32 window => win_pairs == full_pairs == 1024^2 = 1,048,576
    img32 = estimate_muse_glimmer_flops(
        cfg, 128, [128], 1.0, freeze_vision_model=True, freeze_vision_projection=True, image_grid_thw=[[1, 32, 32]]
    )
    exp_img32 = (
        _expected_decoder_flops(3, 3) + _expected_vision_flops(1024, 256, 1024**2, 1024**2, False, False)
    ) / 1e12
    assert img32 == pytest.approx(exp_img32, rel=1e-12)

    # 2. [1, 40, 40] image: 2D tiling into (32x32, 32x8, 8x32, 8x8) => win_pairs = 1,183,744
    img40 = estimate_muse_glimmer_flops(cfg, 128, [128], 1.0, forward_only=True, image_grid_thw=[[1, 40, 40]])
    exp_win40 = 1024**2 + 256**2 + 256**2 + 64**2
    assert exp_win40 == 1_183_744
    exp_img40 = (
        _expected_decoder_flops(1, 1) + _expected_vision_flops(1600, 400, 1600**2, exp_win40, False, False)
    ) / 1e12
    assert img40 == pytest.approx(exp_img40, rel=1e-12)

    # 3. [2, 16, 16] multi-frame video: per-frame attention => 2 * 256^2 = 131,072 (NOT 512^2)
    vid_fwd = estimate_muse_glimmer_flops(cfg, 128, [128], 1.0, forward_only=True, image_grid_thw=[[2, 16, 16]])
    exp_vid_fwd = (
        _expected_decoder_flops(1, 1) + _expected_vision_flops(512, 128, 2 * 256**2, 2 * 256**2, False, False)
    ) / 1e12
    assert vid_fwd == pytest.approx(exp_vid_fwd, rel=1e-12)

    # 4. Frozen decoder + trainable ViT/projector: exact delta = decoder dX backward + vision/projector backward
    frozen_llm_train_vit = estimate_muse_glimmer_flops(
        cfg,
        128,
        [128],
        1.0,
        freeze_language_model=True,
        freeze_vision_model=False,
        freeze_vision_projection=False,
        image_grid_thw=[[2, 16, 16]],
    )
    exp_frozen_llm = (
        _expected_decoder_flops(2, 3) + _expected_vision_flops(512, 128, 2 * 256**2, 2 * 256**2, True, True)
    ) / 1e12
    assert frozen_llm_train_vit == pytest.approx(exp_frozen_llm, rel=1e-12)
    assert (frozen_llm_train_vit - vid_fwd) == pytest.approx(exp_frozen_llm - exp_vid_fwd, rel=1e-12)


def test_muse_glimmer_provider_finalize_runs_transformer_finalize():
    """MuseGlimmerModelProvider.finalize() invokes TransformerConfig.finalize (not ModelProviderMixin pass)."""
    from relax.models.muse_glimmer.provider import MuseGlimmerModelProvider

    provider = MuseGlimmerModelProvider(
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=16,
        ffn_hidden_size=128,
        hybrid_layer_pattern="SSSF",
        tensor_model_parallel_size=1,
        sequence_parallel=True,
    )
    provider.finalize()
    assert provider.sequence_parallel is False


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
    norm = normalize_muse_glimmer_messages(msgs)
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

    assert muse_glimmer_media_token_wrappers(_NonMuseTok(), frozenset({10})) == {}


def test_opensearch_extract_calls_rejects_malformed_atem_and_to_tool_call():
    import importlib.util

    spec = importlib.util.spec_from_file_location("osvl_common", "examples/opensearch_vl/tools/common.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Valid ATEM call succeeds
    ok = mod.extract_calls(
        '<atem:function_calls><atem:invoke name="crop">'
        '<atem:parameter name="x">5</atem:parameter></atem:invoke></atem:function_calls>'
    )
    assert ok == [{"name": "crop", "arguments": {"x": 5}}]

    # Malformed / unclosed ATEM raises ValueError instead of silently returning []
    with pytest.raises(ValueError, match="ATEM"):
        mod.extract_calls('<atem:function_calls><atem:invoke name="crop"><response>A</response>')

    # Valid assistant to=tool_call with trailing whitespace before <|end|> succeeds
    ok_ws = mod.extract_calls('<|start|>assistant to=tool_call<|message|>{"name":"crop","arguments":{"x":1}}\n<|end|>')
    assert ok_ws == [{"name": "crop", "arguments": {"x": 1}}]

    # Unclosed <atem:parameter> or </atem:function_calls> raises ValueError
    with pytest.raises(ValueError, match="ATEM"):
        mod.extract_calls(
            '<atem:function_calls><atem:invoke name="crop">'
            '<atem:parameter name="x">5</atem:invoke></atem:function_calls>'
        )
    with pytest.raises(ValueError, match="ATEM"):
        mod.extract_calls(
            '<atem:function_calls><atem:invoke name="crop"><atem:parameter name="x">5</atem:parameter></atem:invoke>'
        )

    # Malformed assistant to=tool_call raises ValueError
    with pytest.raises(ValueError):
        mod.extract_calls("<|start|>assistant to=tool_call<|message|>not-json<response>A</response>")


def test_sglang_rollout_sanitizes_processor_media_tokens():
    """Check rollout sanitization for Muse processor IDs, text-only models, empty responses, and multi-EOS lists."""
    from types import SimpleNamespace

    from relax.engine.rollout.sglang_rollout import (
        _collect_media_token_ids,
        _resolve_pad_token_id,
        _sanitize_response_media_tokens,
    )

    # 1. Muse-Glimmer processor-only media IDs
    tok = SimpleNamespace(pad_token_id=200018, eos_token_id=200001, unk_token_id=0)
    proc = SimpleNamespace(image_token_id=200092, video_token_id=200091, tokenizer=tok)
    tokens = [10, 200092, 20, 200091, 30]
    _sanitize_response_media_tokens(tokens, tok, proc)
    assert tokens == [10, 200018, 20, 200018, 30]
    collected = _collect_media_token_ids(proc, tok)
    assert collected["image_token_id"] == {200092}
    assert collected["video_token_id"] == {200091}

    # 2. Pure text model (processor=None, no image_token_id) must NOT raise
    text_tok = SimpleNamespace(pad_token_id=0, eos_token_id=2, unk_token_id=3)
    text_tokens = [10, 20, 30]
    _sanitize_response_media_tokens(text_tokens, text_tok, None)
    assert text_tokens == [10, 20, 30]

    # 3. Empty response is a safe no-op even on text-only tokenizer
    empty_tokens: list[int] = []
    _sanitize_response_media_tokens(empty_tokens, text_tok, None)
    assert empty_tokens == []

    # 4. Multi-EOS list fallback selects the first valid integer (never inserts a list)
    multi_eos_tok = SimpleNamespace(pad_token_id=None, eos_token_id=[200001, 200007], unk_token_id=0)
    assert _resolve_pad_token_id(multi_eos_tok) == 200001
    tokens_multi = [10, 200092, 30]
    _sanitize_response_media_tokens(tokens_multi, multi_eos_tok, proc)
    assert tokens_multi == [10, 200001, 30]


def test_sglang_rollout_aborts_training_on_sampled_media_token_to_preserve_logprobs(monkeypatch):
    """Training rollout must abort on sampled processor media tokens instead of mutating tokens with stale logprobs."""
    import asyncio
    from contextlib import ExitStack
    from types import SimpleNamespace

    from relax.engine.rollout import sglang_rollout
    from relax.utils.types import Sample

    tok = SimpleNamespace(
        pad_token_id=200018,
        eos_token_id=200001,
        unk_token_id=0,
        encode=lambda text, add_special_tokens=False: [1, 2],
        convert_tokens_to_ids=lambda token: 200092 if token == "<|patch|>" else 0,
    )
    proc = SimpleNamespace(image_token="<|patch|>", image_token_id=200092, video_token_id=200091, tokenizer=tok)

    fake_state = SimpleNamespace(
        tokenizer=tok,
        processor=proc,
        opd_manager=None,
        partial_genrm=None,
    )
    fake_output = {
        "text": "oops<|patch|>end",
        "meta_info": {
            "output_token_logprobs": [(-0.1, 10), (-0.5, 200092), (-0.2, 20)],
            "finish_reason": {"type": "stop"},
        },
    }

    async def _fake_post(*_args, **_kwargs):
        return fake_output

    discarded_calls: list[tuple[dict, bool]] = []
    orig_register = sglang_rollout.replay_data_manager.register_producer

    class _SpyProducer:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def discard_response(self, meta, *, evaluation=False):
            discarded_calls.append((meta, evaluation))
            return self._inner.discard_response(meta, evaluation=evaluation)

    def _spy_register(kinds):
        return _SpyProducer(orig_register(kinds))

    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: fake_state)
    monkeypatch.setattr(sglang_rollout, "_post_generation", _fake_post)
    monkeypatch.setattr(sglang_rollout, "router_routing_policies", lambda _args: set())
    monkeypatch.setattr(sglang_rollout.replay_data_manager, "register_producer", _spy_register)

    args = SimpleNamespace(
        ci_test=False,
        advantage_estimator="grpo",
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        partial_rollout=False,
        mask_offpolicy_in_partial_rollout=False,
        use_rollout_indexer_replay=False,
        use_rollout_routing_replay=False,
        use_rollout_sampling_replay=False,
        use_opd=False,
        opd_type=None,
        score_centering=False,
        multimodal_keys=None,
        lora_adapter_mode=None,
        lora_rank=0,
        rollout_top_k=0,
        rollout_top_logprobs_num=0,
        sglang_speculative_algorithm=None,
        use_tis=True,
        rollout_stop_token_ids=None,
        rollout_max_response_len=16,
        rollout_max_context_len=128,
    )

    # 1. Training rollout aborts cleanly without appending corrupted tokens or misaligned logprobs
    train_sample = Sample(prompt="hello", prompt_token_ids=[1, 2], tokens=[1, 2], rollout_tokens=[1, 2])
    with ExitStack() as scope:
        res_train = asyncio.run(
            sglang_rollout._generate(
                args, train_sample, {"max_new_tokens": 16}, evaluation=False, response_scope=scope
            )
        )
    assert res_train.status == Sample.Status.ABORTED
    assert res_train.tokens == [1, 2]
    assert res_train.rollout_log_probs is None
    assert res_train.response_length == 0
    assert not res_train.rollout_replay_refs
    assert discarded_calls == [(fake_output["meta_info"], False)]

    # 2. Evaluation rollout still sanitizes stray media placeholder safely
    eval_sample = Sample(prompt="hello", prompt_token_ids=[1, 2], tokens=[1, 2], rollout_tokens=[1, 2])
    with ExitStack() as scope:
        res_eval = asyncio.run(
            sglang_rollout._generate(args, eval_sample, {"max_new_tokens": 16}, evaluation=True, response_scope=scope)
        )
    assert res_eval.status == Sample.Status.COMPLETED
    assert res_eval.tokens == [1, 2, 10, 200018, 20]


def test_adapt_vision_encoder_layers_fail_fast():
    """Vision layer adaptation must fail fast on unknown upstream layer types or count mismatch."""
    from types import SimpleNamespace

    from relax.models.muse_glimmer.model import _adapt_vision_encoder_layers

    cfg = SimpleNamespace(layer_types=["full_attention", "window_attention"])
    with pytest.raises(ValueError, match="Expected 2"):
        _adapt_vision_encoder_layers(torch.nn.ModuleList([torch.nn.Identity()]), cfg)
    with pytest.raises(TypeError, match="Unsupported upstream Muse vision encoder layer"):
        _adapt_vision_encoder_layers(torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()]), cfg)


def test_openr1mm_reward_extracts_muse_user_channel():
    """Muse custom-rm OpenR1-MM adapter parses recipient channels strictly without modifying core openr1mm."""
    args = SimpleNamespace()

    def _score(response: str, label: str) -> float:
        return muse_openr1mm_reward_func(args, SimpleNamespace(response=response, label=label))

    # Standard self -> user transition ignores <answer> drafts in to=self
    muse_resp = (
        " to=self<|message|>Let's check: 12 - 8 = 4. Draft: <answer>4</answer>."
        "<|eom|><|start|>assistant to=user<|message|><answer>4</answer><|eot|>"
    )
    assert extract_muse_user_response(muse_resp) == "<answer>4</answer>"
    assert _score(muse_resp, "<think>12-8=4</think><answer>4</answer>") == 1.0

    # Direct to=user without prior thinking is parsed cleanly
    direct_user = " to=user<|message|>42<|eot|>"
    assert extract_muse_user_response(direct_user) == "42"
    assert _score(direct_user, "<answer>42</answer>") == 1.0

    # Truncated to=self without to=user scores 0.0
    truncated = " to=self<|message|>Draft <answer>4</answer> still thinking..."
    assert extract_muse_user_response(truncated) == ""
    assert _score(truncated, "<answer>4</answer>") == 0.0

    # Tool-call-only without to=user scores 0.0
    tool_only = " to=tool_call<|message|><answer>blue</answer><|eom|>"
    assert extract_muse_user_response(tool_only) == ""
    assert _score(tool_only, "<answer>blue</answer>") == 0.0

    # Multiple to=user channels are rejected (prevents bypassing duplicate-answer check)
    dup_user = (
        " to=user<|message|><answer>wrong</answer><|eom|>"
        "<|start|>assistant to=user<|message|><answer>4</answer><|eot|>"
    )
    assert extract_muse_user_response(dup_user) == ""
    assert _score(dup_user, "<answer>4</answer>") == 0.0

    # Non-Muse responses are untouched even if they contain control-like substrings later
    non_muse = "<think>ok</think><answer>wrong</answer><|start|>assistant to=user<|message|><answer>4</answer>"
    assert extract_muse_user_response(non_muse) is None
    assert _score(non_muse, "<answer>4</answer>") == 0.0


def test_muse_glimmer_cp_configure_runtime_validation_and_flags():
    """CP>1 sets global_packed_thd_cp/uses_unsplit_forward and rejects incompatible TE SWA or packing configs."""
    from relax.models.muse_glimmer.provider import MuseGlimmerModelProvider

    def _make_provider(*, tp=2, cp=2, cp_comm_type="all_gather", window_size=(2047, 0)):
        p = MuseGlimmerModelProvider.__new__(MuseGlimmerModelProvider)
        p.num_query_groups = 2
        p.tensor_model_parallel_size = tp
        p.context_parallel_size = cp
        p.cp_comm_type = cp_comm_type
        p.window_size = window_size
        p.linear_cp_mode = "chunkwise"
        p.recompute_vision_layers = False
        return p

    def _make_args(**overrides):
        base = dict(
            dynamic_context_parallel=False,
            qkv_format="thd",
            allgather_cp=False,
            cp_partition_mode="zigzag",
            enable_mtp_training=False,
            freeze_language_model=False,
            freeze_vision_model=True,
            freeze_vision_projection=False,
            recompute_granularity="full",
            linear_cp_mode="chunkwise",
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    # Valid TP=2, CP=2, all_gather -> enables global_packed_thd_cp + uses_unsplit_forward
    # and coerces chunkwise linear_cp_mode to headwise so zigzag CP passes MCore layout validation.
    args = _make_args()
    provider = _make_provider(tp=2, cp=2, cp_comm_type="all_gather")
    provider.configure_runtime(args)
    assert args.global_packed_thd_cp is True
    assert args.uses_unsplit_forward is True
    assert provider.linear_cp_mode == "headwise"

    # SWA rejects default p2p in TransformerEngine
    with pytest.raises(ValueError, match="cp_comm_type"):
        _make_provider(tp=2, cp=2, cp_comm_type="p2p").configure_runtime(_make_args())

    # a2a requires per-TP KV heads >= CP (TP=2 -> 1 KV head < CP=2 fails; TP=1, CP=2 -> 2 >= 2 passes)
    with pytest.raises(ValueError, match="a2a"):
        _make_provider(tp=2, cp=2, cp_comm_type="a2a").configure_runtime(_make_args())
    args_a2a = _make_args()
    _make_provider(tp=1, cp=2, cp_comm_type="a2a").configure_runtime(args_a2a)
    assert args_a2a.global_packed_thd_cp is True

    # Reject dynamic CP, --allgather-cp, non-zigzag, BSHD, and MTP
    with pytest.raises(ValueError, match="dynamic"):
        _make_provider(tp=2, cp=1).configure_runtime(_make_args(dynamic_context_parallel=True))
    with pytest.raises(ValueError, match="allgather-cp"):
        _make_provider(tp=2, cp=2).configure_runtime(_make_args(allgather_cp=True))
    with pytest.raises(ValueError, match="zigzag"):
        _make_provider(tp=2, cp=2).configure_runtime(_make_args(cp_partition_mode="contiguous"))
    with pytest.raises(ValueError, match="thd"):
        _make_provider(tp=2, cp=2).configure_runtime(_make_args(qkv_format="bshd"))
    with pytest.raises(ValueError, match="MTP"):
        _make_provider(tp=2, cp=2).configure_runtime(_make_args(enable_mtp_training=True))


def test_muse_glimmer_forward_cp_non_first_pp_stage_and_sp_padding_mask(monkeypatch):
    """Non-first PP stages skip THD CP slicing when no global tensors exist and shard padding_mask for SP."""
    import relax.models.muse_glimmer.model as muse_mod
    from relax.models.muse_glimmer.model import MuseGlimmerModel

    slice_calls = []

    def _forbid_slice(**kwargs):
        slice_calls.append(kwargs)
        raise AssertionError("slice_batch_for_context_parallel must not be called on pre_process=False with all None")

    captured = {}

    def _fake_base_forward(self, **kwargs):
        captured.update(kwargs)
        return torch.zeros(1)

    monkeypatch.setattr(muse_mod, "slice_batch_for_context_parallel", _forbid_slice)
    monkeypatch.setattr(muse_mod._BaseMuseGlimmerModel.__mro__[1], "forward", _fake_base_forward)

    m = MuseGlimmerModel.__new__(MuseGlimmerModel)
    m.pre_process = False
    m.config = SimpleNamespace(sequence_parallel=True)
    m.pg_collection = SimpleNamespace(
        tp=SimpleNamespace(size=lambda: 2, rank=lambda: 1),
        cp=SimpleNamespace(size=lambda: 2, rank=lambda: 0),
    )

    pad_mask = torch.tensor([[False, False, True, True]])
    m.forward(input_ids=None, padding_mask=pad_mask, packed_seq_params=SimpleNamespace(qkv_format="thd"))
    assert slice_calls == []
    assert torch.equal(captured["padding_mask"], torch.tensor([[True, True]]))


def test_opensearch_vl_benchmark_muse_http_runner_multiturn_and_tool_calls():
    """HTTPRunner.infer handles Muse tools, multi-turn history formats, control tokens, and structured tool_calls."""
    import importlib.util
    import json
    import sys
    from pathlib import Path

    tools_dir = Path(__file__).resolve().parents[3] / "examples" / "opensearch_vl" / "tools"
    sys.path.insert(0, str(tools_dir))
    try:
        spec = importlib.util.spec_from_file_location("opensearch_vl_benchmark_behav", tools_dir / "benchmark.py")
        bench = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(bench)
        common_spec = importlib.util.spec_from_file_location("opensearch_vl_common_behav", tools_dir / "common.py")
        common = importlib.util.module_from_spec(common_spec)
        assert common_spec is not None and common_spec.loader is not None
        common_spec.loader.exec_module(common)
    finally:
        sys.path.remove(str(tools_dir))

    sys_prompt = (
        "Answer using images.\n"
        "<tools>\n"
        '{"type":"function","function":{"name":"crop","description":"Crop","parameters":{"type":"object"}}}\n'
        "</tools>\n"
        'Call it as <tool_call>{"name":"crop","arguments":{"image":"img_1"}}</tool_call>.\n'
        "Finish with <response>A</response>."
    )

    tpl_calls = []
    api_calls = []

    class MuseGlimmerProcessor:
        chat_template = "<|start|>assistant to="

        def apply_chat_template(self, messages, **kwargs):
            tpl_calls.append((messages, kwargs))
            return {"input_ids": SimpleNamespace(shape=(1, 128))}

    def _make_runner(response_message, finish_reason="stop"):
        runner = bench.HTTPRunner.__new__(bench.HTTPRunner)
        runner.processor = MuseGlimmerProcessor()
        runner.chat_template_kwargs = {}
        runner.model, runner.requests, runner.error, runner.last_response = "muse", [], None, None

        def create(**kwargs):
            api_calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=response_message, finish_reason=finish_reason)],
                model="muse",
                usage=None,
            )

        runner.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return runner

    # Multi-turn replay covering:
    # (1) full ATEM block + commentary + <|eom|>/<|eot|>
    # (2) shorthand leading to=crop<|message|> + bare <atem:invoke> + <|eom|>
    # (3) <|start|>assistant to=tool_call<|message|>{...}<|eot|>
    history = [
        {"role": "user", "parts": [{"text": "What color is the sign?"}]},
        {
            "role": "model",
            "parts": [
                {
                    "text": (
                        "<think>Inspect left.</think>Zooming in.<|eom|>"
                        "<|start|>assistant to=crop<|message|><atem:function_calls>\n"
                        '<atem:invoke name="crop"><atem:parameter name="image">img_1</atem:parameter>'
                        '<atem:parameter name="x">10</atem:parameter></atem:invoke>\n'
                        "</atem:function_calls><|eot|>"
                    )
                }
            ],
        },
        {"role": "user", "parts": [{"text": "<tool_response>Cropped img_2.</tool_response>"}]},
        {
            "role": "model",
            "parts": [
                {
                    "text": (
                        ' to=crop<|message|><atem:invoke name="crop">'
                        '<atem:parameter name="image">img_2</atem:parameter></atem:invoke><|eom|>'
                    )
                }
            ],
        },
        {"role": "user", "parts": [{"text": "<tool_response>Tool error: out of bounds</tool_response>"}]},
        {
            "role": "model",
            "parts": [
                {
                    "text": (
                        "<|start|>assistant to=tool_call<|message|>"
                        '{"name":"crop","arguments":{"image":"img_1","x":20}}<|eot|>'
                    )
                }
            ],
        },
        {"role": "user", "parts": [{"text": "<tool_response>Cropped img_3.</tool_response>"}]},
    ]

    # Server using --tool-call-parser muse returns structured tool_calls + finish_reason="tool_calls"
    structured_resp = SimpleNamespace(
        content="",
        reasoning_content="Need one more crop.",
        tool_calls=[
            SimpleNamespace(
                id="call_srv_1",
                type="function",
                function=SimpleNamespace(name="crop", arguments='{"image": "img_3", "x": 5, "y": "10"}'),
            )
        ],
    )
    runner = _make_runner(structured_resp, finish_reason="tool_calls")
    result = runner.infer(history, system_instruction=sys_prompt)

    # Verify extracted tools forwarded to both template and API
    hf_msgs, tpl_kwargs = tpl_calls[0]
    api_req = api_calls[0]
    assert len(tpl_kwargs["tools"]) == 1 and tpl_kwargs["tools"][0]["function"]["name"] == "crop"
    assert api_req["tools"] == tpl_kwargs["tools"]
    assert "<tools>" not in api_req["messages"][0]["content"]
    assert "<tool_call>" not in api_req["messages"][0]["content"]

    # Verify all 3 assistant turns & linked role="tool" replies (no leftover control tokens/headers)
    api_msgs = api_req["messages"]
    for turn_idx, expected_content, expected_args, expected_obs in (
        (2, "Zooming in.", {"image": "img_1", "x": 10}, "Cropped img_2."),
        (4, "", {"image": "img_2"}, "Tool error: out of bounds"),
        (6, "", {"image": "img_1", "x": 20}, "Cropped img_3."),
    ):
        a_msg, t_msg = api_msgs[turn_idx], api_msgs[turn_idx + 1]
        hf_a, hf_t = hf_msgs[turn_idx], hf_msgs[turn_idx + 1]
        assert a_msg["role"] == "assistant" and a_msg["content"] == expected_content
        assert "<|eom|>" not in a_msg["content"] and "<|eot|>" not in a_msg["content"]
        assert "to=crop" not in a_msg["content"] and "to=tool_call" not in a_msg["content"]
        assert json.loads(a_msg["tool_calls"][0]["function"]["arguments"]) == expected_args
        assert hf_a["tool_calls"][0]["function"]["arguments"] == expected_args
        call_id = a_msg["tool_calls"][0]["id"]
        assert t_msg == {
            "role": "tool",
            "name": "crop",
            "tool_call_id": call_id,
            "content": [{"type": "text", "text": expected_obs}],
        }
        assert hf_t["role"] == "tool" and hf_t["tool_call_id"] == call_id and hf_t["name"] == "crop"
    assert api_msgs[2]["reasoning_content"] == "Inspect left."

    # Verify structured tool_calls response is converted into ATEM text parseable by common.extract_calls
    out_text = result["candidates"][0]["content"]["parts"][0]["text"]
    assert out_text.startswith("<think>Need one more crop.</think>")
    parsed = common.extract_calls(out_text.rsplit("</think>", 1)[-1])
    assert parsed == [{"name": "crop", "arguments": {"image": "img_3", "x": 5, "y": "10"}}]
    assert type(parsed[0]["arguments"]["x"]) is int
    assert type(parsed[0]["arguments"]["y"]) is str

    # Empty tool_calls with finish_reason="tool_calls" must still fail as server_finish_error
    bad_runner = _make_runner(
        SimpleNamespace(content="", reasoning_content=None, tool_calls=[]), finish_reason="tool_calls"
    )
    with pytest.raises(ValueError, match="finish_reason"):
        bad_runner.infer([{"role": "user", "parts": [{"text": "hi"}]}], system_instruction=sys_prompt)
    assert bad_runner.error == "server_finish_error"


def test_muse_glimmer_external_sglang_package_overrides_and_adapter(monkeypatch, tmp_path):
    """Temporary relax.models.muse_glimmer.sglang overrides work cleanly without leaking stub state."""
    import importlib
    import json
    import os
    import sys
    from pathlib import Path
    from types import ModuleType
    from typing import TypedDict

    import numpy as np

    from relax.backends.sglang import tp_shard_adapters

    customized_processors: dict[str, type] = {}
    is_cpu_flag = [False]
    loaded_video_paths: list[str] = []

    class _FakeRMSNorm(torch.nn.Module):
        def __init__(self, hidden_size, eps=1e-5, has_weight=True):
            super().__init__()
            self.has_weight = has_weight
            self.weight = torch.nn.Parameter(torch.ones(hidden_size), requires_grad=has_weight)

        def forward(self, x):
            return x * self.weight

    class _FakeUpstreamVisionModel(torch.nn.Module):
        def __init__(self, config, quant_config=None, prefix=""):
            super().__init__()
            self.config = config

    class _FakeUpstreamVisionAdapter(torch.nn.Module):
        def __init__(self, config, quant_config=None, prefix=""):
            super().__init__()
            self.config = config

    class _FakeUpstreamCausalLM(torch.nn.Module):
        def __init__(self, config, quant_config=None, prefix=""):
            super().__init__()
            self.embed_norm = _FakeRMSNorm(4, has_weight=False)
            self.affine_norm = _FakeRMSNorm(4, has_weight=True)
            self.loaded = []

        def load_weights(self, weights):
            self.loaded.extend(weights)

    class _FakeUpstreamConditional(_FakeUpstreamCausalLM):
        pass

    class _FakeUpstreamImgProc:
        def rescale_and_normalize(self, x, *args, **kwargs):
            return x

    class _FakeUpstreamProc:
        def __init__(self, image_processor=None, tokenizer=None, chat_template=None):
            self.image_processor = image_processor
            self.tokenizer = tokenizer
            self.chat_template = chat_template
            self.image_token = "<|patch|>"
            self.image_token_id = 200080

    class _FakeUpstreamMMProc:
        def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
            self._processor = _processor

    class _FakeMMTokens:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def build(self, _proc):
            return self

    class _FakeVideosKwargs(TypedDict, total=False):
        fps: float
        num_frames: int

    load_video_calls: list[dict] = []

    def _fake_make_batched_videos(videos):
        # Match transformers==5.23.0 where make_batched_videos([]) accesses videos[0] and raises IndexError.
        if isinstance(videos, (list, tuple)):
            first = videos[0]
            if isinstance(first, (list, tuple)):
                return [item for group in videos for item in group]
            return list(videos)
        if isinstance(videos, (str, os.PathLike, np.ndarray, torch.Tensor)):
            return [videos]
        return list(videos)

    def _fake_load_video(path, sample_indices_fn=None, **_kwargs):
        loaded_video_paths.append(path)
        load_video_calls.append({"path": path, "has_sampler": sample_indices_fn is not None})
        total = 240
        src_fps = 24.0
        if sample_indices_fn is not None:
            meta = SimpleNamespace(total_num_frames=total, fps=src_fps)
            indices = [int(i) for i in sample_indices_fn(meta)]
        else:
            indices = list(range(4))
        frames = np.zeros((len(indices), 28, 28, 3), dtype=np.uint8)
        return frames, {"fps": src_fps, "frames_indices": indices, "total_num_frames": total}

    fake_modules = {
        "sglang": ModuleType("sglang"),
        "sglang.srt": ModuleType("sglang.srt"),
        "sglang.srt.layers": ModuleType("sglang.srt.layers"),
        "sglang.srt.layers.attention": ModuleType("sglang.srt.layers.attention"),
        "sglang.srt.layers.attention.vision": ModuleType("sglang.srt.layers.attention.vision"),
        "sglang.srt.layers.layernorm": ModuleType("sglang.srt.layers.layernorm"),
        "sglang.srt.layers.linear": ModuleType("sglang.srt.layers.linear"),
        "sglang.srt.layers.utils": ModuleType("sglang.srt.layers.utils"),
        "sglang.srt.layers.utils.common": ModuleType("sglang.srt.layers.utils.common"),
        "sglang.srt.managers": ModuleType("sglang.srt.managers"),
        "sglang.srt.managers.mm_utils": ModuleType("sglang.srt.managers.mm_utils"),
        "sglang.srt.managers.req_types": ModuleType("sglang.srt.managers.req_types"),
        "sglang.srt.models": ModuleType("sglang.srt.models"),
        "sglang.srt.models.muse_glimmer": ModuleType("sglang.srt.models.muse_glimmer"),
        "sglang.srt.runtime_context": ModuleType("sglang.srt.runtime_context"),
        "sglang.srt.utils": ModuleType("sglang.srt.utils"),
        "sglang.srt.configs": ModuleType("sglang.srt.configs"),
        "sglang.srt.configs.muse_glimmer": ModuleType("sglang.srt.configs.muse_glimmer"),
        "sglang.srt.configs.muse_glimmer_processing": ModuleType("sglang.srt.configs.muse_glimmer_processing"),
        "sglang.srt.multimodal": ModuleType("sglang.srt.multimodal"),
        "sglang.srt.multimodal.customized_mm_processor_utils": ModuleType(
            "sglang.srt.multimodal.customized_mm_processor_utils"
        ),
        "sglang.srt.multimodal.modality": ModuleType("sglang.srt.multimodal.modality"),
        "sglang.srt.multimodal.processors": ModuleType("sglang.srt.multimodal.processors"),
        "sglang.srt.multimodal.processors.base_processor": ModuleType(
            "sglang.srt.multimodal.processors.base_processor"
        ),
        "sglang.srt.multimodal.processors.muse_glimmer": ModuleType("sglang.srt.multimodal.processors.muse_glimmer"),
        "transformers.vision_utils": ModuleType("transformers.vision_utils"),
        "transformers.video_utils": ModuleType("transformers.video_utils"),
        "transformers.processing_utils": ModuleType("transformers.processing_utils"),
        "transformers.utils": ModuleType("transformers.utils"),
        "transformers.utils.constants": ModuleType("transformers.utils.constants"),
        "transformers.utils.hub": ModuleType("transformers.utils.hub"),
        "transformers": ModuleType("transformers"),
    }
    fake_modules["sglang.srt.layers.attention.vision"].prepare_vision_attention_metadata = lambda *a, **kw: kw
    fake_modules["sglang.srt.layers.layernorm"].RMSNorm = _FakeRMSNorm
    fake_modules["sglang.srt.layers.linear"].ReplicatedLinear = torch.nn.Linear
    fake_modules["sglang.srt.layers.utils.common"].add_prefix = lambda a, b="": f"{b}.{a}" if b else a
    fake_modules["sglang.srt.managers.mm_utils"].general_mm_embed_routine = lambda **kw: kw
    fake_modules["sglang.srt.managers.req_types"].MultimodalDataItem = SimpleNamespace
    fake_modules["sglang.srt.managers.req_types"].MultimodalProcessorOutput = SimpleNamespace
    fake_modules["sglang.srt.models.muse_glimmer"].MuseGlimmerForCausalLM = _FakeUpstreamCausalLM
    fake_modules["sglang.srt.models.muse_glimmer"].MuseGlimmerForConditionalGeneration = _FakeUpstreamConditional
    fake_modules["sglang.srt.models.muse_glimmer"].MuseGlimmerVisionAdapter = _FakeUpstreamVisionAdapter
    fake_modules["sglang.srt.models.muse_glimmer"].MuseGlimmerVisionModel = _FakeUpstreamVisionModel
    fake_modules["sglang.srt.runtime_context"].get_parallel = lambda: SimpleNamespace(tp_size=2)
    fake_modules["sglang.srt.utils"].is_cpu = lambda: is_cpu_flag[0]
    fake_modules["sglang.srt.configs.muse_glimmer_processing"].PROCESSOR_CONFIG_NAME = "processor_config.json"
    fake_modules["sglang.srt.configs.muse_glimmer_processing"]._load_image_processor_kwargs = lambda *a, **kw: {}
    fake_modules["sglang.srt.configs.muse_glimmer_processing"].get_aspect_ratio_preserving_size = lambda **kw: (28, 28)
    fake_modules["sglang.srt.configs.muse_glimmer_processing"].MuseGlimmerImageProcessor = _FakeUpstreamImgProc
    fake_modules["sglang.srt.configs.muse_glimmer_processing"].MuseGlimmerProcessor = _FakeUpstreamProc
    fake_modules[
        "sglang.srt.multimodal.customized_mm_processor_utils"
    ]._CUSTOMIZED_MM_PROCESSOR = customized_processors
    fake_modules["sglang.srt.multimodal.modality"].Modality = SimpleNamespace(IMAGE="image", VIDEO="video")
    fake_modules["sglang.srt.multimodal.processors.base_processor"].MultimodalSpecialTokens = _FakeMMTokens
    fake_modules["sglang.srt.multimodal.processors.muse_glimmer"].MuseGlimmerMultimodalProcessor = _FakeUpstreamMMProc
    fake_modules["transformers"].AutoTokenizer = SimpleNamespace()
    fake_modules["transformers.processing_utils"].VideosKwargs = _FakeVideosKwargs
    fake_modules["transformers.utils.constants"].IMAGENET_STANDARD_MEAN = [0.5, 0.5, 0.5]
    fake_modules["transformers.utils.constants"].IMAGENET_STANDARD_STD = [0.5, 0.5, 0.5]
    fake_modules["transformers.utils.hub"].cached_file = lambda *a, **kw: ""
    fake_modules["transformers.vision_utils"].get_vision_cu_seqlens = lambda g: torch.tensor([0, int(g.prod())])
    fake_modules["transformers.vision_utils"].get_vision_position_ids = lambda g, **kw: torch.zeros(int(g.prod()), 2)
    fake_modules["transformers.vision_utils"].get_vision_window_index = lambda g, **kw: (
        torch.arange(int(g.prod())),
        torch.tensor([0, int(g.prod())]),
    )
    fake_modules["transformers.video_utils"].make_batched_videos = _fake_make_batched_videos
    fake_modules["transformers.video_utils"].load_video = _fake_load_video

    always_override = {"transformers.vision_utils", "transformers.video_utils"}
    for name, mod in fake_modules.items():
        if name.startswith("transformers") and name not in always_override and name in sys.modules:
            continue
        monkeypatch.setitem(sys.modules, name, mod)

    parent_pkg = importlib.import_module("relax.models.muse_glimmer.sglang")
    target_names = ("relax.models.muse_glimmer.sglang.model", "relax.models.muse_glimmer.sglang.processor")
    saved_modules = {name: sys.modules.get(name) for name in target_names}
    saved_attrs = {attr: getattr(parent_pkg, attr, None) for attr in ("model", "processor")}
    had_attrs = {attr: hasattr(parent_pkg, attr) for attr in ("model", "processor")}
    saved_env = {
        key: os.environ.get(key)
        for key in ("SGLANG_EXTERNAL_MODEL_PACKAGE", "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", "PYTHONPATH")
    }
    saved_sys_path = list(sys.path)
    for name in target_names:
        sys.modules.pop(name, None)

    try:
        sglang_model = importlib.import_module("relax.models.muse_glimmer.sglang.model")
        sglang_proc = importlib.import_module("relax.models.muse_glimmer.sglang.processor")

        # 1. EntryClass & customized processor registration (after importing upstream configs.muse_glimmer)
        assert sglang_model.EntryClass == [
            sglang_model.MuseGlimmerForConditionalGeneration,
            sglang_model.MuseGlimmerForCausalLM,
        ]
        assert customized_processors["muse_glimmer"] is sglang_proc.MuseGlimmerProcessor
        assert sglang_proc.MuseGlimmerMultimodalProcessor.models == [sglang_model.MuseGlimmerForConditionalGeneration]

        # 2. _MuseGlimmerVisionModel._embed_patches honors use_ij_pos_encoding & zero-padding on non-square grids
        pos_table = torch.nn.Embedding(32 * 32, 4)
        with torch.no_grad():
            pos_table.weight.copy_(torch.arange(32 * 32, dtype=torch.float32)[:, None].expand(-1, 4))
        fake_patch_embedder = SimpleNamespace(
            num_grid_per_side=32,
            patch_embedding=lambda px: (torch.zeros((px.shape[0], 4), dtype=torch.float32), None),
            position_embedding_table=pos_table,
        )
        vm_ij = sglang_model._MuseGlimmerVisionModel(SimpleNamespace(use_ij_pos_encoding=True))
        vm_ij.patch_embedder = fake_patch_embedder
        vm_xy = sglang_model._MuseGlimmerVisionModel(SimpleNamespace(use_ij_pos_encoding=False))
        vm_xy.patch_embedder = fake_patch_embedder
        out_ij = vm_ij._embed_patches(torch.zeros((32, 8)), torch.tensor([[1, 4, 8]]))
        out_xy = vm_xy._embed_patches(torch.zeros((32, 8)), torch.tensor([[1, 4, 8]]))
        # Hand-calculated first patch on side=32 (h_grid[0]=3.5, w_grid[0]=1.5):
        # ij corners: {97, 98, 129, 130} avg = 113.5; xy corners: {35, 36, 67, 68} avg = 51.5.
        assert torch.allclose(out_ij[0], torch.full((4,), 113.5))
        assert torch.allclose(out_xy[0], torch.full((4,), 51.5))

        # Oversize 16x64 grid on all-ones table verifies zero-padding (0.75, not 1.0)
        ones_table = torch.nn.Embedding(32 * 32, 4)
        with torch.no_grad():
            ones_table.weight.fill_(1.0)
        vm_ij.patch_embedder = SimpleNamespace(
            num_grid_per_side=32,
            patch_embedding=lambda px: (torch.zeros((px.shape[0], 4), dtype=torch.float32), None),
            position_embedding_table=ones_table,
        )
        out_os = vm_ij._embed_patches(torch.zeros((16 * 64, 8)), torch.tensor([[1, 16, 64]]))
        assert torch.allclose(out_os[0], torch.full((4,), 0.75))

        # 3. _MuseGlimmerVisionAdapter guards non-CPU unaligned TP while allowing CPU unaligned TP
        unaligned_cfg = SimpleNamespace(projector_hidden_size=4095)
        is_cpu_flag[0] = False
        with pytest.raises(ValueError, match="divisible by tp_size"):
            sglang_model._MuseGlimmerVisionAdapter(unaligned_cfg, quant_config=None)
        is_cpu_flag[0] = True
        assert sglang_model._MuseGlimmerVisionAdapter(unaligned_cfg, quant_config=None).config is unaligned_cfg
        is_cpu_flag[0] = False

        # 4. _restore_weightless_norms restores has_weight=False norms to 1.0 without touching affine norms
        lm = sglang_model.MuseGlimmerForCausalLM(SimpleNamespace())
        lm.embed_norm.weight.data.zero_()
        lm.affine_norm.weight.data.fill_(2.5)
        lm.load_weights([])
        assert torch.equal(lm.embed_norm.weight, torch.ones(4))
        assert torch.equal(lm.affine_norm.weight, torch.full((4,), 2.5))

        # 5. _MuseGlimmerEmbedRoutineLM applies embed_norm to text before scatter and skips second norm on input_embeds
        embed_norm_calls = []

        def _counting_norm(x):
            embed_norm_calls.append(x.shape)
            return x * 2.0

        embed_tokens = torch.nn.Embedding(16, 4)
        torch.nn.init.ones_(embed_tokens.weight)
        fake_inner = SimpleNamespace(
            embed_tokens=embed_tokens,
            embed_norm=_counting_norm,
            layers=[lambda pos, h, fb: h + 1.0],
            norm=lambda h: h,
            layers_to_capture=(),
        )
        lm_view = sglang_model._MuseGlimmerEmbedRoutineLM(fake_inner)
        text_embeds = lm_view.get_input_embeddings()(torch.tensor([1, 2]))
        assert torch.equal(text_embeds, torch.full((2, 4), 2.0))
        out = lm_view(None, None, None, input_embeds=text_embeds)
        assert len(embed_norm_calls) == 1
        assert torch.equal(out, torch.full((2, 4), 3.0))

        # 6. _expand_input_ids preserves wrappers for bare placeholders and avoids double-wrapping pre-wrapped inputs
        mm_proc = sglang_proc.MuseGlimmerMultimodalProcessor.__new__(sglang_proc.MuseGlimmerMultimodalProcessor)
        mm_proc.image_start_token_id = 200084
        mm_proc.image_end_token_id = 200085
        assert mm_proc._expand_input_ids([1, 200080, 2, 200080, 3], [2, 3], 200080) == [
            1,
            200084,
            200080,
            200080,
            200085,
            2,
            200084,
            200080,
            200080,
            200080,
            200085,
            3,
        ]
        assert mm_proc._expand_input_ids([1, 200084, 200080, 200085, 2], [2], 200080) == [
            1,
            200084,
            200080,
            200080,
            200085,
            2,
        ]

        # 7. MuseGlimmerVideoProcessor valid_kwargs + _process_videos empty/string/metadata/do_sample_frames handling
        assert "max_video_frame_tokens" in sglang_proc.MuseGlimmerVideoProcessor.valid_kwargs.__annotations__
        assert "video_compression_ratio" in sglang_proc.MuseGlimmerVideoProcessor.valid_kwargs.__annotations__
        fake_tok = SimpleNamespace(
            convert_tokens_to_ids=lambda t: {
                "<|image_start|>": 200084,
                "<|image_end|>": 200085,
                "<|video|>": 200091,
                "<|vid_start|>": 200082,
                "<|vid_end|>": 200083,
                "<|vid_frame_separator|>": 200086,
            }[t],
            convert_ids_to_tokens=lambda ids: ["<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>"],
        )
        proc = sglang_proc.MuseGlimmerProcessor(image_processor=_FakeUpstreamImgProc(), tokenizer=fake_tok)
        # Empty list must be guarded BEFORE make_batched_videos (which raises IndexError on [])
        assert proc._process_videos([]) == ({}, [])

        # Path input defaults to pushed-down sampling (240 frames @ 24fps -> 20 frames / 10 groups @ 2fps)
        default_path_proc, _ = proc._process_videos("/tmp/default_sampled.mp4")
        assert load_video_calls[-1] == {"path": "/tmp/default_sampled.mp4", "has_sampler": True}
        assert default_path_proc["video_grid_thw"].tolist() == [[10, 2, 2]]

        # Path input with external video_metadata (fps-only or full frames_indices) preserves sampled source indices
        ext_fps_proc, ext_fps_repl = proc._process_videos(
            "/tmp/default_sampled.mp4",
            video_metadata={"fps": 24.0},
        )
        assert ext_fps_proc["video_grid_thw"].tolist() == [[10, 2, 2]]
        # Group 1 starts at sampled frame index 25 (25 / 24.0 = 1.04s -> Time: 1.0s, NOT 0.1s)
        assert "Time: 1.0s" in ext_fps_repl[0]
        ext_full_proc, ext_full_repl = proc._process_videos(
            "/tmp/default_sampled.mp4",
            video_metadata={"fps": 24.0, "frames_indices": [240 + i for i in range(240)]},
        )
        assert ext_full_proc["video_grid_thw"].tolist() == [[10, 2, 2]]
        # Offset by +240 frames (+10.0s): group 0 starts at 10.0s, group 1 starts at 11.0s
        assert "Time: 10.0s" in ext_full_repl[0] and "Time: 11.0s" in ext_full_repl[0]

        # Invalid external fps (-1, NaN) falls back consistently to loaded_meta (24.0), and numeric string "24" works
        neg_fps_proc, neg_fps_repl = proc._process_videos("/tmp/default_sampled.mp4", video_metadata={"fps": -1})
        assert neg_fps_proc["video_grid_thw"].tolist() == [[10, 2, 2]]
        assert "Time: 1.0s" in neg_fps_repl[0]
        nan_fps_proc, _ = proc._process_videos("/tmp/default_sampled.mp4", video_metadata={"fps": float("nan")})
        assert nan_fps_proc["video_grid_thw"].tolist() == [[10, 2, 2]]
        str_fps_proc, str_fps_repl = proc._process_videos("/tmp/default_sampled.mp4", video_metadata={"fps": "24"})
        assert str_fps_proc["video_grid_thw"].tolist() == [[10, 2, 2]]
        assert "Time: 1.0s" in str_fps_repl[0]

        # Mixed image+video path must NOT double-wrap pre-wrapped <|image_start|><|patch|><|image_end|>
        import asyncio

        from PIL import Image as _PILImage

        fake_tok.bos_token = None
        fake_tok.encode = lambda s, add_special_tokens=False: [999]
        mm_mixed = sglang_proc.MuseGlimmerMultimodalProcessor(
            hf_config=SimpleNamespace(vision_config=SimpleNamespace(merge_size=2, video_compression_ratio=4)),
            server_args=SimpleNamespace(),
            _processor=proc,
        )
        mm_mixed.image_token_id = 200080
        mm_mixed.image_start_token_id = 200084
        mm_mixed.image_end_token_id = 200085
        mm_mixed.video_token_id = 200091
        mm_mixed.vid_start_token_id = 200082
        mm_mixed.vid_end_token_id = 200083
        mm_mixed.vid_frame_separator_token_id = 200086

        async def _fake_load_mm_data(**_kw):
            return SimpleNamespace(
                input_ids=[1, 200084, 200080, 200085, 2, 200091, 3],
                input_text="",
                images=[_PILImage.new("RGB", (28, 28))],
                videos=[np.zeros((4, 28, 28, 3), dtype=np.uint8)],
            )

        mm_mixed.load_mm_data = _fake_load_mm_data
        mm_mixed.mm_processor_executor = None
        proc.image_processor = lambda images, return_tensors=None: {
            "pixel_values": torch.zeros((4, 12)),
            "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
        }
        mixed_res = asyncio.run(
            mm_mixed.process_mm_data_async(
                image_data=["img"],
                input_text="",
                request_obj=SimpleNamespace(video_data=["vid"], audio_data=None),
            )
        )
        # Exactly one pair of image_start/image_end around the expanded image token (no duplicate wrapper)
        assert mixed_res.input_ids.count(200084) == 1
        assert mixed_res.input_ids.count(200085) == 1

        # Pre-wrapped video tokens must not be double-wrapped, and extra placeholders must raise ValueError
        async def _fake_load_wrapped_vid(**_kw):
            return SimpleNamespace(
                input_ids=[1, 200082, 200091, 200083, 2],
                input_text="",
                images=[],
                videos=[np.zeros((4, 28, 28, 3), dtype=np.uint8)],
            )

        mm_mixed.load_mm_data = _fake_load_wrapped_vid
        wrapped_vid_res = asyncio.run(
            mm_mixed.process_mm_data_async(
                image_data=[],
                input_text="",
                request_obj=SimpleNamespace(video_data=["vid"], audio_data=None),
            )
        )
        assert wrapped_vid_res.input_ids.count(200082) == 1
        assert wrapped_vid_res.input_ids.count(200083) == 1

        async def _fake_load_extra_placeholder(**_kw):
            return SimpleNamespace(
                input_ids=[1, 200091, 200091, 2],
                input_text="",
                images=[],
                videos=[np.zeros((4, 28, 28, 3), dtype=np.uint8)],
            )

        mm_mixed.load_mm_data = _fake_load_extra_placeholder
        with pytest.raises(ValueError, match="media placeholders do not match"):
            asyncio.run(
                mm_mixed.process_mm_data_async(
                    image_data=[],
                    input_text="",
                    request_obj=SimpleNamespace(video_data=["vid"], audio_data=None),
                )
            )

        # Explicit do_sample_frames=False skips sampling callback on path input
        processed, replacements = proc._process_videos("/tmp/fake.mp4", do_sample_frames=False)
        assert load_video_calls[-1] == {"path": "/tmp/fake.mp4", "has_sampler": False}
        assert "Time: 0.0s" in replacements[0]
        assert processed["video_grid_thw"].tolist() == [[2, 2, 2]]

        # Pre-decoded video with no metadata falls back to 24.0 fps (HF processing_muse_glimmer.py parity)
        nometa_proc, nometa_repl = proc._process_videos([np.zeros((24, 28, 28, 3), dtype=np.uint8)])
        assert nometa_proc["video_grid_thw"].tolist() == [[12, 2, 2]]
        # Frame 2 at 24fps is 2/24 = 0.083s -> 0.1s (NOT 2/2.0 = 1.0s)
        assert "Time: 0.1s" in nometa_repl[0]

        # Nested batched videos + nested video_metadata flatten in lockstep; mismatch raises ValueError
        v = np.zeros((4, 28, 28, 3), dtype=np.uint8)
        m1 = {"fps": 4.0, "frames_indices": [0, 1, 2, 3]}
        m2 = {"fps": 2.0, "frames_indices": [0, 1, 2, 3]}
        m3 = {"fps": 1.0, "frames_indices": [0, 1, 2, 3]}
        nested_proc, nested_repl = proc._process_videos([[v, v], [v]], video_metadata=[[m1, m2], [m3]])
        assert nested_proc["video_grid_thw"].shape == (3, 3)
        assert "Time: 0.5s" in nested_repl[0]
        assert "Time: 1.0s" in nested_repl[1]
        assert "Time: 2.0s" in nested_repl[2]
        with pytest.raises(ValueError, match="video_metadata"):
            proc._process_videos([[v, v], [v]], video_metadata=[m1, m2])

        # 8. Shard P2P adapter recognizes external relax.models.muse_glimmer.sglang.model class
        assert tp_shard_adapters.needs_native_refresh(lm) is True

        # 9. serve_sglang auto-injects external package env vars (--model-path, --model, empty env vars, HF cache)
        import importlib.util

        serve_path = Path(__file__).resolve().parents[3] / "examples/opensearch_vl/tools/serve_sglang.py"
        spec = importlib.util.spec_from_file_location("opensearch_serve_sglang_test", serve_path)
        serve_mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(serve_mod)
        muse_dir = tmp_path / "muse"
        muse_dir.mkdir()
        (muse_dir / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}))
        qwen_dir = tmp_path / "qwen"
        qwen_dir.mkdir()
        (qwen_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}))

        os.environ.pop("SGLANG_EXTERNAL_MODEL_PACKAGE", None)
        os.environ.pop("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", None)
        serve_mod._configure_external_sglang_package(["--model-path", str(qwen_dir)])
        assert "SGLANG_EXTERNAL_MODEL_PACKAGE" not in os.environ

        # Empty-string env vars must be overwritten, and --model alias must be recognized
        os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = ""
        os.environ["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"] = "  "
        serve_mod._configure_external_sglang_package(["--model", str(muse_dir)])
        assert os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] == "relax.models.muse_glimmer.sglang"
        assert os.environ["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"] == "relax.models.muse_glimmer.sglang"
    finally:
        for name, old_mod in saved_modules.items():
            if old_mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old_mod
        for attr in ("model", "processor"):
            if had_attrs[attr]:
                setattr(parent_pkg, attr, saved_attrs[attr])
            elif hasattr(parent_pkg, attr):
                delattr(parent_pkg, attr)
        for key, old_val in saved_env.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val
        sys.path[:] = saved_sys_path


def test_conditional_branch_sync_supports_muse_glimmer_mixed_batches():
    """Muse-Glimmer text-only microbatches trigger dummy vision sync under overlap_grad_reduce until fully frozen."""
    from types import SimpleNamespace

    from relax.backends.megatron.conditional_branch_sync import (
        disable_frozen_conditional_branch_sync,
        install_conditional_branch_sync,
    )

    class MuseGlimmerModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pre_process = True
            self.pg_collection = SimpleNamespace(dp=None)
            self.model_config = SimpleNamespace(
                freeze_vision_model=True,
                vision=SimpleNamespace(merge_size=2),
            )
            self.vision_tower = torch.nn.Module()
            self.vision_tower.patch_embedder = torch.nn.Module()
            self.vision_tower.patch_embedder.patch_embedding = torch.nn.Linear(12, 8, bias=False)
            self.vision_adapter = torch.nn.Linear(8, 8, bias=False)
            self.vision_projection = torch.nn.Linear(8, 4, bias=False)
            self.decoder = torch.nn.Linear(4, 4, bias=False)
            self.vision_calls = 0

        def _vision_features(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
            self.vision_calls += 1
            if self.model_config.freeze_vision_model:
                with torch.no_grad():
                    feat = self.vision_tower.patch_embedder.patch_embedding(pixel_values)
            else:
                feat = self.vision_tower.patch_embedder.patch_embedding(pixel_values)
            return self.vision_projection(self.vision_adapter(feat))

        def forward(
            self,
            input_ids=None,
            position_ids=None,
            attention_mask=None,
            inputs_embeds=None,
            pixel_values=None,
            image_grid_thw=None,
            pixel_values_videos=None,
            video_grid_thw=None,
            **_kwargs,
        ):
            if pixel_values is not None:
                self._vision_features(pixel_values, image_grid_thw)
            return self.decoder(inputs_embeds)

    model = MuseGlimmerModel()
    for p in model.vision_tower.parameters():
        p.requires_grad = False
    args = SimpleNamespace(
        use_megatron_fsdp=False,
        data_parallel_sharding_strategy="no_shard",
        overlap_param_gather=False,
        overlap_grad_reduce=True,
    )
    install_conditional_branch_sync(args, model)
    assert model._relax_conditional_branch_sync_specs == ("muse_glimmer_vision",)

    # ViT is frozen, but adapter/projection are trainable -> must stay active!
    disable_frozen_conditional_branch_sync(model)
    assert model._relax_conditional_branch_sync_active is True

    # Text-only microbatch must run dummy vision so adapter/projection receive zero-valued gradients
    out = model(inputs_embeds=torch.randn(2, 4, requires_grad=True))
    assert model.vision_calls == 1
    out.sum().backward()
    assert model.vision_adapter.weight.grad is not None
    assert model.vision_projection.weight.grad is not None
    assert torch.all(model.vision_adapter.weight.grad == 0)
    assert torch.all(model.vision_projection.weight.grad == 0)

    # Once adapter and projection are also frozen, conditional sync disables cleanly
    for p in list(model.vision_adapter.parameters()) + list(model.vision_projection.parameters()):
        p.requires_grad = False
    disable_frozen_conditional_branch_sync(model)
    assert model._relax_conditional_branch_sync_active is False


def test_muse_glimmer_chat_template_multiturn_learn_false():
    """Multi-turn Muse SFT with learn=False on an earlier assistant turn must not fall back to ChatML headers."""
    from relax.engine.sft.dataset.chat_template import render_with_loss_mask
    from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample

    muse_template = (
        "{% for msg in messages %}"
        "{% if msg['role'] == 'user' %}<|start|>user<|message|>{{ msg['content'] }}<|eot|>"
        "{% elif msg['role'] == 'assistant' %}<|start|>assistant to=user<|message|>"
        "{% generation %}{{ msg['content'] }}<|eot|>{% endgeneration %}"
        "{% endif %}{% endfor %}"
    )

    class _CharFastTokenizer:
        chat_template = muse_template

        def _render(self, messages):
            parts = []
            gen_spans = []
            pos = 0
            for m in messages:
                if m["role"] == "user":
                    seg = f"<|start|>user<|message|>{m['content']}<|eot|>"
                    parts.append(seg)
                    pos += len(seg)
                elif m["role"] == "assistant":
                    prefix = "<|start|>assistant to=user<|message|>"
                    body = f"{m['content']}<|eot|>"
                    parts.append(prefix)
                    pos += len(prefix)
                    gen_spans.append((pos, pos + len(body)))
                    parts.append(body)
                    pos += len(body)
            return "".join(parts), gen_spans

        def __call__(self, text, return_offsets_mapping=False, **_kwargs):
            ids = [ord(ch) for ch in text]
            out = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
            return out

        def apply_chat_template(
            self,
            messages,
            tokenize=True,
            return_dict=False,
            return_assistant_tokens_mask=False,
            return_tensors=None,
            **_kwargs,
        ):
            text, gen_spans = self._render(messages)
            if not tokenize:
                return text
            ids = [ord(ch) for ch in text]
            mask = [0] * len(ids)
            for s, e in gen_spans:
                for i in range(s, e):
                    mask[i] = 1
            if return_dict:
                res = {"input_ids": torch.tensor([ids]) if return_tensors == "pt" else ids}
                if return_assistant_tokens_mask:
                    res["assistant_masks"] = torch.tensor([mask]) if return_tensors == "pt" else mask
                return res
            return ids

    sample = CanonicalSample(
        messages=[
            CanonicalMessage(role="user", content="Q1", learn=False),
            CanonicalMessage(role="assistant", content="A1", learn=False),
            CanonicalMessage(role="user", content="Q2", learn=False),
            CanonicalMessage(role="assistant", content="A2", learn=True),
        ],
        metadata={"source_dataset": "test", "row_index": 0},
    )
    tok = _CharFastTokenizer()
    input_ids, loss_mask = render_with_loss_mask(sample, tokenizer=tok, last_turn_only=False)
    decoded = "".join(chr(i) for i in input_ids.tolist())
    learned = "".join(chr(i) for i, m in zip(input_ids.tolist(), loss_mask.tolist(), strict=True) if m == 1)
    assert "A1" in decoded and "A2" in decoded
    assert "A1" not in learned
    assert learned == "A2<|eot|>"

    # ChatML template mentioning <atem:function_calls> must NOT be hijacked by _MuseGlimmerDialect
    from relax.engine.sft.dataset.chat_template import _select_dialect

    chatml_with_atem = "<|im_start|>system\nUse <atem:function_calls><|im_end|><|im_start|>user\n{{ msg }}<|im_end|>"
    assert _select_dialect(chatml_with_atem).name != "muse_glimmer"
    assert not is_muse_glimmer_chat_template(chatml_with_atem)

    # Leading named tool channel shorthand and leading-whitespace full headers must be recognized
    assert extract_muse_user_response(' to=crop<|message|><atem:invoke name="crop"></atem:invoke><|eom|>') == ""
    assert extract_muse_user_response("\n<|start|>assistant to=self<|message|><answer>blue</answer><|eom|>") == ""
    assert extract_muse_user_response("\n<|start|>assistant to=user<|message|>42<|eot|>") == "42"
    assert (
        muse_openr1mm_reward_func(
            SimpleNamespace(),
            SimpleNamespace(
                response="\n<|start|>assistant to=self<|message|><answer>blue</answer><|eom|>",
                label="blue",
            ),
        )
        == 0.0
    )


def test_muse_glimmer_training_scripts_guard_cluster_and_forward_args():
    """Verify the RL and SFT arguments and worker environment submitted to Ray."""
    import json
    import os
    import subprocess
    from pathlib import Path

    repo = Path(__file__).resolve().parents[3]
    rl_script = repo / "scripts/training/multimodal/run-muse-glimmer-1.5-30B-8xgpu-openr1mm-colocate.sh"
    sft_script = repo / "scripts/training/sft/run-muse-glimmer-1.5-30B-sft-8xgpu.sh"

    # Both scripts must pass bash syntax check
    for script in (rl_script, sft_script):
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stderr

    # RL script must reject RELAX_ENTRYPOINT_MODE=local instead of killing processes
    env_local = {**os.environ, "RELAX_ENTRYPOINT_MODE": "local"}
    res_local = subprocess.run(["bash", str(rl_script)], env=env_local, capture_output=True, text=True, check=False)
    assert res_local.returncode != 0
    assert "RELAX_ENTRYPOINT_MODE=local" in res_local.stderr

    # Behavioral execution with stub ray & pkill verifies $@ forwarding and zero process cleanup
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        captured = tmp / "ray_args.txt"
        pkill_log = tmp / "pkill_called.txt"
        (bin_dir / "ray").write_text(f"#!/bin/bash\nprintf '%s\n' \"$@\" > {captured}\n")
        (bin_dir / "ray").chmod(0o755)
        (bin_dir / "pkill").write_text(f"#!/bin/bash\necho called > {pkill_log}\n")
        (bin_dir / "pkill").chmod(0o755)
        run_env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "RELAX_ENTRYPOINT_MODE": "ray-job",
            "RUNTIME_ENV_JSON": json.dumps({"env_vars": {}}),
            "MODEL_DIR": tmpdir,
            "DATA_DIR": tmpdir,
        }
        run_res = subprocess.run(
            ["bash", str(rl_script), "--check-shard-p2p-weight-consistency", "--lr", "5e-7"],
            cwd=tmpdir,
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert run_res.returncode == 0, run_res.stderr
        assert not pkill_log.exists()
        ray_args = captured.read_text().splitlines()
        assert "--check-shard-p2p-weight-consistency" in ray_args
        assert ray_args[-2:] == ["--lr", "5e-7"]

        run_env.update(
            PROMPT_DATA=str(tmp / "train.jsonl"),
            SAVE_DIR=tmpdir,
            LOG_DIR=tmpdir,
            RELAX_SELECTIVE_LOGITS="0",
            LOG_PROBS_CHUNK_SIZE="512",
            RUNTIME_ENV_JSON=json.dumps({"env_vars": {"RELAX_SELECTIVE_LOGITS": "1"}}),
            GLOO_SOCKET_IFNAME="eth0",
            NCCL_SOCKET_IFNAME="eth0",
        )
        subprocess.run(["bash", str(sft_script)], cwd=tmpdir, env=run_env, check=True, capture_output=True, text=True)
        ray_args = captured.read_text().splitlines()
        assert ray_args[ray_args.index("--log-probs-chunk-size") + 1] == "512"
        runtime = next(arg.partition("=")[2] for arg in ray_args if arg.startswith("--runtime-env-json="))
        env_vars = json.loads(runtime)["env_vars"]
        assert env_vars["RELAX_SELECTIVE_LOGITS"] == "0"
        assert env_vars["GLOO_SOCKET_IFNAME"] == "eth0"
        assert env_vars["NCCL_SOCKET_IFNAME"] == "eth0"
        assert env_vars["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


class _FakeNPUTensor(torch.Tensor):
    @property
    def device(self):
        return SimpleNamespace(type="npu")

    @property
    def is_cuda(self):
        return True


class _CuSeqlensSpy(torch.Tensor):
    conversions = []

    def to(self, *args, **kwargs):
        result = super().to(*args, **kwargs)
        if kwargs.get("dtype") is torch.int32:
            self.conversions.append((result.device.type, result.dtype))
        return result


def _make_packed_vision_attention():
    from relax.models.muse_glimmer.model import MuseGlimmerVisionAttention

    config = MuseGlimmerVisionConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        patch_size=2,
        patch_temporal=1,
        merge_size=2,
        pos_emb_height=2,
        pos_emb_width=2,
        max_position_embeddings=4,
        layer_types=["full_attention"],
    )
    attention = MuseGlimmerVisionAttention(config)
    attention.q_proj = torch.nn.Identity()
    attention.k_proj = torch.nn.Identity()
    attention.v_proj = torch.nn.Identity()
    attention.proj = torch.nn.Identity()
    return attention


def test_muse_glimmer_vision_attention_npu_dispatch(monkeypatch):
    """NPU dispatch uses device.type even when transfer_to_npu aliases is_cuda."""
    attention = _make_packed_vision_attention()
    hidden_states = torch.tensor(
        [[float(index + channel) for channel in range(8)] for index in range(3)],
        dtype=torch.bfloat16,
    ).as_subclass(_FakeNPUTensor)
    cu_seqlens = torch.tensor([0, 2, 3], dtype=torch.int64).as_subclass(_CuSeqlensSpy)
    _CuSeqlensSpy.conversions.clear()
    position_embeddings = (torch.ones(3, 4), torch.zeros(3, 4))
    npu_attention = Mock(return_value=(hidden_states.reshape(3, 2, 4),))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_fusion_attention=npu_attention))

    output = attention(hidden_states, cu_seqlens, position_embeddings)

    npu_attention.assert_called_once()
    args, kwargs = npu_attention.call_args
    assert args[3] == 2
    assert args[4] == "TND"
    assert kwargs["actual_seq_qlen"] == [2, 3]
    assert kwargs["actual_seq_kvlen"] == [2, 3]
    assert kwargs["keep_prob"] == 1.0
    assert kwargs["pre_tockens"] == 2147483647
    assert kwargs["next_tockens"] == 2147483647
    assert kwargs["sparse_mode"] == 0
    assert _CuSeqlensSpy.conversions == [("cpu", torch.int32)]
    assert torch.equal(output, hidden_states)


def test_muse_glimmer_vision_attention_fp32_fallback(monkeypatch):
    attention = _make_packed_vision_attention()
    hidden_states = torch.tensor(
        [[float(index * 2 + channel) / 8 for channel in range(8)] for index in range(3)],
        dtype=torch.float32,
    ).as_subclass(_FakeNPUTensor)
    cu_seqlens = torch.tensor([0, 2, 3], dtype=torch.int32)
    position_embeddings = (torch.ones(3, 4), torch.zeros(3, 4))
    npu_attention = Mock()
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_fusion_attention=npu_attention))

    output = attention(hidden_states, cu_seqlens, position_embeddings)

    npu_attention.assert_not_called()
    reference = hidden_states.as_subclass(torch.Tensor)
    expected = []
    for start, end in ((0, 2), (2, 3)):
        values = reference[start:end].reshape(end - start, 2, 4).transpose(0, 1).unsqueeze(0)
        weights = torch.matmul(values, values.transpose(-2, -1)) * 0.5
        probabilities = torch.softmax(weights, dim=-1)
        expected.append(torch.matmul(probabilities, values).squeeze(0).transpose(0, 1).reshape(end - start, 8))
    torch.testing.assert_close(output.as_subclass(torch.Tensor), torch.cat(expected))


def test_muse_glimmer_launch_adapter_clears_external_package_only(tmp_path):
    """Muse launch adapter keeps POLICY_ENV_VARS empty (leaving global ASCEND_USE_FIA untouched)
    and drops only the Muse external package for auxiliary engines."""
    import json

    from relax.backends.sglang import model_launch_adapters
    from relax.backends.sglang import muse_glimmer as muse_adapter

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}))
    assert muse_adapter.POLICY_ENV_VARS == ()
    assert model_launch_adapters(str(tmp_path), hook="clear_policy_settings") == (muse_adapter,)

    aux_args = SimpleNamespace(sglang_external_model_package="relax.models.muse_glimmer.sglang")
    aux_env = {
        "ASCEND_USE_FIA": "1",
        "SGLANG_EXTERNAL_MODEL_PACKAGE": "relax.models.muse_glimmer.sglang",
        "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE": "relax.models.muse_glimmer.sglang",
        "SGLANG_EXTERNAL_MM_MODEL_ARCH": "MuseGlimmerForConditionalGeneration",
    }
    muse_adapter.clear_policy_settings(aux_args, aux_env, keep_model_package=False)
    assert aux_args.sglang_external_model_package is None
    assert aux_env == {"ASCEND_USE_FIA": "1"}


def test_muse_glimmer_provider_to_model_config_preserves_dynamic_npu_attrs(monkeypatch):
    """Dynamic runtime attributes attached to MuseGlimmerModelProvider survive to_model_config()
    without deepcopying or leaking provider-only fields."""
    import dataclasses
    from typing import Any

    from relax.models.muse_glimmer import provider as provider_mod

    @dataclasses.dataclass
    class _FakeTransformerConfig:
        num_layers: int = 2
        hidden_size: int = 16
        params_dtype: Any = torch.bfloat16
        pipeline_dtype: Any = None
        pipeline_model_parallel_size: int = 1
        num_layers_in_first_pipeline_stage: int | None = None
        num_layers_in_last_pipeline_stage: int | None = None
        init_method: Any = None
        embedding_init_method: Any = None
        output_layer_init_method: Any = None
        init_method_std: float = 0.02

        def finalize(self) -> None:
            self.finalized = True

    monkeypatch.setattr(provider_mod, "MuseGlimmerTransformerConfig", _FakeTransformerConfig)

    class _Uncopyable:
        def __deepcopy__(self, memo):
            raise TypeError("cannot deepcopy")

    @dataclasses.dataclass
    class _MiniProvider(_FakeTransformerConfig):
        vocab_size: int = 32
        should_pad_vocab: bool = False
        make_vocab_size_divisible_by: int = 8
        seq_length: int = 64
        parallel_output: bool = True
        share_embeddings_and_output_weights: bool = False
        hybrid_layer_pattern: str = "**"
        position_embedding_type: str = "rope"
        rotary_percent: float = 1.0
        rotary_base: float = 500_000.0
        seq_len_interpolation_factor: float | None = None
        fp16_lm_cross_entropy: bool = False
        vision: Any = "provider-vision"
        image_token_id: int = 1
        video_token_id: int = 2
        bos_token_id: int | None = 3
        eos_token_id: int | list[int] | None = 4
        pad_token_id: int | None = 5
        vision_output_size: int = 8
        projector_hidden_size: int = 8
        projector_hidden_activation: str = "gelu"
        freeze_language_model: bool = False
        freeze_vision_model: bool = False
        freeze_vision_projection: bool = False
        recompute_vision_layers: bool = False
        to_model_config = provider_mod.MuseGlimmerModelProvider.to_model_config

    prov = _MiniProvider()
    marker = _Uncopyable()
    prov.use_ascend_mc2 = True
    prov.runtime_handle = marker
    prov._private_state = "ignored"

    model_cfg = prov.to_model_config()
    assert model_cfg.transformer.finalized is True
    assert model_cfg.transformer.use_ascend_mc2 is True
    assert model_cfg.transformer.runtime_handle is marker
    assert not hasattr(model_cfg.transformer, "_private_state")
    assert not hasattr(model_cfg.transformer, "vision")


def test_muse_glimmer_model_scatter_features_matches_and_validates():
    """MuseGlimmerModel._scatter_features scatters vision features without boolean-index copies."""
    from relax.models.muse_glimmer.model import MuseGlimmerModel

    embeds = torch.zeros(1, 5, 4)
    input_ids = torch.tensor([[10, 99, 20, 99, 30]])
    feats = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)
    out = MuseGlimmerModel._scatter_features(embeds, input_ids, feats, token_id=99)
    assert torch.equal(out[0, 1], feats[0])
    assert torch.equal(out[0, 3], feats[1])
    assert torch.equal(out[0, 0], torch.zeros(4))

    with pytest.raises(ValueError, match="token count mismatch"):
        MuseGlimmerModel._scatter_features(embeds, input_ids, feats[:1], token_id=99)


def test_muse_glimmer_provider_configure_runtime_vpp2_hybrid_pattern():
    """SFT VPP=2 hybrid_layer_pattern validates 8 segments and enables dynamic min-G grouping."""
    from relax.models.muse_glimmer.provider import MuseGlimmerModelProvider

    pattern = "****|*******|********|*******|*****|*******|*******|*******"
    provider = MuseGlimmerModelProvider(
        num_layers=52,
        hidden_size=256,
        ffn_hidden_size=512,
        num_attention_heads=4,
        num_query_groups=2,
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
        num_layers_in_first_pipeline_stage=10,
        num_layers_in_last_pipeline_stage=12,
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    args = SimpleNamespace(
        loss_type="sft",
        hybrid_layer_pattern=pattern,
        use_dynamic_batch_size=True,
        freeze_language_model=False,
        freeze_vision_model=True,
        freeze_vision_projection=False,
        recompute_granularity="full",
    )
    provider.configure_runtime(args)
    assert provider.hybrid_layer_pattern == pattern
    assert provider.num_layers_in_first_pipeline_stage is None
    assert provider.num_layers_in_last_pipeline_stage is None
    assert getattr(provider, "relax_min_vp_group", False) is True
    assert provider.microbatch_group_size_per_vp_stage == 4

    model_cfg = provider.to_model_config()
    assert model_cfg.hybrid_layer_pattern == pattern
    assert getattr(model_cfg.transformer, "relax_min_vp_group", False) is True
    assert model_cfg.transformer.microbatch_group_size_per_vp_stage == 4

    # Invalid segment count, empty segment, and mismatched layer count are rejected.
    for bad_pattern in (
        "****|*******|********|*******",
        "****||********|*******|*****|*******|*******|*******",
        "***|*******|********|*******|*****|*******|*******|*******",
    ):
        bad_args = SimpleNamespace(**{**vars(args), "hybrid_layer_pattern": bad_pattern})
        with pytest.raises(ValueError, match="nonempty Muse segments"):
            provider.configure_runtime(bad_args)

    # Non-SFT runs do not activate relax_min_vp_group.
    rl_provider = MuseGlimmerModelProvider(
        num_layers=52,
        hidden_size=256,
        ffn_hidden_size=512,
        num_attention_heads=4,
        num_query_groups=2,
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    rl_args = SimpleNamespace(**{**vars(args), "loss_type": "policy_loss"})
    rl_provider.configure_runtime(rl_args)
    assert getattr(rl_provider, "relax_min_vp_group", False) is False

    # Static SFT with VPP > 1 still initializes microbatch_group_size_per_vp_stage to pp_size without relax_min_vp_group.
    static_provider = MuseGlimmerModelProvider(
        num_layers=52,
        hidden_size=256,
        ffn_hidden_size=512,
        num_attention_heads=4,
        num_query_groups=2,
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
        microbatch_group_size_per_vp_stage=1,
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    static_args = SimpleNamespace(**{**vars(args), "use_dynamic_batch_size": False})
    static_provider.configure_runtime(static_args)
    assert static_provider.microbatch_group_size_per_vp_stage == 4
    assert getattr(static_provider, "relax_min_vp_group", False) is False
