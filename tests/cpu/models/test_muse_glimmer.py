# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU unit tests for Meta Muse Glimmer 1.0/1.5 integration in Relax."""

from __future__ import annotations

import math
import sys
from types import ModuleType, SimpleNamespace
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
from tests.cpu.backends.sglang.test_router_registration import sglang_engine_module as sglang_engine_module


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
    assert is_muse_glimmer_chat_template("<|start|>assistant to=self<|message|>")
    assert is_muse_glimmer_chat_template("<atem:function_calls>")
    assert not is_muse_glimmer_chat_template("<|im_start|>assistant\n")

    msgs = [
        {"role": "user", "content": "Find the text"},
        {
            "role": "assistant",
            "content": '<think>Need to zoom in.</think><tool_call>{"name":"crop","arguments":{"image":"img_1","x":10,"y":20,"width":30,"height":40}}</tool_call>',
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

    def _attention(*args, **kwargs):
        assert all(tensor.device.type == "npu" for tensor in args[:3])
        return (args[2],)

    npu_attention = Mock(side_effect=_attention)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_fusion_attention=npu_attention))
    output = attention(hidden_states, cu_seqlens, position_embeddings)

    npu_attention.assert_called_once()
    args, kwargs = npu_attention.call_args
    assert args[3:] == (attention.num_heads, "TND")
    assert kwargs["actual_seq_qlen"] == [2, 3]
    assert kwargs["actual_seq_kvlen"] == [2, 3]
    assert kwargs["scale"] == attention.head_dim**-0.5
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


def _transformer_engine_npu_modules():
    backends = pytest.importorskip(
        "transformer_engine.pytorch.attention.dot_product_attention.backends",
        reason="TransformerEngineNPU is not importable in this CPU environment",
    )
    attention = pytest.importorskip(
        "transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention",
        reason="TransformerEngineNPU is not importable in this CPU environment",
    )
    return backends, attention


def test_transformer_engine_npu_swa_config():
    backends, _ = _transformer_engine_npu_modules()

    assert backends.get_fa_config("causal", (2047, 0)) == {
        "pre_tokens": 2047,
        "next_tokens": 0,
        "sparse_mode": 4,
    }
    assert backends.get_fa_config("causal", (15, -1))["next_tokens"] == 0
    for window_size in (None, (-1, -1), (-1, 0)):
        assert backends.get_fa_config("causal", window_size)["sparse_mode"] == 2
    with pytest.raises(ValueError, match="non-negative"):
        backends.get_fa_config("causal", (-1, 1))
    with pytest.raises(ValueError, match="non-negative"):
        backends.get_fa_config("no_mask", (15, -1))


def test_transformer_engine_npu_window_override_and_compressed_mask(monkeypatch):
    backends, attention_module = _transformer_engine_npu_modules()
    attention = attention_module.DotProductAttention(num_attention_heads=1, kv_channels=4, window_size=(15, 0))
    compressed_mask = torch.tensor([[False]])
    monkeypatch.setattr(backends, "get_compressed_causal_mask", lambda: compressed_mask)

    class _Recorder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return args[0]

    recorder = _Recorder()
    attention.core_attention = recorder
    query = torch.randn(3, 1, 1, 4)
    attention(query, query, query)
    attention(query, query, query, window_size=(7, 0))

    assert [kwargs["window_size"] for _, kwargs in recorder.calls] == [(15, 0), (7, 0)]
    assert all(args[3] is compressed_mask for args, _ in recorder.calls)


def test_transformer_engine_npu_swa_rejects_context_parallel(monkeypatch):
    _, attention_module = _transformer_engine_npu_modules()
    monkeypatch.setattr(
        attention_module,
        "get_distributed_world_size",
        lambda group=None: 1 if group is None else 2,
    )
    monkeypatch.setattr(attention_module.torch.distributed, "get_rank", lambda group=None: 0)

    with pytest.raises(NotImplementedError, match=r"Context Parallelism \(cp_size > 1\)"):
        attention_module.DotProductAttention(
            num_attention_heads=1,
            kv_channels=4,
            window_size=(15, 0),
            cp_group=[object()],
        )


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

    from relax.utils.training.muse_glimmer_flops import estimate_muse_glimmer_flops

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
        '<atem:function_calls><atem:invoke name="crop"><atem:parameter name="x">5</atem:parameter></atem:invoke></atem:function_calls>'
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
            '<atem:function_calls><atem:invoke name="crop"><atem:parameter name="x">5</atem:invoke></atem:function_calls>'
        )
    with pytest.raises(ValueError, match="ATEM"):
        mod.extract_calls(
            '<atem:function_calls><atem:invoke name="crop"><atem:parameter name="x">5</atem:parameter></atem:invoke>'
        )

    # Malformed assistant to=tool_call raises ValueError
    with pytest.raises(ValueError):
        mod.extract_calls("<|start|>assistant to=tool_call<|message|>not-json<response>A</response>")


def test_sglang_rollout_sanitizes_processor_media_tokens(monkeypatch):
    """Rollout media sanitization handles Muse processor IDs, text-only models, empty responses, and multi-EOS lists."""
    from types import SimpleNamespace

    rollout_module = ModuleType("relax.distributed.ray.rollout")
    rollout_module._log_rollout_data = Mock()
    monkeypatch.setitem(sys.modules, "relax.distributed.ray.rollout", rollout_module)
    lifecycle_module = ModuleType("relax.utils.tq.lifecycle")
    lifecycle_module.clear_training_partition = Mock()
    monkeypatch.setitem(sys.modules, "relax.utils.tq.lifecycle", lifecycle_module)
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
                        '<|start|>assistant to=tool_call<|message|>{"name":"crop","arguments":{"image":"img_1","x":20}}<|eot|>'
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
                function=SimpleNamespace(name="crop", arguments='{"image": "img_3", "x": 5}'),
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
    assert common.extract_calls(out_text.rsplit("</think>", 1)[-1]) == [
        {"name": "crop", "arguments": {"image": "img_3", "x": 5}}
    ]

    # Empty tool_calls with finish_reason="tool_calls" must still fail as server_finish_error
    bad_runner = _make_runner(
        SimpleNamespace(content="", reasoning_content=None, tool_calls=[]), finish_reason="tool_calls"
    )
    with pytest.raises(ValueError, match="finish_reason"):
        bad_runner.infer([{"role": "user", "parts": [{"text": "hi"}]}], system_instruction=sys_prompt)
    assert bad_runner.error == "server_finish_error"


@pytest.mark.parametrize(
    ("model_type", "megatron_to_hf_mode", "use_tensor_update"),
    [
        pytest.param("muse_glimmer", "bridge", True, id="muse-bridge-non-colocate-uses-tensor"),
        pytest.param("qwen3_vl", "bridge", False, id="non-muse-bridge-non-colocate-uses-distributed"),
        pytest.param("muse_glimmer", "raw", False, id="muse-raw-non-colocate-uses-distributed"),
    ],
)
def test_actor_bridge_mode_selects_weight_updater_from_model_assets(
    monkeypatch, model_type, megatron_to_hf_mode, use_tensor_update
):
    """actor._init_weight_management selects tensor sync for Muse bridge mode without changing non-Muse routing."""
    from relax.backends.megatron import actor as actor_module

    backuper = SimpleNamespace(backup=Mock(), get=Mock(return_value={}))
    monkeypatch.setattr(actor_module.TensorBackuper, "create", lambda **kwargs: backuper)
    tensor_updater = SimpleNamespace(actor_weight_retention_requested=False)
    distributed_updater = SimpleNamespace(actor_weight_retention_requested=False)
    tensor_cls = Mock(return_value=tensor_updater)
    distributed_cls = Mock(return_value=distributed_updater)
    monkeypatch.setattr(actor_module, "UpdateWeightFromTensor", tensor_cls)
    monkeypatch.setattr(actor_module, "UpdateWeightFromDistributed", distributed_cls)

    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor.role = "actor"
    actor.model = []
    actor.hf_config = SimpleNamespace(model_type=model_type)
    actor.args = SimpleNamespace(
        colocate=False,
        megatron_to_hf_mode=megatron_to_hf_mode,
        fully_async=False,
        hybrid=False,
        hybrid_weights_backuper_on_gpu=False,
        enable_weights_backuper=False,
        use_shard_p2p_weight_sync=False,
        keep_old_actor=False,
        model_name="test-model",
    )
    actor._switch_model = Mock()
    actor._resolve_push_quantization_config = Mock(return_value=None)

    actor._init_weight_management(
        with_ref=False, with_opd_teacher=False, resumed_from_megatron=False, loaded_rollout_id=0
    )

    if use_tensor_update:
        assert actor.weight_updater is tensor_updater
        tensor_cls.assert_called_once()
        distributed_cls.assert_not_called()
    else:
        assert actor.weight_updater is distributed_updater
        distributed_cls.assert_called_once()
        tensor_cls.assert_not_called()


@pytest.mark.parametrize(
    ("model_type", "is_npu", "initial_fia", "expected_fia"),
    [
        pytest.param("muse_glimmer", True, None, "1", id="muse-on-npu-sets-fia"),
        pytest.param("qwen3_vl", True, None, None, id="non-muse-on-npu-leaves-unset"),
        pytest.param("muse_glimmer", True, "0", "0", id="preexisting-fia-not-overwritten"),
        pytest.param("muse_glimmer", False, None, None, id="non-npu-leaves-unset"),
    ],
)
def test_sglang_engine_sets_ascend_use_fia_for_muse_glimmer_on_npu(
    monkeypatch, sglang_engine_module, tmp_path, model_type, is_npu, initial_fia, expected_fia
):
    """SGLangEngine._init_normal sets ASCEND_USE_FIA=1 only for muse_glimmer on NPU when unset."""
    import json
    import os

    engine_mod = sglang_engine_module
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    if initial_fia is None:
        monkeypatch.delenv("ASCEND_USE_FIA", raising=False)
    else:
        monkeypatch.setenv("ASCEND_USE_FIA", initial_fia)
    monkeypatch.setattr(engine_mod.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    monkeypatch.setattr(engine_mod.device_utils, "is_npu_available", is_npu)
    launch = Mock(return_value=SimpleNamespace(is_alive=lambda: False))
    monkeypatch.setattr(engine_mod, "launch_server_process", launch)
    monkeypatch.setattr(
        engine_mod, "ServerArgs", lambda **kw: SimpleNamespace(dp_size=1, disaggregation_bootstrap_port=None)
    )

    engine = engine_mod.SGLangEngine.__new__(engine_mod.SGLangEngine)
    engine.server_host = "127.0.0.1"
    engine.server_port = 30000
    engine._is_scaled_out = False
    engine.is_policy_engine = True
    engine._skip_router_registration = True
    engine.worker_type = "regular"
    engine.args = SimpleNamespace(
        train_backend="megatron",
        debug_rollout_only=False,
        optimize_routing_replay=False,
        sglang_external_model_package=None,
        warm_hf_checkpoint_page_cache=False,
        record_memory_history=False,
    )

    engine._init_normal(
        {"host": "127.0.0.1", "port": 30000, "model_path": str(tmp_path), "load_format": "auto"},
        apply_policy_load_plan=False,
    )

    launch.assert_called_once()
    assert engine.process is launch.return_value
    assert os.environ.get("ASCEND_USE_FIA") == expected_fia
