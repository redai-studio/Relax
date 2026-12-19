# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-GPU regressions for Qwen4 rollout vs training reduction order."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.usefixtures("sglang_cuda")
def test_qwen4_router_retains_full_softmax_rounding(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

    from relax.utils.train_infer_bitwise import QWEN4_ROLLOUT_ENV

    # Run 141 on Hopper. Normalizing the winning logits directly changes
    # seven FP32 weights even though the same eight experts are selected.
    for key, value in QWEN4_ROLLOUT_ENV.items():
        monkeypatch.setenv(key, value)
    logits = torch.randn((1, 256), generator=torch.Generator().manual_seed(42), device="cpu").cuda()
    weights, ids = moe_fused_gate(logits, None, 8, scoring_func="softmax", renormalize=True)
    assert ids.tolist() == [[66, 45, 201, 175, 231, 128, 0, 61]]
    assert weights.view(torch.int32).tolist() == [
        [1041942321, 1041020361, 1040921786, 1040160936, 1039547186, 1038637156, 1038572649, 1037374449]
    ]


@pytest.mark.usefixtures("sglang_cuda")
def test_qwen4_mrope_keeps_training_rounding(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
    from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer

    # One TP4 row. At position 4, rotating (1, 1) with BF16 rather than
    # FP32 cos/sin changes the leading element before the FP4 KV round trip.
    layer = Qwen3_5AttentionDecoderLayer.__new__(Qwen3_5AttentionDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.attn_output_gate = True
    layer.num_heads, layer.num_kv_heads, layer.head_dim = 4, 1, 256
    layer.q_size, layer.kv_size = 1024, 256
    layer.rotary_emb = MRotaryEmbedding(
        256, 64, 128, 10_000_000, True, torch.float32, mrope_section=[11, 11, 10], mrope_interleaved=True
    ).cuda()
    layer.rotary_emb.min_kv_head_tile = 2
    qkv = torch.ones((1, 2560), device="cuda", dtype=torch.bfloat16)
    layer.q_norm = layer.k_norm = SimpleNamespace(weight=qkv.new_zeros(256), variance_epsilon=1e-6)
    layer.qkv_proj = Mock(return_value=(qkv, None))
    positions = torch.full((3, 1), 4, device="cuda", dtype=torch.long)
    monkeypatch.delenv("RELAX_TRAIN_INFER_BITWISE", raising=False)
    native, *_ = layer._prepare_qkv_gate(positions, qkv, None)
    monkeypatch.setenv("RELAX_TRAIN_INFER_BITWISE", "1")
    q, k, *_ = layer._prepare_qkv_gate(positions, qkv, None)
    assert native[0, 0].item() == 0.10302734375
    assert q[0, 0].item() == k[0, 0].item() == 0.10546875
    assert layer.rotary_emb.cos_sin_cache.dtype == torch.bfloat16


@pytest.mark.usefixtures("sglang_cuda")
def test_qwen4_qsa_pool_keeps_training_rounding_under_batch_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.srt.batch_invariant_ops import (
        disable_batch_invariant_mode,
        enable_batch_invariant_mode,
        is_batch_invariant_mode_enabled,
    )
    from sglang.srt.layers.attention.qsa.kernel import average_pool_qsa_keys

    from relax.models.qwen4.qsa import _pool_qsa_keys

    # Run 126, sample 535, layer 8, block 574, channel 62. The ordered FP32
    # average is one FP32 ulp below the BF16 midpoint 0.4365234375. The BI
    # mean reduction landed on the midpoint, rounding up and changing top-k.
    groups = torch.zeros((1, 4, 1, 128), dtype=torch.bfloat16, device="cuda")
    groups[0, :, 0, 62] = groups.new_tensor([0.91015625, 0.56640625, -7.916241884231567e-08, 0.26953125])
    training = _pool_qsa_keys(groups.view(4, 128), torch.zeros(1, dtype=torch.long, device="cuda"))
    assert training[0, 62].item() == 0.435546875

    monkeypatch.setenv("SGLANG_QSA_DETERMINISTIC_TOPK", "1")
    was_enabled = is_batch_invariant_mode_enabled()
    try:
        if not was_enabled:
            enable_batch_invariant_mode(enable_bmm=False)
        serving = average_pool_qsa_keys(groups)
    finally:
        if not was_enabled:
            disable_batch_invariant_mode()
    torch.testing.assert_close(serving.view(torch.int16), training[:, None].view(torch.int16), rtol=0, atol=0)


def _decode_gate(key: torch.Tensor, query: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.qwen4_exp import Qwen4ExpPLELayer

    # Supply the already normalized inputs at the projection boundary and
    # isolate the downstream stateful convolution. The layer executes the
    # actual BF16 dot product, scaling and decode gate/value kernel.
    rows, streams, width = key.shape
    layer = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    torch.nn.Module.__init__(layer)
    layer.hc_count, layer.hidden_size = streams, width
    layer._prefetch_state = None
    layer.ple_embedding = Mock(enable_ple_fusion=False, return_value=None)
    layer.key_proj = Mock(return_value=(key.flatten(1), None))
    layer.value_proj = Mock(return_value=(value, None))
    layer.norm_key = torch.nn.Identity()
    layer.norm_query = torch.nn.Identity()
    layer.norm_conv = torch.nn.Identity()
    layer._short_conv = Mock(return_value=torch.zeros_like(query.flatten(1)))
    batch = SimpleNamespace(processed_tokens=rows, physical_tokens=rows, use_decode_fast_path=True)
    forward_batch = SimpleNamespace(_original_forward_mode=None, forward_mode=ForwardMode.DECODE)
    return layer(query.flatten(1), forward_batch, batch).view_as(key)


@pytest.mark.usefixtures("sglang_cuda")
def test_qwen4_ple_decode_gate_matches_training_below_four_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.srt.runtime_context import get_exec, publish, restore_context, snapshot_context
    from sglang.srt.server_args import ServerArgs

    from relax.models.qwen4.ple import gated_value

    # Run 127, sample 3708, position 10367. Recreate the -1024 / -1032
    # BF16 boundary without storing a model activation. Two half-ulp terms
    # disappear separately in FP32 or cross the midpoint when summed first.
    # Vary their spacing across streams to exercise different vector widths.
    key = torch.zeros((4, 4, 2048), dtype=torch.bfloat16, device="cuda")
    key[:, :, 0] = -1024
    key[:, :, 16] = -4
    key[:, :, 1] = -(2**-14)
    for stream, stride in enumerate((64, 128, 256, 512)):
        key[:, stream, stride + 1] = -(2**-14)
    query = torch.ones_like(key)
    value = torch.arange(1, 5, dtype=key.dtype, device="cuda")[:, None].expand(-1, 2048).contiguous()
    training = gated_value(key, query, value)
    assert torch.isfinite(training).all() and training.count_nonzero() == training.numel()

    monkeypatch.delenv("RELAX_QWEN38_PLE_MCORE_GATE", raising=False)
    state = snapshot_context()
    try:
        publish(ServerArgs(model_path="dummy"), role="test")
        with get_exec().deterministic.override(enable_deterministic_inference=True):
            for rows in (1, 2, 3, 4):
                serving = _decode_gate(key[:rows], query[:rows], value[:rows])
                torch.testing.assert_close(
                    serving.view(torch.int16), training[:rows].view(torch.int16), rtol=0, atol=0, msg=f"{rows=}"
                )
    finally:
        restore_context(state)
