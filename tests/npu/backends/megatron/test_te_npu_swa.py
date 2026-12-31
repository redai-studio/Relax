# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Ascend 910C tests for TransformerEngineNPU causal sliding-window attention."""

import math

import pytest
import torch
import torch.nn.functional as F


def _transformer_engine_npu_modules():
    backends = pytest.importorskip(
        "transformer_engine.pytorch.attention.dot_product_attention.backends",
        reason="TransformerEngineNPU is not importable in this environment",
    )
    attention = pytest.importorskip(
        "transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention",
        reason="TransformerEngineNPU is not importable in this environment",
    )
    if not hasattr(backends, "get_fa_config") or not hasattr(backends, "get_compressed_causal_mask"):
        pytest.skip("Requires TransformerEngineNPU with the Ascend sliding-window patch")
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
    with pytest.raises(ValueError, match="window_size\\[1\\] == 0"):
        backends.get_fa_config("causal", (15, 1))
    for unsupported in ("no_mask", "arbitrary", "causal_bottom_right", "padding_causal_bottom_right"):
        with pytest.raises(NotImplementedError, match="Sliding Window Attention"):
            backends.get_fa_config(unsupported, (15, 0))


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

    with pytest.raises(NotImplementedError, match="Sliding Window Attention"):
        attention(query, query, query, attn_mask_type="no_mask", window_size=(7, 0))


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


def test_transformer_engine_npu_swa_forward_backward_numerical_parity():
    """Verify tiny-tensor causal SWA forward/backward on real Ascend 910C against eager PyTorch."""
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("Ascend NPU device is not available")
    _, attention_module = _transformer_engine_npu_modules()

    torch.manual_seed(0)
    seq_len, batch, n_heads, head_dim, left_window = 12, 1, 2, 64, 3
    q_ref = torch.randn(seq_len, batch, n_heads, head_dim, device="npu", dtype=torch.bfloat16, requires_grad=True)
    k_ref = torch.randn(seq_len, batch, n_heads, head_dim, device="npu", dtype=torch.bfloat16, requires_grad=True)
    v_ref = torch.randn(seq_len, batch, n_heads, head_dim, device="npu", dtype=torch.bfloat16, requires_grad=True)

    q_te = q_ref.detach().clone().requires_grad_(True)
    k_te = k_ref.detach().clone().requires_grad_(True)
    v_te = v_ref.detach().clone().requires_grad_(True)

    attn = attention_module.DotProductAttention(
        num_attention_heads=n_heads,
        kv_channels=head_dim,
        attn_mask_type="causal",
        window_size=(left_window, 0),
        qkv_format="sbhd",
    ).to("npu")

    out_te = attn(q_te, k_te, v_te, attn_mask_type="causal", window_size=(left_window, 0))
    grad_out = torch.randn_like(out_te)
    out_te.backward(grad_out)

    # Eager FP32 causal sliding-window reference (inclusive look-back of left_window + 1 tokens).
    q_bhsd = q_ref.float().permute(1, 2, 0, 3)
    k_bhsd = k_ref.float().permute(1, 2, 0, 3)
    v_bhsd = v_ref.float().permute(1, 2, 0, 3)
    scores = torch.matmul(q_bhsd, k_bhsd.transpose(-2, -1)) / math.sqrt(head_dim)
    pos = torch.arange(seq_len, device="npu")
    dist = pos[:, None] - pos[None, :]
    allow = (dist >= 0) & (dist <= left_window)
    scores = scores.masked_fill(~allow[None, None, :, :], float("-inf"))
    probs = F.softmax(scores, dim=-1)
    out_ref = (
        torch.matmul(probs, v_bhsd).permute(2, 0, 1, 3).reshape(seq_len, batch, n_heads * head_dim).to(torch.bfloat16)
    )
    out_ref.backward(grad_out)

    torch.testing.assert_close(out_te, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(q_te.grad, q_ref.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_te.grad, k_ref.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(v_te.grad, v_ref.grad, atol=3e-2, rtol=3e-2)
