# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA GPU")
def test_qwen38_decode_matches_materialized_bf16_qk(monkeypatch: pytest.MonkeyPatch) -> None:
    l2norm = pytest.importorskip("fla.modules.l2norm").l2norm
    module = pytest.importorskip("sglang.kernels.ops.attention.fla.fused_recurrent")
    decode = module.fused_recurrent_gated_delta_rule_packed_decode

    batch, heads, value_heads, key_dim, value_dim = 8, 2, 4, 128, 128
    torch.manual_seed(123)
    q = torch.randn(batch, heads, key_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(batch, value_heads, value_dim, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(batch, value_heads, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    a_log = torch.randn(value_heads, device="cuda")
    bias = torch.randn_like(a_log)
    initial = torch.randn(batch, value_heads, value_dim, key_dim, device="cuda") * 0.1
    packed = torch.cat([q.flatten(1), k.flatten(1), v.flatten(1)], dim=-1)

    # Megatron materializes FLA-normalized Q/K in BF16 before the recurrence.
    query = l2norm(q).float().repeat_interleave(value_heads // heads, dim=1) * key_dim**-0.5
    key = l2norm(k).float().repeat_interleave(value_heads // heads, dim=1)
    decay = -a_log.exp() * F.softplus(a.float() + bias)
    beta = b.float().sigmoid().to(b.dtype).float()
    state = initial * decay.exp()[:, :, None, None]
    residual = (v.float() - (state * key[:, :, None, :]).sum(-1)) * beta[:, :, None]
    state = state + residual[:, :, :, None] * key[:, :, None, :]
    expected = (state * query[:, :, None, :]).sum(-1).to(v.dtype)

    errors = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("RELAX_GDN_MATCH_TRAINING_QK_NORM", enabled)
        output = torch.empty(batch, 1, value_heads, value_dim, device="cuda", dtype=torch.bfloat16)
        decode(
            packed,
            a,
            b,
            a_log,
            bias,
            key_dim**-0.5,
            initial.clone(),
            output,
            torch.arange(batch, device="cuda"),
            use_qk_l2norm_in_kernel=True,
        )
        errors.append((output[:, 0].float() - expected.float()).abs().mean().item())
    assert errors[1] < 1e-7
    assert errors[1] < errors[0] * 0.01


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or not torch.cuda.is_bf16_supported(),
    reason="Fullcore GDN prefill requires a BF16 CUDA GPU",
)
def test_qwen38_fullcore_prefill_updates_padded_pool_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

    monkeypatch.setenv("RELAX_GDN_PREFILL_FULLCORE", "1")
    monkeypatch.setenv("RELAX_GDN_PREFILL_BETA_BF16", "1")
    heads, dim = 2, 128
    width = heads * dim * dim
    backing = torch.full((3, width + 32), -1.0, device="cuda", dtype=torch.float32)
    pool = backing[:, :width].view(3, heads, dim, dim)
    pool[1].zero_()
    expected = backing.clone()

    # One token, zero initial state, unit beta and k=e0. The update writes
    # the value vector to column zero of the live slot only.
    expected[1, :width:dim] = 1
    k = torch.zeros(1, 1, heads, dim, device="cuda", dtype=torch.bfloat16)
    k[..., 0] = 1
    gate = torch.zeros(1, 1, heads, device="cuda")
    chunk_gated_delta_rule(
        q=k,
        k=k,
        v=torch.ones_like(k),
        g=gate,
        beta=torch.ones_like(gate),
        initial_state=pool,
        initial_state_indices=torch.tensor([1], device="cuda", dtype=torch.int32),
        cu_seqlens=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        inplace_update=True,
    )
    assert torch.equal(backing, expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or not torch.cuda.is_bf16_supported(),
    reason="GDN prefill requires a BF16 CUDA GPU",
)
@pytest.mark.parametrize(
    ("bf16", "mapped", "expected"), [(False, False, 193 / 256), (True, False, 0.75), (True, True, 0.75)]
)
def test_qwen38_native_prefill_beta_rounding(
    monkeypatch: pytest.MonkeyPatch, bf16: bool, mapped: bool, expected: float
) -> None:
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

    # Mapped outputs force the native fallback even when fullcore is requested.
    monkeypatch.setenv("RELAX_GDN_PREFILL_FULLCORE", "1" if mapped else "0")
    monkeypatch.setenv("RELAX_GDN_PREFILL_BETA_BF16", "1" if bf16 else "0")
    q = torch.zeros(1, 1, 2, 128, dtype=torch.bfloat16, device="cuda")
    q[..., 0] = 1
    gate = torch.zeros(1, 1, 2, dtype=torch.float32, device="cuda")
    state = torch.zeros(1, 2, 128, 128, dtype=torch.float32, device="cuda")
    target = torch.full((1, 2, 2, 128), -1, dtype=q.dtype, device="cuda")
    one = torch.tensor([1], dtype=torch.int32, device="cuda")
    # With q=k=e0 the only write is beta * 1.5. In BF16, beta rounds to 0.5
    # before multiplication. With FP32 beta the product rounds to 193/256.
    output, _, _ = chunk_gated_delta_rule(
        q=q,
        k=q,
        v=torch.full_like(q, 1.5),
        g=gate,
        beta=torch.full_like(gate, 0.5019),
        scale=1.0,
        initial_state=state,
        initial_state_indices=torch.tensor([0], dtype=torch.int32, device="cuda"),
        cu_seqlens=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        **({"out": target, "output_indices": one} if mapped else {}),
    )
    if mapped:
        assert torch.all(target[:, 0] == -1)
        output = target[:, 1:]
    torch.testing.assert_close(output, torch.full_like(q, expected), atol=0, rtol=0)
    expected_state = torch.zeros_like(state)
    expected_state[..., 0] = expected
    torch.testing.assert_close(state, expected_state, atol=0, rtol=0)
