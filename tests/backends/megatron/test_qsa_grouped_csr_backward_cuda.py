# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Single-GPU CUDA Triton parity tests for atomic-free CSR grouped QSA
backward."""

from __future__ import annotations

import pytest
import torch

from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped
from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped_csr_bwd as csr_bwd


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton CSR backward tests")


def _make_block_and_tail_indices(
    t_q: int,
    t_kv: int,
    max_blocks: int,
    *,
    unsorted: bool = False,
    seed: int = 77,
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    n_blocks = t_kv // 4
    s = max_blocks * 4 + 3
    indices = torch.full((t_q, s), -1, dtype=torch.int32)
    for t in range(t_q):
        if t == t_q - 1 and t_q >= 4:
            # Leave one row completely masked (-1) to verify lse == -inf handling.
            continue
        k_blk = min(max_blocks, n_blocks)
        perm = torch.randperm(n_blocks, generator=gen)[:k_blk]
        if not unsorted:
            perm = torch.sort(perm).values
        # Force tile 0 (tokens 0..3) into every active row to simulate a hot sink tile.
        if k_blk > 0 and 0 not in perm.tolist():
            perm[0] = 0
            if not unsorted:
                perm = torch.sort(perm).values
        # Also force token 31 (bit 31 of tile 0) into row 0 to test int32 sign-bit handling.
        if t == 0 and n_blocks > 7 and 7 not in perm.tolist():
            perm[-1] = 7
            if not unsorted:
                perm = torch.sort(perm).values
        toks = (perm[:, None] * 4 + torch.arange(4)).reshape(-1)
        indices[t, : toks.numel()] = toks.to(torch.int32)
        tail_base = min(t_kv - 3, (t % max(1, n_blocks)) * 4)
        for r in range(t % 4):
            cand = tail_base + r
            if cand not in toks.tolist() and 0 <= cand < t_kv:
                indices[t, toks.numel() + r] = cand
    return indices


def _assert_csr_matches(csr_gpu: csr_bwd.TokenKVTileCSR, csr_ref: csr_bwd.TokenKVTileCSR) -> None:
    torch.testing.assert_close(csr_gpu.tile_offsets.cpu(), csr_ref.tile_offsets)
    offsets = csr_ref.tile_offsets.tolist()
    gpu_q, gpu_m = csr_gpu.entry_query.cpu().tolist(), csr_gpu.entry_mask.cpu().tolist()
    ref_q, ref_m = csr_ref.entry_query.tolist(), csr_ref.entry_mask.tolist()
    for tile_id in range(csr_ref.n_tiles):
        lo, hi = offsets[tile_id], offsets[tile_id + 1]
        assert sorted(zip(gpu_q[lo:hi], gpu_m[lo:hi], strict=True)) == sorted(
            zip(ref_q[lo:hi], ref_m[lo:hi], strict=True)
        )


def _assert_matches_atomic(
    monkeypatch: pytest.MonkeyPatch,
    *,
    t_q: int,
    t_kv: int,
    hq: int,
    hk: int,
    bf16_products: bool,
    split_threshold: int,
    unsorted: bool,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    device = torch.device("cuda")
    d = 256
    scale = d**-0.5
    q = (torch.randn(t_q, hq, d, device=device, dtype=torch.bfloat16) * 0.25).requires_grad_()
    k = (torch.randn(t_kv, hk, d, device=device, dtype=torch.bfloat16) * 0.25).requires_grad_()
    v = (torch.randn(t_kv, hk, d, device=device, dtype=torch.bfloat16) * 0.25).requires_grad_()
    grad_out = torch.randn(t_q, hq, d, device=device, dtype=torch.bfloat16) * 0.25
    indices = _make_block_and_tail_indices(t_q, t_kv, max_blocks=40, unsorted=unsorted, seed=seed + 35).to(device)

    _assert_csr_matches(
        csr_bwd.build_token_kv_tile_csr(indices, t_kv),
        csr_bwd.build_token_kv_tile_csr_torch(indices.cpu(), t_kv),
    )

    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", "0")
    fn = grouped.attention_bf16 if bf16_products else grouped.attention
    out_ref = fn(q, k, v, indices, scale)
    out_ref.backward(grad_out)
    dq_ref, dk_ref, dv_ref = q.grad.detach().clone(), k.grad.detach().clone(), v.grad.detach().clone()

    q2 = q.detach().clone().requires_grad_()
    k2 = k.detach().clone().requires_grad_()
    v2 = v.detach().clone().requires_grad_()
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_SPLIT_THRESHOLD", str(split_threshold))
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_NUM_SPLITS", "4")
    out_csr = fn(q2, k2, v2, indices, scale)
    out_csr.backward(grad_out)

    torch.testing.assert_close(out_csr, out_ref, rtol=0.0, atol=0.0)
    for name, actual, expected in (("dQ", q2.grad, dq_ref), ("dK", k2.grad, dk_ref), ("dV", v2.grad, dv_ref)):
        cos = torch.nn.functional.cosine_similarity(actual.flatten().float(), expected.flatten().float(), dim=0).item()
        assert cos > 0.9999, f"{name} cosine similarity too low: {cos}"
        # Both paths return BF16 gradients; allow ~1-2 BF16 ULPs across reduction orders.
        tol = 2e-2 if bf16_products else 1.5e-2
        torch.testing.assert_close(actual.float(), expected.float(), rtol=tol, atol=tol)


@pytest.mark.parametrize("bf16_products", [True, False], ids=["bf16", "tf32x3"])
@pytest.mark.parametrize("split_threshold", [1024, 8], ids=["no_split", "hot_split"])
def test_csr_grouped_backward_triton_cuda_matches_atomic(
    monkeypatch: pytest.MonkeyPatch,
    bf16_products: bool,
    split_threshold: int,
) -> None:
    _assert_matches_atomic(
        monkeypatch,
        t_q=64,
        t_kv=512,
        hq=16,
        hk=2,
        bf16_products=bf16_products,
        split_threshold=split_threshold,
        unsorted=False,
    )


def test_csr_grouped_backward_triton_cuda_nonpow2_unsorted_and_unaligned(monkeypatch: pytest.MonkeyPatch) -> None:
    _assert_matches_atomic(
        monkeypatch,
        t_q=40,
        t_kv=500,
        hq=12,
        hk=1,
        bf16_products=True,
        split_threshold=8,
        unsorted=True,
        seed=53,
    )


def test_csr_grouped_backward_triton_cuda_masks_inactive_v_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    q = (torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16) * 0.25).requires_grad_()
    k = (torch.randn(32, 2, 256, device=device, dtype=torch.bfloat16) * 0.25).requires_grad_()
    v_data = torch.randn(32, 2, 256, device=device, dtype=torch.bfloat16) * 0.25
    v_data[4:] = float("nan")
    v = v_data.requires_grad_()
    indices = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], device=device, dtype=torch.int32)

    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", "1")
    out = grouped.attention_bf16(q, k, v, indices, 256**-0.5)
    out.float().sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()
    assert torch.count_nonzero(k.grad[4:]) == 0 and torch.count_nonzero(v.grad[4:]) == 0


@pytest.mark.parametrize("csr_backward", ["0", "1"])
def test_grouped_replay_preserves_backward(monkeypatch: pytest.MonkeyPatch, csr_backward: str) -> None:
    from unittest.mock import patch

    from torch.utils.checkpoint import checkpoint

    from relax.models.qwen3_8.qsa_cp import _with_replay

    monkeypatch.setenv("RELAX_QWEN38_QSA_CP", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", csr_backward)
    # Disjoint neighborhoods make the KV gradient accumulation deterministic.
    indices = torch.arange(512, device="cuda", dtype=torch.int32).view(4, 128)
    inputs = [
        torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for shape in ((4, 8, 256), (512, 1, 256), (512, 1, 256))
    ]
    grad = torch.randn_like(inputs[0])

    def attention(q, k, v):
        return grouped.attention_bf16(q, k, v, indices, 256**-0.5)

    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_REPLAY", "0")
    expected = attention(*inputs)
    gradients = torch.autograd.grad(expected, inputs, grad)

    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_REPLAY", "1")
    with patch.object(grouped._forward, "run", wraps=grouped._forward.run) as launch:
        actual = checkpoint(_with_replay(attention), *inputs, use_reentrant=True)
        actual.backward(grad)
    assert launch.call_count == 1
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(tuple(x.grad for x in inputs), gradients)
