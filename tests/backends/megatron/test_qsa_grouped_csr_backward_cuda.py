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
        perm = torch.sort(torch.randperm(n_blocks, generator=gen)[:k_blk]).values
        # Force tile 0 (tokens 0..3) into every active row to simulate a hot sink tile.
        if k_blk > 0 and 0 not in perm.tolist():
            perm[0] = 0
            perm = torch.sort(perm).values
        # Also force token 31 (bit 31 of tile 0) into row 0 to test int32 sign-bit handling.
        if t == 0 and n_blocks > 7 and 7 not in perm.tolist():
            perm[-1] = 7
            perm = torch.sort(perm).values
        toks = (perm[:, None] * 4 + torch.arange(4)).reshape(-1)
        indices[t, : toks.numel()] = toks.to(torch.int32)
        tail_base = min(t_kv - 3, (t % max(1, n_blocks)) * 4)
        for r in range(t % 4):
            cand = tail_base + r
            if cand not in toks.tolist() and 0 <= cand < t_kv:
                indices[t, toks.numel() + r] = cand
    return indices


@pytest.mark.parametrize("bf16_products", [True, False], ids=["bf16", "tf32x3"])
@pytest.mark.parametrize("split_threshold", [1024, 8], ids=["no_split", "hot_split"])
def test_csr_grouped_backward_triton_cuda_matches_atomic(
    monkeypatch: pytest.MonkeyPatch,
    bf16_products: bool,
    split_threshold: int,
) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    t_q, t_kv, hq, hk, d = 64, 512, 16, 2, 256
    scale = d**-0.5
    q = (torch.randn(t_q, hq, d, device=device, dtype=torch.bfloat16) * 0.25).requires_grad_()
    k = (torch.randn(t_kv, hk, d, device=device, dtype=torch.bfloat16) * 0.25).requires_grad_()
    v = (torch.randn(t_kv, hk, d, device=device, dtype=torch.bfloat16) * 0.25).requires_grad_()
    grad_out = torch.randn(t_q, hq, d, device=device, dtype=torch.bfloat16) * 0.25
    indices = _make_block_and_tail_indices(t_q, t_kv, max_blocks=40, seed=77).to(device)

    # First verify Triton CSR builder matches PyTorch reference bit-for-bit on tile offsets.
    csr_gpu = csr_bwd.build_token_kv_tile_csr(indices, t_kv)
    csr_ref = csr_bwd.build_token_kv_tile_csr_torch(indices.cpu(), t_kv)
    torch.testing.assert_close(csr_gpu.tile_offsets.cpu(), csr_ref.tile_offsets)

    # Run atomic baseline.
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", "0")
    fn = grouped.attention_bf16 if bf16_products else grouped.attention
    out_ref = fn(q, k, v, indices, scale)
    out_ref.backward(grad_out)
    dq_ref, dk_ref, dv_ref = q.grad.detach().clone(), k.grad.detach().clone(), v.grad.detach().clone()

    # Run atomic-free CSR backward.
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
