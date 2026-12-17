# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU tests for atomic-free KV-tile CSR grouped QSA backward."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped
from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped_csr_bwd as csr_bwd


NUM_GPUS = 0


def _dense_sparse_gqa_forward_and_grads(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    grad_out: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch autograd reference for grouped sparse GQA."""
    t_q, hq, d = q.shape
    t_kv, hk, _ = k.shape
    g = hq // hk

    qr = q.detach().float().clone().requires_grad_()
    kr = k.detach().float().clone().requires_grad_()
    vr = v.detach().float().clone().requires_grad_()

    out_rows: list[torch.Tensor] = []
    lse_rows: list[torch.Tensor] = []
    for t in range(t_q):
        ids = indices[t].long()
        valid = (ids >= 0) & (ids < t_kv)
        valid_ids = ids[valid]
        head_outs: list[torch.Tensor] = []
        head_lses: list[torch.Tensor] = []
        for kh in range(hk):
            q_g = qr[t, kh * g : (kh + 1) * g]  # [G, D]
            if valid_ids.numel() == 0:
                head_outs.append(torch.zeros_like(q_g))
                head_lses.append(torch.full((g,), float("-inf"), dtype=torch.float32, device=q.device))
                continue
            k_sel = kr[valid_ids, kh]  # [M, D]
            v_sel = vr[valid_ids, kh]
            scores = (q_g @ k_sel.T) * scale
            lse_g = torch.logsumexp(scores, dim=-1)
            probs = torch.softmax(scores, dim=-1)
            head_outs.append(probs @ v_sel)
            head_lses.append(lse_g)
        out_rows.append(torch.cat(head_outs, dim=0))
        lse_rows.append(torch.cat(head_lses, dim=0))

    out = torch.stack(out_rows, dim=0)
    lse = torch.stack(lse_rows, dim=0)
    (out * grad_out.float()).sum().backward()
    assert qr.grad is not None and kr.grad is not None and vr.grad is not None
    return out.detach(), lse.detach(), qr.grad.detach(), kr.grad.detach(), vr.grad.detach()


def _make_block_and_tail_indices(
    t_q: int,
    t_kv: int,
    max_blocks: int,
    *,
    unsorted: bool = False,
    seed: int = 13,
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
        # Force tile 0 (tokens 0..3) into every active row to simulate hot sink tile.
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


def test_build_token_kv_tile_csr_handles_bit31_chunk_boundary_and_unsorted() -> None:
    t_kv = 160
    # Construct row spanning >128 slots with a tile run crossing slot 127 -> 128 and bit 31 set.
    row = [-1] * 140
    # Tile 0 run from slot 125..131 covering tokens 26..31 (includes bit 31!).
    for idx, tok in enumerate(range(26, 32)):
        row[125 + idx] = tok
    # Separate unsorted hit on tile 0 at slot 2 (token 1) and tile 3 at slot 10 (tokens 96, 97).
    row[2] = 1
    row[10] = 96
    row[11] = 97
    indices = torch.tensor([row], dtype=torch.int32)

    csr = csr_bwd.build_token_kv_tile_csr_torch(indices, t_kv)
    assert csr.n_tiles == 5
    # Tile 0 gets two disjoint runs: {1} and {26..31}.
    s0, e0 = int(csr.tile_offsets[0]), int(csr.tile_offsets[1])
    assert e0 - s0 == 2
    masks_t0 = sorted(int(csr.entry_mask[i]) & 0xFFFFFFFF for i in range(s0, e0))
    expected_run2 = sum(1 << b for b in range(26, 32))
    assert masks_t0 == sorted([1 << 1, expected_run2])
    # Bit 31 must be set in expected_run2 (negative signed int32).
    assert any(int(csr.entry_mask[i]) < 0 for i in range(s0, e0))

    # Tile 3 gets one run: {0, 1}.
    s3, e3 = int(csr.tile_offsets[3]), int(csr.tile_offsets[4])
    assert e3 - s3 == 1
    assert (int(csr.entry_mask[s3]) & 0xFFFFFFFF) == ((1 << 0) | (1 << 1))


@pytest.mark.parametrize(
    "hq,hk",
    [(4, 4), (8, 2), (16, 2), (12, 1)],
    ids=["g1", "g4", "g8_qwen4", "g12_nonpow2"],
)
@pytest.mark.parametrize("unsorted", [False, True], ids=["sorted", "unsorted"])
@pytest.mark.parametrize("split_threshold", [1024, 3], ids=["normal_no_split", "hot_tile_split"])
def test_csr_grouped_backward_torch_matches_dense_autograd(
    hq: int,
    hk: int,
    unsorted: bool,
    split_threshold: int,
) -> None:
    torch.manual_seed(31)
    t_q, t_kv, d = 10, 96, 32
    scale = d**-0.5
    q = torch.randn(t_q, hq, d, dtype=torch.float32) * 0.2
    k = torch.randn(t_kv, hk, d, dtype=torch.float32) * 0.2
    v = torch.randn(t_kv, hk, d, dtype=torch.float32) * 0.2
    grad_out = torch.randn(t_q, hq, d, dtype=torch.float32) * 0.2
    indices = _make_block_and_tail_indices(t_q, t_kv, max_blocks=6, unsorted=unsorted, seed=100 + hq)

    out, lse, ref_dq, ref_dk, ref_dv = _dense_sparse_gqa_forward_and_grads(q, k, v, indices, grad_out, scale)
    dq, dk, dv = csr_bwd.csr_grouped_backward_torch(
        q,
        k,
        v,
        indices,
        out,
        lse,
        grad_out,
        scale,
        split_threshold=split_threshold,
        num_splits=4,
    )

    torch.testing.assert_close(dq, ref_dq, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dk, ref_dk, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dv, ref_dv, rtol=1e-5, atol=1e-5)


def test_csr_grouped_backward_empty_inputs() -> None:
    q = torch.empty(0, 16, 256, dtype=torch.bfloat16)
    kv = torch.empty(32, 2, 256, dtype=torch.bfloat16)
    indices = torch.empty(0, 16, dtype=torch.int32)
    out = torch.empty(0, 16, 256, dtype=torch.float32)
    lse = torch.empty(0, 16, dtype=torch.float32)
    grad = torch.empty(0, 16, 256, dtype=torch.bfloat16)

    dq, dk, dv = csr_bwd.csr_grouped_backward(q, kv, kv, indices, out, lse, grad, scale=0.0625, bf16_products=True)
    assert (dq.shape, dk.shape, dv.shape) == (q.shape, kv.shape, kv.shape)
    assert torch.count_nonzero(dk) == 0 and torch.count_nonzero(dv) == 0


def test_csr_grouped_backward_torch_clamps_splits_and_masks_inactive_v_nan() -> None:
    torch.manual_seed(5)
    q = torch.randn(4, 8, 16, dtype=torch.float32) * 0.2
    k = torch.randn(32, 2, 16, dtype=torch.float32) * 0.2
    v = torch.randn(32, 2, 16, dtype=torch.float32) * 0.2
    v[4:] = float("nan")
    grad_out = torch.randn(4, 8, 16, dtype=torch.float32) * 0.2
    indices = torch.tensor([[0, 1, 2, 3]] * 4, dtype=torch.int32)
    scale = 16**-0.5

    out, lse, ref_dq, ref_dk, ref_dv = _dense_sparse_gqa_forward_and_grads(q, k, v, indices, grad_out, scale)
    for bad_splits in (0, -2):
        dq, dk, dv = csr_bwd.csr_grouped_backward_torch(
            q, k, v, indices, out, lse, grad_out, scale, split_threshold=1, num_splits=bad_splits
        )
        assert torch.isfinite(dk).all() and torch.isfinite(dv).all()
        assert torch.count_nonzero(dk[4:]) == 0 and torch.count_nonzero(dv[4:]) == 0
        torch.testing.assert_close(dq, ref_dq, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dk[:4], ref_dk[:4], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dv[:4], ref_dv[:4], rtol=1e-5, atol=1e-5)


def test_grouped_backward_dispatches_to_csr_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict] = []

    def fake_csr_backward(q, k, v, indices, out, lse, grad, **kwargs):
        seen.append(kwargs)
        return (
            torch.zeros_like(q, dtype=torch.float32),
            torch.zeros_like(k, dtype=torch.float32),
            torch.zeros_like(v, dtype=torch.float32),
        )

    def forbidden_atomic_backward(*_args, **_kwargs):
        pytest.fail("Atomic grouped._backward must not run when RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD=1")

    monkeypatch.setattr(csr_bwd, "csr_grouped_backward", fake_csr_backward)
    monkeypatch.setattr(grouped, "_backward", forbidden_atomic_backward)
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_SPLIT_THRESHOLD", "512")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_NUM_SPLITS", "4")

    q = torch.zeros(4, 16, 256, dtype=torch.bfloat16)
    kv = torch.zeros(32, 2, 256, dtype=torch.bfloat16)
    indices = torch.full((4, 16), -1, dtype=torch.int32)
    out = torch.zeros(4, 16, 256, dtype=torch.float32)
    lse = torch.full((4, 16), float("-inf"), dtype=torch.float32)
    ctx = SimpleNamespace(
        saved_tensors=(q, kv, kv, indices, out, lse),
        gradient_group=None,
        params={"SCALE": 0.0625, "BF16_PRODUCTS": True, "BK": 64},
        backward_launch={"num_warps": 4, "num_stages": 2},
        needs_input_grad=(True, True, True, False, False, False, False, False),
    )

    dq, dk, dv = grouped._Grouped.backward(ctx, torch.ones_like(q))[:3]
    assert len(seen) == 1
    assert seen[0]["split_threshold"] == 512
    assert seen[0]["num_splits"] == 4
    assert seen[0]["bf16_products"] is True
    assert (dq.shape, dk.shape, dv.shape) == (q.shape, kv.shape, kv.shape)
    assert (dq.dtype, dk.dtype, dv.dtype) == (torch.bfloat16, torch.bfloat16, torch.bfloat16)
