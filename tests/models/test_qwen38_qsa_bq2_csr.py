# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Single-GPU CUDA parity and zero-sync tests for Hopper QSA BQ=2
block-union attention and block-native CSR backward."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _dense_sparse_gqa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selected_ids: torch.Tensor,
    doc_starts: torch.Tensor,
    positions: torch.Tensor,
    grad_out: torch.Tensor,
    scale: float,
    compress_ratio: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent FP32 PyTorch autograd reference for QSA block+tail attention.

    Shares no Triton kernels, KV preparation, or CSR backward code with the
    implementation under test.
    """
    t_q, hq, _ = q.shape
    t_kv, hk, _ = k.shape
    g = hq // hk

    qr = q.detach().float().clone().requires_grad_()
    kr = k.detach().float().clone().requires_grad_()
    vr = v.detach().float().clone().requires_grad_()

    sel_cpu = selected_ids.detach().cpu().tolist()
    doc_cpu = doc_starts.detach().cpu().tolist()
    pos_cpu = positions.detach().cpu().tolist()

    out_rows: list[torch.Tensor] = []
    for t in range(t_q):
        ds = doc_cpu[t]
        pos = pos_cpu[t]
        toks: list[int] = []
        for blk in sel_cpu[t]:
            if blk >= 0:
                base = ds + blk * compress_ratio
                for r in range(compress_ratio):
                    tok = base + r
                    if 0 <= tok < t_kv:
                        toks.append(tok)
        tail_start = ds + (pos // compress_ratio) * compress_ratio
        tail_cnt = (pos + 1) % compress_ratio
        for r in range(tail_cnt):
            tok = tail_start + r
            if 0 <= tok < t_kv:
                toks.append(tok)

        if not toks:
            out_rows.append(torch.zeros_like(qr[t]))
            continue
        valid_ids = torch.tensor(toks, dtype=torch.long, device=q.device)
        head_outs: list[torch.Tensor] = []
        for kh in range(hk):
            q_g = qr[t, kh * g : (kh + 1) * g]
            k_sel = kr[valid_ids, kh]
            v_sel = vr[valid_ids, kh]
            scores = (q_g @ k_sel.T) * scale
            probs = torch.softmax(scores, dim=-1)
            head_outs.append(probs @ v_sel)
        out_rows.append(torch.cat(head_outs, dim=0))

    out = torch.stack(out_rows, dim=0)
    (out * grad_out.float()).sum().backward()
    assert qr.grad is not None and kr.grad is not None and vr.grad is not None
    return out.detach(), qr.grad.detach(), kr.grad.detach(), vr.grad.detach()


def _make_heterogeneous_multidoc_selection(
    *,
    t_q: int,
    s_blk: int,
    bounds_aligned_4: bool,
    seed: int,
    device: torch.device,
) -> tuple[SimpleNamespace, torch.Tensor, torch.Tensor]:
    """Build heterogeneous, unsorted, multi-document selections with `-1`
    padding, hot sink blocks, same-tile block+tail overlaps, and an all-masked
    row."""
    gen = torch.Generator().manual_seed(seed)
    doc0_queries = 19  # Odd so BQ=2 tiles straddle the doc0/doc1 boundary.
    doc0_start = 0
    doc1_start = 256 if bounds_aligned_4 else 257

    doc_starts = torch.empty(t_q, dtype=torch.int32)
    positions = torch.empty(t_q, dtype=torch.int32)
    sel_ids = torch.full((t_q, s_blk), -1, dtype=torch.int32)

    for i in range(t_q):
        if i < doc0_queries:
            doc_starts[i] = doc0_start
            # Place early queries so selected blocks and causal tails share
            # 32-token KV tiles (e.g. block 8 + tail 36..38 in tile 1;
            # block 16 + tail 68..70 in tile 2) and some rows exercise tail-only
            # or completely masked (lse == -inf) paths.
            if i == 0:
                pos = 37
            elif i == 1:
                pos = 38
            elif i == 2:
                pos = 66
            elif i == 3:
                pos = 70
            elif i == 4:
                pos = 38  # tail-only (all selected_ids = -1)
            elif i == 5:
                pos = 3  # tail_cnt == 0 and all selected_ids = -1 -> empty row
            else:
                pos = 40 + i * 9
        else:
            doc_starts[i] = doc1_start
            pos = 37 + (i - doc0_queries) * 10
        positions[i] = pos

        if i in (4, 5):
            continue
        n_complete = pos // 4 if ((pos + 1) % 4) > 0 else (pos + 1) // 4
        if n_complete <= 0:
            continue
        k_pick = min(n_complete, 4 + (i % (s_blk - 3)))
        chosen = torch.randperm(n_complete, generator=gen)[:k_pick].tolist()
        # Force hot sink block 0 into most queries so total_q > split_threshold.
        if 0 not in chosen:
            chosen[0] = 0
        # Force block adjacent to tail into the same 32-token KV tile.
        if i in (0, 1, 3, 20, 21) and (n_complete - 1) not in chosen:
            chosen[-1] = n_complete - 1
        # Keep block IDs unsorted and interleaved with -1 padding slots.
        slot_perm = torch.randperm(s_blk, generator=gen)[: len(chosen)]
        for slot, blk in zip(slot_perm.tolist(), chosen, strict=True):
            sel_ids[i, slot] = blk

    doc_starts_gpu = doc_starts.to(device)
    positions_gpu = positions.to(device)
    q_pos_gpu = doc_starts_gpu + positions_gpu
    sel_ids_gpu = sel_ids.to(device)
    selection = SimpleNamespace(
        compress_ratio=4,
        selected_ids=sel_ids_gpu.unsqueeze(0),
        positions=positions_gpu.unsqueeze(0),
    )
    return selection, q_pos_gpu, doc_starts_gpu


def _assert_bf16_matches_fp32(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    assert torch.isfinite(actual).all(), f"{name} contains non-finite values"
    a, b = actual.float(), expected.float()
    rel_l2 = (a - b).norm() / b.norm().clamp_min(1e-12)
    assert rel_l2 < 1.5e-2, f"{name} relative L2 error too high: {rel_l2:.5f}"
    torch.testing.assert_close(a, b, atol=2.5e-2, rtol=2.5e-2)


def _assert_bq_parity(
    selection: SimpleNamespace,
    q_pos: torch.Tensor,
    doc_starts: torch.Tensor,
    t_kv: int,
    bounds_aligned_4: bool,
) -> None:
    from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped_bq import attention_bq_from_selection

    t_q, hq, hk, d = q_pos.numel(), 16, 2, 256
    device = q_pos.device
    q = (torch.randn((t_q, hq, d), device=device, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    # Poison padding so invalid block and tail loads fail deterministically.
    storage = torch.randn((t_kv + 8, 2 * hk, d), device=device, dtype=torch.bfloat16) * 0.25
    storage[t_kv:] = float("nan")
    kv = storage[:t_kv].requires_grad_()
    k, v = kv.split(hk, dim=-2)
    grad_out = torch.randn((t_q, hq, d), device=device, dtype=torch.bfloat16) * 0.25

    out_ref, dq_ref, dk_ref, dv_ref = _dense_sparse_gqa_reference(
        q, k, v, selection.selected_ids[0], doc_starts, selection.positions[0], grad_out, d**-0.5
    )
    out_got = attention_bq_from_selection(
        q, k, v, selection, q_pos, d**-0.5, bq=2, bf16_products=True, bounds_aligned_4=bounds_aligned_4
    )
    out_got.backward(grad_out)

    _assert_bf16_matches_fp32(out_got, out_ref, "out")
    _assert_bf16_matches_fp32(q.grad, dq_ref, "dQ")
    dk_got, dv_got = kv.grad.split(hk, dim=-2)
    _assert_bf16_matches_fp32(dk_got, dk_ref, "dK")
    _assert_bf16_matches_fp32(dv_got, dv_ref, "dV")


@pytest.mark.parametrize("bounds_aligned_4", [False, True])
def test_qsa_bq_block_union_cuda_matches_independent_fp32_autograd(monkeypatch, bounds_aligned_4: bool):
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_SPLIT_THRESHOLD", "8")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_NUM_SPLITS", "4")
    torch.manual_seed(2096)
    selection, q_pos, doc_starts = _make_heterogeneous_multidoc_selection(
        t_q=37, s_blk=16, bounds_aligned_4=bounds_aligned_4, seed=934, device=torch.device("cuda")
    )
    _assert_bq_parity(selection, q_pos, doc_starts, t_kv=520, bounds_aligned_4=bounds_aligned_4)


def test_qsa_bq2_production_budget_cuda_parity_and_launch(monkeypatch):
    from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped_bq, grouped_csr_bwd

    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K", "64")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_BACKWARD_WARPS", "4")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES", "2")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_SPLIT_THRESHOLD", "3")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_NUM_SPLITS", "2")

    torch.manual_seed(2026)
    device = torch.device("cuda")
    t_q, t_kv, s_blk = 9, 2598, 512
    doc_starts = torch.tensor([0] * 5 + [2304] * 4, dtype=torch.int32)
    positions = torch.tensor([2050, 2101, 2175, 2240, 2302, 65, 150, 294, 298], dtype=torch.int32)
    ids = torch.full((t_q, s_blk), -1, dtype=torch.int32)
    for row, pos in enumerate(positions.tolist()):
        # Share block zero while varying the other blocks and padding slots.
        n_complete = (pos + 1) // 4
        chosen = torch.randperm(n_complete - 1, dtype=torch.int32)[: s_blk - 1] + 1
        slots = torch.randperm(s_blk)
        ids[row, slots[0]] = 0
        ids[row, slots[1 : 1 + chosen.numel()]] = chosen
    # Row 7's tail and row 8's block 73 straddle T_KV. Block 74 and row 8's
    # tail are entirely outside the logical tensor but inside poisoned padding.
    ids[-1, (ids[-1] == -1).nonzero()[0, 0]] = 74
    doc_starts, positions = doc_starts.to(device), positions.to(device)
    selection = SimpleNamespace(compress_ratio=4, selected_ids=ids[None].to(device), positions=positions[None])

    # Exercise Hopper defaults directly there, and force the same dKV launch elsewhere.
    if torch.cuda.get_device_capability(device)[0] != 9:
        monkeypatch.setattr(
            grouped_csr_bwd,
            "csr_grouped_backward",
            partial(grouped_csr_bwd.csr_grouped_backward, dkv_bm=64, dkv_warps=4),
        )

    class _LaunchSpy:
        def __init__(self, kernel):
            self.kernel = kernel
            self.launches = []

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                self.launches.append(kwargs)
                return self.kernel[grid](*args, **kwargs)

            return launch

    csr_pass, csr_dq, csr_dkv = grouped_csr_bwd._load_triton_kernels()
    dq_spy = _LaunchSpy(grouped_bq._dq_bq_block_union_kernel)
    dkv_spy = _LaunchSpy(csr_dkv)
    monkeypatch.setattr(grouped_bq, "_dq_bq_block_union_kernel", dq_spy)
    monkeypatch.setattr(grouped_csr_bwd, "_load_triton_kernels", lambda: (csr_pass, csr_dq, dkv_spy))
    _assert_bq_parity(selection, doc_starts + positions, doc_starts, t_kv, bounds_aligned_4=True)
    (dq_launch,) = dq_spy.launches
    (dkv_launch,) = dkv_spy.launches
    assert (dq_launch["BK"], dq_launch["num_warps"], dq_launch["num_stages"]) == (64, 4, 2)
    assert (dkv_launch["BM"], dkv_launch["num_warps"]) == (64, 4)


def _assert_csr_equal(csr_gpu, csr_ref) -> None:
    torch.testing.assert_close(csr_gpu.tile_offsets.cpu(), csr_ref.tile_offsets, rtol=0.0, atol=0.0)
    offsets = csr_ref.tile_offsets.tolist()
    gpu_q, gpu_m = csr_gpu.entry_query.cpu().tolist(), csr_gpu.entry_mask.cpu().tolist()
    ref_q, ref_m = csr_ref.entry_query.tolist(), csr_ref.entry_mask.tolist()
    for tile_id in range(csr_ref.n_tiles):
        lo, hi = offsets[tile_id], offsets[tile_id + 1]
        assert sorted(zip(gpu_q[lo:hi], gpu_m[lo:hi], strict=True)) == sorted(
            zip(ref_q[lo:hi], ref_m[lo:hi], strict=True)
        )


def test_qsa_csr_builders_zero_host_sync_and_exact_cuda():
    """Verify both token-level and block-native CSR builders execute with zero
    host-device synchronization and match the PyTorch reference exactly."""
    from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped_bq import build_block_kv_tile_csr
    from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped_csr_bwd import (
        build_token_kv_tile_csr,
        build_token_kv_tile_csr_torch,
    )
    from relax.models.qwen3_8.ops.qsa_mixed_ops.routes import token_routes

    device = torch.device("cuda")
    t_q, t_kv, s_blk = 37, 520, 16
    selection, q_pos, doc_starts = _make_heterogeneous_multidoc_selection(
        t_q=t_q, s_blk=s_blk, bounds_aligned_4=True, seed=3141, device=device
    )
    sel_ids = selection.selected_ids[0].contiguous()
    positions = selection.positions[0].to(torch.int32).contiguous()
    tail_starts = (doc_starts + (positions // 4) * 4).contiguous()
    tail_counts = ((positions + 1) % 4).contiguous()
    indices = token_routes(selection, 1, t_q, query_positions=q_pos)[0].contiguous()

    # Warm up Triton kernel compilation before enabling sync-error checks.
    build_token_kv_tile_csr(indices, t_kv)
    build_block_kv_tile_csr(sel_ids, doc_starts, tail_starts, tail_counts, t_kv)
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        tok_csr = build_token_kv_tile_csr(indices, t_kv)
        blk_csr = build_block_kv_tile_csr(sel_ids, doc_starts, tail_starts, tail_counts, t_kv)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    ref_csr = build_token_kv_tile_csr_torch(indices.cpu(), t_kv)
    _assert_csr_equal(tok_csr, ref_csr)
    _assert_csr_equal(blk_csr, ref_csr)


def test_qsa_bq2_recompute_replay_hook_cuda(monkeypatch):
    """Verify `_GroupedBQ` cooperates with `qsa_cp.replay_output` without
    requiring `RELAX_QWEN38_QSA_CP=1` and forwards `replay_owner`."""
    from relax.models.qwen3_8 import qsa_cp
    from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped_bq import attention_bq_from_selection

    monkeypatch.setenv("RELAX_QWEN38_QSA_CP", "0")
    monkeypatch.setenv("RELAX_QWEN38_QSA_RECOMPUTE_REPLAY", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", "1")

    cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
    seen_owners: list[object] = []
    build_calls = 0

    def _fake_replay_output(kind, owner, build):
        nonlocal build_calls
        seen_owners.append(owner)
        key = (kind, id(owner))
        if key not in cache:
            build_calls += 1
            cache[key] = build()
        return cache[key]

    monkeypatch.setattr(qsa_cp, "replay_output", _fake_replay_output, raising=False)

    torch.manual_seed(2099)
    t_q, t_kv, hq, hk, d, s_blk = 32, 256, 16, 2, 256, 16
    q = torch.randn((t_q, hq, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn((t_kv, 2 * hk, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k, v = kv.split(hk, dim=-2)
    q_pos = torch.arange(t_q, device="cuda", dtype=torch.int32) + 64
    sel_ids = torch.arange(s_blk, device="cuda", dtype=torch.int32).unsqueeze(0).expand(t_q, s_blk).contiguous()
    selection = SimpleNamespace(compress_ratio=4, selected_ids=sel_ids.unsqueeze(0), positions=q_pos.unsqueeze(0))
    owner = object()

    with torch.no_grad():
        out1 = attention_bq_from_selection(
            q, k, v, selection, q_pos, d**-0.5, bq=2, bounds_aligned_4=True, replay_owner=owner
        )
    out2 = attention_bq_from_selection(
        q, k, v, selection, q_pos, d**-0.5, bq=2, bounds_aligned_4=True, replay_owner=owner
    )
    assert build_calls == 1
    assert seen_owners == [owner, owner]
    torch.testing.assert_close(out1, out2, rtol=0.0, atol=0.0)
    out2.sum().backward()
    assert q.grad is not None and kv.grad is not None
