# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise GDN reorders and gradients over two Gloo ranks."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.gated_delta_net import common, gdn
from torch.utils._python_dispatch import TorchDispatchMode

from relax.models.qwen3_8 import gdn_cp
from relax.models.qwen3_8.ops import gdn_cp_ops


class _RecordOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.add(func)
        return func(*args, **(kwargs or {}))


def _compare(rank: int, store: str) -> None:
    from megatron.core.ssm.gated_delta_net import kda

    dist.init_process_group("gloo", init_method=store, world_size=2, rank=rank, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(1729 + rank)
        group = dist.group.WORLD
        sections = (8, 4, 2)
        cu = torch.tensor([0, 8, 24], dtype=torch.int32)
        thd = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
        gdn_cp.install()
        gdn_cp.install()
        assert kda.a2a_cp_to_hp is common.a2a_cp_to_hp and kda.a2a_hp_to_cp is common.a2a_hp_to_cp
        for dtype in (torch.float32, torch.bfloat16):
            for packed in (thd, None):
                x = torch.randn(12, 1, sum(sections), dtype=dtype, requires_grad=True)
                expected, inv = common.a2a_cp_to_hp(x, sections, 2, group, cu, 24, packed)
                actual, actual_inv = gdn.a2a_cp_to_hp(x, sections, 2, group, cu, 24, packed)
                torch.testing.assert_close(actual_inv, inv, atol=0, rtol=0)
                # Independent HP input keeps a matching pair of wrong permutations
                # from cancelling in a round trip.
                y = torch.randn_like(expected, requires_grad=True)
                for result, reference, source in (
                    (actual, expected, x),
                    (
                        gdn.a2a_hp_to_cp(y, 2, group, packed, actual_inv),
                        common.a2a_hp_to_cp(y, 2, group, packed, inv),
                        y,
                    ),
                ):
                    torch.testing.assert_close(result, reference, atol=0, rtol=0)
                    grad = torch.randn_like(result)
                    (expected_grad,) = torch.autograd.grad(reference, source, grad)
                    with _RecordOps() as backward:
                        (actual_grad,) = torch.autograd.grad(result, source, grad)
                    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)
                    # A permutation has a unique source for each gradient and needs no accumulation.
                    assert backward.ops.isdisjoint(
                        {
                            torch.ops.aten.index_add.default,
                            torch.ops.aten.index_add_.default,
                            torch.ops.aten.scatter_add.default,
                            torch.ops.aten.scatter_add_.default,
                        }
                    )
                if packed is thd:
                    split_sections = (4, 1, 1, 1)
                    expected_for_split, _ = common.a2a_cp_to_hp(x, sections, 2, group, cu, 24, packed)
                    split_actual, split_inv = gdn.a2a_cp_to_hp(
                        x, sections, 2, group, cu, 24, packed, split_sections=split_sections
                    )
                    torch.testing.assert_close(split_inv, inv, atol=0, rtol=0)
                    expected_parts = torch.split(expected_for_split.transpose(0, 1), split_sections, dim=-1)
                    assert isinstance(split_actual, tuple) and len(split_actual) == 4
                    for got, want in zip(split_actual, expected_parts, strict=True):
                        assert got.is_contiguous()
                        torch.testing.assert_close(got, want, atol=0, rtol=0)
                    part_grads = [torch.randn_like(p) for p in expected_parts]
                    (expected_split_grad,) = torch.autograd.grad(expected_parts, x, part_grads)
                    with _RecordOps() as split_backward:
                        (actual_split_grad,) = torch.autograd.grad(split_actual, x, part_grads)
                    torch.testing.assert_close(actual_split_grad, expected_split_grad, atol=0, rtol=0)
                    assert split_backward.ops.isdisjoint(
                        {
                            torch.ops.aten.index_add.default,
                            torch.ops.aten.index_add_.default,
                            torch.ops.aten.scatter_add.default,
                            torch.ops.aten.scatter_add_.default,
                        }
                    )
                    # Incompatible split_sections must fall back cleanly to the single tensor layout.
                    fallback, _ = gdn.a2a_cp_to_hp(x, sections, 2, group, cu, 24, packed, split_sections=(4, 3))
                    assert isinstance(fallback, torch.Tensor)
                    torch.testing.assert_close(fallback, expected, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(hasattr(common, "_PermuteAlongDim"), reason="Relax installs its fallback only on pre-8161 MCore")
def test_gdn_cp_reorders_match_megatron_with_gather_backward(tmp_path):
    torch.multiprocessing.spawn(_compare, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_gdn_cp_preserves_native_implementation(monkeypatch):
    if not hasattr(common, "_PermuteAlongDim"):
        # Reproduce the upstream call sites on the pre-8161 CI image.
        monkeypatch.setattr(common, "_PermuteAlongDim", object(), raising=False)
        monkeypatch.delattr(gdn, "a2a_hp_to_cp")
    native = (gdn.a2a_cp_to_hp, common.a2a_hp_to_cp)
    gdn_cp.install()
    assert (gdn.a2a_cp_to_hp, common.a2a_hp_to_cp) == native


def test_build_a2a_tiled_runs_matches_reference_pack():
    for sections, cp_size in (
        ((8, 4, 2), 2),
        ((512, 512, 256, 16, 16), 4),
        ((600, 300, 40, 12), 4),
    ):
        perm = common._build_head_perm_for_split_sections(sections, cp_size, torch.device("cpu"))
        c_full = perm.numel()
        c_hp = c_full // cp_size
        src_starts, dst_ranks, dst_cols, lengths = gdn_cp_ops.build_a2a_tiled_runs(
            perm.tolist(), c_hp, torch.device("cpu")
        )
        rows = 5
        x = torch.arange(rows * c_full, dtype=torch.int64).reshape(rows, c_full)
        expected = torch.cat(torch.split(x.index_select(-1, perm), c_hp, dim=-1), dim=0)
        actual = torch.full_like(expected, -1)
        for s0, r, d0, ln in zip(
            src_starts.tolist(), dst_ranks.tolist(), dst_cols.tolist(), lengths.tolist(), strict=True
        ):
            assert 0 < ln <= gdn_cp_ops.LAST_DIM_TILE
            assert d0 + ln <= c_hp
            actual[r * rows : (r + 1) * rows, d0 : d0 + ln] = x[:, s0 : s0 + ln]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_thd_cp_perm_cache_reuses_and_invalidates_on_mutation(monkeypatch):
    cu = torch.tensor([0, 8, 24], dtype=torch.int32)
    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
    calls = 0
    orig_build = common._build_thd_cp_a2a_perm

    def counting_build(cu_seqlens, cp_size, seq_len):
        nonlocal calls
        calls += 1
        return orig_build(cu_seqlens, cp_size, seq_len)

    monkeypatch.setattr(common, "_build_thd_cp_a2a_perm", counting_build)

    idx1, inv1 = gdn_cp._get_thd_cp_a2a_perm(cu, 2, 24, packed)
    idx2, inv2 = gdn_cp._get_thd_cp_a2a_perm(cu, 2, 24, packed)
    assert calls == 1
    assert idx2 is idx1 and inv2 is inv1

    # In-place mutation bumps tensor version and must invalidate the cache.
    cu[1] = 16
    idx3, inv3 = gdn_cp._get_thd_cp_a2a_perm(cu, 2, 24, packed)
    assert calls == 2
    ref_idx, ref_inv = orig_build(cu, 2, 24)
    torch.testing.assert_close(idx3, ref_idx, atol=0, rtol=0)
    torch.testing.assert_close(inv3, ref_inv, atol=0, rtol=0)

    # Different cp_size must also miss the cache.
    idx4, inv4 = gdn_cp._get_thd_cp_a2a_perm(cu, 4, 24, packed)
    assert calls == 3
    ref_idx4, ref_inv4 = orig_build(cu, 4, 24)
    torch.testing.assert_close(idx4, ref_idx4, atol=0, rtol=0)
    torch.testing.assert_close(inv4, ref_inv4, atol=0, rtol=0)


@pytest.mark.parametrize("drop_grad_idx", [None, 2])
def test_fused_gather_rows_and_split4_cpu_parity(drop_grad_idx):
    torch.manual_seed(42)
    sections = (12, 8, 3, 5)
    num_rows = 16
    idx = torch.randperm(num_rows)
    inv = torch.argsort(idx)
    x_ref = torch.randn(num_rows, 1, sum(sections), requires_grad=True)
    x_act = x_ref.detach().clone().requires_grad_(True)

    ref_outs = torch.split(x_ref.index_select(0, idx).transpose(0, 1), sections, dim=-1)
    act_outs = gdn_cp_ops.FusedGatherRowsAndSplit4.apply(x_act, idx, inv, sections)
    for got, want in zip(act_outs, ref_outs, strict=True):
        assert got.is_contiguous()
        torch.testing.assert_close(got, want, atol=0, rtol=0)

    weights = [torch.randn_like(t) for t in ref_outs]
    ref_loss = sum((t * w).sum() for i, (t, w) in enumerate(zip(ref_outs, weights, strict=True)) if i != drop_grad_idx)
    act_loss = sum((t * w).sum() for i, (t, w) in enumerate(zip(act_outs, weights, strict=True)) if i != drop_grad_idx)
    (ref_dx,) = torch.autograd.grad(ref_loss, x_ref)
    (act_dx,) = torch.autograd.grad(act_loss, x_act)
    torch.testing.assert_close(act_dx, ref_dx, atol=0, rtol=0)
