# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise GDN reorders and gradients over two Gloo ranks."""

from collections import Counter
from datetime import timedelta

import torch
import torch.distributed as dist
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.gated_delta_net import common, gdn, kda
from torch.utils._python_dispatch import TorchDispatchMode

from relax.models.qwen3_8 import gdn_cp


class _RecordOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[func] += 1
        return func(*args, **(kwargs or {}))


def _compare(rank: int, store: str) -> None:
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
                    # CP-to-HP permutes heads, and each packed direction also permutes tokens.
                    assert backward.ops[torch.ops.aten.index_select.default] == int(source is x) + int(packed is thd)
                    assert torch.ops.aten.index_add_.default not in backward.ops
    finally:
        dist.destroy_process_group()


def test_gdn_cp_reorders_match_megatron_with_gather_backward(tmp_path):
    torch.multiprocessing.spawn(_compare, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_gdn_cp_preserves_native_implementation(monkeypatch):
    monkeypatch.setattr(common, "_PermuteAlongDim", object(), raising=False)
    native = (gdn.a2a_cp_to_hp, gdn.a2a_hp_to_cp)
    gdn_cp.install()
    assert (gdn.a2a_cp_to_hp, gdn.a2a_hp_to_cp) == native
