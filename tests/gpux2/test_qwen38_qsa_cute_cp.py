# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""NCCL + real sparse QSA CP parity on two GPUs, bounded timeout."""

import os
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Two CUDA GPUs required for real QSA CP/NCCL validation",
)


def _worker(rank, rendezvous, backend):
    from relax.models.qwen3_8.ops.qsa_cute.triton_qsa_select import qsa_cp_layout_static

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        torch.manual_seed(23)
        device = torch.device("cuda", rank)
        cu = torch.tensor([0, 16, 32], device=device)
        rows, reorder = qsa_cp_layout_static(cu, 16, 2, rank, "per_document")
        shapes = ((32, 12, 256), (32, 1, 256), (32, 1, 256))
        full = [torch.randn(shape, device=device, dtype=torch.bfloat16) for shape in shapes]
        ids = torch.arange(4, device=device)[None].expand(16, -1)
        ids = torch.where(ids < ((rows % 16 + 1) // 4)[:, None], ids, -1).int()
        qr, kr, vr = [tensor.detach().float().requires_grad_() for tensor in full]
        positions = torch.arange(32, device=device)
        mask = (positions[:, None] >= positions[None]) & (positions[:, None] // 16 == positions[None] // 16)
        logits = torch.einsum("qhd,khd->hqk", qr, kr.repeat_interleave(12, dim=1)) * 256**-0.5
        reference = torch.einsum(
            "hqk,khd->qhd", logits.masked_fill(~mask, -torch.inf).softmax(-1), vr.repeat_interleave(12, dim=1)
        )
        reference.square().sum().backward()

        if backend == "cute":
            from relax.models.qwen3_8.ops.qsa_cute.adapter import sparse_attention
            from relax.models.qwen3_8.ops.qsa_cute.collectives import gather_sequence

            q, k, v = [tensor[rows].detach().requires_grad_() for tensor in full]
            kg = gather_sequence(k, dist.group.WORLD, reorder)
            vg = gather_sequence(v, dist.group.WORLD, reorder)
            out = sparse_attention(q[None], kg[None], vg[None], ids[None], (0, 16, 32), 256**-0.5, rows)[0]
            out.float().square().sum().backward()
            torch.testing.assert_close(out.float(), reference[rows], atol=0.035, rtol=0.035)
            for actual, expected in zip((q, k, v), (qr, kr, vr)):
                torch.testing.assert_close(actual.grad.float(), expected.grad[rows], atol=0.15, rtol=0.06)
        else:
            from relax.models.qwen3_8.ops.qsa_cute.cp import core_forward
            from relax.models.qwen3_8.qsa_cp import _with_replay

            owner = SimpleNamespace(pg_collection=SimpleNamespace(cp=dist.group.WORLD), softmax_scale=256**-0.5)
            packed = SimpleNamespace(qkv_format="thd")
            selection = SimpleNamespace(
                selected_ids=ids,
                positions=(rows % 16).int()[None],
                compress_ratio=4,
                _relax_qsa_query_positions=rows,
                _relax_qsa_key_reorder=reorder,
            )
            os.environ["RELAX_QWEN38_QSA_MIXED_LONG_BACKEND"] = "grouped_cp"
            os.environ["RELAX_QWEN38_QSA_GROUPED_CP_BF16"] = "1"
            for csr_backward in ("0", "1"):
                os.environ["RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD"] = csr_backward
                ql, kl, vl = [tensor[rows].detach().requires_grad_() for tensor in full]
                os.environ["RELAX_QWEN38_QSA_PREFETCH_KV"] = csr_backward
                run = _with_replay(core_forward)
                with torch.no_grad():
                    original = run(owner, ql, kl, vl, selection, packed)
                out = run(owner, ql, kl, vl, selection, packed).view_as(ql)
                torch.testing.assert_close(out, original.view_as(ql), rtol=0, atol=0)
                out.float().square().sum().backward()
                torch.testing.assert_close(out.float(), reference[rows], atol=0.035, rtol=0.035)
                for actual, expected in zip((ql, kl, vl), (qr, kr, vr)):
                    torch.testing.assert_close(actual.grad.float(), expected.grad[rows], atol=0.15, rtol=0.06)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Two Blackwell GPUs required for real CuTe CP/NCCL validation",
)
def test_qsa_cute_cp_remote_kv_gradients(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(), "cute"), nprocs=2, join=True)


def test_qsa_grouped_cp_core_forward_remote_kv_gradients(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "nccl_grouped").as_uri(), "grouped_cp"), nprocs=2, join=True)
