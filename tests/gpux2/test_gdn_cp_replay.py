# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
from datetime import timedelta
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        from fla.ops.cp import build_cp_context
        from megatron.core import tensor_parallel

        from relax.models.qwen3_8 import qsa_cp

        chunk = import_module("fla.ops.gated_delta_rule.chunk")
        torch.manual_seed(42 + rank)
        # Both ranks see two sequences. Only the middle document spans the rank boundary.
        cu = torch.tensor([0, 64, 192, 256], dtype=torch.int32, device="cuda")
        context = build_cp_context(cu, dist.group.WORLD)
        q, k, v = [torch.randn(1, 128, 2, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        g = -0.01 * torch.rand(1, 128, 2, device="cuda")
        beta = torch.rand_like(g)
        grad = torch.randn_like(v)

        def run(reuse: bool):
            os.environ["RELAX_QWEN38_GDN_STATE_REUSE"] = str(int(reuse))

            def forward(*inputs):
                out, _ = chunk.chunk_gated_delta_rule(*inputs, cp_context=context, use_qk_l2norm_in_kernel=True)
                if not torch.is_grad_enabled() and reuse:
                    tape = qsa_cp._active_tape.get()
                    h0 = next(value for (kind, _), value in tape.entries if kind == "gdn_h0")
                    assert h0.untyped_storage().nbytes() == h0[0].nbytes
                return out

            inputs = [x.detach().requires_grad_() for x in (q, k, v, g, beta)]
            prepare = chunk.chunk_gated_delta_rule_fwd_h_pre_process
            with patch.object(chunk, "chunk_gated_delta_rule_fwd_h_pre_process", wraps=prepare) as calls:
                out = tensor_parallel.checkpoint(forward, False, *inputs)
                out.backward(grad)
            assert calls.call_count == (1 if reuse else 2)
            return out.detach(), [x.grad for x in inputs]

        reference = run(False)
        torch.testing.assert_close(run(True), reference)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2 or torch.version.hip is not None, reason="Requires two CUDA GPUs")
def test_gdn_cp_replay_packed_sequences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RELAX_QWEN38_QSA_RECOMPUTE_REPLAY", "1")
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


def _flashqla_worker(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(minutes=5))
    try:
        from flash_qla import chunk_gated_delta_rule
        from megatron.core import tensor_parallel

        from relax.models.qwen3_8 import qsa_cp
        from relax.models.qwen3_8.flashqla_cp import build_dual_cp

        torch.manual_seed(42 + rank)
        length, heads = 4096, 4
        q, k, v = [torch.randn(1, length, heads, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        g = -0.01 * torch.rand(1, length, heads, device="cuda")
        beta = torch.rand_like(g)
        grad = torch.randn_like(v)

        def run(reuse: bool):
            os.environ["RELAX_QWEN38_GDN_STATE_REUSE"] = str(int(reuse))
            build_dual_cp.cache_clear()
            cu, context = build_dual_cp(length, dist.group.WORLD, heads, 4, q.device)

            def forward(*inputs):
                out, _ = chunk_gated_delta_rule(
                    *inputs, cp_context=context, cu_seqlens=cu, use_qk_l2norm_in_kernel=True, enable_fwd_cp_cache=False
                )
                if not torch.is_grad_enabled():
                    tape = qsa_cp._active_tape.get()
                    assert len(tape.entries) == int(reuse)
                return out

            inputs = [x.detach().requires_grad_() for x in (q, k, v, g, beta)]
            out = tensor_parallel.checkpoint(forward, False, *inputs)
            out.backward(grad)
            return out.detach(), [x.grad for x in inputs]

        reference = run(False)
        torch.testing.assert_close(run(True), reference)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or torch.cuda.get_device_capability() != (9, 0) or find_spec("flash_qla") is None,
    reason="Requires two Hopper GPUs and the FlashQLA 0.1.4 image",
)
def test_flashqla_zigzag_cp_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RELAX_QWEN38_QSA_RECOMPUTE_REPLAY", "1")
    mp.spawn(_flashqla_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
