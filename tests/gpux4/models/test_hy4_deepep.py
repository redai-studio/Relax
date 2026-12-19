# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compare expanded expert routing to the NCCL path on four local GPUs."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint


def _worker(rank: int, path: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=path, rank=rank, world_size=4, device_id=torch.device("cuda", rank))
    try:
        from megatron.core.transformer.moe.fused_a2a import get_elastic_buffer

        from relax.models.hy_v4_flash.routing import Experts

        torch.manual_seed(31 + rank)
        cfg = SimpleNamespace(
            n_routed_experts=512, routed_expert_hidden_size=1536, moe_intermediate_size=1536, swiglu_limit=10
        )
        with torch.device("meta"):
            layer = Experts(cfg, dist.group.WORLD).bfloat16()
        layer.to_empty(device=torch.device("cuda", rank))
        with torch.no_grad():
            for p in layer.parameters():
                p.normal_(0, 0.015)
        n = 1024 + rank * 32
        buffer = get_elastic_buffer(dist.group.WORLD, 2048, 1536, 16)
        x = torch.randn(n, 1536, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        grad = torch.randn_like(x)
        scores = torch.rand(n, 16, device="cuda").softmax(-1).requires_grad_()
        for active in (512, 384):
            # Unequal lengths and one entirely empty owner in the second pass.
            ids = torch.rand(n, active, device="cuda").topk(16, sorted=False).indices

            def run(replay):
                layer.zero_grad(set_to_none=True)
                x.grad = scores.grad = None
                y = checkpoint(layer, x, ids, scores, replay, use_reentrant=True, preserve_rng_state=False)
                y.backward(grad)
                return (y.detach(), x.grad, scores.grad, *(p.grad for p in layer.parameters()))

            expected = run({})
            actual = run({"ep_buffer": buffer})
            observed = Mock(wraps=buffer)
            replay = {"ep_buffer": observed, "cache_dispatch": True, "ep_sms": 96}
            cached = run(replay)
            # Initial forward plus Combine.backward only.
            assert observed.dispatch.call_count == 2
            assert replay["ep_handle"].num_sms == 96
            assert "dispatched" not in replay
            for a, ref in zip(cached, actual, strict=True):
                torch.testing.assert_close(a, ref, rtol=0, atol=0)
            for a, ref in zip(actual, expected, strict=True):
                assert a is not None and ref is not None
                if not ref.count_nonzero():
                    assert not a.count_nonzero()
                else:
                    assert (a.float() - ref.float()).norm() <= 0.006 * ref.float().norm()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 4 or os.getenv("RELAX_RUN_BLACKWELL_GPU_TESTS") != "1",
    reason="Requires four NVLink GPUs and the pinned Relax DeepEP v2 image",
)
def test_deepep_recomputed_expert_outputs_and_gradients(monkeypatch, tmp_path):
    monkeypatch.setenv("RELAX_HY4_FUSED_MOE", "1")
    monkeypatch.setenv("EP_DISABLE_GIN", "1")
    mp.spawn(_worker, args=((tmp_path / "init").as_uri(),), nprocs=4, join=True)
