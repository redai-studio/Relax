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

        from relax.models.hy_v4_flash.routing import Engram, Experts

        # Four unequal inputs, with three heads straddling owner boundaries
        # and a short final shard. The table has an exact reference per rank.
        cfg = SimpleNamespace(
            engram_layer_head_vocab_sizes={"2": [[5, 7], [11, 14]]},
            engram_n_embed_per_ngram=8,
            engram_n_head_per_ngram=2,
            engram_pad_id=0,
            engram_seed=0,
            engram_max_ngram_size=3,
            hidden_size=8,
            hc_mult=4,
        )
        owner = Engram(cfg, 2, dist.group.WORLD)
        table = torch.arange(37 * 4, device="cuda", dtype=torch.bfloat16).view(37, 4)
        owner.bind(torch.arange(21, device="cuda"), table.chunk(4)[rank])
        rows = torch.tensor([[0, 5, 12, 23], [4, 11, 22, 36], [1, 10, 20, 30], [2, 9, 19, 29]], device="cuda")
        rows = rows[: rank + 1]
        torch.testing.assert_close(owner._packed_lookup(rows, [1, 2, 3, 4]), table[rows], rtol=0, atol=0)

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

            def run(replay, *, recompute=True):
                layer.zero_grad(set_to_none=True)
                x.grad = scores.grad = None
                if recompute:
                    y = checkpoint(layer, x, ids, scores, replay, use_reentrant=True, preserve_rng_state=False)
                else:
                    y = layer(x, ids, scores, replay)
                y.backward(grad)
                return (y.detach(), x.grad, scores.grad, *(p.grad for p in layer.parameters()))

            expected = run({})
            actual = run({"ep_buffer": buffer})
            single_pass = run({"ep_buffer": buffer}, recompute=False)
            for a, ref in zip(single_pass, actual, strict=True):
                torch.testing.assert_close(a, ref, rtol=0, atol=0)
            del single_pass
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

        # Input gather requires equal source lengths, even when a destination
        # has no assignments. Exercise both directions with a nonuniform VJP.
        x = x[:1024].detach().requires_grad_()
        scores = scores[:1024].detach().requires_grad_()
        grad = grad[:1024]
        ids = ids[:1024]
        expected = run({})
        gathered = run({"gather_ep": True, "copies": torch.cuda.Stream()})
        for actual, ref in zip(gathered, expected, strict=True):
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 4 or os.getenv("RELAX_RUN_BLACKWELL_GPU_TESTS") != "1",
    reason="Requires four NVLink GPUs and the pinned Relax DeepEP v2 image",
)
def test_deepep_recomputed_expert_outputs_and_gradients(monkeypatch, tmp_path):
    monkeypatch.setenv("EP_DISABLE_GIN", "1")
    mp.spawn(_worker, args=((tmp_path / "init").as_uri(),), nprocs=4, join=True)
