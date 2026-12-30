# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron import adaptive_offload_runtime as runtime
from relax.backends.megatron.adaptive_offload_pool import Lease, Pool


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA correctness check")


def test_many_live_regions():
    pool = Pool(20 << 20, torch.device("cuda"))
    leases = [Lease(pool) for _ in range(6)]
    for i, lease in enumerate(leases):
        assert lease.allocate((i % 2 + 1) << 20)
        lease.view(0, 1024, torch.float32).fill_(i)
    for i, lease in enumerate(leases):
        assert (lease.view(0, 1024, torch.float32) == i).all()
        lease.written(torch.cuda.current_stream().record_event())
    assert not pool.active


@pytest.fixture
def scheduler():
    manager = SimpleNamespace(
        device=torch.device("cuda"),
        arena=SimpleNamespace(pool=torch.empty(16 << 20, pin_memory=True, dtype=torch.uint8)),
        stats=Counter(),
        d2h=torch.cuda.Stream(),
        h2d=torch.cuda.Stream(),
    )

    layers = [torch.nn.Sequential() for _ in range(3)]
    for layer in layers:
        layer.add_module("mlp", torch.nn.SiLU())
    return runtime.AdaptiveOffloadRuntime(manager, layers, 2 << 30, native_mok=True)


def test_three_steps_measure_real_copies(scheduler):
    s = scheduler
    for step in range(3):
        s.advance(step)
        s.micro = 0
        s.enter(1, False)
        timer = s.timer(("fwd", 0))
        assert timer is not None
        timer.record()
    assert len(s.samples["d2h"]) == len(s.samples["h2d"]) == 3
    assert all(len(s.samples["d2d", mib]) == 1 for mib in (128, 256, 512))
    s.advance(3)
    assert s.d2d_ms_per_mib > 0
    assert s.probe_mib == 16 and all(ms_per_mib > 0 for ms_per_mib in s.speeds)
    assert s.timer(("fwd", 0)) is None


def test_checkpoint_round_trip_with_shared_prefetch_storage(scheduler):
    s = scheduler
    s.step = 3
    s.consumed = set()
    keys = [(1, "mlp"), (2, "mlp"), (3, "mlp")]
    s.plan = {key: key[0] - 1 for key in keys}
    s.offsets = dict.fromkeys(s.plan.values(), 0)
    s.sizes = dict.fromkeys(keys, 2 << 20)
    s.layout()
    for key in keys:
        x = torch.full((1024 * 1024,), key[0], device="cuda", dtype=torch.bfloat16)
        s._stage(key, (x,))
    actual = []
    for key in reversed(keys):
        s.transfer(s.plan[key])
        actual.append(s.read(key)[0].clone())
    assert [x.unique().tolist() for x in actual] == [[3], [2], [1]]
    assert s.manager.stats["d2h_bytes"] == s.manager.stats["h2d_bytes"] == 6 << 20


@pytest.mark.parametrize("grouped_experts", [False, True])
def test_saved_tensors_restore_gradients_after_reusing_dma_storage(grouped_experts):
    from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload

    class DecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attention = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.Tanh())
            if grouped_experts:
                from transformer_engine.pytorch.module.grouped_linear import GroupedLinear

                self.mlp = GroupedLinear(2, 64, 128, bias=False, params_dtype=torch.bfloat16)
            else:
                self.mlp = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.SiLU())

        def forward(self, x):
            x = self.self_attention(x)
            return self.mlp(x, splits) if grouped_experts else self.mlp(x)

    splits = [32, 64]  # TE GroupedLinear passes the per-expert sizes to torch.split.
    layer = DecoderLayer().to(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(96, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    params = (x, *layer.parameters())
    expected = layer(x)
    grad = torch.randn_like(expected)
    reference = torch.autograd.grad(expected, params, grad)

    manager = CheckpointActivationOffload(layer, capacity_bytes=2 << 20, layers=[])
    s = runtime.AdaptiveOffloadRuntime(manager, [layer], 5 << 30, native_mok=True)
    s.step = 4
    s.plan = {(1, "self_attention"): 0, (1, "mlp"): 0}
    s.resident = {(1, "self_attention"): 0}
    s.sizes = dict.fromkeys(s.plan, 2 << 20)
    s.offsets = {0: 0}
    s.layout()
    actual = s.checkpoint(0, layer, (x,), lambda: pytest.fail("selected group unexpectedly recomputed"))
    # Destroy the forward snapshot before reload. Backward must consume the pinned copy.
    torch.cuda.current_stream().wait_stream(manager.d2h)
    s.pool.buffer[: s.packed[0]].zero_()
    gradients = torch.autograd.grad(actual, params, grad)

    assert s.count["resident", "self_attention"] == s.count["read", "mlp"] == 1
    assert manager.stats["d2h_bytes"] == manager.stats["h2d_bytes"] > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for got, ref in zip(gradients, reference, strict=True):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
