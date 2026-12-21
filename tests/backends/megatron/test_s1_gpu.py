# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Synthetic PP1 backward equivalence.

No optimizer, Ray job, training data or model weights.
"""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from megatron.core import tensor_parallel
from torch import nn

from relax.backends.megatron.checkpoint_offload_plan import CheckpointOffloadPlan
from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload
from relax.backends.megatron.s1_pool import Lease, Pool
from relax.backends.megatron.s1_runtime import Adaptive


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA correctness check")


class GatedDeltaNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(512, device="cuda") * 0.05)

    def forward(self, x):
        y = ((x.T * self.w).sin()).bfloat16()
        return x + y.sin().float().tanh().T


class QwenSparseSelfAttention(GatedDeltaNet):
    project = True

    def get_query_key_value_tensors(self, x):
        return x

    def forward(self, x):
        if self.project:
            x = self.get_query_key_value_tensors(x)
        return super().forward(x)


class Block(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.self_attention = QwenSparseSelfAttention() if i % 4 == 3 else GatedDeltaNet()
        self.mlp = GatedDeltaNet()
        self.mlp.router = nn.Identity()
        self.self_attention_hyper_connection = SimpleNamespace(_relax_recompute_mix=False)
        self.mlp_hyper_connection = SimpleNamespace(_relax_recompute_mix=False)

    def _forward_attention(self, hidden_states, context=None):
        return self.self_attention(hidden_states), context

    def _forward_mlp(self, hidden_states, inference_context=None):
        return self.mlp(hidden_states)

    def forward(self, x):
        z, ctx = self._forward_attention(hidden_states=x, context=None)
        return self._forward_mlp(z, None), ctx


def test_s1_segments_and_backward():
    torch.manual_seed(19)
    layers = nn.ModuleList([Block(i) for i in range(12)])
    reference = deepcopy(layers)
    m = CheckpointActivationOffload(layers, capacity_bytes=64 << 20, layers=layers)
    m.s1 = Adaptive(m, list(layers), 48 << 20)
    plan = CheckpointOffloadPlan(
        m, SimpleNamespace(recompute_method="uniform", recompute_num_layers=1, pipeline_model_parallel_size=1), 12
    )
    base = m.s1.pool.buffer.data_ptr()

    def execute():
        x = torch.randn(512, 512, device="cuda", requires_grad=True)
        x0 = x.detach().clone().requires_grad_()
        y, prev = x, None
        for idx, layer in enumerate(layers):

            def native(layer=layer, y=y):
                return tensor_parallel.checkpoint(layer, False, y)

            (y, _), prev = plan.checkpoint(layer, idx, layer, (y,), prev, native)
            if m.s1.step == 0:
                assert layer.self_attention_hyper_connection._relax_recompute_mix == (m.s1.micro == 0)
                assert not layer.mlp_hyper_connection._relax_recompute_mix
        y.sum().backward()
        expected = x0
        for layer in reference:
            expected = layer(expected)[0]
        expected.sum().backward()
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        torch.testing.assert_close(x.grad, x0.grad, rtol=0, atol=0)
        for a, b in zip(layers.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        assert base == m.s1.pool.buffer.data_ptr()
        assert not m.s1.pool.active

    for _ in range(8):
        execute()
    assert m.stats["d2h_bytes"] == 0
    assert len(m.s1.replay_bytes) == 24 and min(m.s1.replay_bytes) > 0
    assert not m.s1.pool.active and m.stats["h2d_bytes"] == 0
    for step in (1, 2):
        m.s1.advance(step)
        for _ in range(8):
            execute()
        assert m.s1.policy is None
    m.s1.advance(3)
    assert len(m.s1.policy.rows) == 24
    assert {i for i, row in enumerate(m.s1.policy.rows) if row.size} == set(range(22))
    assert m.s1.selected <= set(range(22))
    assert m.s1.policy.fits(m.s1.selected)
    assert all(r.forward > 0 and r.replay > 0 for r in m.s1.policy.rows)
    execute()
    # Exercise the tail prefetch and check exact gradients independently of synthetic timing.
    m.s1.selected = m.s1.policy.active = {6, 14}
    for i in (6, 14):
        m.s1.policy.rows[i] = replace(m.s1.policy.rows[i], d2h=0.01)
    for i in (14, 22):
        assert m.s1.policy.rows[i].post_qkv > 0
        m.s1.policy.rows[i] = replace(m.s1.policy.rows[i], forward=10.0, post_qkv=8.0)
    before = m.stats.copy()
    execute()
    assert m.stats["staged_chunks"] - before["staged_chunks"] == 2
    assert m.stats["post_qkv_chunks"] - before["post_qkv_chunks"] == 2
    assert m.s1.pending_write is None
    assert m.stats["resident_chunks"] == 0
    assert m.stats["executed_chunks"] - before["executed_chunks"] == 2
    assert m.stats["d2h_bytes"] == m.stats["h2d_bytes"] > before["h2d_bytes"]
    # Force GDN, MoE and QSA through one backward, including a deferred transfer before MoE.
    m.s1.selected = m.s1.policy.active = {0, 7, 10, 14}
    for i in m.s1.selected:
        m.s1.policy.rows[i] = replace(m.s1.policy.rows[i], d2h=0.01)
    before = m.stats.copy()
    execute()
    assert m.stats["executed_chunks"] - before["executed_chunks"] == 4
    assert m.s1.pending_write is None
    assert m.stats["d2h_bytes"] == m.stats["h2d_bytes"] > before["h2d_bytes"]
    m.s1.selected = m.s1.policy.active = {6, 14}
    # A bypassed projection must not overwrite an outstanding snapshot or defer it into backward.
    for i in (7, 11):
        layers[i].self_attention.project = False
    before = m.stats.copy()
    execute()
    assert m.stats["post_qkv_chunks"] == before["post_qkv_chunks"]
    assert m.stats["d2h_bytes"] == m.stats["h2d_bytes"] > before["h2d_bytes"]
    assert m.s1.pending_write is None and not m.s1.submit_on_projection
    # Exhaust the GPU pool. The graph must retain its original saves, never wait for the lease.
    holder = m.s1.pool.take(m.s1.pool.capacity)
    if holder is None:
        torch.cuda.synchronize()
        holder = m.s1.pool.take(m.s1.pool.capacity)
    assert holder == 0
    m.s1.pool.retire(holder, [])
    m.s1.pool = Pool(2 << 20, m.device)
    base = m.s1.pool.buffer.data_ptr()
    m.s1.missed.clear()
    execute()
    assert m.s1.missed == m.s1.selected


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


def test_compact_gate_value_gradients():
    state = SimpleNamespace(split=6, step=3, micro=0)
    x = torch.randn(64, 1, 36, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = x.detach().clone().requires_grad_()

    def project(t):
        q, gate, k, v = t.split((16, 16, 2, 2), dim=2)
        return q[:, :, :8], k, v, gate[:, :, :8]

    def run(q, k, v, gate):
        return (q + (v * k).repeat_interleave(4, dim=2)) * gate.float().sigmoid()

    actual = run(*Adaptive.compact_views(state, project)(x))
    expected = run(*project(y))
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0)


def test_contiguous_aliases_share_only_identical_intervals():
    layers = nn.ModuleList([Block(i) for i in range(4)])
    m = CheckpointActivationOffload(layers, capacity_bytes=16 << 20, layers=layers)
    m.s1 = Adaptive(m, list(layers), 16 << 20)
    x = torch.randn(1024, 512, device="cuda", requires_grad=True)
    ref = x.detach().clone().requires_grad_()

    def run(z):
        # Same range twice, followed by a different offset and a shorter view of the same base.
        a = z[:512]
        return a.sin().sum() + a.view(256, 1024).cos().sum() + z[512:].sin().sum() + z[:256].cos().sum()

    y = m.s1.save(6, run, (x,), {})
    expected = run(ref)
    y.backward()
    expected.backward()
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, ref.grad, rtol=0, atol=0)
    assert m.stats["alias_bytes"] == 1 << 20
    assert m.stats["d2h_bytes"] == m.stats["h2d_bytes"] == (5 << 19)
    assert not m.s1.pool.active


def test_aliases_keep_version_checks():
    layers = nn.ModuleList([Block(i) for i in range(4)])
    m = CheckpointActivationOffload(layers, capacity_bytes=16 << 20, layers=layers)
    m.s1 = Adaptive(m, list(layers), 16 << 20)
    x = torch.randn(512, 512, device="cuda", requires_grad=True)
    y = m.s1.save(6, lambda z: z.sin().sum() + z.flatten().cos().sum(), (x,), {})
    assert m.stats["alias_bytes"] == 1 << 20
    with torch.no_grad():
        x.add_(1)
    with pytest.raises(RuntimeError, match="modified in-place"):
        y.backward()
