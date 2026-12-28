# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron import adaptive_offload_ops as ops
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
def scheduler(monkeypatch):
    monkeypatch.setattr(runtime, "_sorted_topk", lambda: None)
    manager = SimpleNamespace(
        device=torch.device("cuda"),
        arena=SimpleNamespace(pool=torch.empty(16 << 20, pin_memory=True, dtype=torch.uint8)),
        stats=Counter(),
        d2h=torch.cuda.Stream(),
        h2d=torch.cuda.Stream(),
    )

    return runtime.AdaptiveOffloadRuntime(manager, [torch.nn.Identity() for _ in range(40)], 2 << 30)


def test_three_steps_measure_real_copies(scheduler):
    s = scheduler
    for step in range(3):
        s.advance(step)
        s.micro = 0
        s.enter(1, False)
        timer = s.timer(("fwd", 0), True)
        assert timer is not None
        timer.record()
    assert len(s.samples["d2h"]) == len(s.samples["h2d"]) == 3
    assert all(len(s.samples["d2d", mib]) == 1 for mib in (128, 256, 512))
    s.advance(3)
    assert s.d2d_ms_per_mib > 0
    assert s.probe_mib == 16 and all(ms_per_mib > 0 for ms_per_mib in s.speeds)
    assert s.timer(("fwd", 0), True) is None


def test_checkpoint_round_trip_with_shared_prefetch_storage(scheduler):
    s = scheduler
    s.step = 3
    s.consumed = set()
    keys = [(4, "core"), (8, "core"), (12, "core")]
    s.plan = {key: key[0] - 1 for key in keys}
    s.offsets = dict.fromkeys(s.plan.values(), 0)
    s.sizes = dict.fromkeys(keys, 2 << 20)
    s.layout()
    for key in keys:
        x = torch.full((1024, 1024), key[0], device="cuda", dtype=torch.bfloat16)
        s.finish(key, False, None, (x,))
    actual = []
    for key in reversed(keys):
        s.transfer(s.plan[key])
        actual.append(s.read(key)[0].clone())
    assert [x.unique().tolist() for x in actual] == [[12], [8], [4]]
    assert s.manager.stats["d2h_bytes"] == s.manager.stats["h2d_bytes"] == 6 << 20


def test_tp1_two_layer_checkpoint_replays_local_projections(scheduler):
    import transformer_engine.pytorch as te
    from megatron.core.tensor_parallel import checkpoint

    class Attention(torch.nn.Module):
        def __init__(self, sparse):
            super().__init__()
            self.sparse = sparse
            inp = te.LayerNormLinear(64, 64, bias=False, params_dtype=torch.bfloat16)
            out = te.Linear(64, 64, bias=False, params_dtype=torch.bfloat16)
            if sparse:
                self.linear_qkv, self.linear_proj = inp, out
            else:
                self.in_proj, self.out_proj = inp, out

        def forward(self, x):
            if self.sparse:
                return self.linear_proj(self.linear_qkv(x)), None
            return self.out_proj(self.in_proj(x)), None

    layers = [Attention(n % 4 == 0) for n in range(1, 41)]
    calls = []

    def group(x, start):
        for i in (start, start + 1):
            x = x + layers[i](x)[0]
            calls.append(i)
        return x

    def run(x):
        calls.clear()
        y = x
        for start in range(0, 40, 2):
            y = checkpoint(group, False, y, start)
        y.float().sum().backward()
        assert Counter(calls) == Counter({i: 2 for i in range(40)})
        grads = [p.grad.clone() for layer in layers for p in layer.parameters()]
        for layer in layers:
            layer.zero_grad(set_to_none=True)
        return [y.detach(), x.grad, *grads]

    x = torch.randn(64, 1, 64, dtype=torch.bfloat16, device="cuda")
    expected = run(x.clone().requires_grad_())
    s = runtime.AdaptiveOffloadRuntime(scheduler.manager, layers, 2 << 30, native_mok=True, width=2, max_tokens=128)
    for step, rows in enumerate((32, 64, 48)):
        s.advance(step)
        run(x[:rows].clone().requires_grad_())
    s.advance(3)
    assert {op for _, op in s.sizes} == {"in_proj", "out_proj", "linear_qkv", "linear_proj"}
    assert set(s.sizes.values()) == {128 * 64 * 2}
    assert all(t > 0 for t in s.gaps[1:])
    # Use controlled timing to force both ends of the schedule even on a tiny test model.
    keys = [(1, "in_proj"), (2, "out_proj"), (4, "linear_qkv"), (4, "linear_proj"), (38, "out_proj")]
    s.measure = dict.fromkeys(keys, 1)
    s.replay_ms = dict(s.measure)
    s.slack = dict.fromkeys(keys, 100)
    s.gaps = [20] * 20
    s.speeds = [1, 1]
    s.select()
    s.checking = True
    run(x.clone().requires_grad_())
    s.finish_shadow()
    assert len(s.plan) == 5
    s.count.clear()
    actual = run(x.clone().requires_grad_())
    assert sum(v for (action, _), v in s.count.items() if action == "read") == 5
    for new, old in zip(actual, expected, strict=True):
        torch.testing.assert_close(new, old, rtol=0, atol=0)


def test_tp1_cute_reuses_output_and_lse_with_native_backward(scheduler):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("CuTe QSA requires SM10x")
    from relax.models.qwen3_8.ops.qsa_cute.cute_qsa_attn import qsa_sparse_attention

    s = scheduler
    s.native_mok = True
    s.start_micro()
    s.step = 4
    key = (4, "core")
    s.plan = {key: 1}
    s.offsets = {1: 0}
    s.sizes = {key: 2 << 20}
    s.layout()

    q, k, v = [
        torch.randn(1, 128, heads, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for heads in (16, 2, 2)
    ]
    bases = torch.arange(0, 128, 4, device="cuda", dtype=torch.int32)
    ids = torch.arange(32, device="cuda", dtype=torch.int32).expand(1, 128, 32).contiguous()
    counts = torch.full((1, 128), 32, device="cuda", dtype=torch.int32)

    def run():
        return qsa_sparse_attention(q, k, v, ids, counts, bases, bases + 4, static_shapes=True)

    y = run()
    grad = torch.randn_like(y)
    expected = torch.autograd.grad(y, (q, k, v), grad)
    s.active_layer = 4
    cached = ops.wrap_operator(s, key, ops.CORE, "qsa", run)
    with torch.no_grad():
        cached()
    s.transfer(1)
    out = cached()
    assert s.count["read", "core"] == 1
    torch.testing.assert_close(out, y, rtol=0, atol=0)
    for new, old in zip(torch.autograd.grad(out, (q, k, v), grad), expected, strict=True):
        torch.testing.assert_close(new, old, rtol=0, atol=0)


@pytest.mark.parametrize("bf16_products", [True, False])
def test_grouped_cp_reuses_local_fp32_output_and_lse(scheduler, monkeypatch, bf16_products):
    from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped

    monkeypatch.setenv("RELAX_QWEN38_QSA_MIXED_LONG_BACKEND", "grouped_cp")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", "1")
    fn = grouped.attention_bf16 if bf16_products else grouped.attention

    class QSACoreAttention(torch.nn.Module):
        def forward(self, q, k, v, indices):
            return fn(q, k, v, indices, 256**-0.5)

    # Local queries attend to disjoint slices of the gathered KV sequence.
    q, k, v = [
        torch.randn(rows, heads, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for rows, heads in ((16, 16), (512, 2), (512, 2))
    ]
    indices = torch.arange(512, dtype=torch.int32, device="cuda").view(16, 32)
    core = QSACoreAttention()
    expected = core(q, k, v, indices)
    grad = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, (q, k, v), grad)

    s = scheduler
    key = (4, "core_attention")
    s.start_micro()
    s.step = 4
    s.plan, s.offsets, s.sizes = {key: 1}, {1: 0}, {key: 2 << 20}
    s.layout()
    s.active_layer = 4
    kind, backend = ops.operator(core, key[1])
    cached = ops.wrap_operator(s, key, kind, backend, core.forward)
    with torch.no_grad():
        cached(q, k, v, indices)
    s.transfer(1)
    actual = cached(q, k, v, indices)
    assert s.count["read", key[1]] == 1
    assert [(t.shape, t.dtype) for t in s.spec[key]] == [(q.shape, torch.float32), (q.shape[:2], torch.float32)]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for got, ref in zip(torch.autograd.grad(actual, (q, k, v), grad), expected_grads, strict=True):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_packed_gdn_shadow_matches_native_training_and_backward(scheduler):
    if torch.cuda.get_device_capability()[0] not in (9, 10):
        pytest.skip("FlashQLA requires SM90 or SM10x")
    pytest.importorskip("flash_qla")
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    # Packed lengths that selected different forward and training splits on SM103.
    cu = torch.tensor(
        [0, 1736, 36203, 37725, 39562, 40488, 40520, 63497, 67370, 86016], device="cuda", dtype=torch.int32
    )
    rng = torch.Generator(device="cuda").manual_seed(123)

    def rand(*dims):
        return torch.randn(1, 86016, *dims, generator=rng, device="cuda")

    q, k = [torch.nn.functional.normalize(rand(16, 128), dim=-1).bfloat16() for _ in range(2)]
    v = rand(32, 128).bfloat16()
    g = -torch.nn.functional.softplus(rand(32) - 5)
    beta = rand(32).sigmoid()
    inputs = dict(q=q, k=k, v=v, g=g, beta=beta)
    scheduler.width = 2
    scheduler.plan = {(4, "core"): 1}
    scheduler.gdn_dependencies[4, "core"].add(3)
    scheduler.sizes = {(4, "core"): 2 << 20}
    scheduler.layout()
    att = SimpleNamespace(gated_delta_rule=chunk_gated_delta_rule, training=True)
    rule = scheduler._consistent_gdn(att, 3)
    with torch.no_grad():
        shadow, _ = rule(**inputs, cu_seqlens=cu)
    assert not shadow.requires_grad and not any(x.requires_grad for x in inputs.values())
    for x in inputs.values():
        x.requires_grad_()
    expected, _ = chunk_gated_delta_rule(**inputs, cu_seqlens=cu)
    torch.testing.assert_close(shadow, expected, rtol=0, atol=0)
    grad = torch.randn(v.shape, device=v.device, dtype=v.dtype, generator=rng)
    grads = torch.autograd.grad(expected, tuple(inputs.values()), grad)
    actual, _ = rule(**inputs, cu_seqlens=cu)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for new, old in zip(torch.autograd.grad(actual, tuple(inputs.values()), grad), grads, strict=True):
        torch.testing.assert_close(new, old, rtol=0, atol=0)


def test_expert_replay_preserves_te_grouped_input_and_weight_gradients(scheduler):
    from transformer_engine.pytorch.module import grouped_linear

    s = scheduler
    mod = grouped_linear.GroupedLinear(2, 64, 128, bias=False, params_dtype=torch.bfloat16)
    x = torch.randn(96, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    splits = torch.tensor([32, 64], dtype=torch.int64, device="cpu")
    params = (x, *mod.parameters())
    reference = mod(x, splits)
    grad = torch.randn_like(reference)
    expected = torch.autograd.grad(reference, params, grad)
    key = (4, "fc1")
    assert ops.operator(mod, "fc1") == (ops.GROUPED, "te_grouped")
    grouped = ops.wrap_operator(s, key, ops.GROUPED, "te_grouped", mod.forward)
    s.active_layer = 4
    s.step = 4
    s.plan, s.sizes = {key: 3}, {key: reference.nbytes}
    s.offsets, s.launches = {3: 0}, {4: [3]}
    s.layout()
    s.start_micro()
    with torch.no_grad():
        grouped(x, splits)
    s.enter(5, True)
    output = grouped(x, splits)
    actual = torch.autograd.grad(output, params, grad)
    assert s.count["read", "fc1"] == 1
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
