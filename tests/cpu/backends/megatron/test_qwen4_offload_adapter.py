# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise the Qwen4 adapter with CPU kernels and real checkpoint replay."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from relax.backends.megatron import adaptive_offload_runtime as runtime
from relax.models.qwen3_8 import adaptive_offload as adapter


class Linear(nn.Identity):
    __module__ = "transformer_engine.pytorch.module.linear"
    sequence_parallel = True

    def __init__(self, mode):
        super().__init__()
        self.parallel_mode = mode


class GroupedLinear(nn.Identity):
    __module__ = "transformer_engine.pytorch.module.grouped_linear"


class QSACoreAttention(nn.Identity):
    pass


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            bf16=True,
            sequence_parallel=True,
            tensor_model_parallel_size=4,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="deepep",
        )
        att = self.self_attention = nn.Identity()
        att.linear_qkv, att.linear_proj = Linear("column"), Linear("row")
        att.core_attention = QSACoreAttention()
        self.mlp = nn.Identity()
        shared = self.mlp.shared_experts = nn.Module()
        shared.linear_fc1, shared.linear_fc2 = Linear("column"), Linear("row")
        experts = self.mlp.experts = nn.Module()
        experts.linear_fc1, experts.linear_fc2 = GroupedLinear(), GroupedLinear()

    def forward(self, x):
        return self.mlp(self.self_attention(x))


def _resident(monkeypatch, layers, *keys, width=1):
    monkeypatch.setenv("RELAX_QWEN38_QSA_FUSED_ATTENTION", "triton_v2")
    monkeypatch.setattr(runtime, "_sorted_topk", lambda: None)
    monkeypatch.setattr(adapter, "_install_hooks", lambda: None)
    manager = SimpleNamespace(device="meta", arena=SimpleNamespace(pool=torch.empty(0)))
    runner = runtime.AdaptiveOffloadRuntime(manager, layers, 4 << 30, width=width)
    runner.step = 4
    runner.start_micro()
    runner.sizes = dict.fromkeys(keys, 256)
    runner.resident = {key: i * 256 for i, key in enumerate(keys)}
    runner.plan = {key: (key[0] - 1) // width for key in keys}
    runner.layout()
    return runner


def test_qwen4_unsupported_sibling_declines_entire_checkpoint(monkeypatch):
    good, bad = _Block(), _Block()
    bad.mlp.shared_experts.linear_fc2 = nn.Identity()
    original = good.self_attention.linear_qkv.forward
    runner = _resident(monkeypatch, [good, bad], width=2)
    assert not runner.operator_keys and good.self_attention.linear_qkv.forward == original
    x = torch.randn(2, 3, requires_grad=True)
    checkpoint(lambda t: bad(good(t)), x, use_reentrant=True).sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_qwen4_gdn_tracks_packed_downstream_dependencies(monkeypatch):
    modes = []

    def rule(*, q, v, cu_seqlens):
        modes.append((torch.is_grad_enabled(), q.requires_grad))
        return q * v, None

    block = _Block()
    att = block.self_attention = nn.Module()
    att.in_proj, att.out_proj = Linear("column"), Linear("row")
    att.gdn_backend, att.gated_delta_rule = "fla", rule
    att.forward = lambda x: att.gated_delta_rule(q=x + 1, v=x * 2, cu_seqlens=torch.tensor([0, 2]))[0]
    runner = _resident(monkeypatch, [block, _Block()], (1, "gin"), (1, "router"), (2, "core"), width=2)
    del runner.plan[2, "core"]
    runner.layout()  # MoE consumes the GDN output even without a cached gout.
    x = torch.tensor([[1.0, 2.0]], requires_grad=True)
    checkpoint(block, x, use_reentrant=True).sum().backward()
    torch.testing.assert_close(x.grad, 4 * x.detach() + 2)
    with torch.no_grad():
        del runner.plan[1, "router"]
        runner.plan[2, "core"] = 0
        runner.layout()
        block(x)  # The later QSA in this checkpoint still needs training dispatch.
        del runner.plan[2, "core"]
        runner.layout()
        block(x)  # Only the GDN input projection remains.
    assert modes == [(True, True), (True, True), (True, True), (False, False)]


def test_qwen4_expert_recomputes_changed_splits_and_rejects_shadow(monkeypatch):
    block = _Block()
    splits = [2, 2]

    @adapter._expert_gemm
    def gemm(weights, inputs, outputs, quantizers, dtype, **kwargs):
        outputs[0].copy_(torch.cat([x @ w.T for x, w in zip(inputs, weights, strict=True)]))

    def project(x):
        out = torch.empty_like(x)
        weights = [torch.eye(2, dtype=x.dtype), -torch.eye(2, dtype=x.dtype)]
        gemm(weights, x.split(splits), [out], None, x.dtype, m_splits=splits, single_output=True)
        return out

    fc = block.mlp.experts.linear_fc1
    fc.forward = project
    block.mlp.forward = lambda x: fc(x)
    key = (1, "fc1")
    runner = _resident(monkeypatch, [block], key)
    x = torch.arange(8, dtype=torch.bfloat16).view(4, 2)
    with torch.no_grad():
        block(x)
    torch.testing.assert_close(block(x), torch.cat([x[:2], -x[2:]]))
    assert runner.count["read", "fc1"] == 1
    runner.start_micro()
    runner.checking, runner.shadow_keys = True, {key}
    with torch.no_grad():
        block(x)
    splits[:] = [1, 3]  # Same output shape, different routing.
    torch.testing.assert_close(block(x), torch.cat([x[:1], -x[1:]]))
    runner.finish_shadow()
    assert key not in runner.plan and runner.count["fallback", "routing"] == 1


def test_qwen4_replay_rebuilds_router_gradients_and_uses_new_combine_handle(monkeypatch):
    handles = []

    class Gate(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, bias, dtype):
            ctx.save_for_backward(x, weight, bias)
            return x @ weight.T

        @staticmethod
        def backward(ctx, grad):
            x, weight, _ = ctx.saved_tensors
            return grad @ weight, grad.T @ x, None, None

    class Combine(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, group, handle, async_finish, allocate_on_comm_stream):
            ctx.handle = handle
            return x * 2, None

        @staticmethod
        def backward(ctx, grad, unused):
            assert ctx.handle is handles[-1] and ctx.handle is not handles[0]
            return grad * 2, None, None, None, None

    routing = SimpleNamespace(get_routing_replay_compute_topk=lambda fn: fn)
    adapter._install_moe(
        routing, SimpleNamespace(RouterGatingLinearFunction=Gate), SimpleNamespace(FusedCombine=Combine)
    )
    weight = nn.Parameter(torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]]))

    def moe(x):
        scores = Gate.apply(x, weight, None, x.dtype)
        topk = routing.get_routing_replay_compute_topk(lambda s, k, *a: s.topk(k, dim=1))
        values, _ = topk(scores, 2)
        handles.append(object())
        return Combine.apply(values, None, handles[-1], False, False)[0]

    block = _Block()
    block.mlp.forward = moe
    runner = _resident(monkeypatch, [block], (1, "router"), (1, "topk"), (1, "combine"))
    x = torch.tensor([[1.0, 3.0], [4.0, 1.0]], requires_grad=True)
    y = checkpoint(block, x, use_reentrant=True)
    y.sum().backward()
    expected = (x @ weight.T).topk(2, dim=1).values * 2
    torch.testing.assert_close(y, expected)
    for got, want in zip((x.grad, weight.grad), torch.autograd.grad(expected.sum(), (x, weight)), strict=True):
        torch.testing.assert_close(got, want)
    assert all(runner.count["read", name] == 1 for name in ("router", "topk", "combine"))
    # The same process-wide hook outside the adapter must use fresh values.
    torch.testing.assert_close(moe(2 * x), 2 * expected)
    del runner.plan[1, "router"]
    runner.layout()
    assert (1, "topk") not in runner.plan


def test_qwen4_tp_reuses_projection_outputs_below_autograd(monkeypatch):
    # Stand in for TE's collectives with distinct linear maps. A duplicated
    # scatter or a lost gather changes the result even for scalar weights.
    calls = []

    def gather(x, group):
        calls.append("gather")
        return x * 2, None

    def scatter(x, group):
        calls.append("scatter")
        return x * 3, None

    def gemm(weight, x):
        calls.append("gemm")
        return x * weight, None, None, None

    te = SimpleNamespace(gather_along_first_dim=gather, reduce_scatter_along_first_dim=scatter, general_gemm=gemm)
    adapter._install_linear(te)

    class Projection(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, column):
            ctx.save_for_backward(x, weight)
            ctx.factor = 2 if column else 3
            if column:
                x, _ = te.gather_along_first_dim(x, None)
            out = te.general_gemm(weight, x)[0]
            return out if column else te.reduce_scatter_along_first_dim(out, None)[0]

        @staticmethod
        def backward(ctx, grad):
            x, weight = ctx.saved_tensors
            return grad * weight * ctx.factor, (grad * x).sum() * ctx.factor, None

    block = _Block()
    att = block.self_attention
    x, a, b = [torch.tensor(t, dtype=torch.bfloat16, requires_grad=True) for t in ([1.0, 2.0], 2.0, 3.0)]
    att.linear_qkv.forward = lambda x: Projection.apply(x, a, True)
    att.linear_proj.forward = lambda x: Projection.apply(x, b, False)
    att.forward = lambda x: att.linear_proj(att.linear_qkv(x))
    _resident(monkeypatch, [block], (1, "qin"), (1, "qout"))
    y = checkpoint(block, x, use_reentrant=True)
    y.sum().backward()
    expected = x * a * b * 6
    torch.testing.assert_close(y, expected)
    for got, want in zip((x.grad, a.grad, b.grad), torch.autograd.grad(expected.sum(), (x, a, b)), strict=True):
        torch.testing.assert_close(got, want)
    assert calls == ["gather", "gemm", "gemm", "scatter"]


def test_qwen4_declines_chunked_mlp(monkeypatch):
    block = _Block()
    block.config.mlp_chunks_for_training = 2
    runner = _resident(monkeypatch, [block])
    assert not runner.operator_keys
    assert set(runner.kinds) == {(1, "self_attention"), (1, "mlp")}


def test_topk_shadow_rejects_corrupt_index_without_gathering_it(monkeypatch):
    key = (1, "topk")
    runner = _resident(monkeypatch, [_Block()], (1, "router"), key)
    runner.checking, runner.shadow_keys = True, {key}
    runner.spec[key] = [torch.tensor([[8]])]
    scores = torch.tensor([[0.25, 0.5]])
    token = adapter._MOE.set((runner, 1, True))
    try:
        fn = adapter._cached_topk(lambda x, k, *_: x.topk(k))
        values, _ = fn(scores, 1)
        torch.testing.assert_close(values, torch.tensor([[0.5]]))
    finally:
        adapter._MOE.reset(token)
    runner.finish_shadow()
    assert key not in runner.plan and (1, "router") in runner.plan
