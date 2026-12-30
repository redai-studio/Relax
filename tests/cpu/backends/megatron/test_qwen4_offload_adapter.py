# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise the Qwen4 adapter with CPU kernels and real checkpoint replay."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from relax.backends.megatron.adaptive_offload_ops import OperatorReplay, offload
from relax.backends.megatron.adaptive_offload_runtime import AdaptiveOffloadRuntime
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


def _runtime(monkeypatch, layers, *only, width=1):
    monkeypatch.setenv("RELAX_QWEN38_QSA_FUSED_ATTENTION", "triton_v2")
    monkeypatch.setattr(adapter, "_install_hooks", lambda: None)
    if only:
        # Exercise a non-default placement without mutating a live plan.
        declare = OperatorReplay.declare

        def place(ops, name, **kwargs):
            with offload("resident" if (ops.index, name) in only else "recompute"):
                return declare(ops, name, **kwargs)

        monkeypatch.setattr(OperatorReplay, "declare", place)
    arena = SimpleNamespace(pool=torch.empty(4096, dtype=torch.uint8))
    manager = SimpleNamespace(device=torch.device("cpu"), arena=arena, stats=Counter())
    runner = AdaptiveOffloadRuntime(manager, layers, 4096, width=width, native_mok=True)
    runner.start_micro()
    return runner


def test_qwen4_unsupported_sibling_declines_entire_checkpoint(monkeypatch):
    good, bad = _Block(), _Block()
    bad.mlp.shared_experts.linear_fc2 = nn.Identity()
    original = good.self_attention.linear_qkv.forward
    runner = _runtime(monkeypatch, [good, bad], width=2)
    assert not runner.operator_keys and good.self_attention.linear_qkv.forward == original
    x = torch.randn(2, 3, requires_grad=True)
    checkpoint(lambda t: bad(good(t)), x, use_reentrant=True).sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


@pytest.mark.parametrize(
    ("downstream", "width", "aligned"),
    [((1, "router"), 1, True), ((2, "core"), 2, True), ((2, "core"), 1, False), (None, 2, False)],
)
def test_qwen4_gdn_tracks_packed_downstream_dependencies(monkeypatch, downstream, width, aligned):
    modes = []

    def rule(*, q, v, cu_seqlens):
        modes.append((torch.is_grad_enabled(), q.requires_grad))
        return q * v, None

    block = _Block()
    att = block.self_attention = nn.Module()
    att.in_proj, att.out_proj = Linear("column"), Linear("row")
    att.gdn_backend, att.gated_delta_rule = "fla", rule
    att.forward = lambda x: att.gated_delta_rule(q=x + 1, v=x * 2, cu_seqlens=torch.tensor([0, 2]))[0]
    _runtime(monkeypatch, [block, _Block()], (1, "gin"), downstream, width=width)
    x = torch.tensor([[1.0, 2.0]], requires_grad=True)
    checkpoint(block, x, use_reentrant=True).sum().backward()
    torch.testing.assert_close(x.grad, 4 * x.detach() + 2)
    assert modes == [(aligned, aligned), (True, True)]


def test_qwen4_unselected_core_uses_native_forward(monkeypatch):
    block = _Block()
    att = block.self_attention
    qsa = SimpleNamespace(_Attention=SimpleNamespace(forward=lambda ctx, q, *args: q * 2))
    forward = adapter._triton_fwd(qsa)
    att.core_attention.forward = lambda x: forward(None, x, x, x, None, None, None, None, None, False)
    att.forward = lambda x: att.core_attention(x)
    _runtime(monkeypatch, [block], (1, "router"))
    x = torch.ones(1, requires_grad=True)
    checkpoint(block, x, use_reentrant=True).sum().backward()
    torch.testing.assert_close(x.grad, 2 * x.detach())


def test_qwen4_expert_recomputes_changed_splits(monkeypatch):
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
    runner = _runtime(monkeypatch, [block], key)
    x = torch.arange(8, dtype=torch.bfloat16).view(4, 2)
    with torch.no_grad():
        block(x)
    torch.testing.assert_close(block(x), torch.cat([x[:2], -x[2:]]))
    assert runner.count["read", "fc1"] == 1
    runner.start_micro()
    with torch.no_grad():
        block(x)
    splits[:] = [1, 3]  # Same output shape, different routing.
    torch.testing.assert_close(block(x), torch.cat([x[:1], -x[1:]]))
    assert runner.count["read", "fc1"] == runner.count["fallback", "routing"] == 1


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
    runner = _runtime(monkeypatch, [block])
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
    _runtime(monkeypatch, [block])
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
    runner = _runtime(monkeypatch, [block])
    assert not runner.operator_keys and not runner.plan


def test_qwen4_topk_miss_recomputes_when_router_unavailable(monkeypatch):
    block = _Block()
    topk = adapter._cached_topk(lambda x, k, *_: x.topk(k))
    block.mlp.forward = lambda x: topk(x, 1)[0]
    runner = _runtime(monkeypatch, [block])
    with torch.no_grad():
        block(torch.tensor([[3.0, 1.0]]))
    assert (1, "topk") in runner.spec and (1, "router") not in runner.spec
    x = torch.tensor([[1.0, 2.0]], requires_grad=True)
    block(x).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[0.0, 1.0]]))
