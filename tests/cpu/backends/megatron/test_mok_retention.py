# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from relax.backends.megatron.mok_retention import _retain


class CpuExpert(torch.autograd.Function):
    """CPU stand-in for the fused expert.

    Exercise its saved-context contract.
    """

    @staticmethod
    def forward(ctx, module, x, weights, experts, scale):
        module.calls += 1
        ctx.module = module
        ctx.workspace = module
        ctx.schedule = SimpleNamespace(top_experts=experts.clone())
        ctx.forward_context = scale.detach() * x.detach()
        if getattr(module, "ddp", False):
            ctx.routed_weight_views = (scale,)
            ctx.save_for_backward(x, weights, scale)
        else:
            ctx.save_for_backward(x, weights)
        return x * weights * scale

    @staticmethod
    def backward(ctx, grad):
        x, weights, *params = ctx.saved_tensors
        if getattr(ctx.module, "ddp", False):
            (scale,) = params
            assert ctx.routed_weight_views == (scale,)
        module = ctx.module
        assert ctx.workspace is module
        return None, grad * weights * module.scale, grad * ctx.forward_context, None, (grad * x * weights).sum()


def cpu_checkpoint(fn, _distribute, *args):
    return checkpoint(fn, *args, use_reentrant=True)


@pytest.mark.parametrize("ddp", [False, True])
def test_retained_mok_matches_full_checkpoint_across_outstanding_microbatches(ddp):
    def exercise(retain):
        selected, other = torch.nn.Module(), torch.nn.Module()
        for module in (selected, other):
            module.ddp = ddp
            module.calls = 0
            module.scale = torch.tensor(1.25, requires_grad=True)
        tp = SimpleNamespace(checkpoint=cpu_checkpoint)
        x = torch.tensor([1.0, -2.0], requires_grad=True)
        weights = torch.tensor([0.2, 0.7], requires_grad=True)
        experts = torch.tensor([0, 1])

        def segment(value, w):
            value = CpuExpert.apply(selected, value, w, experts, selected.scale)
            return CpuExpert.apply(other, value, w, experts, other.scale)

        with _retain(tp, CpuExpert, {selected}) if retain else nullcontext():
            a = tp.checkpoint(segment, False, x, weights)
            b = tp.checkpoint(segment, False, x + 3, weights)
            a.sum().backward()
            b.square().sum().backward()
        assert tp.checkpoint is cpu_checkpoint
        return (a, b, x.grad, weights.grad, selected.scale.grad, other.scale.grad), (selected.calls, other.calls)

    baseline, base_calls = exercise(False)
    actual, calls = exercise(True)
    for expected, observed in zip(baseline, actual, strict=True):
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    assert base_calls == (4, 4)
    assert calls == (2, 4)


def test_retained_mok_rejects_changed_routing_and_restores_hooks():
    module = torch.nn.Module()
    module.scale = torch.tensor(2.0)
    module.calls = 0
    tp = SimpleNamespace(checkpoint=cpu_checkpoint)
    original = CpuExpert.forward
    x = torch.ones(2, requires_grad=True)

    def segment(value):
        experts = torch.full_like(value, int(torch.is_grad_enabled()), dtype=torch.int32)
        return CpuExpert.apply(module, value, value, experts, module.scale)

    with pytest.raises(RuntimeError, match="route changed"), _retain(tp, CpuExpert, {module}):
        tp.checkpoint(segment, False, x).sum().backward()
    assert CpuExpert.forward is original
    assert tp.checkpoint is cpu_checkpoint


def test_saved_softmax_routes_use_original_support_and_gradient():
    from relax.backends.megatron.mok_retention import _SavedSoftmaxRoutes

    logits = torch.tensor([[1.5, 3.0, -1.0], [2.0, -1.0, 3.0]], requires_grad=True)
    ids = torch.tensor([[0, 1], [0, 2]])
    selected = logits.gather(1, ids).softmax(-1)
    expected = torch.zeros_like(logits).scatter(1, ids, selected)
    replay_logits = (-logits).detach().requires_grad_()
    actual, mask = _SavedSoftmaxRoutes.apply(replay_logits, ids.int(), selected.detach())
    grad = torch.tensor([[2.0, 0.3, -1.5], [3.5, 0.9, -0.7]])
    expected.backward(grad)
    actual.backward(grad)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(mask, expected != 0)
    torch.testing.assert_close(replay_logits.grad, logits.grad)
