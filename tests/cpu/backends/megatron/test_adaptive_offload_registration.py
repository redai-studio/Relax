# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import torch
from torch.utils.checkpoint import checkpoint

from relax.backends.megatron import adaptive_offload_submodules as submodules
from relax.backends.megatron.adaptive_offload_ops import OperatorReplay
from tests.cpu.backends.megatron.test_adaptive_offload_plan import _submodules
from tests.cpu.backends.megatron.test_adaptive_offload_plan import copies as copies
from tests.cpu.backends.megatron.test_adaptive_offload_plan import offload_setup as offload_setup
from tests.cpu.backends.megatron.test_adaptive_offload_plan import scheduler as scheduler


def test_operator_replay_registration_skips_only_the_forward_kernel(copies, monkeypatch):
    monkeypatch.setattr(submodules, "_replay_adapters", {})

    class Projection(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, gemm):
            ctx.save_for_backward(x, weight)
            return gemm(x, weight)

        @staticmethod
        def backward(ctx, grad):
            x, weight = ctx.saved_tensors
            return grad @ weight.T, x.T @ grad, None

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.linspace(-0.5, 0.5, 64).reshape(8, 8))
            self.calls = 0

        def gemm(self, x, weight):
            self.calls += 1
            return torch.mm(x, weight)

        def forward(self, x):
            # The tanh gradient also checks that replay used this microbatch's output.
            return Projection.apply(x, self.weight, self.gemm).tanh()

    def adapt(layer: Layer, ops: OperatorReplay) -> bool:
        ops.bind(layer, "gemm", ops.wrap("projection", layer.gemm))
        return True

    submodules.register_offload_adapter(Layer, adapt, replay=True)
    layer = Layer()
    runtime = _submodules(copies, [layer], monkeypatch)
    generator = torch.Generator().manual_seed(17)
    # Three calibration steps, one shadow comparison, then a resident hit.
    for step, expected_calls in enumerate((2, 2, 2, 2, 1)):
        runtime.advance(step)
        layer.calls = 0
        layer.weight.grad = None
        x = torch.randn(8, 8, generator=generator, requires_grad=True)
        upstream = torch.randn(8, 8, generator=generator)
        expected = (x @ layer.weight).tanh()
        dx, dw = torch.autograd.grad(expected, (x, layer.weight), upstream)
        actual = runtime.checkpoint(0, layer, (x,), lambda: checkpoint(layer, x, use_reentrant=True))
        actual.backward(upstream)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(x.grad, dx)
        torch.testing.assert_close(layer.weight.grad, dw)
        assert layer.calls == expected_calls
        if step == 3:
            assert runtime.checking and runtime.count["read", "projection"] == 1
