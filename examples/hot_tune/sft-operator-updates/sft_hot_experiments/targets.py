# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from collections import Counter
from collections.abc import Sequence

import torch

from relax.hot_tune.sft.protocol import PreparedUpdate, UpdatePlan

from .swiglu import swiglu


class HeadTarget:
    def __init__(self, args: Namespace, candidate: str) -> None:
        self.args = args
        self.candidate = candidate
        args._sft_live_ce_calls = 0

    def plan(self, candidate: str) -> UpdatePlan:
        if candidate != self.candidate or not self.args.sft_chunked_logits:
            raise ValueError("Expected the experiment's registered chunked CE backend")
        if candidate == "quack" and torch.cuda.get_device_capability()[0] != 9:
            raise ValueError("This experiment requires Hopper Quack linear CE")
        return UpdatePlan(1 if candidate == "te" else 2, (candidate, "chunked_lm_head"))

    def prepare(self, candidate: str) -> PreparedUpdate:
        if candidate == "te":
            from transformer_engine.pytorch.cross_entropy import parallel_cross_entropy  # noqa: F401

            attr, value = "_sft_live_logprob_ce", "te"
        else:
            from relax.backends.megatron.fused_linear_ce import linear_cross_entropy

            x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            weight = torch.randn(512, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            labels = torch.arange(64, device="cuda")
            loss, _ = linear_cross_entropy(x, weight, labels, None)
            grads = torch.autograd.grad(loss.mean(), (x, weight))
            if not all(torch.isfinite(t).all() for t in (loss, *grads)):
                raise ValueError("Quack CE forward/backward probe produced nonfinite values")
            attr, value = "_sft_live_linear_ce", True
        previous = getattr(self.args, attr, None)
        start = self.args._sft_live_ce_calls

        def witness() -> dict:
            calls = self.args._sft_live_ce_calls - start
            return {"executed": calls > 0, "calls": calls, "implementation": candidate}

        return PreparedUpdate(
            candidate, lambda: setattr(self.args, attr, value), lambda: setattr(self.args, attr, previous), witness
        )


class ActivationTarget:
    """Install a versioned pure SwiGLU implementation at the native dispatch
    site."""

    def __init__(self, level: int) -> None:
        from megatron.core.transformer import mlp

        self.level = level
        self.native = mlp.bias_swiglu_impl
        self.active = self.native
        self.shapes = Counter()
        self.hits = 0
        mlp.bias_swiglu_impl = self.dispatch

    def dispatch(self, input, bias, fp8_input_store=False, cpu_offload_input=False, clamp_value=None):
        if not (bias is not None or fp8_input_store or cpu_offload_input or clamp_value is not None):
            if input.is_contiguous() and input.is_cuda:
                self.shapes[(tuple(input.shape), input.dtype, input.device)] += 1
        return self.active(input, bias, fp8_input_store, cpu_offload_input, clamp_value)

    def plan(self, candidate: str) -> UpdatePlan:
        if candidate != "swiglu" or not self.shapes:
            raise ValueError("SwiGLU needs at least one observed training shape")
        return UpdatePlan(self.level, ("swiglu", "inductor" if self.level == 3 else "cuda_graph"))

    def prepare(self, candidate: str) -> PreparedUpdate:
        del candidate
        previous = self.active
        start = self.hits
        if self.level == 3:
            call = torch.compile(swiglu, dynamic=True, fullgraph=True)
        else:
            from .swiglu import capture_swiglu

            (shape, dtype, device), _ = self.shapes.most_common(1)[0]
            call = capture_swiglu(shape, dtype, device)
        for (shape, dtype, device), _ in self.shapes.most_common(2):
            x = torch.randn(shape, dtype=dtype, device=device, requires_grad=True)
            native = self.native(x, None)
            result = call(x)
            if result is None:
                continue
            torch.testing.assert_close(result, native)
            upstream = torch.randn_like(native)
            expected = torch.autograd.grad(native, x, upstream)[0]
            actual = torch.autograd.grad(result, x, upstream)[0]
            torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)

        def dispatch(input, bias, fp8_input_store=False, cpu_offload_input=False, clamp_value=None):
            if (
                input.is_contiguous()
                and bias is None
                and not fp8_input_store
                and not cpu_offload_input
                and clamp_value is None
            ):
                result = call(input)
                if result is not None:
                    self.hits += 1
                    return result
            return self.native(input, bias, fp8_input_store, cpu_offload_input, clamp_value)

        def witness() -> dict:
            calls = self.hits - start
            return {"executed": calls > 0, "calls": calls, "level": self.level}

        return PreparedUpdate(
            f"swiglu-l{self.level}",
            lambda: setattr(self, "active", dispatch),
            lambda: setattr(self, "active", previous),
            witness,
        )


def register(args: Namespace, model: Sequence[torch.nn.Module]) -> dict:
    del model
    level = args.sft_operator_experiment["level"]
    if level in (1, 2):
        return {"sft.head": HeadTarget(args, "te" if level == 1 else "quack")}
    return {"sft.swiglu": ActivationTarget(level)}
