# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch.autograd.function import once_differentiable

from relax.hot_tune.protocol import PreparedUpdate, UpdatePlan

from .bindings import RuntimeArtifact, prepare_bindings


class RuntimeSwiGLU(RuntimeArtifact):
    abi = "activation-swiglu-v1"

    def __init__(self, args: Namespace, inbox: Path, directory: Path, level: int) -> None:
        super().__init__(args, inbox, directory)
        from megatron.core.fusions.fused_bias_swiglu import bias_swiglu_impl
        from megatron.core.transformer import mlp

        self.level = level
        self.call_site = f"sft.swiglu.l{level}"
        self.original = bias_swiglu_impl
        self.active = mlp.bias_swiglu_impl
        self.shapes: Counter = Counter()
        mlp.bias_swiglu_impl = self.dispatch

    def dispatch(
        self,
        tensor: torch.Tensor,
        bias: torch.Tensor | None,
        fp8_input_store: bool = False,
        cpu_offload_input: bool = False,
        clamp_value: float | None = None,
        gate_clamp_scale: float | None = None,
        linear_clamp_scale: float | None = None,
    ) -> torch.Tensor:
        if gate_clamp_scale is not None or linear_clamp_scale is not None:
            return self.original(
                tensor,
                bias,
                fp8_input_store,
                cpu_offload_input,
                clamp_value,
                gate_clamp_scale=gate_clamp_scale,
                linear_clamp_scale=linear_clamp_scale,
            )
        if (
            bias is None
            and not fp8_input_store
            and not cpu_offload_input
            and clamp_value is None
            and tensor.is_contiguous()
            and tensor.is_cuda
            and tensor.dtype == torch.bfloat16
            and tensor.requires_grad
            and torch.is_grad_enabled()
            and not torch.is_autocast_enabled()
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.shapes[(tuple(tensor.shape), tensor.device)] += 1
        return self.active(tensor, bias, fp8_input_store, cpu_offload_input, clamp_value)

    def plan(self, candidate: dict[str, Any]) -> UpdatePlan:
        if not self.shapes:
            raise ValueError("No eligible training activation has reached SwiGLU yet")
        return super().plan(candidate)

    def prepare(self, candidate: dict[str, Any]) -> PreparedUpdate:
        digest, module = self.load_artifact(candidate)
        eager = getattr(module, "swiglu", None)
        if not callable(eager):
            raise ValueError("Artifact must define swiglu(tensor)")
        previous = self.active
        executions = {"forward": 0, "backward": 0, "fallback": 0}
        compiled: dict = {}
        device = next(iter(self.shapes))[1]
        initial = torch.cuda.memory_allocated(device)
        generator = torch.Generator(device=device).manual_seed(27)

        def compiled_call() -> Callable:
            from torch._dynamo.backends.common import aot_autograd
            from torch._inductor import config
            from torch._inductor.compile_fx import compile_fx_inner
            from torch._inductor.decomposition import select_decomp_table

            def compiler(stage: str) -> Callable:
                def build(graph, inputs):
                    with config.patch({"triton.cudagraphs": False}):
                        run = compile_fx_inner(graph, inputs, is_backward=stage == "backward")

                    def boxed(args):
                        executions[stage] += 1
                        return run(args)

                    boxed._boxed_call = True
                    return boxed

                return build

            backend = aot_autograd(
                fw_compiler=compiler("forward"),
                bw_compiler=compiler("backward"),
                decompositions=select_decomp_table(),
            )
            return torch.compile(eager, backend=backend, fullgraph=True, dynamic=True)

        operation = compiled_call() if self.level == 3 else eager
        profiles = (
            [shape for shape, _ in self.shapes.most_common(3)]
            if self.level == 3
            else [max(self.shapes, key=lambda profile: profile[0][0])]
        )
        for shape, device in profiles:
            with torch.enable_grad():
                x = torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator, requires_grad=True)
                upstream = torch.randn(
                    (*shape[:-1], shape[-1] // 2), device=device, dtype=x.dtype, generator=generator
                )
                reference = self.original(x, None)
                expected = torch.autograd.grad(reference, x, upstream)[0]
                selected = operation
                if self.level == 4:
                    selected = _capture(eager, x, upstream, executions)
                output = selected(x)
                gradient = torch.autograd.grad(output, x, upstream)[0]
                torch.testing.assert_close(output, reference, atol=0.035, rtol=0.04)
                torch.testing.assert_close(gradient, expected, atol=0.035, rtol=0.04)
                compiled[(shape[1:], device)] = selected
                if self.level == 4:
                    smaller = x[: max(1, x.shape[0] // 2)].detach().requires_grad_(True)
                    replayed = selected(smaller)
                    original = self.original(smaller, None)
                    dy = upstream[: smaller.shape[0]]
                    torch.testing.assert_close(replayed, original, atol=0.035, rtol=0.04)
                    torch.testing.assert_close(
                        torch.autograd.grad(replayed, smaller, dy)[0],
                        torch.autograd.grad(original, smaller, dy)[0],
                        atol=0.035,
                        rtol=0.04,
                    )
                    del smaller, replayed, original, dy
                del x, upstream, reference, expected, output, gradient

        for key in executions:
            executions[key] = 0
        retained = max(0, torch.cuda.memory_allocated(device) - initial)

        def call(tensor, bias, fp8_input_store=False, cpu_offload_input=False, clamp_value=None):
            if (
                bias is None
                and not fp8_input_store
                and not cpu_offload_input
                and clamp_value is None
                and tensor.is_contiguous()
                and tensor.is_cuda
                and tensor.dtype == torch.bfloat16
                and tensor.requires_grad
                and torch.is_grad_enabled()
                and not torch.is_autocast_enabled()
                and not torch.cuda.is_current_stream_capturing()
                and (selected := compiled.get((tuple(tensor.shape[1:]), tensor.device))) is not None
            ):
                if self.level == 3:
                    prior_forward = executions["forward"]
                    with torch.compiler.set_stance("eager_on_recompile"):
                        result = selected(tensor)
                    if executions["forward"] == prior_forward:
                        executions["fallback"] += 1
                    return result
                result = selected(tensor)
                if result is not None:
                    return result
            if torch.is_grad_enabled():
                executions["fallback"] += 1
            return previous(tensor, bias, fp8_input_store, cpu_offload_input, clamp_value)

        reported = executions.copy()

        def evidence() -> dict:
            executed = all(executions[key] > reported[key] for key in ("forward", "backward"))
            reported.update(executions)
            return {
                "executed": executed,
                **executions,
                "retained_bytes": retained,
                "warmup_shapes": [list(shape) for shape, _ in profiles],
            }

        return prepare_bindings(digest, [(self, "active", call)], evidence=evidence)


def _capture(operation: Callable, x: torch.Tensor, upstream: torch.Tensor, executions: dict) -> Callable:
    device = x.device
    caller = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    static_x = x.detach().clone().requires_grad_(True)
    static_grad = upstream.detach().clone()
    stream.wait_stream(caller)
    with torch.cuda.stream(stream), torch.enable_grad():
        for _ in range(3):
            torch.autograd.grad(operation(static_x), static_x, static_grad)
    caller.wait_stream(stream)
    forward = torch.cuda.CUDAGraph()
    backward = torch.cuda.CUDAGraph()
    with torch.cuda.graph(forward, stream=stream), torch.no_grad():
        static_y = operation(static_x)
    with torch.cuda.graph(backward, stream=stream), torch.enable_grad():
        static_dx = torch.autograd.grad(operation(static_x), static_x, static_grad)[0]

    class Graph(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor):
            ctx.save_for_backward(tensor)
            rows = tensor.shape[0]
            static_x[:rows].copy_(tensor)
            forward.replay()
            executions["forward"] += 1
            return static_y[:rows].clone()

        @staticmethod
        @once_differentiable
        def backward(ctx, grad):
            if torch.cuda.current_stream(device) != caller:
                raise RuntimeError("Captured activation backward changed CUDA stream")
            (tensor,) = ctx.saved_tensors
            with torch.no_grad():
                rows = tensor.shape[0]
                static_x[:rows].copy_(tensor)
                static_grad[:rows].copy_(grad)
                backward.replay()
                executions["backward"] += 1
                return static_dx[:rows].clone()

    def replay(tensor):
        if tensor.shape[0] > static_x.shape[0] or torch.cuda.current_stream(device) != caller:
            return None
        return Graph.apply(tensor)

    return replay
