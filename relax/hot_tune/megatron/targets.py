# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from argparse import Namespace
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from relax.hot_tune.protocol import PreparedUpdate, UpdatePlan
from relax.utils.data.packing import token_budget_limits, validate_token_budgets
from relax.utils.data.wholepack_policy import enabled as wholepack_enabled


def outer_artifact_level(model: Sequence[torch.nn.Module]) -> int:
    level = 0
    for chunk in model:
        for module in chunk.modules():
            config = getattr(module, "config", None)
            if (
                getattr(config, "cuda_graph_impl", "none") not in (None, "none")
                or getattr(config, "enable_cuda_graph", False)
                or getattr(config, "external_cuda_graph", False)
            ):
                return 4
            if hasattr(module, "_orig_mod") or getattr(module, "_compiled_call_impl", None) is not None:
                level = 3
    return level


class PackingTarget:
    def __init__(self, args: Namespace, model: Sequence[torch.nn.Module]) -> None:
        self.args = args
        self.outer_level = outer_artifact_level(model)
        self.supported = (
            args.use_dynamic_batch_size
            and not wholepack_enabled(args)
            and not getattr(args, "sft_async_prepack", False)
            and not getattr(args, "dynamic_context_parallel", False)
            and not getattr(args, "allgather_cp", False)
            and getattr(args, "task_type", None) != "embedding"
            and not self.outer_level
        )
        self.runtime = getattr(getattr(args, "_hot_tune", None), "mode", None) == "runtime"
        self.max_budget = args.max_tokens_per_gpu
        self.minimum, self.alignment = token_budget_limits(args)
        self.options = {
            "max_tokens_per_gpu": args.max_tokens_per_gpu,
            "packing_strategy": args.sft_packing_strategy,
        }
        self.calls = 0

    def describe(self) -> dict:
        site = {"level": 0, "options": list(self.options)}
        if self.runtime:
            site.update(
                max_tokens_per_gpu=self.max_budget, min_tokens_per_gpu=self.minimum, token_alignment=self.alignment
            )
        return site

    def plan(self, candidate: dict) -> UpdatePlan:
        if not isinstance(candidate, dict) or not candidate or candidate.keys() - self.options.keys():
            raise ValueError("Specify max_tokens_per_gpu or packing_strategy")
        if "max_tokens_per_gpu" in candidate and (
            type(candidate["max_tokens_per_gpu"]) is not int or candidate["max_tokens_per_gpu"] < 1
        ):
            raise ValueError("max_tokens_per_gpu must be positive")
        if self.runtime and "max_tokens_per_gpu" in candidate and candidate["max_tokens_per_gpu"] > self.max_budget:
            raise ValueError("Runtime packing cannot exceed the initial token budget")
        if "packing_strategy" in candidate and candidate["packing_strategy"] not in ("balanced", "binpack"):
            raise ValueError("packing_strategy must be balanced or binpack")
        if not self.supported:
            return UpdatePlan(
                self.outer_level,
                ("training_iterator",),
                "Current adapter cannot invalidate this prepack, context layout or outer graph",
                supported=False,
            )
        if "max_tokens_per_gpu" in candidate:
            validate_token_budgets(Namespace(**(vars(self.args) | candidate)))
        if "max_tokens_per_gpu" in candidate and getattr(self.args, "mimo_local_image_cp", False):
            from relax.backends.megatron.data import _get_micro_batch_token_capacity

            _get_micro_batch_token_capacity(
                self.args, candidate["max_tokens_per_gpu"], self.args.context_parallel_size
            )
        return UpdatePlan(0, ("training_iterator",))

    def prepare(self, candidate: dict) -> PreparedUpdate:
        previous = self.options
        effective = previous | candidate
        start = self.calls

        def commit() -> None:
            self.options = effective

        def rollback() -> None:
            self.options = previous

        def witness() -> dict:
            return {"executed": self.calls > start, "packing": effective, "calls": self.calls - start}

        return PreparedUpdate(
            json.dumps(effective, sort_keys=True),
            commit,
            rollback,
            witness,
            verify_rollback=lambda: self.options is previous,
        )

    def iterator_options(self) -> dict:
        if not self.supported:
            return {}
        self.calls += 1
        return self.options


TensorOp = Callable[..., torch.Tensor]


@dataclass(frozen=True)
class RegionVariant:
    artifact_id: str
    level: int
    build: Callable[[], TensorOp]


class TrainingRegion:
    """A job-registered pure tensor region whose outer call remains eager.

    The same callable must complete backward before another captured call.
    Inputs must be activations or disposable tensors, and the operation must be
    deterministic, free of collectives and free of training-state writes.
    """

    def __init__(
        self,
        original: TensorOp,
        variants: dict[str, RegionVariant],
        samples: Callable[[], Sequence[tuple[torch.Tensor, ...]]],
    ) -> None:
        self.original = original
        self.active = original
        self.variants = variants
        self.samples = samples

    def __call__(self, *args: torch.Tensor) -> torch.Tensor:
        return self.active(*args)

    def plan(self, candidate: str) -> UpdatePlan:
        if not isinstance(candidate, str) or candidate not in self.variants:
            raise ValueError("Choose a registered training-region variant")
        variant = self.variants[candidate]
        if variant.level not in (1, 2, 3, 4):
            raise ValueError("Training regions support levels 1–4")
        if variant.level == 4 and not torch.cuda.is_available():
            raise ValueError("CUDA Graph preparation requires CUDA")
        artifacts = ("binding", "kernel", "compiled_forward_backward", "cuda_graph_forward_backward")
        return UpdatePlan(variant.level, (artifacts[variant.level - 1], variant.artifact_id))

    @staticmethod
    def _signature(tensors: tuple[torch.Tensor, ...]) -> tuple:
        return tuple((t.shape, t.stride(), t.dtype, t.device, t.requires_grad) for t in tensors)

    @staticmethod
    def _probe(operation: TensorOp, samples: tuple[torch.Tensor, ...], cotangent: torch.Tensor | None = None) -> tuple:
        inputs = tuple(
            torch.empty_strided(t.shape, t.stride(), device=t.device, dtype=t.dtype)
            .copy_(t.detach())
            .requires_grad_(t.requires_grad)
            for t in samples
        )
        output = operation(*inputs)
        if cotangent is None:
            with torch.random.fork_rng(devices=[output.device.index] if output.is_cuda else []):
                cotangent = torch.rand_like(output).add_(0.5)
        grads = torch.autograd.grad(output, [t for t in inputs if t.requires_grad], cotangent, allow_unused=True)
        return (output.detach().clone(), grads), cotangent

    def prepare(self, candidate: str) -> PreparedUpdate:
        variant = self.variants[candidate]
        eager = variant.build()
        operation = eager
        captured: dict[tuple, TensorOp] = {}
        samples = self.samples()
        if not samples or any(not any(t.requires_grad for t in sample) for sample in samples):
            raise ValueError("Training-region preparation requires forward/backward samples")
        if variant.level == 3:
            operation = torch.compile(eager, fullgraph=True, dynamic=False)
        for sample in samples:
            reference, cotangent = self._probe(self.original, sample)
            selected = operation
            if variant.level == 4:
                self._probe(eager, sample, cotangent)
                selected = torch.cuda.make_graphed_callables(eager, sample, allow_unused_input=True)
                captured[self._signature(sample)] = selected
            result, _ = self._probe(selected, sample, cotangent)
            torch.testing.assert_close(result, reference)
        previous = self.active
        hits = 0
        fallbacks = 0
        signatures = {self._signature(sample) for sample in samples}

        def invoke(*args: torch.Tensor) -> torch.Tensor:
            nonlocal hits, fallbacks
            signature = self._signature(args)
            if variant.level >= 3 and signature not in signatures:
                fallbacks += 1
                return eager(*args)
            selected = captured[signature] if variant.level == 4 else operation
            output = selected(*args)
            hits += 1
            return output

        def commit() -> None:
            self.active = invoke

        def rollback() -> None:
            self.active = previous

        def witness() -> dict:
            return {"executed": hits > 0, "artifact": variant.artifact_id, "hits": hits, "eager_fallbacks": fallbacks}

        return PreparedUpdate(
            variant.artifact_id, commit, rollback, witness, verify_rollback=lambda: self.active is previous
        )
