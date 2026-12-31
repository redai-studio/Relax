# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from relax.hot_tune.protocol import PreparedUpdate, UpdatePlan
from relax.utils.training import projection_chunk_size

from .bindings import prepare_bindings
from .ce import RuntimeCrossEntropy


LINEAR_CE_SITE = "sft.linear_ce"
LINEAR_CE_ABI = "sharded-linear-cross-entropy-v1"


class RuntimeLinearCrossEntropy(RuntimeCrossEntropy):
    call_site = LINEAR_CE_SITE
    abi = LINEAR_CE_ABI
    level = 2
    binding_attribute = "_sft_runtime_linear_ce"
    entry_point = "linear_cross_entropy"

    def plan(self, candidate: dict[str, Any]) -> UpdatePlan:
        if self.head is None or self.head.weight is None:
            raise ValueError("Runtime linear CE requires a local materialized LM-head weight")
        weight = self.head.weight
        from relax.backends.megatron.fused_linear_ce import supported

        if not supported(self.head, weight, weight, enabled=True, check_backend=False):
            raise ValueError("The live LM head does not support the fused linear CE contract")
        if self.head.gradient_accumulation_fusion and weight.requires_grad:
            main_grad = getattr(weight, "main_grad", None)
            if main_grad is None or main_grad.dtype != torch.float32 or main_grad.shape != weight.shape:
                raise ValueError("Runtime linear CE requires the resident FP32 head main_grad buffer")
        return super().plan(candidate)

    def prewarm(self, implementation: Any) -> None:
        # Rank-local qualification avoids entering TP collectives before all ranks
        # have reported a successful load. Live training supplies the real group.
        with torch.enable_grad():
            weight = self.head.weight.detach().clone().requires_grad_(True)
            for rows in sorted({128, projection_chunk_size(self.args.log_probs_chunk_size)}):
                x = torch.full((rows, 1, weight.shape[-1]), 0.015625, device=weight.device, dtype=weight.dtype)
                x.requires_grad_(True)
                labels = torch.arange(rows, device=weight.device) % weight.shape[0]
                loss = implementation(x, weight, labels, None, temperature=1.0, accumulate=False)
                if loss.shape != x.shape[:-1]:
                    raise ValueError("Runtime linear CE must return one loss per hidden row")
                gradients = torch.autograd.grad(loss.mean(), (x, weight))
                if not all(bool(torch.isfinite(t).all()) for t in (loss, *gradients)):
                    raise ValueError("Runtime linear CE prewarm produced nonfinite outputs or gradients")
                del loss, gradients


class RuntimeLinearCERegion(RuntimeLinearCrossEntropy):
    abi = "sharded-linear-ce-region-v1"

    def __init__(
        self, args: Namespace, inbox: Path, directory: Path, model: Sequence[torch.nn.Module], level: int
    ) -> None:
        super().__init__(args, inbox, directory, model)
        self.level = level
        self.call_site = f"sft.linear_ce.l{level}"

    def prepare(self, candidate: dict[str, Any]) -> PreparedUpdate:
        digest, module = self.load_artifact(candidate)
        builder = getattr(module, "build", None)
        if not callable(builder):
            raise ValueError("Linear CE region artifact must define build(weight, rows, level)")
        base_rows = projection_chunk_size(self.args.log_probs_chunk_size)
        choose_rows = getattr(module, "chunk_rows", None)
        rows = choose_rows(base_rows, self.level) if choose_rows else base_rows
        if type(rows) is not int or not base_rows <= rows <= max(base_rows, 4096):
            raise ValueError("Linear CE region requested an unsupported logits chunk size")
        implementation, evidence = builder(self.head.weight, rows, self.level)
        implementation._relax_chunk_rows = rows
        previous = evidence()
        backward = "compiled_backward" if self.level == 3 else "graph_backward"

        def step_evidence():
            nonlocal previous
            current = evidence()
            executed = current["executed"]
            if "compiled_forward" in current and backward in current:
                executed = executed and all(current[key] > previous[key] for key in ("compiled_forward", backward))
            previous = current
            return {**current, "executed": executed, "chunk_rows": rows}

        return prepare_bindings(
            digest,
            [(self.head, self.binding_attribute, implementation)],
            evidence=step_evidence,
        )
