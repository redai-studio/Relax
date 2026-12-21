# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Sequence
from functools import wraps
from typing import Any

import torch
from torch import nn

from relax.hot_tune.sft.protocol import PreparedUpdate, UpdatePlan

from .gdn import gdn_training_forward


TARGET = "megatron.recompute"
GDN = "gdn"


class MegatronRecompute:
    """Toggle native selective checkpointing on eager GDN instances."""

    def __init__(self, model: Sequence[nn.Module], *, forward_only: bool = False) -> None:
        from megatron.core.ssm.gated_delta_net import GatedDeltaNet

        self.forward_only = forward_only
        self.layers = tuple(
            dict.fromkeys(layer for chunk in model for layer in chunk.modules() if isinstance(layer, GatedDeltaNet))
        )

    def plan(self, candidate: Any) -> UpdatePlan:
        if not isinstance(candidate, dict) or candidate.keys() != {GDN} or type(candidate[GDN]) is not bool:
            raise ValueError("Expected {'gdn': true} or {'gdn': false}")
        if not self.layers:
            raise ValueError("No live Megatron GDN modules")
        for layer in self.layers:
            config = layer.config
            forward = getattr(gdn_training_forward(layer.forward), "__func__", None)
            code = getattr(forward, "__code__", None)
            if (
                code is None
                or not {"recompute_gdn", "_forward_compute"} <= set(code.co_names)
                or config.recompute_granularity not in (None, "selective")
                or config.cuda_graph_impl != "none"
                or config.cpu_offloading
                or layer.recompute_norm_out
            ):
                raise ValueError(
                    "GDN recompute requires native eager GDN without conflicting checkpointing or offload"
                )
        return UpdatePlan(
            1, (GDN,), reason="Native launch option: --recompute-granularity selective --recompute-modules gdn"
        )

    def prepare(self, candidate: dict[str, bool]) -> PreparedUpdate:
        enabled = candidate[GDN]
        if self.forward_only:
            # The ActorFwd peer votes on compatibility, but owns no backward graph.
            return PreparedUpdate(GDN, lambda: None, lambda: None, lambda: {"executed": True, "forward_only": True})
        old_flags = tuple(layer.recompute_gdn for layer in self.layers)
        old_instance_methods = tuple(vars(layer).get("_forward_compute") for layer in self.layers)
        calls = [0] * len(self.layers)
        checkpoint_forwards = [0] * len(self.layers)

        def instrument(index, original):
            @wraps(original)
            def execute(*args, **kwargs):
                result = original(*args, **kwargs)
                if not self.layers[index].training:
                    return result
                if torch.is_grad_enabled():
                    calls[index] += 1
                else:
                    checkpoint_forwards[index] += 1
                return result

            return execute

        implementations = tuple(instrument(index, layer._forward_compute) for index, layer in enumerate(self.layers))

        def commit() -> None:
            for layer, implementation in zip(self.layers, implementations, strict=True):
                layer.recompute_gdn = enabled
                layer._forward_compute = implementation

        def restore_methods() -> None:
            for layer, method in zip(self.layers, old_instance_methods, strict=True):
                if method is None:
                    vars(layer).pop("_forward_compute", None)
                else:
                    layer._forward_compute = method

        def rollback() -> None:
            for layer, flag in zip(self.layers, old_flags, strict=True):
                layer.recompute_gdn = flag
            restore_methods()

        def witness() -> dict[str, Any]:
            restore_methods()
            return {
                "executed": all(calls) and (all(checkpoint_forwards) if enabled else not any(checkpoint_forwards)),
                "gdn_layers": len(self.layers),
                "gdn_recompute": enabled,
                "checkpoint_forwards": sum(checkpoint_forwards),
                "grad_enabled_calls": sum(calls),
            }

        return PreparedUpdate(GDN, commit, rollback, witness, rollback_on_unverified=True)
