# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Callable

from .bindings import RuntimeMethodPatch


def gdn_training_forward(forward: Callable) -> Callable:
    """Resolve the native GDN training path across Megatron versions."""
    code = getattr(forward, "__code__", None)
    if code is not None and "_forward_training" in code.co_names:
        return forward.__self__._forward_training
    return forward


def gdn_cp_patch(args, inbox, directory, model) -> RuntimeMethodPatch | None:
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet

    layers = [layer for chunk in model for layer in chunk.modules() if isinstance(layer, GatedDeltaNet)]
    if not layers and args.pipeline_model_parallel_size > 1:
        return None
    modes = {layer.config.linear_cp_mode for layer in layers}
    if len(modes) != 1 or not modes <= {"chunkwise", "headwise", "all_gather"}:
        raise ValueError("The model must have GDN layers using one supported CP mode")
    return RuntimeMethodPatch(
        args,
        inbox,
        directory,
        layers,
        call_site="megatron.gdn_cp",
        abi="gdn-cp-forward-v1",
        method="forward",
        entry_point="gdn_forward",
        metadata={"linear_cp_mode": modes.pop(), "layers": len(set(layers)), "cp": args.context_parallel_size},
    )
