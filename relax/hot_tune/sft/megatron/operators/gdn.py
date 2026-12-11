# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from .bindings import RuntimeMethodPatch


def gdn_cp_patch(args, inbox, directory, model) -> RuntimeMethodPatch:
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet

    layers = [layer for chunk in model for layer in chunk.modules() if isinstance(layer, GatedDeltaNet)]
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
        metadata={"linear_cp_mode": modes.pop(), "layers": len(set(layers)), "cp": 2},
    )
