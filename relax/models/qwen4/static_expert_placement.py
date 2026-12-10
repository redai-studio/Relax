# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Apply an opt-in static expert permutation during Qwen4 HF import.

Use this module's install function as --custom-megatron-init-path with PP=1 and
one MTP layer. Set RELAX_MOK_EXPERT_ORDER in the worker environment to a JSON
file containing physical_to_logical arrays keyed by HF layer name. The
distributed checkpoint stores experts and router rows in physical order.
"""

import json
import os
from pathlib import Path
from typing import Any

import torch


def place_weight(
    weight: torch.Tensor, physical_to_logical: list[int], physical_slot: int | None = None
) -> torch.Tensor:
    """Permute router rows or select the source expert for one physical
    slot."""
    if physical_slot is None:
        indices = torch.tensor(physical_to_logical, device=weight.device)
        return weight.index_select(0, indices)
    return weight[physical_to_logical[physical_slot]]


def install(args: Any) -> None:
    if args.pipeline_model_parallel_size != 1 or args.mtp_num_layers != 1:
        raise ValueError("Static expert placement requires PP=1 and exactly one MTP layer")

    from megatron.bridge.models.conversion.param_mapping import FusedExpertMapping, FusedGatedExpertMapping
    from megatron.bridge.utils.common_utils import extract_expert_number_from_param
    from megatron.core import parallel_state

    from relax.models.qwen4.bridge import Qwen4MoeVLBridge

    path = os.environ.get("RELAX_MOK_EXPERT_ORDER")
    if not path:
        raise ValueError("Set RELAX_MOK_EXPERT_ORDER to the expert placement JSON path")
    order = json.loads(Path(path).read_text())["physical_to_logical"]
    expected = {f"model.language_model.layers.{i}" for i in range(40)} | {"mtp.layers.0"}
    if set(order) != expected or any(sorted(p) != list(range(256)) for p in order.values()):
        raise ValueError("Expected a permutation of 256 experts for each of the 40 decoder layers and MTP")
    if (
        args.loss_type != "sft"
        or args.moe_megakernel_backend != "mok"
        or args.expert_model_parallel_size != 8
        or args.moe_router_enable_expert_bias
        or args.moe_router_num_groups is not None
        or args.moe_expert_capacity_factor is not None
    ):
        raise ValueError(
            "Static placement requires Qwen4 MoK SFT with EP8, ungrouped routing and no expert bias or capacity limit"
        )

    native_convert = Qwen4MoeVLBridge._convert_loaded_hf_weight
    native_load = Qwen4MoeVLBridge.load_weights_hf_to_megatron
    target = {"gate.weight", "experts.gate_up_proj", "experts.down_proj"}

    def load(bridge: Any, *load_args: Any, **kwargs: Any) -> Any:
        rank = parallel_state.get_expert_model_parallel_rank()
        physical_slots = set(range(rank * 32, (rank + 1) * 32))
        seen = {}

        def convert(task: Any, weight: torch.Tensor) -> Any:
            key = task.mapping.hf_param
            if isinstance(key, str):
                layer, _, suffix = key.rpartition(".mlp.")
                if layer in order and suffix in target:
                    slot = None
                    if weight.shape[0] != 256:
                        raise ValueError(f"Expected 256 expert rows for {key}")
                    if suffix == "gate.weight":
                        if weight.ndim != 2:
                            raise ValueError(f"Expected a rank-2 router tensor for {key}")
                    else:
                        if weight.ndim != 3 or not isinstance(
                            task.mapping, (FusedExpertMapping, FusedGatedExpertMapping)
                        ):
                            raise ValueError(f"Expected a grouped expert mapping for {key}")
                        slot = extract_expert_number_from_param(task.mapping.megatron_param)
                        if slot not in physical_slots:
                            raise ValueError(f"Expert slot {slot} does not belong to EP rank {rank}")
                    seen.setdefault((layer, suffix), set()).add(slot)
                    weight = place_weight(weight, order[layer], slot)
            return native_convert(task, weight)

        Qwen4MoeVLBridge._convert_loaded_hf_weight = staticmethod(convert)
        try:
            result = native_load(bridge, *load_args, **kwargs)
        finally:
            Qwen4MoeVLBridge._convert_loaded_hf_weight = staticmethod(native_convert)
        for layer in expected:
            for suffix in target:
                desired = {None} if suffix == "gate.weight" else physical_slots
                if seen.get((layer, suffix)) != desired:
                    raise ValueError(f"Incomplete expert permutation for {layer}.{suffix} on EP rank {rank}")
        return result

    Qwen4MoeVLBridge.load_weights_hf_to_megatron = load
