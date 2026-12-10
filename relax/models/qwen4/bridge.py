# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import torch
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import ColumnParallelMapping
from megatron.bridge.models.conversion.peft_bridge import AdapterWeight, AdapterWeightConversionTask
from megatron.bridge.models.qwen.qwen4_exp_vl_bridge import Qwen3VLModel, Qwen4ExpVLBridge, Qwen4ExpVLMoEModelProvider
from megatron.bridge.utils.common_utils import extract_expert_number_from_param
from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING


# Transformers 5.16 in the training image only registers the experimental schema.
# Drop these aliases once all supported images register qwen4_moe natively.
if "qwen4_moe" not in CONFIG_MAPPING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import (
        Qwen4ExpConfig,
        Qwen4ExpTextConfig,
        Qwen4ExpVisionConfig,
    )

    class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
        model_type = "qwen4_moe_text"

    class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
        model_type = "qwen4_moe_vision"

    class Qwen4MoeConfig(Qwen4ExpConfig):
        model_type = "qwen4_moe"
        sub_configs = {"text_config": Qwen4MoeTextConfig, "vision_config": Qwen4MoeVisionConfig}
        if hasattr(Qwen4ExpConfig, "sub_configs_defaults"):
            # Transformers 5.23 builds nested configs from this newer schema.
            sub_configs_defaults = sub_configs

    AutoConfig.register(Qwen4MoeConfig.model_type, Qwen4MoeConfig)


@MegatronModelBridge.register_bridge(
    source="Qwen4MoeForConditionalGeneration",
    target=Qwen3VLModel,
    provider=Qwen4ExpVLMoEModelProvider,
    model_type="qwen4_moe",
)
class Qwen4MoeVLBridge(Qwen4ExpVLBridge):
    """Reuse the shape-driven GDN/QSA, MoE, PLE and vision mappings."""

    def provider_bridge(self, hf_pretrained) -> Qwen4ExpVLMoEModelProvider:
        config = hf_pretrained.config
        if "indexed_attention" in config.text_config.layer_types:
            # Remove this translation once all supported Bridge providers accept indexed_attention.
            config = copy(config)
            config.text_config = copy(config.text_config)
            config.text_config.layer_types = [
                "qwen_sparse_attention" if kind == "indexed_attention" else kind
                for kind in config.text_config.layer_types
            ]
            hf_pretrained = SimpleNamespace(config=config)
        return super().provider_bridge(hf_pretrained)

    def materialize_adapter_weights(self, adapter_tasks: list[AdapterWeightConversionTask]) -> list[AdapterWeight]:
        adapters = super().materialize_adapter_weights(adapter_tasks)
        for i, (task, adapter) in enumerate(zip(adapter_tasks, adapters, strict=True)):
            mapping = task.linear_out_task.mapping
            b = adapter.linear_out_weight
            if (
                task.adapter_key is None
                and isinstance(mapping, ColumnParallelMapping)
                and mapping.hf_param.endswith(".experts.gate_up_proj.lora_B.weight")
                and mapping.tp_size > 1
                and b.weight.ndim == adapter.linear_in_weight.weight.ndim
            ):
                # Gathered FC1 rows are [gate_0, up_0, gate_1, up_1, ...] on the output axis.
                by_rank = b.weight.unflatten(-2, (mapping.tp_size, 2, -1))
                weight = by_rank.transpose(-4, -3).reshape_as(b.weight)
                adapters[i] = replace(adapter, linear_out_weight=b._replace(weight=weight))
        return adapters

    def _merge_grouped_export_adapter_weights(self, task, converted_weights_dict, adapter_weights, num_moe_experts):
        ep_size = task.mapping.ep_size
        if (
            ep_size == 1
            or not converted_weights_dict
            or len(adapter_weights) != 1
            or adapter_weights[0].adapter_key is not None
        ):
            return super()._merge_grouped_export_adapter_weights(
                task, converted_weights_dict, adapter_weights, num_moe_experts
            )

        if task.mapping.tp_size > 1 and ".linear_fc1." in f".{task.param_name}.":
            raise ValueError("Qwen4 grouped expert FC1 LoRA export with EP > 1 requires expert tensor parallel size 1")

        # Grouped export packs the same local expert from each EP rank on axis 0.
        # Gather just that expert's adapter and pair each base slice with its owner.
        per_rank = num_moe_experts // ep_size
        local_expert = extract_expert_number_from_param(task.param_name) % per_rank
        adapter = adapter_weights[0]

        def gather_local(weight):
            return self._gather_expert_adapter_weight(weight[local_expert] if weight.ndim == 3 else weight)

        inputs = gather_local(adapter.linear_in_weight.weight)
        outputs = gather_local(adapter.linear_out_weight.weight)
        merged = {}
        for name, base in converted_weights_dict.items():
            if base.ndim != 3 or base.shape[0] != ep_size:
                raise ValueError(f"Expected {ep_size} expert slices for {name}, got {tuple(base.shape)}")
            merged[name] = torch.stack(
                [
                    self._merge_single_adapter_weight(shard, adapter.alpha, adapter.dim, linear_in, linear_out)
                    for shard, linear_in, linear_out in zip(base.unbind(), inputs, outputs, strict=True)
                ]
            )
        return merged
