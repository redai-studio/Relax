# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Opt-in saved-activation offload for Qwen4 language checkpoint regions."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any

from relax.utils.env import Envs


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn

    from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload


def validate_recompute(config: Any) -> None:
    if (
        config.recompute_granularity != "full"
        or config.recompute_method not in ("uniform", "block")
        or config.recompute_num_layers is None
        or config.recompute_num_layers < 1
    ):
        raise ValueError(
            "--checkpoint-offload-mib requires --recompute-granularity full, "
            "--recompute-method uniform or block and a positive --recompute-num-layers"
        )


class _DecoderOffload:
    """Choose a shared prefix of whole checkpoint groups for the next
    forward."""

    def __init__(self, manager: CheckpointActivationOffload, config: Any, layers: int) -> None:
        self.manager = manager
        self.width = config.recompute_num_layers if config.recompute_method == "uniform" else 1
        self.capacity = manager.arena.pool.numel()
        self.fit = layers
        self.layer_limit = min(layers, max(2, self.width))
        self.calibrate = config.pipeline_model_parallel_size == 1

    def synchronize(self) -> None:
        import torch
        import torch.distributed as dist

        from relax.utils.distributed_utils import get_gloo_group

        # All ranks must replay the same groups, even when token counts differ.
        if dist.is_initialized() and dist.get_world_size(group=dist.group.WORLD) > 1:
            limit = torch.tensor(self.fit, dtype=torch.int64, device="cpu")
            dist.all_reduce(limit, op=dist.ReduceOp.MIN, group=get_gloo_group())
            self.fit = int(limit)
        self.layer_limit = self.fit
        self.calibrate = False

    def run(self, start: int, forward: Callable, inputs: tuple, previous: Any) -> tuple[Any, Any]:
        stats = self.manager.stats
        before = stats["d2h_bytes"]
        kept = stats["budget_kept_bytes"]
        result = self.manager.run(forward, inputs, previous)
        used = stats["d2h_bytes"] - before
        if stats["budget_kept_bytes"] > kept:
            self.fit = min(self.fit, start)
        elif used:
            self.fit = min(self.fit, (self.capacity // used) * self.width)
        # A frozen input can make the first group smaller. Sample the next
        # group too. Pipeline stages only synchronize between train steps.
        if self.calibrate and start + self.width >= self.layer_limit:
            self.synchronize()
        return result


def install(
    args: Any, rollout_id: int, step_id: int, model: list[nn.Module], optimizer: Any, opt_param_scheduler: Any
) -> None:
    """Install from the before-train-step hook and refresh weight storage after
    optimizer offload."""
    from megatron.bridge.models.qwen.qwen4_exp_vl_bridge import Qwen4ExpVLMoEModelProvider
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block import Qwen3VLTransformerBlock
    from megatron.core.models.hybrid.hybrid_block import HybridStack
    from megatron.core.transformer.hyper_connection import GatedResidualHyperConnection

    from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload
    from relax.utils.megatron_peft_utils import is_lora_enabled

    if len(model) != 1 or not is_lora_enabled(args):
        raise ValueError("Qwen4 checkpoint activation offload requires LoRA and one local model chunk")
    chunk = model[0]
    existing = getattr(chunk, "_relax_qwen4_saved_tensors", None)
    if existing is not None:
        existing.manager.refresh(chunk)
        existing.synchronize()
        return
    decoders = [module for module in chunk.modules() if isinstance(module, Qwen3VLTransformerBlock)]
    if len(decoders) != 1 or not isinstance(decoders[0].config, Qwen4ExpVLMoEModelProvider):
        raise ValueError("Expected one Qwen4 language decoder")
    decoder = decoders[0]
    if not hasattr(decoder, "_relax_checkpoint_saved_tensors"):
        raise RuntimeError("Qwen4 saved-activation offload requires the patched Megatron Bridge in the Relax image")
    cfg = decoder.config
    validate_recompute(cfg)
    if (
        not cfg.bf16
        or cfg.fp8
        or cfg.fp4
        or cfg.distribute_saved_activations
        or cfg.cpu_offloading
        or getattr(cfg, "fine_grained_activation_offloading", False)
        or getattr(cfg, "cuda_graph_impl", "none") not in (None, "none")
        or getattr(args, "use_megatron_fsdp", False)
        or getattr(args, "use_torch_fsdp2", False)
        or Envs.RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD
        or Envs.RELAX_QWEN38_ROUTER_SORTED_REPLAY
        or Envs.ENABLE_ROUTING_REPLAY
        or any(getattr(layer, "_relax_qsa_attention_retained", False) for layer in decoder.layers)
    ):
        raise ValueError("Qwen4 saved-activation offload requires eager BF16 with native layer and router execution")
    layers = decoder.layers[: cfg.recompute_num_layers] if cfg.recompute_method == "block" else decoder.layers
    manager = CheckpointActivationOffload(chunk, capacity_bytes=args.checkpoint_offload_mib << 20, layers=layers)
    # The MTP stack shares its config with the decoder. Keep its resident
    # autograd path without changing checkpoint selection for the decoder.
    for module in chunk.modules():
        if isinstance(module, HybridStack) and module.is_mtp_layer:
            module.config = copy(module.config)
            module.config.recompute_granularity = None
            module.config.recompute_method = None
            module.config.recompute_num_layers = None
    for layer in layers:
        for module in layer.modules():
            if isinstance(module, GatedResidualHyperConnection):
                module._relax_recompute_mix = True
    plan = _DecoderOffload(manager, cfg, len(layers))
    decoder._relax_checkpoint_saved_tensors = plan
    chunk._relax_qwen4_saved_tensors = plan
