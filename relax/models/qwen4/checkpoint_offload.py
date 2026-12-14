# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Opt-in saved-activation offload for width-one Qwen4 language checkpoint
regions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from relax.utils.env import Envs


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor, nn

    from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload


def run_checkpoint_layer(
    manager: CheckpointActivationOffload, forward: Callable, inputs: tuple, previous: Any
) -> tuple[tuple[Tensor, Tensor | None], Any]:
    from megatron.core.transformer.moe.moe_utils import checkpoint_first_pass_topk

    # The live closure needs autograd for the real auxiliary losses. Only the
    # top-k ordering follows the first forward of the checkpoint it replaces.
    token = checkpoint_first_pass_topk.set(True)
    try:
        result, handle = manager.run(forward, inputs)
    finally:
        checkpoint_first_pass_topk.reset(token)
    if previous is not None:
        manager.prefetch_after(result[0], previous)
    return result, handle


def install(
    args: Any, rollout_id: int, step_id: int, model: list[nn.Module], optimizer: Any, opt_param_scheduler: Any
) -> None:
    """Install from the before-train-step hook and refresh weight storage after
    optimizer offload."""
    from megatron.bridge.models.qwen.qwen4_exp_vl_bridge import Qwen4ExpVLMoEModelProvider
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block import Qwen3VLTransformerBlock
    from megatron.core.transformer.hyper_connection import GatedResidualHyperConnection
    from megatron.core.transformer.moe.router import TopKRouter

    from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload
    from relax.utils.megatron_peft_utils import is_lora_enabled

    if len(model) != 1 or not is_lora_enabled(args):
        raise ValueError("Qwen4 checkpoint activation offload requires LoRA and one local model chunk")
    chunk = model[0]
    existing = getattr(chunk, "_relax_qwen4_saved_tensors", None)
    if existing is not None:
        existing.refresh(chunk)
        return
    decoders = [module for module in chunk.modules() if isinstance(module, Qwen3VLTransformerBlock)]
    if len(decoders) != 1 or not isinstance(decoders[0].config, Qwen4ExpVLMoEModelProvider):
        raise ValueError("Expected one Qwen4 language decoder")
    decoder = decoders[0]
    if not hasattr(decoder, "_relax_checkpoint_saved_tensors"):
        raise RuntimeError("Qwen4 saved-activation offload requires the patched Megatron Bridge in the Relax image")
    cfg = decoder.config
    if (cfg.recompute_granularity, cfg.recompute_method, cfg.recompute_num_layers) != ("full", "uniform", 1):
        raise ValueError("Qwen4 saved-activation offload requires full uniform recomputation with one layer per group")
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
    routers = [router for layer in decoder.layers for router in layer.modules() if isinstance(router, TopKRouter)]
    if (
        len(routers) != len(decoder.layers)
        or not routers
        or any(
            router.score_function != "softmax"
            or router.config.moe_router_pre_softmax
            or router.config.moe_router_fusion
            or router.config.moe_router_group_topk
            or router.use_quantile_balancing
            or router.is_hash_layer
            or router.router_replay is not None
            for router in routers
        )
    ):
        raise ValueError("Qwen4 saved-activation offload requires unfused post-top-k softmax routing in every layer")
    manager = CheckpointActivationOffload(
        chunk, capacity_bytes=args.checkpoint_offload_mib << 20, layers=decoder.layers
    )
    # Recompute the mixer's FP32 intermediates locally, including the MTP and output mixers.
    for module in chunk.modules():
        if isinstance(module, GatedResidualHyperConnection):
            module._relax_recompute_mix = True
    decoder._relax_checkpoint_saved_tensors = manager
    chunk._relax_qwen4_saved_tensors = manager
