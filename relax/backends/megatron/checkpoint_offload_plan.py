# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bind explicit activation policies to Megatron checkpoint groups."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import TYPE_CHECKING, Any

import torch

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from torch import nn

    from relax.backends.megatron.adaptive_offload_runtime import AdaptiveOffloadRuntime


logger = get_logger(__name__)
_ATTR = "_relax_checkpoint_saved_tensors"


def validate_recompute(config: Any) -> None:
    if not getattr(config, "adaptive_activation_offload", True):
        raise ValueError("--checkpoint-offload-mib requires --adaptive-activation-offload")
    if (
        config.recompute_granularity != "full"
        or config.recompute_method != "uniform"
        or config.recompute_num_layers is None
        or config.recompute_num_layers < 1
    ):
        raise ValueError(
            "--checkpoint-offload-mib requires --recompute-granularity full, "
            "--recompute-method uniform and a positive --recompute-num-layers"
        )


class CheckpointOffloadPlan:
    """Keep the Megatron checkpoint callback ABI. The runtime owns all prefetch state."""

    def __init__(self, runtime: AdaptiveOffloadRuntime) -> None:
        self.runtime = runtime

    def checkpoint(
        self, block: nn.Module, start: int, forward: Callable, inputs: tuple, previous: Any, native: Callable
    ) -> tuple[Any, Any]:
        if not (block.training and torch.is_grad_enabled()):
            return native(), previous
        return self.runtime.checkpoint(start, forward, inputs, native), None


def _supports_block(module: nn.Module, transformer_block_cls: type, hybrid_stack_cls: type | tuple[()]) -> bool:
    cls = type(module)
    if not hasattr(cls, _ATTR):
        return False
    if isinstance(module, hybrid_stack_cls):
        return not module.is_mtp_layer
    if _ATTR in cls.__dict__:
        return True
    return (
        isinstance(module, transformer_block_cls)
        and cls._checkpointed_forward is transformer_block_cls._checkpointed_forward
    )


def _decoder(chunk: nn.Module) -> nn.Module:
    from megatron.core.transformer.transformer_block import TransformerBlock

    try:
        from megatron.core.models.hybrid.hybrid_block import HybridStack

        hybrid_stack_cls: type | tuple[()] = HybridStack
    except ImportError:
        hybrid_stack_cls = ()

    blocks = [
        module
        for module in chunk.modules()
        if _supports_block(module, TransformerBlock, hybrid_stack_cls)
        and getattr(module.config, "recompute_granularity", None) == "full"
        and any(p.requires_grad for p in module.parameters())
    ]
    if not blocks:
        raise RuntimeError(
            "Saved-activation offload found no trainable full-recompute decoder. "
            "It requires the patched Megatron in the Relax image."
        )
    if len(blocks) != 1:
        raise ValueError(f"Saved-activation offload supports one trainable decoder block, found {len(blocks)}")
    return blocks[0]


def _validate(args: Any, cfg: Any, decoder: nn.Module, *, native_mok: bool = False) -> None:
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
        or (Envs.RELAX_QWEN38_ROUTER_SORTED_REPLAY and not native_mok)
        or Envs.ENABLE_ROUTING_REPLAY
        or any(getattr(layer, "_relax_qsa_attention_retained", False) for layer in decoder.layers)
    ):
        raise ValueError("Saved-activation offload requires eager BF16 with native layer and router execution")


def _keep_mtp_resident(chunk: nn.Module) -> None:
    # MTP stacks share the decoder config. Keep their resident autograd path.
    for module in chunk.modules():
        if getattr(module, "is_mtp_layer", False) and hasattr(module, "config"):
            module.config = copy(module.config)
            module.config.recompute_granularity = None
            module.config.recompute_method = None
            module.config.recompute_num_layers = None


def install(
    args: Any, rollout_id: int, step_id: int, model: list[nn.Module], optimizer: Any, opt_param_scheduler: Any
) -> None:
    """Install from the before-train-step hook and refresh weight storage after
    optimizer offload."""
    from relax.backends.megatron.adaptive_offload_runtime import AdaptiveOffloadRuntime
    from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload

    if len(model) != 1:
        raise ValueError("Saved-activation offload requires one local model chunk")
    chunk = model[0]
    existing = getattr(chunk, _ATTR, None)
    if existing is not None:
        existing.runtime.manager.refresh(chunk)
        return
    native_mok = getattr(args, "moe_megakernel_backend", None) == "mok"
    decoder = _decoder(chunk)
    cfg = decoder.config
    _validate(args, cfg, decoder, native_mok=native_mok)
    manager = CheckpointActivationOffload(chunk, capacity_bytes=args.checkpoint_offload_mib << 20)
    runtime = AdaptiveOffloadRuntime(
        manager,
        list(decoder.layers),
        int(args.activation_gpu_pool_gib * (1 << 30)),
        native_mok=native_mok,
        width=cfg.recompute_num_layers,
    )
    if Envs.RELAX_ADAPTIVE_OFFLOAD_DMA_ONLY:
        from relax.backends.megatron.adaptive_offload_dma import CHUNK_BYTES, MAX_IN_FLIGHT, ChunkedDMA

        runtime.dma = {"d2h": ChunkedDMA(manager.d2h), "h2d": ChunkedDMA(manager.h2d)}
        logger.info("ADAPTIVE_OFFLOAD_DMA_ONLY chunk_bytes=%d max_in_flight=%d", CHUNK_BYTES, MAX_IN_FLIGHT)
    _keep_mtp_resident(chunk)
    plan = CheckpointOffloadPlan(runtime)
    setattr(decoder, _ATTR, plan)
    setattr(chunk, _ATTR, plan)
    logger.info("Activation offload on %s with %d MiB pinned", type(decoder).__name__, args.checkpoint_offload_mib)
