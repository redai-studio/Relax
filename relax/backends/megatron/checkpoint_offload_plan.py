# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Model-agnostic saved-activation offload for Megatron full-recompute
groups."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import TYPE_CHECKING, Any

import torch

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from torch import nn

    from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload


logger = get_logger(__name__)
_ATTR = "_relax_checkpoint_saved_tensors"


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


class CheckpointOffloadPlan:
    """Choose a shared prefix of whole checkpoint groups and run them with
    offload.

    Patched Megatron blocks call :meth:`checkpoint` for every full-recompute
    group.
    """

    def __init__(self, manager: CheckpointActivationOffload, config: Any, layers: int) -> None:
        self.manager = manager
        self.width = config.recompute_num_layers if config.recompute_method == "uniform" else 1
        self.capacity = manager.arena.pool.numel()
        self.fit = layers
        # Adaptive replay uses native checkpoints, including input-grad handling for frozen embeddings.
        self.layer_limit = 0 if hasattr(manager, "adaptive_offload") else min(layers, max(2, self.width))
        self.calibrate = config.pipeline_model_parallel_size == 1

    def synchronize(self) -> None:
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

    def checkpoint(
        self, block: nn.Module, start: int, forward: Callable, inputs: tuple, previous: Any, native: Callable
    ) -> tuple[Any, Any]:
        """Run one checkpoint group starting at local layer ``start`` and
        return ``(result, next_previous)``."""
        if not (block.training and torch.is_grad_enabled()):
            return native(), previous
        if hasattr(self.manager, "adaptive_offload"):
            return self.manager.adaptive_offload.run(start, native), None
        if start < self.layer_limit:
            return self.run(start, forward, inputs, previous)
        from megatron.core.transformer.moe.moe_utils import checkpoint_sorted_topk

        # Keep the resident routing order when a group falls back to recomputation.
        token = checkpoint_sorted_topk.set(True)
        try:
            result = native()
        finally:
            checkpoint_sorted_topk.reset(token)
        # Overlap reloading the last offloaded group with the first fallback recompute backward.
        if previous is not None:
            hidden = result[0] if isinstance(result, (tuple, list)) else result
            self.manager.prefetch_after(hidden, previous)
        return result, None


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


def _decoder(chunk: nn.Module, *, native_mok: bool = False) -> nn.Module:
    from megatron.core.transformer.transformer_block import TransformerBlock

    try:
        from megatron.core.models.hybrid.hybrid_block import HybridStack

        hybrid_stack_cls: type | tuple[()] = HybridStack
    except ImportError:
        hybrid_stack_cls = ()

    blocks = [
        module
        for module in chunk.modules()
        if (
            (
                isinstance(module, (TransformerBlock, hybrid_stack_cls))
                and not getattr(module, "is_mtp_layer", False)
                and len(module.layers) > 0
            )
            if native_mok
            else _supports_block(module, TransformerBlock, hybrid_stack_cls)
        )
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


def _recompute_hyper_connection_mix(layers: list[nn.Module]) -> int:
    try:
        from megatron.core.transformer.hyper_connection import GatedResidualHyperConnection
    except ImportError:
        return 0
    # The mixer saves wide FP32 tensors. Replaying it is cheaper than moving them.
    mixers = [m for layer in layers for m in layer.modules() if isinstance(m, GatedResidualHyperConnection)]
    for mixer in mixers:
        mixer._relax_recompute_mix = True
    return len(mixers)


def install(
    args: Any, rollout_id: int, step_id: int, model: list[nn.Module], optimizer: Any, opt_param_scheduler: Any
) -> None:
    """Install from the before-train-step hook and refresh weight storage after
    optimizer offload."""
    from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload

    if len(model) != 1:
        raise ValueError("Saved-activation offload requires one local model chunk")
    if getattr(args, "adaptive_activation_offload", False):
        from relax.backends.megatron.adaptive_probe import align_full_gc, record_gc

        record_gc(rollout_id)
        align_full_gc(rollout_id)
    chunk = model[0]
    existing = getattr(chunk, _ATTR, None)
    if existing is not None:
        existing.manager.refresh(chunk)
        if hasattr(existing.manager, "adaptive_offload"):
            scheduler = existing.manager.adaptive_offload
            scheduler.advance(scheduler.step + 1)
            return
        existing.synchronize()
        return
    native_mok = (
        getattr(args, "adaptive_activation_offload", False) and getattr(args, "moe_megakernel_backend", None) == "mok"
    )
    decoder = _decoder(chunk, native_mok=native_mok)
    cfg = decoder.config
    _validate(args, cfg, decoder, native_mok=native_mok)
    layers = list(decoder.layers[: cfg.recompute_num_layers] if cfg.recompute_method == "block" else decoder.layers)
    manager = CheckpointActivationOffload(
        chunk,
        capacity_bytes=args.checkpoint_offload_mib << 20,
        layers=() if getattr(args, "adaptive_activation_offload", False) else decoder.layers,
    )
    if getattr(args, "adaptive_activation_offload", False):
        from relax.backends.megatron.adaptive_offload_runtime import AdaptiveOffloadRuntime
        from relax.backends.megatron.adaptive_probe import warm_first_gdn

        warm_first_gdn(layers)
        manager.adaptive_offload = AdaptiveOffloadRuntime(
            manager,
            layers,
            int(args.activation_gpu_pool_gib * (1 << 30)),
            native_mok=native_mok,
            width=cfg.recompute_num_layers,
            max_tokens=(getattr(args, "max_tokens_per_gpu", None) or args.seq_length) if native_mok else None,
        )
    if native_mok:
        # Keep native checkpoint, MTP and sorted routing. Only local decoder kernels are intercepted.
        setattr(chunk, _ATTR, CheckpointOffloadPlan(manager, cfg, len(layers)))
        return
    _keep_mtp_resident(chunk)
    mixers = 0 if hasattr(manager, "adaptive_offload") else _recompute_hyper_connection_mix(layers)
    from relax.backends.megatron.checkpoint_metadata_transfer import install as install_metadata_transfer

    meta_direct = install_metadata_transfer(device=manager.device, model=chunk)
    plan = CheckpointOffloadPlan(manager, cfg, len(layers))
    setattr(decoder, _ATTR, plan)
    setattr(chunk, _ATTR, plan)
    logger.info(
        "Saved-activation offload: %s with %d candidate layers, %d hyper-connection mixers replayed, "
        "%d MiB pinned (zero-copy MoE metadata=%s)",
        type(decoder).__name__,
        len(layers),
        mixers,
        args.checkpoint_offload_mib,
        meta_direct,
    )
