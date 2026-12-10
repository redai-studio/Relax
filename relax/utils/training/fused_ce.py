# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Transformer Engine vocabulary-parallel cross entropy and exact policy
entropy."""

from functools import lru_cache

import torch
import torch.distributed as dist

from relax.utils.device import AcceleratorType, get_accelerator_type
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def resolve_cross_entropy_backend(requested: str | None) -> str:
    """Resolve an unset CLI option from the local Megatron worker's
    hardware."""
    accelerator = get_accelerator_type()
    if requested is None:
        backend = "te" if accelerator == AcceleratorType.CUDA else "native"
    else:
        backend = requested
    if backend not in ("native", "te", "fused_linear_ce"):
        raise ValueError(f"Unknown --cross-entropy-backend {backend!r}")
    if backend == "fused_linear_ce" and accelerator != AcceleratorType.CUDA:
        raise ValueError(
            f"Fused linear CE requires NVIDIA CUDA, got {accelerator.value}. Use --cross-entropy-backend native."
        )
    if backend == "te" and accelerator not in (AcceleratorType.CUDA, AcceleratorType.ROCM):
        raise ValueError(f"TE CE is unsupported on {accelerator.value}. Use --cross-entropy-backend native.")
    logger.info("Megatron worker cross-entropy backend=%s (accelerator=%s)", backend, accelerator.value)
    return backend


@lru_cache(maxsize=1)
def _te_ce():
    from transformer_engine.pytorch.cross_entropy import parallel_cross_entropy

    logger.info("[fused-ce] TE Triton vocabulary-parallel CE enabled")
    return parallel_cross_entropy


def te_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, tp_group: dist.ProcessGroup | None = None
) -> torch.Tensor:
    """Compute unreduced CE over equal vocabulary shards with global labels."""
    if logits.ndim != 3 or labels.shape != logits.shape[:-1]:
        raise ValueError("TE CE requires logits [S,B,V] and labels [S,B]")
    # Singleton B=1 transposes can be contiguous while retaining label stride
    # (1, full_sequence_length). TE uses target.stride(-1) to walk all rows,
    # so normalize to [1, rows, vocab] / [1, rows] explicitly.
    # TE writes softmax into its input. A private FP32 buffer preserves other
    # users of the logits (e.g. entropy, top-k and MTP acceptance) and matches
    # the FP32 loss and gradient computation of the native backend.
    workspace = logits.to(dtype=torch.float32, memory_format=torch.contiguous_format, copy=True)
    loss = _te_ce()(
        workspace.view(1, -1, logits.shape[-1]),
        labels.contiguous().reshape(1, -1),
        reduce_loss=False,
        dist_process_group=tp_group if tp_group is not None and tp_group.size() > 1 else None,
        is_cg_capturable=True,
    )
    return loss.reshape(labels.shape)


class _VocabParallelEntropy(torch.autograd.Function):
    """Shannon entropy of logits already divided by the policy temperature."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, tp_group: dist.ProcessGroup | None) -> torch.Tensor:
        distributed = tp_group is not None and tp_group.size() > 1
        maximum = logits.amax(dim=-1, keepdim=True)
        if distributed:
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=tp_group)
        shifted = logits - maximum
        probabilities = shifted.exp()
        denominator = probabilities.sum(dim=-1, keepdim=True)
        if distributed:
            dist.all_reduce(denominator, op=dist.ReduceOp.SUM, group=tp_group)
        probabilities.div_(denominator)
        mean = torch.einsum("rv,rv->r", probabilities, shifted).unsqueeze(-1)
        if distributed:
            dist.all_reduce(mean, op=dist.ReduceOp.SUM, group=tp_group)
        ctx.save_for_backward(shifted, probabilities, mean)
        return (denominator.log() - mean).squeeze(-1)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        shifted, probabilities, mean = ctx.saved_tensors
        return (mean - shifted).mul_(probabilities).mul_(grad.unsqueeze(-1)), None


def te_log_probs_and_entropy(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    tp_group: dist.ProcessGroup | None,
    *,
    with_entropy: bool,
    with_entropy_grad: bool,
    log_prob_keep_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Score one block of response rows, preserving unmasked policy entropy."""
    entropy = None
    if with_entropy:
        with torch.set_grad_enabled(torch.is_grad_enabled() and with_entropy_grad):
            entropy = _VocabParallelEntropy.apply(logits.float(), tp_group)

    if log_prob_keep_mask is not None:
        # A replay mask can omit the sampled token. Keep it in the support on
        # its owner and preserve the unmasked entropy used for RL above.
        shard_size = logits.shape[-1]
        shard_start = tp_group.rank() * shard_size if tp_group is not None else 0
        vocab_ids = torch.arange(shard_start, shard_start + shard_size, device=logits.device)
        keep = log_prob_keep_mask | (tokens.unsqueeze(-1) == vocab_ids)
        logits = logits.float().masked_fill(~keep, torch.finfo(torch.float32).min)

    losses = te_cross_entropy(logits.unsqueeze(1), tokens.unsqueeze(1), tp_group)
    return -losses, entropy
