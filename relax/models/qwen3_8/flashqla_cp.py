# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""FlashQLA inter- and intra-GPU context parallelism for a single zigzag document."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from relax.utils.env import Envs


if TYPE_CHECKING:
    from flash_qla.ops.gated_delta_rule.chunk.cp import CPCache, FlashQLACPContext
    from megatron.core.packed_seq_params import PackedSeqParams


def supports_dual_cp(packed: PackedSeqParams | None, length: int, width: int) -> bool:
    """Each local half must supply a full short-convolution halo."""
    return (
        packed is not None
        and packed.qkv_format == "thd"
        and packed.cp_partition_mode == "zigzag"
        and packed.cu_seqlens_q is not None
        and packed.cu_seqlens_q.numel() == 2
        and (packed.cu_seqlens_q_padded is None or packed.cu_seqlens_q_padded.numel() == 2)
        and length % 2 == 0
        and length // 2 >= width - 1 > 0
    )


@lru_cache(maxsize=128)
def build_dual_cp(
    length: int, group: dist.ProcessGroup, heads: int, width: int, device: torch.device
) -> tuple[torch.Tensor, FlashQLACPContext]:
    from flash_qla.ops.gated_delta_rule.chunk.cp import build_cp_context

    # Derive global boundaries from the shape without reading the original packed offsets.
    cpu = torch.tensor([0, length * group.size()], dtype=torch.int32, device="cpu")
    cu = cpu.to(device, non_blocking=True)
    context = build_cp_context(cu, group=group, cu_seqlens_cpu=cpu, num_v_heads=heads, zigzag=True, is_train=True)
    # FLA handles the short convolution separately, using the same local boundaries.
    context.conv1d_kernel_size = width
    if Envs.RELAX_QWEN38_GDN_STATE_REUSE and Envs.RELAX_QWEN38_QSA_RECOMPUTE_REPLAY:
        context.preprocess_fwd = _replay_cp_state
    return cu, context


def _replay_cp_state(context: FlashQLACPContext, **inputs: Any) -> tuple[torch.Tensor, CPCache]:
    from flash_qla.ops.gated_delta_rule.chunk.cp import cp_preprocess_fwd

    from relax.models.qwen3_8.qsa_cp import _cached

    # Keep the entering state and fold matrices on the checkpoint tape, never
    # on the shared layout. FlashQLA still recomputes the per-chunk h in backward.
    return _cached("flashqla_cp", context, lambda: cp_preprocess_fwd(context, **inputs))


def _exchange_halos(edges: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """Return the predecessor of each half along 0, 1, ..., P-1, P-1, ..., 1, 0."""
    rank, size = group.rank(), group.size()
    gathered = edges.new_empty(2 * size, *edges.shape[1:])
    dist.all_gather_into_tensor(gathered, edges.contiguous(), group=group)
    early, late = gathered.view(size, 2, *edges.shape[1:]).unbind(1)
    left = early[rank - 1] if rank else torch.zeros_like(edges[0])
    right = late[rank + 1] if rank + 1 < size else early[rank]
    return torch.stack((left, right))


def conv_state(x: torch.Tensor, width: int, group: dist.ProcessGroup) -> torch.Tensor:
    """FLA stores the preceding W-1 inputs in the last W-1 state columns."""
    channels = x.shape[-1]
    tails = x.view(2, -1, channels)[:, 1 - width :]
    state = x.new_zeros(2, channels, width)
    state[:, :, 1:] = _exchange_halos(tails, group).transpose(1, 2)
    return state


def add_conv_grad(dx: torch.Tensor, dh0: torch.Tensor, group: dist.ProcessGroup) -> None:
    """Swapping halves reverses the zigzag walk for the gradient exchange."""
    edges = dh0[:, :, 1:].transpose(1, 2)
    tails = dx.view(2, -1, dx.shape[-1])[:, 1 - dh0.shape[-1] :]
    tails.add_(_exchange_halos(edges.flip(0), group).flip(0))
