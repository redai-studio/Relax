# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from __future__ import annotations

from contextvars import ContextVar

import torch

from relax.backends.megatron.checkpoint_metadata_transfer import _get_ring
from relax.utils.env import Envs


use_sm_metadata = ContextVar("use_sm_metadata", default=False)
reads: dict[str, int] = {}


def read_int(value: torch.Tensor, site: str) -> int:
    """Read a single integer on the producer stream through #1025's mapped host
    ring."""
    if not value.is_cuda or Envs.RELAX_ADAPTIVE_OFFLOAD_DMA_ONLY:
        return int(value.item())
    if value.numel() != 1 or value.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a scalar int32/int64 tensor")
    ring = _get_ring(value.device)
    with torch.cuda.device(value.device):
        host, _ = ring.copy_batch([(value, False)], False, _unexpected)
        torch.cuda.current_stream(value.device).synchronize()
        reads[site] = reads.get(site, 0) + 1
        return int(host[0].item())


def _unexpected(*args: object, **kwargs: object) -> None:
    raise RuntimeError("Unexpected metadata DMA fallback")


def selected_offsets(mask: torch.Tensor, site: str) -> torch.Tensor:
    """Materialize positions once without nonzero's internal count D2H."""
    if Envs.RELAX_ADAPTIVE_OFFLOAD_DMA_ONLY:
        return mask.reshape(-1).nonzero().reshape(-1)
    count = read_int(mask.sum(dtype=torch.int64), site)
    return torch.nonzero_static(mask.reshape(-1), size=count).reshape(-1)
