# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import torch
import torch.distributed as dist

from relax.backends.megatron.fused_linear_ce import linear_cross_entropy as quack_linear_cross_entropy


def linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    tp_group: dist.ProcessGroup | None,
    *,
    temperature: float,
    accumulate: bool,
) -> torch.Tensor:
    loss, _ = quack_linear_cross_entropy(
        hidden, weight, labels, tp_group, temperature=temperature, accumulate=accumulate
    )
    return loss
