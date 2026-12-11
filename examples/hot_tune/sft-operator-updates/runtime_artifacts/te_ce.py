# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import torch
import torch.distributed as dist

from relax.utils.training.fused_ce import te_cross_entropy


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor, tp_group: dist.ProcessGroup) -> torch.Tensor:
    return te_cross_entropy(logits, targets.unsqueeze(1), tp_group).squeeze(1)
