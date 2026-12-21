# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import torch
import torch.nn.functional as F


def swiglu(tensor: torch.Tensor) -> torch.Tensor:
    gate, value = tensor.chunk(2, dim=-1)
    return F.silu(gate) * value
