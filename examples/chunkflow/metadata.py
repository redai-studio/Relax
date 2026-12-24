# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from collections.abc import Sequence


def int32_metadata(values: Sequence[int], device: torch.device) -> torch.Tensor:
    """Copy immutable host metadata on the consumer's current stream."""
    return torch.tensor(values, dtype=torch.int32, device="cpu").to(device, non_blocking=True)
