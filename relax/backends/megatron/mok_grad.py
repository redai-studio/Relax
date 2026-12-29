# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Gradient destinations shared by MoK routed expert kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel
    from torch import Tensor


def routed_main_grad_views(module: MoKMegakernel) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
    """Resolve FC1/FC2 buffers each backward since MFSDP views expire at reduce-scatter."""
    if module.fsdp_bf16:
        return module.fsdp_main_grad_views()

    from megatron.core.transformer.moe.megakernel.parameter_bridge import main_grad_buffer

    return (
        tuple(main_grad_buffer(p) for p in module.routed_fc1_parameters),
        tuple(main_grad_buffer(p) for p in module.routed_fc2_parameters),
    )
