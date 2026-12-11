# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Opt-in ATen settings scoped to a Megatron training schedule."""

from collections.abc import Iterator
from contextlib import contextmanager

from relax.utils.env import Envs


@contextmanager
def scoped_aten_no_fill() -> Iterator[None]:
    """Apply the opt-in F/B policy and restore the caller's ATen settings."""
    if not Envs.RELAX_MEGATRON_SCOPED_ATEN_NO_FILL:
        yield
        return

    import torch

    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.utils.deterministic.fill_uninitialized_memory = False
        yield
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = fill
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
