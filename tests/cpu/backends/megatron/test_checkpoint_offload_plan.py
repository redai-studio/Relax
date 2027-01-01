# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU unit tests for the model-agnostic Megatron checkpoint offload plan."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from relax.backends.megatron.checkpoint_offload_plan import (
    CheckpointOffloadPlan,
    _keep_mtp_resident,
    _supports_block,
    validate_recompute,
)


def _cfg(**overrides):
    defaults = dict(
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        pipeline_model_parallel_size=1,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_checkpoint_offload_plan_supports_block_rejects_unpatched_override():
    """Protects against attaching offload to subclasses (e.g. vision towers)
    that override _checkpointed_forward."""

    class BaseTransformer(nn.Module):
        _relax_checkpoint_saved_tensors = None

        def _checkpointed_forward(self):
            pass

    class PlainSubclass(BaseTransformer):
        pass

    class UnpatchedOverride(BaseTransformer):
        def _checkpointed_forward(self):
            pass

    class OptedInOverride(BaseTransformer):
        _relax_checkpoint_saved_tensors = None

        def _checkpointed_forward(self):
            pass

    class UnpatchedBase(nn.Module):
        def _checkpointed_forward(self):
            pass

    class Hybrid(nn.Module):
        _relax_checkpoint_saved_tensors = None

        def __init__(self, is_mtp_layer: bool = False):
            super().__init__()
            self.is_mtp_layer = is_mtp_layer

    assert _supports_block(BaseTransformer(), BaseTransformer, Hybrid)
    assert _supports_block(PlainSubclass(), BaseTransformer, Hybrid)
    assert _supports_block(OptedInOverride(), BaseTransformer, Hybrid)
    assert _supports_block(Hybrid(is_mtp_layer=False), BaseTransformer, Hybrid)
    assert not _supports_block(UnpatchedOverride(), BaseTransformer, Hybrid)
    assert not _supports_block(Hybrid(is_mtp_layer=True), BaseTransformer, Hybrid)
    assert not _supports_block(UnpatchedBase(), UnpatchedBase, Hybrid)


def test_checkpoint_offload_plan_skips_eval_and_no_grad():
    plan = CheckpointOffloadPlan(None)
    block = nn.Linear(2, 2)
    sentinel = object()

    block.eval()
    assert plan.checkpoint(block, 0, lambda: None, (), sentinel, lambda: (1, 2)) == ((1, 2), sentinel)

    block.train()
    with torch.no_grad():
        assert plan.checkpoint(block, 0, lambda: None, (), sentinel, lambda: (3, 4)) == ((3, 4), sentinel)


def test_checkpoint_offload_plan_keep_mtp_resident_isolates_shared_config():
    """Protects decoder full-recompute config from being cleared when an MTP
    stack shares the same config object."""
    shared = _cfg(recompute_num_layers=2)
    decoder = nn.Module()
    decoder.config = shared
    mtp = nn.Module()
    mtp.is_mtp_layer = True
    mtp.config = shared
    root = nn.Module()
    root.decoder = decoder
    root.mtp = mtp

    _keep_mtp_resident(root)
    assert decoder.config is shared
    assert decoder.config.recompute_granularity == "full"
    assert mtp.config is not shared
    assert mtp.config.recompute_granularity is None
    assert mtp.config.recompute_method is None
    assert mtp.config.recompute_num_layers is None


def test_checkpoint_offload_plan_validate_recompute_rejects_invalid():
    validate_recompute(_cfg())
    for bad in (
        dict(adaptive_activation_offload=False),
        dict(recompute_method="block", recompute_num_layers=4),
        dict(recompute_granularity="selective"),
        dict(recompute_granularity=None),
        dict(recompute_method="other"),
        dict(recompute_num_layers=0),
        dict(recompute_num_layers=None),
    ):
        with pytest.raises(ValueError, match="--checkpoint-offload-mib"):
            validate_recompute(_cfg(**bad))
