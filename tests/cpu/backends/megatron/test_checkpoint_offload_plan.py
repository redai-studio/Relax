# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU unit tests for the model-agnostic Megatron checkpoint offload plan."""

from __future__ import annotations

import weakref
from collections import Counter
from contextvars import ContextVar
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
from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload


def _make_manager(capacity_bytes: int):
    return SimpleNamespace(
        arena=SimpleNamespace(pool=SimpleNamespace(numel=lambda: capacity_bytes)),
        stats=Counter(),
        run=None,
        prefetch_after=CheckpointActivationOffload.prefetch_after,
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


def test_checkpoint_offload_plan_fallback_sorts_topk_and_prefetches_boundary(monkeypatch):
    """Protects routing-order parity on fallback and reload prefetch across the
    offload-to-recompute boundary."""
    from megatron.core.transformer.moe import moe_utils

    flag = ContextVar("checkpoint_sorted_topk", default=False)
    monkeypatch.setattr(moe_utils, "checkpoint_sorted_topk", flag, raising=False)

    reloaded: list[bool] = []

    class FakeGroup:
        def reload(self) -> None:
            reloaded.append(True)

    group = FakeGroup()
    mgr = _make_manager(capacity_bytes=1 << 20)
    plan = CheckpointOffloadPlan(mgr, _cfg(), layers=8)
    plan.layer_limit = 2

    block = nn.Linear(4, 4)
    block.train()
    x = torch.ones(2, 4, requires_grad=True)
    observed_flag: list[bool] = []

    def native():
        observed_flag.append(flag.get())
        return x * 2, None

    (out, ctx), next_prev = plan.checkpoint(block, 2, lambda t: (t, None), (x,), weakref.ref(group), native)
    assert ctx is None
    assert next_prev is None
    assert observed_flag == [True]
    assert flag.get() is False
    assert reloaded == []
    out.sum().backward()
    assert reloaded == [True]

    # Exception in native() must still restore checkpoint_sorted_topk.
    def boom():
        assert flag.get() is True
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        plan.checkpoint(block, 2, lambda t: (t, None), (x,), None, boom)
    assert flag.get() is False


def test_checkpoint_offload_plan_skips_eval_and_no_grad(monkeypatch):
    """Protects eval and forward-only log-prob passes from entering offload or
    mutating routing-order state."""
    from megatron.core.transformer.moe import moe_utils

    flag = ContextVar("checkpoint_sorted_topk", default=False)
    monkeypatch.setattr(moe_utils, "checkpoint_sorted_topk", flag, raising=False)

    mgr = _make_manager(capacity_bytes=1 << 20)
    mgr.run = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("run() must not execute"))
    plan = CheckpointOffloadPlan(mgr, _cfg(), layers=4)
    block = nn.Linear(2, 2)
    sentinel = object()

    block.eval()
    assert plan.checkpoint(block, 0, lambda: None, (), sentinel, lambda: (1, 2)) == ((1, 2), sentinel)
    assert flag.get() is False

    block.train()
    with torch.no_grad():
        assert plan.checkpoint(block, 0, lambda: None, (), sentinel, lambda: (3, 4)) == ((3, 4), sentinel)
    assert flag.get() is False


def test_checkpoint_offload_plan_calibrates_and_shrinks_on_overflow():
    """Protects prefix calibration from per-group usage and monotonic shrinking
    when pinned capacity overflows."""
    mgr = _make_manager(capacity_bytes=1000)

    def fake_run(fn, inputs, prev):
        if inputs[0] == "fit":
            mgr.stats["d2h_bytes"] += 300  # 1000 // 300 == 3 groups
        else:
            mgr.stats["budget_kept_bytes"] += 100
        return ("out", "handle")

    mgr.run = fake_run
    plan = CheckpointOffloadPlan(mgr, _cfg(recompute_num_layers=2), layers=10)
    assert plan.layer_limit == 2
    assert plan.calibrate is True

    plan.run(0, lambda: None, ("fit",), None)
    # 3 * width(2) == 6, and calibration finishes at start(0) + width(2) >= layer_limit(2).
    assert plan.calibrate is False
    assert plan.layer_limit == 6

    plan.run(4, lambda: None, ("overflow",), None)
    assert plan.fit == 4
    plan.synchronize()
    assert plan.layer_limit == 4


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
    validate_recompute(_cfg(recompute_method="block", recompute_num_layers=4))
    for bad in (
        dict(recompute_granularity="selective"),
        dict(recompute_granularity=None),
        dict(recompute_method="other"),
        dict(recompute_num_layers=0),
        dict(recompute_num_layers=None),
    ):
        with pytest.raises(ValueError, match="--checkpoint-offload-mib"):
            validate_recompute(_cfg(**bad))
