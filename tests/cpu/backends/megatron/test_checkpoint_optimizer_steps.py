# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise checkpoint step traversal through the real checkpoint module."""

from types import SimpleNamespace

import pytest
import torch
from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer

from relax.backends.megatron import checkpoint as checkpoint_mod


def _make_hybrid_optimizer(*steps: int) -> HybridDeviceOptimizer:
    optimizer = object.__new__(HybridDeviceOptimizer)
    optimizer.state = {index: {"step": torch.tensor(float(step))} for index, step in enumerate(steps)}
    optimizer.param_groups = [{"step": 0}]
    optimizer.cpu_optimizers = [SimpleNamespace(param_groups=[{"step": 0}])]
    optimizer.gpu_optimizer = SimpleNamespace(param_groups=[{"step": 0}])
    return optimizer


def _assert_synced_step(optimizer: HybridDeviceOptimizer, expected: int) -> None:
    assert optimizer.param_groups == [{"step": expected}]
    assert len(optimizer.sub_optimizers) == 2
    for sub_optimizer in optimizer.sub_optimizers:
        assert sub_optimizer.param_groups == [{"step": expected}]


class _ChainedOptimizer:
    def __init__(self, *children: object) -> None:
        self.chained_optimizers = list(children)

    @property
    def optimizer(self) -> object:
        raise AssertionError("ChainedOptimizer.optimizer must not be accessed when traversing children")


def test_checkpoint_optimizer_steps_preserves_each_chained_child() -> None:
    first, second = _make_hybrid_optimizer(7, 7), _make_hybrid_optimizer(11)
    chain = _ChainedOptimizer(SimpleNamespace(optimizer=first), _ChainedOptimizer(second), _ChainedOptimizer())
    # Wrappers can share child references; cyclic containers must also terminate.
    chain.chained_optimizers.extend([first, chain])

    checkpoint_mod._sync_hybrid_optimizer_checkpoint_steps(chain)

    _assert_synced_step(first, 7)
    _assert_synced_step(second, 11)


@pytest.mark.parametrize("steps, expected", [((), 0), ((5,), 5)])
def test_checkpoint_optimizer_steps_handles_plain_wrapper(steps: tuple[int, ...], expected: int) -> None:
    optimizer = _make_hybrid_optimizer(*steps)

    checkpoint_mod._sync_hybrid_optimizer_checkpoint_steps(SimpleNamespace(optimizer=optimizer))

    _assert_synced_step(optimizer, expected)


def test_checkpoint_optimizer_steps_rejects_inconsistent_child() -> None:
    optimizer = _make_hybrid_optimizer(7, 8)

    with pytest.raises(RuntimeError, match="inconsistent checkpoint steps"):
        checkpoint_mod._sync_hybrid_optimizer_checkpoint_steps(_ChainedOptimizer(optimizer))

    _assert_synced_step(optimizer, 0)
