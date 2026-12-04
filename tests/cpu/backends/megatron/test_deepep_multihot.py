# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Probability placement and gradients through the installed DeepEP
fallback."""

import torch
from megatron.core.transformer.moe.token_dispatcher import _DeepepManager


def _manager() -> _DeepepManager:
    # This local transformation needs no EP buffer or process group.
    manager = object.__new__(_DeepepManager)
    manager.num_local_experts = 4
    return manager


def test_deepep_multihot_preserves_distinct_experts_and_masks_padding_gradients():
    # Production DeepEP returns distinct expert IDs within each token; -1 slots
    # may repeat. Invalid probability values must not leak into expert zero.
    indices = torch.tensor([[2, -1, 0], [-1, -1, -1], [3, 1, -1]])
    probs = torch.tensor(
        [[0.25, float("nan"), 0.5], [7.0, 8.0, 9.0], [0.75, 0.0, float("inf")]],
        requires_grad=True,
    )
    routing, actual = _manager()._indices_to_multihot(indices, probs)
    expected = torch.tensor([[0.5, 0.0, 0.25, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.75]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected_routing = torch.tensor(
        [[True, False, True, False], [False, False, False, False], [False, True, False, True]]
    )
    assert torch.equal(routing, expected_routing)
    weights = torch.tensor([[2.0, 3.0, 5.0, 7.0], [11.0, 13.0, 17.0, 19.0], [23.0, 29.0, 31.0, 37.0]])
    (actual * weights).sum().backward()
    torch.testing.assert_close(probs.grad, torch.tensor([[5.0, 0.0, 2.0], [0.0, 0.0, 0.0], [37.0, 29.0, 0.0]]))


def test_deepep_multihot_accepts_empty_dispatch_and_preserves_autograd():
    indices = torch.empty((0, 2), dtype=torch.int64)
    probs = torch.empty((0, 2), requires_grad=True)
    routing, actual = _manager()._indices_to_multihot(indices, probs)
    assert routing.shape == actual.shape == (0, 4)
    assert routing.dtype == torch.bool
    actual.sum().backward()
    assert probs.grad is not None and probs.grad.shape == probs.shape
