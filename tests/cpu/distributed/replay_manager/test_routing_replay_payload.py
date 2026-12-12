# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Routing-replay TQ payloads must not turn a failed capture into expert 0."""

import numpy as np
import pytest

from relax.distributed.replay_manager import ReplayConfig, ReplayManager
from relax.utils.types import Sample


def _sample(*, routes, tokens=(0, 1, 2, 3), loss_mask=(1,), response_length=1):
    return Sample(
        tokens=list(tokens),
        rollout_routed_experts=routes,
        loss_mask=list(loss_mask),
        response_length=response_length,
        status=Sample.Status.COMPLETED,
    )


def test_build_tq_fields_rejects_missing_routes_for_supervised_sample():
    manager = ReplayManager(config=ReplayConfig(delivery="full"))
    template = np.zeros((1, 3, 2), dtype=np.int32)
    samples = [
        _sample(routes=template),
        _sample(routes=None, loss_mask=[1], response_length=1),
    ]

    with pytest.raises(RuntimeError, match="Refusing to replay expert 0"):
        manager.build_tq_fields(samples, required_fields=frozenset({"rollout_routed_experts"}))


def test_build_tq_fields_placeholders_only_unsupervised_missing_routes():
    manager = ReplayManager(config=ReplayConfig(delivery="full"))
    template = np.zeros((3, 3, 2), dtype=np.int32)
    samples = [
        _sample(routes=template),
        # 4 tokens -> the consumer expects len(tokens) - 1 == 3 replay rows.
        _sample(routes=None, loss_mask=[0], response_length=1),
        # The placeholder tracks each sample's own length.
        _sample(routes=None, tokens=(0, 1), loss_mask=[0], response_length=1),
    ]

    routes = manager.build_tq_fields(samples, required_fields=frozenset({"rollout_routed_experts"}))[
        "rollout_routed_experts"
    ]

    assert routes[0] is template
    assert routes[1].shape == (3, 6)
    assert not routes[1].any()
    assert routes[2].shape == (1, 6)
    assert not routes[2].any()
