# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import copy

from relax.agentic.rollout import _collect_agentic_metadata_metrics
from relax.utils.types import Sample


def test_metadata_metrics_count_outcomes_once_per_session_without_changing_samples():
    samples = [
        Sample(
            index=0,
            session_id="success",
            reward=1.0,
            custom_advantage=0.5,
            metadata={"outcome_reward": 1.0, "context_score": 1.0},
        ),
        *[
            Sample(
                index=1,
                session_id="failure",
                reward=0.0 if context == 2 else None,
                custom_advantage=-0.5,
                metadata={"outcome_reward": 0.0, "context_score": 0.0},
            )
            for context in range(3)
        ],
    ]
    before = copy.deepcopy(samples)

    metrics = _collect_agentic_metadata_metrics(samples)

    # Two equally weighted Session outcomes [1, 0], rather than [1, 0, 0, 0].
    assert metrics["outcome_reward/mean"] == 0.5
    assert metrics["outcome_reward/median"] == 0.5
    assert metrics["outcome_reward/min"] == 0.0
    assert metrics["outcome_reward/max"] == 1.0
    assert metrics["context_score/mean"] == 0.25
    assert metrics["context_score/median"] == 0.0
    assert samples == before
    assert _collect_agentic_metadata_metrics(list(reversed(samples))) == metrics


def test_metadata_metrics_keep_unidentified_samples_and_missing_outcomes_independent():
    samples = [
        # A missing/non-numeric outcome must not consume the Session's slot.
        Sample(session_id="failure", metadata={"outcome_reward": None}),
        Sample(session_id="failure", metadata={"outcome_reward": 0.0}),
        Sample(session_id="failure", metadata={"outcome_reward": 0.0}),
        # An absent Session identity cannot establish that two exports are siblings.
        Sample(metadata={"outcome_reward": 1.0}),
        Sample(metadata={"outcome_reward": 1.0}),
    ]

    metrics = _collect_agentic_metadata_metrics(samples)

    assert metrics["outcome_reward/mean"] == 2 / 3
    assert metrics["outcome_reward/median"] == 1.0
    assert _collect_agentic_metadata_metrics([]) == {}
