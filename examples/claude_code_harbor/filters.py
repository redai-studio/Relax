# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Filter Harbor Groups using outcome metadata shared by Session exports."""

from argparse import Namespace

from relax.engine.filters.base_types import DynamicFilterOutput
from relax.utils.types import Sample


def check_outcome_reward_nonzero_std(args: Namespace, samples: list[Sample]) -> DynamicFilterOutput:
    # Only one export per Session carries reward; all carry the same outcome.
    # Repeated contexts do not change whether the logical outcomes are uniform.
    outcomes = [sample.metadata["outcome_reward"] for sample in samples]
    keep = max(outcomes) != min(outcomes)
    return DynamicFilterOutput(
        keep=keep,
        reason=None if keep else f"zero_std_{round(outcomes[0], 1)}",
    )
