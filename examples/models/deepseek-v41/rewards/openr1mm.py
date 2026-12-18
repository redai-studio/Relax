# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""OpenR1-MM final-answer reward for DeepSeek V4.1 Thinking."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from relax.engine.rewards.openr1mm import _accuracy_final_answer, _accuracy_reward


if TYPE_CHECKING:
    from relax.utils.types import Sample


def reward_func(args: Any, sample: Sample, **kwargs: Any) -> float:
    """Score one tagged answer after reasoning, allowing a prompt-prefilled.

    <think>.
    """
    response = sample.response
    if response.count("</think>") != 1:
        return 0.0
    reasoning, final = response.split("</think>", 1)
    if "<think>" in reasoning.lstrip().removeprefix("<think>") or "<think>" in final:
        return 0.0

    # Reasoning may quote the answer template. Only the final section must contain one nonempty pair.
    if "<answer>" not in final or not _accuracy_final_answer(final):
        return 0.0
    return _accuracy_reward(final, sample.label)
