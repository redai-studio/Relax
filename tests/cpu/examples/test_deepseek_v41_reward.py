# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest

from relax.utils.misc import load_function
from relax.utils.types import Sample


@pytest.mark.parametrize(
    "response,expected",
    [
        ("<think>Reasoning</think><answer>42</answer>", 1.0),
        ("Use <answer>...</answer>.</think>Result: <answer>42</answer><｜end▁of▁sentence｜>", 1.0),
        (r"<think>Try \boxed{42}.</think><answer>43</answer>", 0.0),
        (r"Try \boxed{42}. Maybe <answer>42</answer>", 0.0),
        (r"Reasoning</think>Thus \boxed{42}.", 0.0),
        ("Reasoning</think><answer>42</answer><answer>43</answer>", 0.0),
        ("Reasoning</think><answer>42", 0.0),
        ("Reasoning</think></think><answer>42</answer>", 0.0),
    ],
)
def test_deepseek_v41_thinking_reward(response: str, expected: float) -> None:
    reward = load_function("examples.models.deepseek-v41.rewards.openr1mm.reward_func")
    sample = Sample(response=response, label=r"<think>Try \boxed{43}.</think><answer>42</answer>")
    assert reward(SimpleNamespace(), sample, evaluation=True) == expected
