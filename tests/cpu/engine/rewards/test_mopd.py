# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for the MOPD reward on GSM8K answers."""

import pytest

from relax.engine.rewards.mopd import get_mopd_reward


def _score(response, label):
    return get_mopd_reward(response, label, {"data_source": "openai/gsm8k"})


@pytest.mark.parametrize(
    "response,label,expected",
    [
        (r"The final answer is $\boxed{10}$.", "10", 1.0),
        ("**Final Answer:**\n\n$$\n\\boxed{10}\n$$", "10", 1.0),
        (r"\boxed{-10}<|im_end|>", "-10", 1.0),
        (r"\boxed{\$1,200}", "1,200", 1.0),
        (r"\boxed{10 \text{ miles}}", "10", 1.0),
        (r"First \boxed{3}, so the answer is \boxed{10}.", "10", 1.0),
        (r"First \boxed{10}, so the answer is \boxed{3}.", "10", -1.0),
        ("Answer: 3\n\\boxed{10}", "10", 1.0),
        ("Answer: 10\n\\boxed{3}", "10", -1.0),
        (r"\boxed{11}", "10", -1.0),
        (r"\boxed{-10}", "10", -1.0),
        (r"\boxed{10/2}", "10", -1.0),
        (r"\boxed{10 + 5}", "10", -1.0),
        (r"\boxed{10^2}", "10", -1.0),
        (r"\boxed{10, 20}", "10", -1.0),
    ],
)
def test_gsm8k_boxed(response, label, expected):
    assert _score(response, label) == expected


@pytest.mark.parametrize(
    "response,label,expected",
    [
        ("Answer: 10", "10", 1.0),
        ("**Answer: 10**", "10", 1.0),
        ("Answer: 10 miles", "10", 1.0),
        ("#### $1,200", "1,200", 1.0),
        ("#### 11", "10", -1.0),
        ("The final answer is 10.", "10", -1.0),
    ],
)
def test_gsm8k_unboxed(response, label, expected):
    assert _score(response, label) == expected
