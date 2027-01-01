# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for the multiple-choice reward."""

import pytest

from relax.engine.rewards.multiple_choice import get_multiple_choice_reward


@pytest.mark.parametrize(
    "response,label,expected",
    [
        ("<answer>B</answer>", "B", 1.0),
        ("<answer>B</answer>", " B\n", 1.0),
        ("<answer>C</answer>", "B", 0.0),
        ("I am not sure.", "B", 0.0),
        ("B", "B", 0.0),
        ("I am not sure.", "", 0.0),
        ("<answer></answer>", "", 0.0),
        ("<answer>B</answer>", "<answer>B</answer>", 1.0),
        ("<answer>C</answer>", "<answer>B</answer>", 0.0),
        ("I am not sure.", "<answer>B</answer>", 0.0),
        ("<answer></answer>", "<answer></answer>", 0.0),
    ],
)
def test_multiple_choice_label_format(response, label, expected):
    assert get_multiple_choice_reward(response, label) == expected
