# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for the GPQA multiple-choice reward scorer.

Loads gpqa.py directly from its file path so these pure-function tests do not
import the reward package entrypoint and its Ray/torch/aiohttp dependencies.
"""

import importlib.util
from pathlib import Path

import pytest


def _load_gpqa():
    module_path = Path(__file__).resolve().parents[4] / "relax" / "engine" / "rewards" / "gpqa.py"
    spec = importlib.util.spec_from_file_location("gpqa_under_test", module_path)
    assert spec is not None, f"failed to create module spec for {module_path}"
    assert spec.loader is not None, f"failed to create module loader for {module_path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_module = _load_gpqa()
_extract_letter_from_response = _module._extract_letter_from_response
compute_gpqa_reward = _module.compute_gpqa_reward


@pytest.mark.parametrize(
    "response,valid_letters,expected",
    [
        # Word-prefix and lowercase article false matches
        ("The answer is definitely B", ["A", "B", "C", "D"], "B"),
        ("The answer is clearly B", ["A", "B", "C", "D"], "B"),
        ("The answer is a good match, so final answer: B.", ["A", "B", "C", "D"], "B"),
        ("The answer is c = 3e8, final answer: B.", ["A", "B", "C", "D"], "B"),
        ("The answer is Ba", ["A", "B", "C", "D"], None),
        # Specificity priority and rightmost match
        ("Option A looks tempting, but after checking, final answer is B.", ["A", "B", "C", "D"], "B"),
        ("I think option A is wrong, so B is the correct answer.", ["A", "B", "C", "D"], "B"),
        ("The answer is B, not option A.", ["A", "B", "C", "D"], "B"),
        ("First I thought the answer is A, actually the answer is C.", ["A", "B", "C", "D"], "C"),
        ("The answer is X, actually the answer is B.", ["A", "B", "C", "D"], "B"),
        # Common answer formatting and chain-of-thought stripping
        ("The answer is **B**.", ["A", "B", "C", "D"], "B"),
        ("The answer is (C).", ["A", "B", "C", "D"], "C"),
        (r"Final answer: \boxed{D}", ["A", "B", "C", "D"], "D"),
        ("<think>Maybe option A? No, C seems wrong.</think>\nFinal answer: B", ["A", "B", "C", "D"], "B"),
    ],
)
def test_gpqa_extract_letter(response: str, valid_letters: list[str], expected: str | None) -> None:
    assert _extract_letter_from_response(response, valid_letters) == expected


def test_gpqa_rejects_word_prefix_false_positive() -> None:
    assert compute_gpqa_reward("The answer is definitely B", "D") == 0.0
    assert compute_gpqa_reward("The answer is definitely B", "B") == 1.0


def test_gpqa_choice_labels_do_not_mutate_metadata() -> None:
    choices = ["Alpha", "Beta", "Gamma", "Delta"]
    metadata = {"choices": choices}

    assert compute_gpqa_reward("The answer is B", "Beta", metadata) == 1.0
    assert compute_gpqa_reward("The answer is A", "Beta", metadata) == 0.0
    assert compute_gpqa_reward("The answer is B", 1, metadata) == 1.0
    assert metadata == {"choices": choices}


def test_gpqa_fallback_text_and_degenerate_inputs() -> None:
    metadata = {"choices": ["Alpha", "Beta", "Gamma", "Delta"]}

    assert compute_gpqa_reward("The value corresponds to Beta.", "Beta", metadata) == 1.0
    assert compute_gpqa_reward("No matching content here.", "Beta", metadata) == 0.0
    assert compute_gpqa_reward(None, "B") == 0.0
    assert compute_gpqa_reward("", "B") == 0.0
    assert compute_gpqa_reward("No valid letter here.", "B") == 0.0
