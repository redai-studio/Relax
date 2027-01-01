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


compute_gpqa_reward = _load_gpqa().compute_gpqa_reward
_ABCD = {"valid_letters": ["A", "B", "C", "D"]}


@pytest.mark.parametrize(
    "response,gold,wrong",
    [
        # Word-prefix, lowercase article/variable, and compound-token handling
        ("The answer is definitely B", "B", "D"),
        ("The answer is clearly B", "B", "C"),
        ("The answer is a good match, so B.", "B", "A"),
        ("The answer is c = 3e8, so B.", "B", "C"),
        ("The answer is Cα-Cβ cleavage (option B).", "B", "C"),
        ("αA is correct, so the answer is B.", "B", "A"),
        # Specificity tiers and rightmost tie-breaking
        ("Option A looks tempting, but after checking, final answer is B.", "B", "A"),
        ("Final answer: Option B, not A.", "B", "A"),
        ("If A is correct, the mass would double. It does not. The answer is B.", "B", "A"),
        ("First I thought the answer is A, actually B is the correct answer.", "B", "A"),
        ("I think option A is wrong, so B is the correct answer.", "B", "A"),
        ("The answer is B, not option A.", "B", "A"),
        ("First I thought the answer is A, actually the answer is C.", "C", "A"),
        ("The answer is B, not the answer is X.", "B", "A"),
        ("I choose option B, not option A.", "B", "A"),
        (r"Do not choose A. Therefore, \boxed{B}.", "B", "A"),
        (r"Don't choose option A. \boxed{B}", "B", "A"),
        (r"Never pick option A; \boxed{B}.", "B", "A"),
        ("AB is correct, so the answer is C.", "C", "B"),
        # Formatting wrappers with trailing distractors so fallback cannot mask them
        ("The answer is **B**, not A.", "B", "A"),
        ("The answer is _B_, not A.", "B", "A"),
        ("The answer is __B__, not A.", "B", "A"),
        ("The answer is (C), not A.", "C", "A"),
        (r"Final answer: \boxed{D}, not A.", "D", "A"),
        # Chain-of-thought stripping
        ("<think>Maybe option A? No, C seems wrong.</think>\nFinal answer: B", "B", "A"),
    ],
)
def test_gpqa_reward_scores_extracted_choice(response: str, gold: str, wrong: str) -> None:
    assert compute_gpqa_reward(response, gold, _ABCD) == 1.0
    assert compute_gpqa_reward(response, wrong, _ABCD) == 0.0


@pytest.mark.parametrize(
    "response,label",
    [
        ("The answer is Ba", "B"),
        ("The answer is Ba", "A"),
        ("The answer is C_p", "C"),
        ("The answer is C_p", "A"),
        ("The answer is B_0", "B"),
        ("The answer is B_0", "A"),
        ("The answer is D₂O.", "D"),
        ("The answer is D₂O.", "A"),
        ("The answer is a good match.", "A"),
        ("The answer is c = 3e8.", "C"),
        ("I have no idea.", "A"),
        ("I have no idea.", "D"),
        ("The answer is definitely wrong.", "D"),
        ("The answer is definitely wrong.", "A"),
        ("The answer is b.", "A"),
        (None, "B"),
        ("", "B"),
        ("No valid letter here.", "B"),
    ],
)
def test_gpqa_reward_rejects_unmatched_single_letter_labels(response: str | None, label: str) -> None:
    assert compute_gpqa_reward(response, label, _ABCD) == 0.0


def test_gpqa_choice_labels_fallback_and_metadata_immutability() -> None:
    choices = ["Alpha", "Beta", "Gamma", "Delta"]
    metadata = {"choices": choices}

    assert compute_gpqa_reward("The answer is B", "Beta", metadata) == 1.0
    assert compute_gpqa_reward("The answer is A", "Beta", metadata) == 0.0
    assert compute_gpqa_reward("The answer is B", 1, metadata) == 1.0
    assert compute_gpqa_reward("The answer is Beta.", "B", metadata) == 1.0
    assert compute_gpqa_reward("The answer is Beta.", "A", metadata) == 0.0
    assert compute_gpqa_reward("The value corresponds to Beta.", "Beta", metadata) == 1.0
    assert compute_gpqa_reward("No matching content here.", "Beta", metadata) == 0.0
    assert metadata == {"choices": choices}


def test_gpqa_choices_longer_than_valid_letters_does_not_raise() -> None:
    metadata = {"choices": ["Alpha", "Beta"], "valid_letters": ["A"]}

    assert compute_gpqa_reward("The value corresponds to Beta.", "Beta", metadata) == 1.0
    assert compute_gpqa_reward("The value corresponds to Alpha.", "Beta", metadata) == 0.0


def test_gpqa_unicode_chemical_formula_does_not_override_choice_text() -> None:
    metadata = {"choices": ["Methane", "Benzene", "Water", "Oxygen"]}

    assert compute_gpqa_reward("The answer is C₆H₆ (benzene).", "B", metadata) == 1.0
    assert compute_gpqa_reward("The answer is C₆H₆ (benzene).", "C", metadata) == 0.0
