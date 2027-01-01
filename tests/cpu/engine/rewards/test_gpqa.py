# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest

from relax.engine.rewards.gpqa import compute_gpqa_reward


PLANETS = ["Mercury", "Venus", "Earth", "Mars"]


@pytest.mark.parametrize(
    "response,label",
    [
        ("Unable to decide.", "C"),
        ("The answer cannot be determined.", 2),
        ("A conclusion is impossible.", "A"),
        ("The answer is a mystery.", "A"),
    ],
)
def test_gpqa_does_not_infer_a_choice_from_prose(response: str, label: str | int) -> None:
    assert compute_gpqa_reward(response, label, {"choices": PLANETS}) == 0.0


@pytest.mark.parametrize(
    "response,expected",
    [
        ("Option A is incorrect. Final answer: C.", 1.0),
        ("Option C is incorrect. Final answer: A.", 0.0),
        ("Final answer: A. Correction: final answer is (c).", 1.0),
        ("I ruled out Earth. Final answer: Venus.", 0.0),
        ("<think>Option A</think>The answer is C.", 1.0),
        ("I choose C because of its orbit.", 1.0),
        ("I was going to pick A, but the correct answer is C.", 1.0),
        ("I was going to pick C, but the correct answer is A.", 0.0),
        ("I was going to choose A, but the answer is C.", 1.0),
        ("Final answer: C. A common wrong answer is A.", 1.0),
        ("(c)", 1.0),
        (r"Option A is ruled out. \(\boxed{C}\).", 1.0),
        (r"Option C is ruled out. \[\boxed{A}\]", 0.0),
        (r"\boxed{A} was my initial guess. Answer: C.", 1.0),
    ],
)
def test_gpqa_scores_the_final_answer(response: str, expected: float) -> None:
    assert compute_gpqa_reward(response, 2, {"choices": PLANETS}) == expected


@pytest.mark.parametrize(
    "label,correct,incorrect",
    [
        ("-2 m/s", "B", "A"),
        (1, "Final answer: -2 m/s", "Final answer: +2 m/s"),
        ("3 m/s", "I get 3 m/s.", "I get 13 m/s."),
    ],
)
def test_gpqa_distinguishes_numeric_choices(label: str | int, correct: str, incorrect: str) -> None:
    choices = ["+2 m/s", "-2 m/s", "3 m/s", "13 m/s"]
    assert compute_gpqa_reward(correct, label, {"choices": choices}) == 1.0
    assert compute_gpqa_reward(incorrect, label, {"choices": choices}) == 0.0


def test_gpqa_does_not_interpret_a_unit_as_an_option() -> None:
    metadata = {"choices": ["0.5 c", "0.6 c", "0.7 c", "0.8 c"]}
    assert compute_gpqa_reward("Final answer: 0.7 c", 2, metadata) == 1.0
    assert compute_gpqa_reward("Final answer: 0.5 c", 2, metadata) == 0.0
    assert compute_gpqa_reward("0.9 c", 2, metadata) == 0.0
    assert compute_gpqa_reward(r"\(\boxed{0.5 c}\)", 2, metadata) == 0.0


def test_gpqa_accepts_choice_text_with_a_letter_label() -> None:
    assert compute_gpqa_reward("The answer is Earth.", "C", {"choices": PLANETS}) == 1.0


def test_gpqa_prefers_exact_choice_text_and_rejects_ambiguous_matches() -> None:
    choices = ["Co", "CO"]
    assert compute_gpqa_reward("B", "CO", {"choices": choices}) == 1.0
    assert compute_gpqa_reward("Co", "CO", {"choices": choices}) == 0.0
    assert compute_gpqa_reward("A", "co", {"choices": choices}) == 0.0
    assert compute_gpqa_reward("Final answer: CO", "CO", {"choices": choices}) == 1.0
    assert compute_gpqa_reward("Final answer: Co", "CO", {"choices": choices}) == 0.0
    assert compute_gpqa_reward("Final answer: Co.", "CO", {"choices": choices}) == 0.0
    assert compute_gpqa_reward("Final answer: co", "CO", {"choices": choices}) == 0.0
