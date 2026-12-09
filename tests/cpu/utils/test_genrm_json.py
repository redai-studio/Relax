# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json

import pytest

from relax.utils.genrm_json import extract_genrm_score_json


def test_genrm_json_preserves_braces_and_escapes_in_final():
    verdict = {"score": 1, "reason": 'literal } and \\n with "quotes"'}
    response = f"<think>draft</think>\n```json\n{json.dumps(verdict)}\n```\nDone."

    assert extract_genrm_score_json(response) == verdict


def test_genrm_json_chooses_explicit_final_over_reasoning_and_tail():
    verdict = {"score": {"quality": 2}, "reason": "literal </think> marker"}
    response = (
        '<|channel|>analysis<|message|>{"score": 10}'
        f"<|start|>assistant<|channel|>final<|message|>{json.dumps(verdict)}<|return|>"
        '\nDone. {"note": "unrelated"}'
    )

    assert extract_genrm_score_json(response) == verdict


def test_genrm_json_accepts_plain_existing_integer_or_dict_scores():
    assert extract_genrm_score_json('{"score": 0}') == {"score": 0}
    assert extract_genrm_score_json('Analysis. {"score": {"quality": 2}}') == {"score": {"quality": 2}}
    assert extract_genrm_score_json('Draft {"score": 9}. Result {"score": 2}.') == {"score": 2}


@pytest.mark.parametrize("opening", ["{", "["])
def test_genrm_json_finds_unmarked_final_after_prose_opening(opening):
    response = f'Reasoning includes {opening}unfinished prose\n{{"score": 1}}'

    assert extract_genrm_score_json(response) == {"score": 1}


@pytest.mark.parametrize(
    "response",
    [
        '<think>Draft {"example": {"unfinished": 1 </think>{"score": 1}',
        '<|channel|>analysis<|message|>Draft {"unfinished: <|channel|>final<|message|>{"score": 1}',
    ],
)
def test_genrm_json_ignores_unbalanced_reasoning_before_final(response):
    assert extract_genrm_score_json(response) == {"score": 1}


@pytest.mark.parametrize(
    "response",
    [
        '<think>{"score": 9}</think>{"score": 2, "reason": "truncated',
        '<think>{"score": 9}',
        '{"outer": {"score": 9}',
        '[{"score": 9}]',
        '[{"score": 9}',
        '{"score": NaN}',
        '{"reason":"no verdict"}',
        None,
    ],
)
def test_genrm_json_rejects_missing_or_incomplete_score(response):
    assert extract_genrm_score_json(response) is None
