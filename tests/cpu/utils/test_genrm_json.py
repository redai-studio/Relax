# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json

import pytest

from relax.utils.genrm_json import extract_genrm_score_json, summarize_genrm_json_failure


def test_genrm_json_preserves_braces_and_escapes_in_final():
    verdict = {"score": 1, "reason": 'literal } and \\n with "quotes"'}
    response = f"<think>draft</think>\n```json\n{json.dumps(verdict)}\n```\nDone."

    assert extract_genrm_score_json(response) == verdict


def test_genrm_json_chooses_explicit_final_over_reasoning_and_tail():
    verdict = {"score": {"quality": 2}, "reason": "literal </think> marker"}
    response = (
        '<|channel|>analysis<|message|>{"score": 10}'
        f"<|channel|>final<|message|>{json.dumps(verdict)}"
        '\nDone. {"note": "unrelated"}'
    )

    assert extract_genrm_score_json(response) == verdict


def test_genrm_json_extracts_verdict_between_harmony_channel_tokens():
    response = (
        '<|channel|>analysis<|message|>Draft {"score": 9}<|end|>'
        '<|start|>assistant<|channel|>final<|message|>{"score": 1}<|return|>'
    )

    assert extract_genrm_score_json(response) == {"score": 1}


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


def test_genrm_json_failure_distinguishes_exact_and_spaced_channels():
    content = (
        "<|channel|>analysis<|message|>reasoning text "
        '<|channel|>final \n<|message|>{"score":812983,"reason":"private text"}'
    )
    summary = summarize_genrm_json_failure(content)

    assert extract_genrm_score_json(content) is None
    assert (summary["analysis_exact"], summary["analysis_spaced"]) == (1, 0)
    assert (summary["final_exact"], summary["final_spaced"]) == (0, 1)
    assert summary["json_scope"] == "after_final"
    assert summary["has_top_level_score"]
    metadata = json.dumps(summary)
    assert all(value not in metadata for value in ("812983", "private text", "reasoning text"))


@pytest.mark.parametrize("value", ['{"outer":{"score":9}', '[{"score":9}', '[{"score":9}]'])
def test_genrm_json_failure_does_not_report_nested_score(value):
    text = f'<think>{{"score":8}}</think>{value}'
    summary = summarize_genrm_json_failure(text)

    assert summary["think_open"] == summary["think_close"] == 1
    assert not summary["has_top_level_score"]


def test_genrm_json_failure_reports_bounded_error_categories_and_offsets():
    prefix = "<|channel|> analysis <|message|>"
    summary = summarize_genrm_json_failure(prefix + "{broken}" * 80)

    assert summary["analysis_spaced"] == 1
    assert summary["json_errors"][0] == ("property_name", len(prefix) + 1)
    assert len(summary["json_errors"]) == 4
    assert summary["scan_limited"]
    assert summarize_genrm_json_failure("x" * 70000)["scan_limited"]
