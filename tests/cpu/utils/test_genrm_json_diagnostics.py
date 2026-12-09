# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json

import pytest

from relax.utils.genrm_json_diagnostics import summarize_genrm_json_failure


def test_genrm_json_failure_distinguishes_exact_and_spaced_channels():
    content = (
        "<|channel|>analysis<|message|>reasoning text "
        '<|channel|>final \n<|message|>{"score":812983,"reason":"private text"}'
    )
    summary = summarize_genrm_json_failure(content)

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
