# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for DAPO GenRM answer extraction and judgement parsing.

Loads ``dapo_genrm.py`` directly from its file path so these pure-Python tests
do not import ``relax/engine/rewards/__init__.py`` and its Ray/aiohttp
dependencies.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_dapo_genrm():
    module_path = Path(__file__).resolve().parents[4] / "relax" / "engine" / "rewards" / "dapo_genrm.py"
    spec = importlib.util.spec_from_file_location("dapo_genrm_under_test", module_path)
    assert spec is not None, f"failed to create module spec for {module_path}"
    assert spec.loader is not None, f"failed to create module loader for {module_path}"
    module = importlib.util.module_from_spec(spec)
    saved_client_mod = sys.modules.get("relax.utils.genrm_client")
    if saved_client_mod is None:
        stub = types.ModuleType("relax.utils.genrm_client")
        stub.get_genrm_client = lambda: None  # type: ignore[attr-defined]
        sys.modules["relax.utils.genrm_client"] = stub
    try:
        spec.loader.exec_module(module)
    finally:
        if saved_client_mod is None:
            sys.modules.pop("relax.utils.genrm_client", None)
    return module


dapo_genrm = _load_dapo_genrm()


@pytest.mark.parametrize(
    ("judge_response", "expected"),
    [
        ("1", (1.0, 1, "1")),
        (" 1\n", (1.0, 1, "1")),
        ("1.", (1.0, 1, "1")),
        ("1/1", (1.0, 1, "1")),
        ("1 (consistent)", (1.0, 1, "1")),
        ("1. Both answers equal 145.", (1.0, 1, "1")),
        ("Judgement: 1", (1.0, 1, "1")),
        ("Judgment: 1", (1.0, 1, "1")),
        ("**Judgement:** 1", (1.0, 1, "1")),
        ("**Judgement**: 1", (1.0, 1, "1")),
        ("**Final Judgement:** 1", (1.0, 1, "1")),
        ("**Final Judgement**: 1", (1.0, 1, "1")),
        ("**Judgement: 1**", (1.0, 1, "1")),
        ("Judgement: **1**", (1.0, 1, "1")),
        ("Judgement: **1** (consistent)", (1.0, 1, "1")),
        ("$1$", (1.0, 1, "1")),
        ("Judgement: $1$", (1.0, 1, "1")),
        (r"$\boxed{1}$", (1.0, 1, "1")),
        (r"Judgement: $\boxed{1}$", (1.0, 1, "1")),
        ("1<|im_end|>", (1.0, 1, "1")),
        ("0<|im_end|>", (0.0, 0, "0")),
        ("1</s>", (1.0, 1, "1")),
        (r"Judgement: \boxed{1}", (1.0, 1, "1")),
        ("The answers simplify to the same value.\nJudgement: 1", (1.0, 1, "1")),
        ("<think>12 equals 12.</think>\n1", (1.0, 1, "1")),
        ("1\n\n[Question]: 1+1\n[Standard Answer]: 2\n[Model_answer] : 3\nJudgement: 0", (1.0, 1, "1")),
        ("1\n\n[Question]: Find x.\n<think>Check...", (1.0, 1, "1")),
        ("1\n\nQuestion: 1+1\nJudgement: 0", (1.0, 1, "1")),
        ("0", (0.0, 0, "0")),
        (" 0\n", (0.0, 0, "0")),
        ("0.", (0.0, 0, "0")),
        ("0/1", (0.0, 0, "0")),
        ("0/1 (different)", (0.0, 0, "0")),
        ("0 out of 1", (0.0, 0, "0")),
        ("0 (not 1)", (0.0, 0, "0")),
        ("0 (12 != 145)", (0.0, 0, "0")),
        ("0. Model says 12", (0.0, 0, "0")),
        ("Judgement: 0", (0.0, 0, "0")),
        ("Judgement: 0 (not 1)", (0.0, 0, "0")),
        ("**Judgement: 0**", (0.0, 0, "0")),
        (r"Judgement: \boxed{0}", (0.0, 0, "0")),
        ("1 != 2, so Judgement: 0", (0.0, 0, "0")),
        ("1 + 1 = 2, which differs from 3.\nJudgement: 0", (0.0, 0, "0")),
        ("1) Model wrote 12.\n2) Standard is 145.\nJudgement: 0", (0.0, 0, "0")),
        ("0\n\n[Question]: 1+1\n[Standard Answer]: 2\n[Model_answer] : 2\nJudgement: 1", (0.0, 0, "0")),
        ("Judgement: 0\n\n[Question]: 1+1\n[Standard Answer]: 2\n[Model_answer] : 2\nJudgement: 1", (0.0, 0, "0")),
        ("0\n\nQuestion: 1+1\nJudgement: 1", (0.0, 0, "0")),
        ("Judgement: 0\n\nQuestion: 1+1\nJudgement: 1", (0.0, 0, "0")),
        ("0\n\n[Question]: Find x.\n<think>Check.</think>\n1", (0.0, 0, "0")),
        ("<think>Review [Question]: Find x.\n12 != 145.</think>\n0", (0.0, 0, "0")),
        ("Review [Question]: Find x.\n12 != 145.</think>\n0", (0.0, 0, "0")),
        ("<think>12 != 145, not 1.</think>\n0", (0.0, 0, "0")),
    ],
)
def test_parse_judgement_recognizes_binary_verdicts(judge_response, expected):
    assert dapo_genrm.parse_judgement(judge_response) == expected


@pytest.mark.parametrize(
    "judge_response",
    [
        "",
        "   ",
        "Yes",
        "10",
        "01",
        "1/2",
        "1/10",
        "1/1.5",
        "0.5",
        "1.5",
        "1,000",
        "1:2",
        "145 != 12, so 0",
        "1 != 2, so 0",
        "1!=2, so 0",
        "<think>Compare both answers.</think>1!=2, so 0",
        "1  != 2, so 0",
        "1 < 2, so 0",
        "1  < 2, so 0",
        "1<2",
        "1 + 1 = 2, not 3",
        "1  + 1 = 2",
        "1) Model wrote 12\n2) Standard is 145",
        "$10$",
        r"$\boxed{10}$",
        r"\boxed{10}",
        "<think>1",
        "Reasoning without verdict\n[Question]: 1+1\nJudgement: 1",
    ],
)
def test_parse_judgement_rejects_ambiguous_or_non_binary_outputs(judge_response):
    assert dapo_genrm.parse_judgement(judge_response) == (0.0, 0, "")


@pytest.mark.parametrize(
    ("judge_response", "expected_score", "expected_acc", "expected_pred"),
    [
        ("0/1", 0.0, 0, "0"),
        ("0 (not 1)", 0.0, 0, "0"),
        ("0 (12 != 145)", 0.0, 0, "0"),
        ("0\n\n[Question]: 1+1\n[Standard Answer]: 2\n[Model_answer] : 2\nJudgement: 1", 0.0, 0, "0"),
        ("145 != 12, so 0", 0.0, 0, ""),
        ("1", 1.0, 1, "1"),
        ("Judgement: 1", 1.0, 1, "1"),
    ],
)
def test_async_compute_score_genrm_does_not_flip_negative_verdicts(
    monkeypatch, judge_response, expected_score, expected_acc, expected_pred
):
    class _StubClient:
        async def generate(self, messages):
            assert messages and messages[0]["role"] == "user"
            return judge_response

    monkeypatch.setattr(dapo_genrm, "get_genrm_client", lambda: _StubClient())
    sample = SimpleNamespace(
        prompt="Find $FG^2$.",
        label="145",
        response=r"We compute \boxed{12}.",
        metadata={},
    )

    result = asyncio.run(dapo_genrm.async_compute_score_genrm(SimpleNamespace(), sample))

    assert result["score"] == expected_score
    assert result["acc"] == expected_acc
    assert result["pred"] == expected_pred
    assert result["judge_response"] == judge_response
    assert result["format_error"] == ""
