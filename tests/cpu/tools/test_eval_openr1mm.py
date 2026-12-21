# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import base64
import importlib.util
import io
from pathlib import Path

import pytest


_PATH = Path(__file__).resolve().parents[3] / "scripts/tools/eval_openr1mm.py"
_SPEC = importlib.util.spec_from_file_location("openr1mm_eval", _PATH)
evaluation = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(evaluation)


def test_pass_at_k_uses_all_samples_and_correct_combinations() -> None:
    assert [evaluation.pass_at_k(16, 1, k) for k in (1, 4, 8, 16)] == [1 / 16, 1 / 4, 1 / 2, 1]
    assert evaluation.pass_at_k(16, 0, 16) == 0
    assert evaluation.pass_at_k(16, 16, 1) == 1
    with pytest.raises(ValueError):
        evaluation.pass_at_k(8, 1, 16)


def test_messages_remove_reference_and_replace_image_marker() -> None:
    row = {
        "messages": [
            {"role": "user", "content": "Before<image>After"},
            {"role": "assistant", "content": "SECRET REASONING<answer>42</answer>"},
        ],
        "images": ["data:image/png;base64,abc"],
    }
    messages, gold = evaluation.make_messages(row)
    assert gold == "42"
    assert "SECRET" not in str(messages)
    assert "42" not in str(messages)
    assert [x["type"] for x in messages[-1]["content"]] == ["text", "image_url", "text"]
    row["images"] = []
    with pytest.raises(ValueError, match="Image markers"):
        evaluation.make_messages(row)


@pytest.mark.parametrize(
    "pred,gold,correct",
    [
        ("<answer>\nB\n</answer>", "The correct answer is 151°, which corresponds to option B.", True),
        ("<answer>答案是A项</answer>", "A", True),
        ("<answer>答案是A，因为B不符合条件</answer>", "A", True),
        ("<answer>答案是A，X轴表示时间</answer>", "A", True),
        ("<answer>答案是A，选项A</answer>", "A", True),
        ("<answer>B. A red car</answer>", "B", True),
        ("<answer>B (A red car)</answer>", "B", True),
        ("<answer>The correct answer is B (A red car).</answer>", "B", True),
        ("<answer>The answer is B, A red car.</answer>", "B", True),
        ("<answer>The answer is B (DNA).</answer>", "B", True),
        ("<answer>The answer is B, option B.</answer>", "B", True),
        ("<answer>B</answer>", "The correct answer is YES, which corresponds to option B.", True),
        ("<answer>B</answer>", "答案是DNA，对应选项B。", True),
        ("<answer>B</answer>", "AB + BC = AC, so the answer is B.", True),
        ("<answer>D</answer>", "A + B = C, so the answer is D.", True),
        ("<answer>B</answer>", "A DNA molecule corresponds to option B.", True),
        ("<answer>B</answer>", "The answer is A DNA molecule, which corresponds to option B.", True),
        ("<answer>Answer is A red car</answer>", "A red car", True),
        ("<answer>Answer is A red car</answer>", "A", False),
        ("<answer>The answer is A because the graph rises.</answer>", "A", True),
        ("<answer>The answer is option A red</answer>", "A", True),
        ("<answer>The answer is YES</answer>", "yes", True),
        ("<answer>答案是AB</answer>", "A", False),
        ("<answer>答案是AB</answer>", "答案是AC", False),
        ("<answer>答案是A，答案是AB</answer>", "A", False),
        ("<answer>答案是A、B</answer>", "A", False),
        ("<answer>答案是A和B都正确</answer>", "A", False),
        ("<answer>答案是A/Ｂ</answer>", "A", False),
        ("<answer>答案是A、A、B</answer>", "A", False),
        ("<answer>A</answer>", "答案是A或B", False),
        ("<answer>option A and B</answer>", "A", False),
        ("<answer>A or option B</answer>", "B", False),
        ("<answer>Option A or option B</answer>", "B", False),
        ("<answer>answer is (A), (B)</answer>", "A", False),
        ("<answer>答案是(A)(B)</answer>", "A", False),
        ("<answer>答案是A（B）</answer>", "A", False),
        ("<answer>答案是（A）（B）</answer>", "答案是（A）（C）", False),
        ("<answer>Option A and/or B</answer>", "A", False),
        ("<answer>Option A or B because both work</answer>", "A", False),
        ("<answer>B</answer>", "答案：A 或选项B", False),
        ("<answer>A. B.</answer>", "A", False),
        ("<answer>A. B, C</answer>", "A", False),
        ("<answer>A. B and C</answer>", "A", False),
        ("<answer>A. (B)</answer>", "A", False),
        ("<answer>A. option B</answer>", "B", False),
        ("<answer>25%</answer>", "2013, 2014, and 2015 with a percentage above 25%", False),
        ("<answer>2</answer>", "The answer is Total surface area is 2(A_triangle) + 3(A_rectangle)", False),
        ("<answer>1/2</answer>", "0.5", True),
        (r"<answer>18\pi</answer>", "18", False),
        (r"<answer>18\pi</answer>", r"The volume is \( 18\pi \) cubic units.", True),
        ("<answer>A</answer><answer>B</answer>", "B", False),
        ("The answer is B", "B", False),
        ("<answer>2</answer>", "3", False),
    ],
)
def test_score_only_matches_complete_final_answers(pred: str, gold: str, correct: bool) -> None:
    assert evaluation.score_answer(pred, gold)["correct"] is correct


@pytest.mark.parametrize(
    "left,right,correct",
    [
        # Option lists remain distinct from single choices and from other lists.
        ("answer is (A)(B)", "A", False),
        ("Option A and/or B", "Option A and/or C", False),
        ("Answer: A or Option B", "B", False),
        ("答案是A/B均可", "A", False),
        ("答案是(A)(B)都正确", "A", False),
        ("答案是（A项）和（B项）", "A", False),
        ("答案是（A项）（B项）", "A", False),
        ("Option A or Option AB", "A", False),
        ("Option A, option AB", "A", False),
        ("Option AB or Option C", "C", False),
        ("答案是A或AB", "A", False),
        ("答案是A（甲）或B（乙）", "A", False),
        ("A or option B because both work", "B", False),
        ("Option A or B, $12$", "12", False),
        ("A or option: B", "B", False),
        ("A或选项：B", "B", False),
        ("A or answer is B", "B", False),
        ("A或答案是B", "B", False),
        ("A或选项为B", "B", False),
        ("A and option B because both work", "B", False),
        ("答案是A，答案是AB项", "A", False),
        ("答案是AB，理由是$12$", "12", False),
        ("A. B, C, $12$", "12", False),
        # Parentheses can contain a label, another choice, or just a description.
        ("The correct answer is 151° (option B).", "B", True),
        ("180° (option B)", "B", True),
        ("180° (Option B)", "B", True),
        ("151°（选项B）", "B", True),
        ("The correct answer is DNA (option B).", "B", True),
        ("The answer is A (or option B)", "A", False),
        ("Option A (option B)", "A", False),
        ("答案是A（或选项B）", "A", False),
        ("The answer is A (B or C)", "A", False),
        ("B (DNA) or A", "B", False),
        ("A and (option B)", "B", False),
        # Captions, wrapped labels and lists inside parentheses.
        ("The answer is B (U.S.).", "B", True),
        ("The answer is B (E. coli).", "B", True),
        ("The answer is B (A.M.).", "B", True),
        ("The answer is B (U.S. history).", "B", True),
        ("B (A, a red car)", "B", True),
        ("B (DNA).", "B", True),
        ("B (U.S. history and culture)", "B", True),
        ("The answer is B (U.S.) or C", "B", False),
        ("The answer is B (U.S. and U.K.).", "B", True),
        ("B (U.S., U.K.) or C", "B", False),
        ("The answer is B (E. coli and S. aureus).", "B", True),
        ("The answer is B (U.S. option).", "B", True),
        ("Option A or (B: blue)", "A", False),
        ("Option A or (B. blue)", "A", False),
        ("答案是A或（B：红色）", "A", False),
        ("Option (B: blue) or C", "C", False),
        ("Option A or (B, red)", "A", False),
        ("Option A or (B - blue)", "A", False),
        ("Option A or (A: red)", "A", True),
        ("Option A or (AB)", "A", False),
        ("Option A or Option (AB)", "A", False),
        ("Option (AB) or Option C", "C", False),
        ("答案是A，答案是(AB)", "A", False),
        ("答案是(AB)或选项C", "C", False),
        ("答案是(DNA)，对应选项B。", "B", True),
        ("A (B, C)", "A", False),
        ("A (B/C)", "A", False),
        # Only an equation involving the candidate label should suppress it.
        ("The answer is B (x = 5).", "B", True),
        ("The answer is B (area = 12).", "B", True),
        ("x = 5, so the answer is B (5 cm).", "B", True),
        ("Since x = 5, option B (5 cm) is right.", "B", True),
        ("x = 5, so the answer is B - 5 cm.", "B", True),
        ("The answer is A (x = 5) or option B", "B", False),
        ("答案是A（x=5）或选项B", "B", False),
        ("The answer is A (x = $12$) or B", "12", False),
        ("The answer is A - 2 = 3", "A", False),
        ("The answer is A - 2.5 = 3", "A", False),
        ("The answer is A (area (cm)) = $12$", "12", True),
        ("The answer is A + (B) = $12$", "12", True),
        ("Answer is A + B * C = $12$", "12", True),
        ("Answer is A + B * C = $12$", "A", False),
        ("The answer is A + B^2 = 12", "A", False),
        ("The answer is A - 2 * 3 = 4", "A", False),
        ("The answer is A + (B + C) = $12$", "12", True),
        ("The answer is A + (B + C) = $12$", "A", False),
        ("The answer is A + (B / C) * (D - E) = $12$", "12", True),
        ("The answer is B (x + y * z = 5).", "B", True),
        ("Option D (A / B + C = 12)", "D", True),
        # A clause after A explains the choice.
        ("The answer is A which matches the graph.", "A", True),
        ("The answer is A that matches the graph.", "A", True),
        ("The answer is A when x is positive.", "A", True),
        ("The answer is A where x > 0.", "A", True),
        # Explicit labels can follow an acronym or precede an explanation.
        ("The correct answer is DNA, which corresponds to option B.", "B", True),
        ("The correct answer is II, which corresponds to option B.", "B", True),
        ("YES, option B.", "B", True),
        ("The answer is A based on the graph.", "A", True),
        ("The answer is A in this figure.", "A", True),
        ("The answer is A as shown.", "A", True),
        ("The answer is A only.", "A", True),
        ("The answer is A here.", "A", True),
        ("The answer is A clearly.", "A", True),
        ("Answer is A based on the graph.", "A", True),
        ("The Answer is A only.", "A", True),
        ("The answer is A near the top.", "A", True),
        ("The answer is A clearly visible sign", "A clearly visible sign", True),
        ("The answer is B - 151°", "B", True),
        ("The answer is B - red car", "B", True),
        ("option B - 151°", "B", True),
        ("option B - red car", "B", True),
        # An indefinite article belongs to the noun phrase.
        ("The answer is A red car", "A", False),
        ("The answer is A red car", "A red car", True),
        ("The correct answer is A cat.", "A", False),
        ("The answer is A family", "A family", True),
        ("The Answer is A red car", "A red car", True),
        ("Answer is A T-shirt", "A T-shirt", True),
        ("Answer is A T-shirt", "A", False),
        ("Answer is A 3D shape", "A 3D shape", True),
        ("Answer is A 3D shape", "A", False),
        # Leading variables must not override a quantity or a later explicit choice.
        ("A (area) = $12$", "12", True),
        ("A (area) is $12$", "12", True),
        ("X or Y are perpendicular, so the answer is C.", "C", True),
        ("The answer is A (area) = $12$", "12", True),
        ("A (area) = 20, so the answer is B.", "B", True),
        ("A + B + C = 180°, so the answer is D.", "D", True),
        ("A + B, so the answer is D.", "D", True),
        ("X and Y are perpendicular, so the answer is C.", "C", True),
        ("A + A + A = 3", "A", False),
        ("X / X = 1", "X", False),
        ("X / X", "X", False),
        ("The answer is A - B", "A", False),
    ],
)
def test_score_answer_choice_boundaries_in_prediction_and_reference(left: str, right: str, correct: bool) -> None:
    assert evaluation.score_answer(f"<answer>{left}</answer>", right)["correct"] is correct
    assert evaluation.score_answer(f"<answer>{right}</answer>", left)["correct"] is correct


def test_summary_does_not_treat_missing_requests_as_complete() -> None:
    record = {"score": {"correct": True, "method": "exact"}, "finish_reason": "stop", "content": "A", "usage": {}}
    records = {(10, i): record for i in range(16)}
    records[(20, 0)] = record
    result = evaluation.summarize(records, [10, 20], 16, [1, 4, 8, 16])
    assert result["status"] == "partial"
    assert result["completed_questions"] == 1
    assert result["completed_requests"] == 17
    assert result["pass_at_k"] == {str(k): 1 for k in (1, 4, 8, 16)}


def test_scoring_error_is_not_a_wrong_model_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    import math_verify

    def fail(*args, **kwargs):
        raise RuntimeError("scorer infrastructure failed")

    monkeypatch.setattr(math_verify, "parse", fail)
    with pytest.raises(RuntimeError, match="infrastructure"):
        evaluation.score_answer("<answer>0.5</answer>", "1/2")


def test_image_preprocessing_caps_tokens_and_preserves_aspect_ratio() -> None:
    from PIL import Image

    image = Image.new("RGB", (2000, 1000))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    row, metadata = evaluation.prepare_images({"images": [url]}, 1024)
    width, height = metadata[0]["width"], metadata[0]["height"]
    assert width % 28 == height % 28 == 0
    assert width * height <= 1024 * 28 * 28
    assert abs(width / height - 2) < 0.1
    assert row["images"][0].startswith("data:image/png;base64,")
