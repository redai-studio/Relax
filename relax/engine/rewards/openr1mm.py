# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import ast
import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any


def get_openr1mm_rule_based_reward(response: str, label: str) -> float:
    """Score final-answer accuracy only, without a format bonus."""
    return _accuracy_reward(response, label)


def MiniR1Format(response, label):
    try:
        completion = ensure_think_prefix(response)
        # Check if the format is correct
        regex = r"^<think>([^<]*(?:<(?!/?think>)[^<]*)*)<\/think>\n<answer>([\s\S]*?)<\/answer><|im_end|>$"

        m = re.search(regex, completion, re.DOTALL)
        # if the format is not correct, reward is 0
        if m is None or len(m.groups()) != 2:
            return 0.0
        else:
            return 1.0
    except Exception:
        return 0.0


def ensure_think_prefix(s):
    s = s.strip()
    think = "<think>"
    if s[: len(think)] != think:
        return think + s
    return s


_ACCURACY_CHOICE_MARKER = r"(?:^|\s)(?:\([A-Z]\)(?=\s|$)|[A-Z][.,:)](?=\s|$)|[A-Z]\s+\(|(?i:option|choice)\s+[A-Z]\b)"


def _accuracy_final_answer(text: str, *, require_tag: bool = False) -> str | None:
    text = text.strip().removesuffix("<|im_end|>").rstrip().replace("−", "-")
    # The opening <think> may be part of the prompt. Draft answer tags carry no evidence.
    if text.count("<think>") > 1 or text.count("</think>") > 1:
        return None
    text = text.rpartition("</think>")[2]
    if "<think>" in text:
        return None
    if "<answer>" not in text and "</answer>" not in text:
        return None if require_tag else (text.strip() or None)
    if text.count("<answer>") != 1 or text.count("</answer>") != 1:
        return None
    answer = re.search(
        r"<answer>(.*?)</answer>\s*(?:\((?:exactly|approximately)\s+[^()]+\))?[.。]?\s*$", text, re.DOTALL
    )
    return (answer[1].strip() or None) if answer else None


def _accuracy_gold_answer(text: str) -> str:
    """Unwrap complete reference statements, never search for a number in
    prose."""
    text = re.sub(r"^(?:therefore|so|thus),?\s+", "", text, flags=re.I).removesuffix(".").strip()
    text = re.sub(r"^(?:the )?(?:correct |final )?(?:answer|choice|option) is:?\s+", "", text, flags=re.I)
    # Preserve the value as well as the option so a conflicting pair cannot pass.
    choice = re.fullmatch(
        r"(.+?)(?:(?i:,\s*which corresponds to |(?:,\s*so |[.]\s+(?:therefore,\s*)?)"
        r"(?:the )?(?:correct )?(?:answer|option|choice) is )(?i:option |choice )?|\s+(?=\())"
        r"(\([A-Z]\)|[A-Z])",
        text,
    )
    value = choice[1] if choice else text
    statement = re.fullmatch(r"the [^,;.!?=]+? (?:is|equals) (?:approximately )?(.+)", value, re.I)
    if statement:
        value = statement[1]
    # A label can specify a single result missing from the offered options.
    value = re.sub(
        r", which is not listed in the choices(?:\. (?:Therefore, )?[^0-9,;.!?]+ (?:option|choice))?$",
        "",
        value,
        flags=re.I,
    )
    # Preserve units and percentages. Multi-part results must still match as a whole.
    if not re.fullmatch(
        r"(?:\$?[-+√]?\d+(?:\.\d+)?|\\\(.+?\\\)|\$[^$]+\$)"
        r"(?:[%°]|\s*(?:(?:square|cubic) )?(?:[cmk]?m|units?|inches|degrees?|meters?|minutes?)(?:[²³]|\^[23])?)?",
        value,
        re.I,
    ):
        return text
    return f"{choice[2].strip('()')}: {value}" if choice else value


def _accuracy_choice_answer(text: str) -> tuple[str, str] | None:
    # Only explicit final-answer forms, never letters occurring in prose/reasoning.
    text = text.strip()
    text = re.sub(r"^(?i:(?:the )?(?:correct |final )?answer is )", "", text)
    bare = re.fullmatch(r"([A-Z])|\(([A-Z])\)", text)
    if bare:
        return bare[1] or bare[2], ""
    match = re.fullmatch(
        r"(?:(?i:option|choice)\s+)?([A-Z])(?:(?:[.,)]\s+|:\s*)(.+)|\s+\((.+)\)|[.]?)",
        text,
        re.DOTALL,
    )
    if match is None:
        return None
    payload = (match[2] or match[3] or "").strip()
    # Reject a list of alternatives instead of accepting its first option.
    if re.search(_ACCURACY_CHOICE_MARKER, payload):
        return None
    return match[1], payload


def _accuracy_reward(response: str, label: str) -> float:
    # Tagged OpenR1-MM references use a prompt-prefilled <think>. An unfinished
    # draft may itself end in a well-formed example answer. Keep bare-label callers.
    tagged = "<answer>" in label.rpartition("</think>")[2]
    if tagged and "</think>" not in response and not response.lstrip().startswith("<answer>"):
        return 0.0
    student_answer = _accuracy_final_answer(response, require_tag=tagged)
    ground_truth = _accuracy_final_answer(label)
    if not student_answer or not ground_truth:
        return 0.0
    # A literal multi-part reference (e.g. "O, B, C") is not a list of guesses.
    if student_answer == ground_truth:
        return 1.0
    ground_truth = _accuracy_gold_answer(ground_truth)
    if student_answer == ground_truth:
        return 1.0
    if not ground_truth or len(re.findall(_ACCURACY_CHOICE_MARKER, student_answer)) > 1:
        return 0.0

    student_choice, gold_choice = _accuracy_choice_answer(student_answer), _accuracy_choice_answer(ground_truth)
    if gold_choice is not None and student_choice is None and re.search(_ACCURACY_CHOICE_MARKER, student_answer):
        return 0.0
    if student_choice is not None and gold_choice is not None:
        if student_choice[0] != gold_choice[0]:
            return 0.0
        if not student_choice[1] or not gold_choice[1]:
            return 1.0
        student_answer, ground_truth = student_choice[1], gold_choice[1]
    elif gold_choice is not None and gold_choice[1]:
        ground_truth = gold_choice[1]
    elif student_choice is not None and student_choice[1]:
        student_answer = student_choice[1]
    if student_answer == ground_truth:
        return 1.0

    from math_verify import verify

    try:
        answer = _accuracy_parse_math(student_answer)
        solution = _accuracy_parse_math(ground_truth)
        if verify(solution, answer):
            return 1.0
    except Exception:
        pass
    return 0.0


def _accuracy_parse_math(text: str) -> list[Any]:
    """Reject partial numeric matches in prose or multi-part answers."""
    from math_verify import parse

    text = re.sub(r"^(?:[Tt]he )?(?:final )?answer is\s+", "", text).strip().removesuffix(".").rstrip()
    # A terminal degree unit is conventional on angular answers; do not strip
    # arbitrary units or text, which could hide a different answer.
    text = re.sub(r"(?<=\d)\s*(?:°|degrees?)$", "", text).rstrip()
    parsed = parse(text)
    # math_verify's first_match fallback contains the extracted source expression.
    # It must cover the whole answer, apart from mathematical display wrappers.
    expression = text.strip("$").strip()
    for left, right in ((r"\(", r"\)"), (r"\[", r"\]"), (r"\boxed{", "}"), (r"\fbox{", "}")):
        if expression.startswith(left) and expression.endswith(right):
            expression = expression[len(left) : -len(right)].strip()
    if not parsed or not isinstance(parsed[-1], str):
        return []
    # Numeric extraction removes thousands separators and insignificant spaces.
    normalize = lambda value: re.sub(r"[\s,]", "", value)
    return parsed if normalize(parsed[-1]) == normalize(expression) else []


def _accuracy_format(response: str, label: str) -> float:
    """Score one complete reasoning/answer pair, including a prefilled think
    opener."""
    completion = _accuracy_think_prefix(response)
    completion = completion.removesuffix("<|im_end|>").rstrip()
    if any(completion.count(tag) != 1 for tag in ("<think>", "</think>", "<answer>", "</answer>")):
        return 0.0
    match = re.fullmatch(r"<think>(.*?)</think>\s*<answer>(.*?)</answer>", completion, re.DOTALL)
    return float(match is not None and bool(match[1].strip()) and bool(match[2].strip()))


def get_openr1mm_accuracy_format_reward(response: str, label: str) -> float:
    """Add independent accuracy and format rewards, each in [0, 1]."""
    return _accuracy_reward(response, label) + _accuracy_format(response, label)


def _accuracy_think_prefix(s: str) -> str:
    s = s.strip()
    think = "<think>"
    if s[: len(think)] != think:
        return think + s
    return s


def _benchmark_final_answer(response: str) -> str | None:
    return _accuracy_final_answer(response)


def _benchmark_normalized(text: Any) -> str:
    return " ".join(str(text).strip().casefold().split())


def _benchmark_number(text: str) -> Decimal | None:
    text = text.strip().strip("$").replace("−", "-")
    if "," in text:
        if not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
            return None
        text = text.replace(",", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        return None
    try:
        result = Decimal(text)
        return result if result.is_finite() else None
    except InvalidOperation:
        return None


def get_openr1mm_benchmark_accuracy(response: str, spec: dict[str, Any] | str) -> float:
    if isinstance(spec, str):
        spec = json.loads(spec)
    answer = _benchmark_final_answer(response)
    if answer is None:
        return 0.0
    gold = spec["answer"]
    choices = spec.get("choices") or []
    if choices:
        match = re.fullmatch(r"(?:[Tt]he answer is\s+|[Oo]ption\s+)?\(?([A-Z])\)?[.]?", answer)
        if match:
            return float(ord(match[1]) - ord("A") == spec["correct_index"])
        match = re.fullmatch(r"\(?([A-Z])\)?[.:：、)]\s*(.+)", answer, re.S)
        if match:
            index = ord(match[1]) - ord("A")
            return float(
                index == spec["correct_index"]
                and _benchmark_normalized(match[2]) == _benchmark_normalized(choices[spec["correct_index"]])
            )
        return float(_benchmark_normalized(answer) == _benchmark_normalized(choices[spec["correct_index"]]))
    candidates = gold if isinstance(gold, list) else [gold]
    for expected in candidates:
        if _benchmark_normalized(answer) == _benchmark_normalized(expected):
            return 1.0
        a, b = _benchmark_number(answer), _benchmark_number(str(expected))
        if a is not None and b is not None:
            precision = spec.get("precision")
            if precision is not None:
                try:
                    if round(a, int(precision)) == round(b, int(precision)):
                        return 1.0
                except InvalidOperation:
                    # Finite model outputs can exceed Decimal's rounding context.
                    continue
            elif a == b:
                return 1.0
        if spec.get("answer_type") == "list":
            try:
                if ast.literal_eval(answer) == ast.literal_eval(str(expected)):
                    return 1.0
            except (ValueError, SyntaxError):
                pass
    return 0.0


def get_openr1mm_benchmark_reward(args: Any, sample: Any, **kwargs: Any) -> float:
    metadata = sample.metadata or {}
    if metadata.get("eval_benchmark") in ("mathvista_testmini", "mmmu_validation"):
        return get_openr1mm_benchmark_accuracy(sample.response, json.loads(sample.label))
    # Preserve the training reward; benchmark evaluation has no format point.
    return get_openr1mm_accuracy_format_reward(sample.response, sample.label)
