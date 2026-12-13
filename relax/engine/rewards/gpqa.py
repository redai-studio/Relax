# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import re
import string
from collections.abc import Iterable


DEFAULT_VALID_LETTERS = list(string.ascii_uppercase[:8])


def _answer_text(response: str) -> str:
    text = response.rsplit("</think>", 1)[-1]
    # Keep the answer cue for letter extraction, but drop earlier tentative choices.
    parts = re.split(r"\bfinal\s+(?=(?:answer|option|choice)\b)", text, flags=re.IGNORECASE)
    if len(parts) > 1:
        return parts[-1].strip()
    return re.split(r"\b(?=answer(?:\s+is\b|\s*:))", text, flags=re.IGNORECASE)[-1].strip()


def _normalize_text(text: str) -> str:
    # Keep the sign and decimal point attached to the number they qualify.
    tokens = re.findall(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?|[a-z0-9]+", text.lower().replace("−", "-"))
    return " ".join(tokens)


def _match_choice(label: str, options: dict[str, str]) -> str | None:
    matches = [letter for letter, choice in options.items() if choice == label]
    if not matches:
        target = _normalize_text(label)
        if target:
            matches = [letter for letter, choice in options.items() if _normalize_text(choice) == target]
    # Normalization can collapse distinct choices. Never break a tie by list order.
    return matches[0] if len(matches) == 1 else None


def _extract_letter_from_response(response: str, valid_letters: Iterable[str]) -> str | None:
    """Best-effort extraction of the selected option letter from the model
    response."""
    if not response:
        return None

    patterns = [
        # A terminal boxed choice can follow a discussion of other options.
        r"\\boxed\{\s*([A-Z])\s*\}[.\s]*(?:\\\)|\\\]|\${1,2})?[.!*\s]*\Z",
        r"\b(?:answer|option|choice|choose|select|pick)\b(?:\s+is\b)?[\s:*]*[(\[]?([A-Z])\b",
        r"\b([A-Z])\s+is\s+(?:the\s+)?correct\b",
        r"^\s*[(\[]?([A-Z])[.)\]](?:\s|$)",
        # A trailing letter may be a unit, as in "0.5 c". Require a bare or marked selection.
        r"(?:^|[(\[{*$]|<answer>)\s*([A-Z])\b[\s.)\]}*$!]*(?:</answer>)?\s*$",
    ]

    valid_letters = {letter.upper() for letter in valid_letters}
    for pattern in patterns:
        for match in re.finditer(pattern, response, flags=re.IGNORECASE):
            # In "the answer is a mystery", the lowercase "a" is an article.
            if match.group(1) == "a" and re.match(r"\s+\w", response[match.end() :]):
                continue
            letter = match.group(1).upper()
            if letter in valid_letters:
                return letter

    return None


def compute_gpqa_reward(response: str, label, metadata: dict | None = None) -> float:
    """Rule-based scorer for GPQA-style multiple-choice evaluation."""
    if response is None:
        return 0.0

    metadata = metadata or {}

    choices = metadata.get("choices")
    if isinstance(choices, dict):
        choices = list(choices.values())
    elif choices is not None:
        choices = list(choices)

    valid_letters = metadata.get("valid_letters")
    if valid_letters:
        valid_letters = [str(letter).upper() for letter in valid_letters]
    elif choices:
        valid_letters = list(string.ascii_uppercase[: len(choices)])
    else:
        valid_letters = DEFAULT_VALID_LETTERS

    correct_letter = metadata.get("correct_letter")
    if isinstance(correct_letter, str):
        correct_letter = correct_letter.strip().upper()
    else:
        correct_letter = None

    label_text = None
    if isinstance(label, str):
        label_text = label.strip()
        if len(label_text) == 1 and label_text.upper() in valid_letters and not correct_letter:
            correct_letter = label_text.upper()
    elif isinstance(label, (int, float)):
        idx = int(label)
        if 0 <= idx < len(valid_letters):
            correct_letter = valid_letters[idx]

    options = {letter: str(choice).strip() for letter, choice in zip(valid_letters, choices or [], strict=False)}
    if not correct_letter and options and label_text:
        correct_letter = _match_choice(label_text, options)

    answer = _answer_text(response)
    extracted_letter = _extract_letter_from_response(answer, valid_letters)
    if extracted_letter and correct_letter:
        return 1.0 if extracted_letter == correct_letter else 0.0

    candidate_answers = []
    if correct_letter and correct_letter in options:
        # Compare the payload before normalization can collapse distinct choices such as Co and CO.
        text = re.sub(r"^(?:answer|option|choice)\b(?:\s+is\b)?[\s:*]*", "", answer, flags=re.IGNORECASE)
        for candidate in (answer, text, text.lstrip(" *").rstrip(" *.!")):
            if candidate and candidate in options.values():
                return float(candidate == options[correct_letter])
        normalized = _normalize_text(text)
        if normalized and sum(_normalize_text(choice) == normalized for choice in options.values()) > 1:
            return 0.0
        candidate_answers.append(options[correct_letter])

    for key in ("correct_answer", "answer_text"):
        value = metadata.get(key)
        if value:
            candidate_answers.append(str(value))

    if label_text:
        candidate_answers.append(label_text)

    # An option identifier is only meaningful as a selected letter, never as prose.
    targets = {_normalize_text(text) for text in candidate_answers if text.strip().upper() not in valid_letters}
    normalized_response = f" {_normalize_text(answer)} "
    return float(any(target and f" {target} " in normalized_response for target in targets))
