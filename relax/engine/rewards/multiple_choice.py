# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import re


ANS_TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S)


def extract_answer(text: str) -> str | None:
    m = ANS_TAG.search(text)
    return m.group(1).strip() if m else None


def get_multiple_choice_reward(response, label):
    response = extract_answer(response)
    label_answer = extract_answer(label)
    label = label.strip() if label_answer is None else label_answer
    reward = 1.0 if response and response == label else 0.0
    return reward
