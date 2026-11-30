# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""DAPO GenRM Reward Model Implementation.

This module implements a reward model using GenRM (Generative Reward Model) for
DAPO-style math question answering tasks.
"""

import asyncio
import re
from typing import List

import httpx

from relax.engine.inference.routing import RoutingError
from relax.utils.genrm_client import ManagedGenRMClient, get_genrm_client, get_task_genrm_client
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

# In-context examples steering the judge to output only "1" or "0" and to
# tolerate common math notation differences (LaTeX vs plain, wrapped in prose).
DAPO_GENRM_ICE_EXAMPLES = """
[Question]: Find $FG^2$.
[Standard Answer]: 145
[Model_answer] : 145
Judgement: 1

[Question]: Simplify the fraction.
[Standard Answer]: 2/3
[Model_answer] : \\frac{2}{3}
Judgement: 1

[Question]: Compute the sum.
[Standard Answer]: 12
[Model_answer] : The sum is 12.
Judgement: 1

[Question]: Find $x$.
[Standard Answer]: 7
[Model_answer] : 8
Judgement: 0

[Question]: Compute the area.
[Standard Answer]: 145
[Model_answer] : \\sqrt{145}
Judgement: 0
"""

# GenRM prompt template for DAPO. `{ice_examples}` is inlined between the
# instruction and the actual query so few-shot demonstrations steer format.
DAPO_GENRM_PROMPT_TEMPLATE = """Below are two answers to a question. Question is [Question], [Standard Answer] is the standard answer to the question, and [Model_answer] is the answer extracted from a model's output to this question. Determine whether these two answers are consistent.
Note that [Model Answer] is consistent with [Standard Answer] whenever they are essentially the same. Different notations of the same value are consistent, e.g. '\\frac{{1}}{{2}}' and '0.5', or '145' and 'the answer is 145'.
If they are consistent, Judgement is 1; if they are different, Judgement is 0. Just output Judgement and don't output anything else.
{ice_examples}
[Question]: {question}
[Standard Answer]: {ground_truth}
[Model_answer] : {predict_str}
Judgement:"""


# Cap extracted answer length: prevents the actor from stuffing the answer
# slot with paragraphs to hack the judge into always agreeing.
MAX_ANSWER_LEN = 500

_ANSWER_LINE_RE = re.compile(r"Answer\s*:\s*(.+?)(?:\n|$)", re.IGNORECASE)


def _extract_boxed(text: str) -> str | None:
    # Bracket-balanced walk from the last `\boxed{` — handles nested braces.
    idx = text.rfind(r"\boxed{")
    if idx < 0:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
    return None


def _extract_answer(text: str) -> str | None:
    """Extract math answer: prefer last `\\boxed{...}`, else last `Answer:`
    line."""
    boxed = _extract_boxed(text)
    if boxed:
        return boxed
    matches = list(_ANSWER_LINE_RE.finditer(text))
    if matches:
        return matches[-1].group(1).strip()
    return None


def _format_messages(question: str, ground_truth: str, predict_str: str) -> List[dict]:
    prompt = DAPO_GENRM_PROMPT_TEMPLATE.format(
        ice_examples=DAPO_GENRM_ICE_EXAMPLES,
        question=question,
        ground_truth=ground_truth,
        predict_str=predict_str,
    )
    return [{"role": "user", "content": prompt}]


def _prepare_judge(sample) -> list[dict] | str:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    question = metadata.get("question", getattr(sample, "prompt", ""))
    ground_truth = metadata.get("label", getattr(sample, "label", ""))
    answer = _extract_answer(sample.response)
    if answer is None:
        return "answer_missing"
    if len(answer) > MAX_ANSWER_LEN:
        return "answer_too_long"
    return _format_messages(question, ground_truth, answer)


def _judge_result(response: str = "", *, error: str = "") -> dict:
    if error:
        return {"score": 0.0, "acc": 0, "pred": "", "judge_response": "", "format_error": error}
    prediction = response.strip().split("Judgement:")[-1].strip()
    head = prediction[:16]
    if "1" not in head and "0" not in head:
        logger.warning("GenRM response format unrecognized: %r", prediction)
    acc = int("1" in head)
    return {"score": float(acc), "acc": acc, "pred": prediction, "judge_response": response, "format_error": ""}


def _score_response(response: str | BaseException) -> dict:
    if isinstance(response, (httpx.HTTPError, RoutingError, asyncio.TimeoutError)):
        logger.error("GenRM judge call failed, degrading to score=0: %s", response)
        return _judge_result(error="judge_transient_error")
    if isinstance(response, BaseException):
        raise response
    return _judge_result(response)


async def async_compute_score_genrm(args, sample) -> dict:
    """Score a single valid answer through the configured GenRM."""
    messages = _prepare_judge(sample)
    if isinstance(messages, str):
        return _judge_result(error=messages)
    client = get_task_genrm_client(args) if getattr(args, "_genrm_managers", None) else get_genrm_client()
    try:
        response = await client.generate(messages)
    except (httpx.HTTPError, RoutingError, asyncio.TimeoutError) as exc:
        return _score_response(exc)
    return _score_response(response)


async def async_compute_scores_genrm(args, samples: list) -> list[dict]:
    """Submit the valid answers together through the managed GenRM owner."""
    prepared = [_prepare_judge(sample) for sample in samples]
    messages = [item for item in prepared if not isinstance(item, str)]
    client = get_task_genrm_client(args)
    assert isinstance(client, ManagedGenRMClient)
    try:
        responses = await client.generate_batch(messages)
    except (httpx.HTTPError, RoutingError, asyncio.TimeoutError) as exc:
        responses = [exc] * len(messages)
    results = iter(responses)
    return [
        _judge_result(error=item) if isinstance(item, str) else _score_response(next(results)) for item in prepared
    ]
