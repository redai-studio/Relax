# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""One six-attempt Wordle game per Relax Agentic session."""

import json
import os
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path


# Only the environment sees the target. Each GRPO group shares one target.
WORDS = """
apple beach bread brush chair cloud clock crane
dance dream dress earth field flame floor fruit
ghost glass grape grass green heart honey horse
house juice knife light lemon lunch magic mango
maple money month mouse night ocean olive onion
paint paper peach pearl piano pizza plant plate
queen radio river robot salad sauce sheep shirt
shoes smile snake space spoon sport stone storm
sugar table tiger toast train truck water wheel
world zebra angel arrow bacon brain brick camel
candy clown coral crown eagle fence globe hotel
jelly melon music nurse panda phone photo whale
""".split()
PROMPT = (
    "Play Wordle. Guess a secret common five-letter English word in at most six attempts. "
    "Call guess exactly once per turn. Feedback is positional: G = correct, Y = present elsewhere, "
    "X = absent or no copies left. Use the feedback to choose your next guess. "
    "Keep reasoning brief. Do not give a separate final answer."
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "guess",
            "description": "Submit one five-letter guess and receive feedback.",
            "parameters": {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]},
        },
    }
]


def feedback(target: str, word: str) -> str:
    marks = ["G" if a == b else "X" for a, b in zip(target, word, strict=True)]
    left = Counter(c for c, mark in zip(target, marks, strict=True) if mark == "X")
    for i, c in enumerate(word):
        if marks[i] == "X" and left[c]:
            marks[i] = "Y"
            left[c] -= 1
    return "".join(marks)


def complete(messages: list[dict], budget: int) -> dict:
    request = urllib.request.Request(
        os.environ["RELAX_BASE_URL"].rstrip("/") + "/v1/chat/completions",
        data=json.dumps(dict(model="model", messages=messages, tools=TOOLS, max_tokens=budget)).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['RELAX_SESSION_ID']}"},
    )
    # Relax owns the session timeout. Retrying here could fork a committed turn.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=None) as response:
        return json.load(response)


def play(messages: list[dict], target: str, budget: int) -> dict:
    history = []
    reward = 0
    for _ in range(6):
        response = complete(messages, budget)
        budget -= response["usage"]["completion_tokens"]
        choice = response["choices"][0]
        assistant = choice["message"]
        calls = assistant.get("tool_calls") or []
        if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
            break
        call = calls[0]
        function = call["function"]
        if function["name"] != "guess":
            break
        try:
            args = json.loads(function["arguments"])
        except (TypeError, json.JSONDecodeError):
            break
        if not isinstance(args, dict) or set(args) != {"word"}:
            break
        word = args["word"]
        if not isinstance(word, str) or not re.fullmatch("[A-Za-z]{5}", word):
            break
        word = word.lower()
        marks = feedback(target, word)
        history.append({"word": word, "marks": marks})
        reward = int(marks == "GGGGG")
        if reward or budget <= 0:
            break
        messages.append(assistant)
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": marks})
    return {"reward": reward, "metadata": {"wordle": history}}


if __name__ == "__main__":
    if sys.argv[1:] == ["--prepare"]:
        for target in WORDS:
            row = {"prompt": [{"role": "user", "content": PROMPT}], "metadata": {"target": target}}
            sys.stdout.write(json.dumps(row) + "\n")
    else:
        session = json.loads(Path(os.environ["RELAX_INPUT_JSON"]).read_text())
        result = play(session["messages"], session["metadata"]["target"], int(os.environ["WORDLE_TOKEN_BUDGET"]))
        output = Path(os.environ["RELAX_OUTPUT_JSON"])
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(output)
