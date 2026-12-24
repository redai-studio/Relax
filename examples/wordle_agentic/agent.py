# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A standalone word-guessing task written for Relax. See README.md for the OpenEnv reference."""

import json
import os
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path


# Small example targets for a smoke run. No official game dictionary is bundled.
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
            "parameters": {
                "type": "object",
                "properties": {"word": {"type": "string", "pattern": "^[A-Za-z]{5}$"}},
                "required": ["word"],
                "additionalProperties": False,
            },
        },
    }
]


def prepare(words: list[str]) -> None:
    if not words or any(not re.fullmatch("[A-Za-z]{5}", word) for word in words):
        raise ValueError("Expected one five-letter ASCII target per line")
    targets = [word.lower() for word in words]
    if len(set(targets)) != len(targets):
        raise ValueError("Duplicate Wordle target")
    for target in targets:
        row = {"prompt": [{"role": "user", "content": PROMPT}], "metadata": {"target": target}}
        sys.stdout.write(json.dumps(row) + "\n")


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


def parse_guess(choice: dict) -> tuple[str, str] | None:
    calls = choice["message"].get("tool_calls")
    if choice["finish_reason"] != "tool_calls" or not isinstance(calls, list) or len(calls) != 1:
        return None
    call = calls[0]
    if not isinstance(call, dict) or call.get("type") != "function":
        return None
    call_id = call.get("id")
    function = call.get("function")
    if not isinstance(call_id, str) or not call_id:
        return None
    if not isinstance(function, dict) or function.get("name") != "guess":
        return None
    try:
        # Preserve duplicate keys. A second "word" must not overwrite the first guess.
        args = json.loads(function.get("arguments"), object_pairs_hook=tuple)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(args, tuple) or len(args) != 1:
        return None
    key, word = args[0]
    if key != "word" or not isinstance(word, str) or not re.fullmatch("[A-Za-z]{5}", word):
        return None
    return call_id, word.lower()


def play(messages: list[dict], target: str, budget: int) -> dict:
    if budget <= 0:
        raise ValueError("WORDLE_TOKEN_BUDGET must be positive")
    history = []
    outcome = "out_of_guesses"
    for _ in range(6):
        response = complete(messages, budget)
        budget -= response["usage"]["completion_tokens"]
        if budget < 0:
            raise ValueError("Server exceeded the requested generation budget")
        choice = response["choices"][0]
        guess = parse_guess(choice)
        if guess is None:
            outcome = "truncated" if choice["finish_reason"] == "length" else "invalid_call"
            break
        call_id, word = guess
        marks = feedback(target, word)
        history.append({"word": word, "marks": marks})
        if word == target:
            outcome = "solved"
            break
        if budget == 0:
            outcome = "out_of_tokens"
            break
        messages.append(choice["message"])
        messages.append({"role": "tool", "tool_call_id": call_id, "content": marks})
    return {"reward": int(outcome == "solved"), "metadata": {"wordle": history, "outcome": outcome}}


if __name__ == "__main__":
    if sys.argv[1:] == ["--prepare"]:
        path = os.getenv("WORDLE_WORDS_FILE")
        prepare(Path(path).read_text(encoding="utf-8").splitlines() if path else WORDS)
    else:
        session = json.loads(Path(os.environ["RELAX_INPUT_JSON"]).read_text())
        result = play(session["messages"], session["metadata"]["target"], int(os.environ["WORDLE_TOKEN_BUDGET"]))
        output = Path(os.environ["RELAX_OUTPUT_JSON"])
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(output)
