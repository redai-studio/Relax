# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Relax adapter for TextArena Wordle-v0 with the OpenEnv GRPO reward."""

import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from unittest.mock import patch


PROMPT = (
    "Play Wordle. Guess a secret five-letter English word in six legal guesses. "
    "Call guess exactly once per turn and never repeat a word. Two consecutive invalid moves end the game. "
    "Feedback is positional: G = correct, Y = present elsewhere, X = absent or no copies left. "
    "Use the feedback to choose your next guess. Keep reasoning brief. Do not give a separate final answer."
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


def make_game():
    import nltk
    import textarena as ta

    # TextArena 0.7.4 calls nltk.download("words") even with the corpus installed.
    # Resolve it locally during construction so workers never race to download it.
    nltk.data.find("taggers/averaged_perceptron_tagger_eng")
    nltk.data.find("corpora/words")
    with patch.object(nltk, "download", lambda name: nltk.data.find(f"corpora/{name}")):
        return ta.make(env_id="Wordle-v0")


def prepare(env, words: list[str]) -> None:
    if not words or any(not re.fullmatch("[A-Za-z]{5}", word) for word in words):
        raise ValueError("Expected one five-letter ASCII target per line")
    targets = [word.lower() for word in words]
    if len(set(targets)) != len(targets):
        raise ValueError("Duplicate Wordle target")
    for target in targets:
        if not env.dictionary.is_english_word(target):
            raise ValueError(f"TextArena would reject target {target!r}")
    for target in targets:
        row = {"prompt": [{"role": "user", "content": PROMPT}], "metadata": {"target": target}}
        sys.stdout.write(json.dumps(row) + "\n")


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
    if key != "word" or not isinstance(word, str):
        return None
    return call_id, word


def grpo_reward(won: bool, guesses: int, best_greens: int, invalid_moves: int) -> float:
    # https://github.com/openenv/OpenEnv/blob/049da18e34a924cd2a6c1b5a079c4221a087e2b3/examples/wordle/grpo.py#L49-L61
    score = 1.0 + 0.5 * (1 - guesses / 6) if won else 0.1 * best_greens
    return score - 0.1 * invalid_moves


def play(env, messages: list[dict], target: str, budget: int) -> dict:
    if budget <= 0:
        raise ValueError("WORDLE_TOKEN_BUDGET must be positive")
    # One process per game. Restrict the reset draw for this GRPO group, never the guess dictionary.
    env.word_list[:] = [target]
    env.reset(num_players=1)
    _, observation = env.get_observation()
    guesses = env.state.game_state["guess_history"]
    history = []
    invalid_moves = 0
    env_reward = 0.0
    outcome = "submission_limit"
    for _ in range(12):  # One warning and one legal guess per attempt.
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
        before = len(guesses)
        done, _ = env.step(action=word)
        invalid = len(guesses) == before
        invalid_moves += int(invalid)
        if invalid:
            history.append({"word": word, "marks": None})
        else:
            accepted, marks = guesses[-1]
            history.append({"word": accepted, "marks": "".join(marks)})
        if done:
            rewards, _ = env.close()
            env_reward = float(rewards[0])
            if invalid:
                outcome = "invalid_moves"
            else:
                outcome = "solved" if env_reward == 1 else "out_of_guesses"
            break
        if budget == 0:
            outcome = "out_of_tokens"
            break

        # Wordle-v0 returns cumulative observations. Only send the new feedback.
        _, current = env.get_observation()
        messages.append(choice["message"])
        messages.append({"role": "tool", "tool_call_id": call_id, "content": current[len(observation) :]})
        observation = current

    won = outcome == "solved"
    best_greens = max((marks.count("G") for _, marks in guesses), default=0)
    return {
        "reward": grpo_reward(won, len(guesses), best_greens, invalid_moves),
        "metadata": {
            "wordle": history,
            "outcome": outcome,
            "env_reward": env_reward,
            "won": int(won),
            "legal_guesses": len(guesses),
            "best_greens": best_greens,
            "invalid_moves": invalid_moves,
        },
    }


if __name__ == "__main__":
    game = make_game()
    if sys.argv[1:] == ["--prepare"]:
        path = os.getenv("WORDLE_WORDS_FILE")
        prepare(game, Path(path).read_text(encoding="utf-8").splitlines() if path else game.word_list)
    else:
        session = json.loads(Path(os.environ["RELAX_INPUT_JSON"]).read_text())
        result = play(game, session["messages"], session["metadata"]["target"], int(os.environ["WORDLE_TOKEN_BUDGET"]))
        output = Path(os.environ["RELAX_OUTPUT_JSON"])
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(output)
