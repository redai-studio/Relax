# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Wordle game rules and the Agentic session boundary."""

import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from itertools import product
from threading import Thread

import pytest

from examples.wordle_agentic import agent
from relax.agentic.runner.ipc import SessionOutput
from relax.agentic.session.state import check_messages, normalize_tools


def test_wordle_only_wins_get_the_speed_bonus():
    # Keep the scoring contract testable without the optional game dependencies.
    for guesses in range(1, 7):
        win = agent.grpo_reward(True, guesses, best_greens=5, invalid_moves=0)
        assert win == pytest.approx(1 + (6 - guesses) / 12)
        assert agent.grpo_reward(False, guesses, best_greens=3, invalid_moves=1) == pytest.approx(0.2)
    assert agent.grpo_reward(False, 0, best_greens=0, invalid_moves=2) == pytest.approx(-0.2)


@pytest.fixture(scope="module")
def arena():
    pytest.importorskip("textarena")
    import nltk

    try:
        nltk.data.find("corpora/words")
        nltk.data.find("taggers/averaged_perceptron_tagger_eng")
    except LookupError:
        pytest.skip("See examples/wordle_agentic/README.md for the two offline NLTK resources")
    return agent.make_game()


@pytest.fixture
def game(arena):
    # Reset the candidate pool between tests. Real sessions each own a fresh process.
    targets = arena.word_list.copy()
    yield arena
    arena.word_list[:] = targets


def test_wordle_target_file_keeps_the_answer_out_of_the_prompt(tmp_path, arena):
    words = tmp_path / "words.txt"
    words.write_text("SLATE\ncrane\n")
    output = subprocess.check_output(
        [sys.executable, agent.__file__, "--prepare"],
        env={**os.environ, "WORDLE_WORDS_FILE": str(words)},
        text=True,
        timeout=30,
    )
    first, second = map(json.loads, output.splitlines())
    assert first["prompt"] == second["prompt"]
    assert [first["metadata"]["target"], second["metadata"]["target"]] == ["slate", "crane"]


@pytest.mark.parametrize("words", [[], ["crane", "CRANE"], ["crane", "stones"], ["naïve"], ["apple", "zzzzz"]])
def test_wordle_rejects_invalid_targets_before_writing_any_prompts(words, capsys, game):
    with pytest.raises(ValueError):
        agent.prepare(game, words)
    assert not capsys.readouterr().out


def test_wordle_textarena_targets_and_letter_counts(game, capsys):
    agent.prepare(game, game.word_list)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    targets = [row["metadata"]["target"] for row in rows]
    assert all(row["prompt"] == rows[0]["prompt"] for row in rows)
    assert len(targets) == len(set(targets)) == 156
    for target, word in product(targets, repeat=2):
        game.word_list[:] = [target]
        game.reset(num_players=1)
        game.step(action=word)
        ((_, marks),) = game.state.game_state["guess_history"]
        for a, b, mark in zip(target, word, marks, strict=True):
            assert (mark == "G") == (a == b)
        for letter in set(word):
            hits = [mark for c, mark in zip(word, marks, strict=True) if c == letter]
            assert hits.count("G") + hits.count("Y") == min(target.count(letter), word.count(letter))


def completion(word, finish="tool_calls", call_id="call_1"):
    call = {"id": call_id, "type": "function", "function": {"name": "guess", "arguments": json.dumps({"word": word})}}
    msg = {"role": "assistant", "content": "", "reasoning_content": "test", "tool_calls": [call]}
    return {"choices": [{"message": msg, "finish_reason": finish}], "usage": {"completion_tokens": 17}}


@pytest.mark.parametrize("fail_second_request", [False, True])
def test_wordle_session_preserves_history_and_never_scores_a_transport_error(tmp_path, fail_second_request, arena):
    requests = []
    replies = [completion("SLATE", call_id="first"), completion("crane", call_id="second")]

    class ChatHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), body))
            if fail_second_request and len(requests) == 2:
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(replies[len(requests) - 1]).encode())

    prompt = [{"role": "user", "content": agent.PROMPT}]
    source, result = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps({"messages": prompt, "metadata": {"target": "crane"}}))
    with HTTPServer(("127.0.0.1", 0), ChatHandler) as server:
        env = dict(
            os.environ,
            RELAX_INPUT_JSON=str(source),
            RELAX_OUTPUT_JSON=str(result),
            RELAX_BASE_URL=f"http://127.0.0.1:{server.server_port}/session/",
            RELAX_SESSION_ID="example-session",
            WORDLE_TOKEN_BUDGET="100",
        )
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            run = subprocess.run([sys.executable, agent.__file__], cwd=tmp_path, env=env, timeout=30)
        finally:
            server.shutdown()
            thread.join()

    assert len(requests) == 2
    for path, auth, body in requests:
        assert path == "/session/v1/chat/completions"
        assert auth == "Bearer example-session"
        assert "crane" not in json.dumps(body).lower()
        assert "metadata" not in body
        (tool,) = normalize_tools(body["tools"])
        assert tool["function"]["name"] == "guess"
    first, second = requests[0][2], requests[1][2]
    assert (first["max_tokens"], second["max_tokens"]) == (100, 83)
    assert first["messages"] == prompt
    assert second["messages"][:-1] == prompt + [replies[0]["choices"][0]["message"]]
    feedback = check_messages(second["messages"])[-1]
    assert feedback["role"] == "tool" and feedback["tool_call_id"] == "first"
    assert "X X G X G" in feedback["content"]
    assert "5 guesses left" in feedback["content"]
    assert "You are Playing Wordle" not in feedback["content"]
    if fail_second_request:
        assert run.returncode != 0
        assert not result.exists()
        return
    run.check_returncode()
    output = SessionOutput.from_payload(json.loads(result.read_text()))
    assert output.reward == pytest.approx(4 / 3)
    assert output.metadata["env_reward"] == 1
    assert output.metadata["won"] == 1
    assert output.metadata["legal_guesses"] == 2
    assert output.metadata["outcome"] == "solved"
    assert output.metadata["wordle"] == [{"word": "slate", "marks": "XXGXG"}, {"word": "crane", "marks": "GGGGG"}]


def play_guesses(monkeypatch, game, words, budget=4096):
    replies = iter(completion(word, call_id=f"call_{i}") for i, word in enumerate(words))
    monkeypatch.setattr(agent, "complete", lambda *_: next(replies))
    return agent.play(game, [], "apple", budget)


def test_wordle_loss_uses_best_greens_but_records_last_guess_score(game, monkeypatch):
    # "ample" has four greens. "bread" has only two yellows. A seventh guess must never run.
    result = play_guesses(monkeypatch, game, ["ample", "slate", "crane", "brink", "table", "bread", "apple"])
    assert result["reward"] == pytest.approx(0.4)
    assert result["metadata"]["env_reward"] == pytest.approx(0.2)
    assert result["metadata"]["outcome"] == "out_of_guesses"
    assert result["metadata"]["won"] == 0
    assert len(result["metadata"]["wordle"]) == 6


def test_wordle_six_legal_guesses_can_take_twelve_submissions(game, monkeypatch):
    words = ["ample", "slate", "crane", "brink", "table", "apple"]
    result = play_guesses(monkeypatch, game, [guess for w in words for guess in ("zzzzz", w)])
    assert result["metadata"]["outcome"] == "solved"
    assert result["metadata"]["env_reward"] == 1
    assert result["metadata"]["invalid_moves"] == 6
    assert result["metadata"]["legal_guesses"] == 6
    assert result["reward"] == pytest.approx(0.4)


def test_wordle_repeated_guess_and_terminal_invalid_move_both_cost_points(game, monkeypatch):
    result = play_guesses(monkeypatch, game, ["poppy", "poppy", "stones", "apple"])
    assert result["metadata"]["wordle"][0]["marks"] == "YXGXX"
    assert result["metadata"]["outcome"] == "invalid_moves"
    assert result["metadata"]["invalid_moves"] == 2
    assert result["metadata"]["env_reward"] == pytest.approx(0.3)
    assert result["reward"] == pytest.approx(-0.1)


def test_wordle_truncation_keeps_partial_credit_without_executing_incomplete_call(game, monkeypatch):
    replies = iter([completion("ample"), completion("apple", "length")])
    monkeypatch.setattr(agent, "complete", lambda *_: next(replies))
    result = agent.play(game, [], "apple", 100)
    assert result["metadata"]["outcome"] == "truncated"
    assert result["metadata"]["env_reward"] == 0
    assert result["reward"] == pytest.approx(0.4)
    assert len(result["metadata"]["wordle"]) == 1


@pytest.mark.parametrize("word", ["stones", "cran!", "zzzzz"])
def test_wordle_first_invalid_word_is_a_warning_not_a_legal_guess(game, monkeypatch, word):
    result = play_guesses(monkeypatch, game, [word, "apple"])
    assert result["metadata"]["invalid_moves"] == 1
    assert result["metadata"]["outcome"] == "solved"
    assert result["reward"] == pytest.approx(1 + 5 / 12 - 0.1)


def test_wordle_plain_text_cannot_bypass_the_tool(monkeypatch, game):
    reply = completion("crane", "stop")
    reply["choices"][0]["message"] = {"role": "assistant", "content": "crane"}
    monkeypatch.setattr(agent, "complete", lambda *_: reply)
    assert agent.play(game, [], "crane", 100)["reward"] == 0


@pytest.mark.parametrize(
    "override",
    [
        {"id": ""},
        {"function": {"name": "guess", "arguments": '{"word":12345}'}},
        {"type": "other"},
        {"function": {"name": "other", "arguments": '{"word":"crane"}'}},
        {"function": {"name": "guess", "arguments": "{"}},
        {"function": {"name": "guess", "arguments": '{"word":"slate","word":"crane"}'}},
        {"function": {"name": "guess", "arguments": '{"word":"crane", "extra":"value"}'}},
    ],
)
def test_wordle_malformed_tool_is_never_executed(override):
    reply = completion("crane")
    reply["choices"][0]["message"]["tool_calls"][0].update(override)
    assert agent.parse_guess(reply["choices"][0]) is None


def test_budget_exhaustion_stops_before_another_turn(monkeypatch, game):
    replies = iter([completion("plane")])
    monkeypatch.setattr(agent, "complete", lambda *_: next(replies))
    result = agent.play(game, [], "crane", 17)
    assert result["reward"] == pytest.approx(0.3)
    assert result["metadata"]["env_reward"] == 0
    assert result["metadata"]["outcome"] == "out_of_tokens"


def test_wordle_win_on_last_token_but_never_over_budget(monkeypatch, game):
    monkeypatch.setattr(agent, "complete", lambda *_: completion("crane"))
    assert agent.play(game, [], "crane", 17)["reward"] == pytest.approx(1 + 5 / 12)
    with pytest.raises(ValueError, match="budget"):
        agent.play(game, [], "crane", 16)


def test_multiple_guesses_in_one_turn_cannot_win(monkeypatch, game):
    reply = completion("crane")
    calls = reply["choices"][0]["message"]["tool_calls"]
    calls.append({**calls[0], "id": "call_2"})
    monkeypatch.setattr(agent, "complete", lambda *_: reply)
    assert agent.play(game, [], "crane", 100)["reward"] == 0
