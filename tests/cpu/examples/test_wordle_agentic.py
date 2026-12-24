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


def test_wordle_target_file_keeps_the_answer_out_of_the_prompt(tmp_path):
    words = tmp_path / "words.txt"
    words.write_text("SLATE\ncrane\n")
    output = subprocess.check_output(
        [sys.executable, agent.__file__, "--prepare"],
        env={**os.environ, "WORDLE_WORDS_FILE": str(words)},
        text=True,
        timeout=10,
    )
    first, second = map(json.loads, output.splitlines())
    assert first["prompt"] == second["prompt"]
    assert [first["metadata"]["target"], second["metadata"]["target"]] == ["slate", "crane"]


@pytest.mark.parametrize("words", [[], ["crane", "CRANE"], ["crane", "stones"], ["naïve"]])
def test_wordle_rejects_invalid_targets_before_writing_any_prompts(words, capsys):
    with pytest.raises(ValueError):
        agent.prepare(words)
    assert not capsys.readouterr().out


def test_feedback_reserves_exact_matches_before_assigning_yellows():
    assert agent.feedback("apple", "allee") == "GYXXG"
    assert agent.feedback("apple", "poppy") == "YXGXX"


def test_wordle_feedback_conserves_letter_counts():
    for target, word in product(agent.WORDS, repeat=2):
        marks = agent.feedback(target, word)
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
def test_wordle_session_preserves_history_and_never_scores_a_transport_error(tmp_path, fail_second_request):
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
            run = subprocess.run([sys.executable, agent.__file__], cwd=tmp_path, env=env, timeout=10)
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
    assert second["messages"] == prompt + [
        replies[0]["choices"][0]["message"],
        {"role": "tool", "content": "XXGXG", "tool_call_id": "first"},
    ]
    assert check_messages(second["messages"])[-1]["tool_call_id"] == "first"
    if fail_second_request:
        assert run.returncode != 0
        assert not result.exists()
        return
    run.check_returncode()
    output = SessionOutput.from_payload(json.loads(result.read_text()))
    assert output.reward == 1
    assert output.metadata["outcome"] == "solved"
    assert output.metadata["wordle"] == [{"word": "slate", "marks": "XXGXG"}, {"word": "crane", "marks": "GGGGG"}]


@pytest.mark.parametrize(("wrong", "reward"), [(5, 1), (6, 0)])
def test_only_six_guesses(monkeypatch, wrong, reward):
    replies = iter([completion("plane")] * wrong + [completion("crane")])
    monkeypatch.setattr(agent, "complete", lambda *_: next(replies))
    result = agent.play([], "crane", 200)
    assert result["reward"] == reward
    assert len(result["metadata"]["wordle"]) == 6
    assert result["metadata"]["outcome"] == ("solved" if reward else "out_of_guesses")


@pytest.mark.parametrize(
    ("reply", "outcome"),
    [
        (completion("crane", "length"), "truncated"),
        (completion("stones"), "invalid_call"),
        (completion("cran!"), "invalid_call"),
        (completion(12345), "invalid_call"),
    ],
)
def test_invalid_or_incomplete_call_cannot_win(monkeypatch, reply, outcome):
    monkeypatch.setattr(agent, "complete", lambda *_: reply)
    result = agent.play([], "crane", 100)
    assert result == {"reward": 0, "metadata": {"wordle": [], "outcome": outcome}}


def test_wordle_plain_text_cannot_bypass_the_tool(monkeypatch):
    reply = completion("crane", "stop")
    reply["choices"][0]["message"] = {"role": "assistant", "content": "crane"}
    monkeypatch.setattr(agent, "complete", lambda *_: reply)
    assert agent.play([], "crane", 100)["reward"] == 0


@pytest.mark.parametrize(
    "override",
    [
        {"id": ""},
        {"type": "other"},
        {"function": {"name": "other", "arguments": '{"word":"crane"}'}},
        {"function": {"name": "guess", "arguments": "{"}},
        {"function": {"name": "guess", "arguments": '{"word":"slate","word":"crane"}'}},
        {"function": {"name": "guess", "arguments": '{"word":"crane", "extra":"value"}'}},
    ],
)
def test_wordle_malformed_tool_is_never_executed(monkeypatch, override):
    reply = completion("crane")
    reply["choices"][0]["message"]["tool_calls"][0].update(override)
    monkeypatch.setattr(agent, "complete", lambda *_: reply)
    result = agent.play([], "crane", 100)
    assert result == {"reward": 0, "metadata": {"wordle": [], "outcome": "invalid_call"}}


def test_budget_exhaustion_stops_before_another_turn(monkeypatch):
    replies = iter([completion("plane")])
    monkeypatch.setattr(agent, "complete", lambda *_: next(replies))
    result = agent.play([], "crane", 17)
    assert result["reward"] == 0
    assert result["metadata"]["outcome"] == "out_of_tokens"


def test_wordle_win_on_last_token_but_never_over_budget(monkeypatch):
    monkeypatch.setattr(agent, "complete", lambda *_: completion("crane"))
    assert agent.play([], "crane", 17)["reward"] == 1
    with pytest.raises(ValueError, match="budget"):
        agent.play([], "crane", 16)


def test_multiple_guesses_in_one_turn_cannot_win(monkeypatch):
    reply = completion("crane")
    calls = reply["choices"][0]["message"]["tool_calls"]
    calls.append({**calls[0], "id": "call_2"})
    monkeypatch.setattr(agent, "complete", lambda *_: reply)
    assert agent.play([], "crane", 100)["reward"] == 0
