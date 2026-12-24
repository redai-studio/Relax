# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Wordle scoring and tool-history contracts.

Only model responses are stubbed.
"""

import json

import pytest

from examples.wordle_agentic import agent


def test_feedback_reserves_exact_matches_before_assigning_yellows():
    assert agent.feedback("apple", "allee") == "GYXXG"
    assert agent.feedback("apple", "poppy") == "YXGXX"


def completion(word, finish="tool_calls"):
    call = {"id": "call_1", "type": "function", "function": {"name": "guess", "arguments": json.dumps({"word": word})}}
    msg = {"role": "assistant", "content": "", "reasoning_content": "test", "tool_calls": [call]}
    return {"choices": [{"message": msg, "finish_reason": finish}], "usage": {"completion_tokens": 17}}


def test_game_preserves_tool_history_and_total_budget(monkeypatch):
    first = completion("SLATE")

    def request(messages, budget):
        if len(messages) == 1:
            return first
        assert budget == 83
        assert messages[1] == first["choices"][0]["message"]
        assert messages[2] == {"role": "tool", "content": "XXGXG", "tool_call_id": "call_1"}
        return completion("crane")

    monkeypatch.setattr(agent, "complete", request)
    result = agent.play([{"role": "user", "content": agent.PROMPT}], "crane", 100)
    assert result["reward"] == 1
    assert len(result["metadata"]["wordle"]) == 2


@pytest.mark.parametrize(("wrong", "reward"), [(5, 1), (6, 0)])
def test_only_six_guesses(monkeypatch, wrong, reward):
    replies = iter([completion("plane")] * wrong + [completion("crane")])
    monkeypatch.setattr(agent, "complete", lambda *_: next(replies))
    result = agent.play([], "crane", 200)
    assert result["reward"] == reward
    assert len(result["metadata"]["wordle"]) == 6


@pytest.mark.parametrize("reply", [completion("crane", "length"), completion("crane!"), completion(12345)])
def test_invalid_or_incomplete_call_cannot_win(monkeypatch, reply):
    monkeypatch.setattr(agent, "complete", lambda *_: reply)
    assert agent.play([], "crane", 100)["reward"] == 0


def test_budget_exhaustion_stops_before_another_turn(monkeypatch):
    replies = iter([completion("plane")])
    monkeypatch.setattr(agent, "complete", lambda *_: next(replies))
    assert agent.play([], "crane", 17)["reward"] == 0


def test_multiple_guesses_in_one_turn_cannot_win(monkeypatch):
    reply = completion("crane")
    calls = reply["choices"][0]["message"]["tool_calls"]
    calls.append({**calls[0], "id": "call_2"})
    monkeypatch.setattr(agent, "complete", lambda *_: reply)
    assert agent.play([], "crane", 100)["reward"] == 0
