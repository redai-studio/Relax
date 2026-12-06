# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Use the real Session proxy and a loopback model transport."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen

import pytest

from examples.claude_code_harbor.proxy import LocalModelProxy


@pytest.fixture
def model_replies():
    return []


@pytest.fixture
def proxy(model_replies):
    calls = []

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            message = (
                model_replies.pop(0) if model_replies else {"role": "assistant", "content": f"reply-{len(calls)}"}
            )
            payload = {
                "choices": [
                    {"message": message, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    backend = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    thread = threading.Thread(target=backend.serve_forever, daemon=True)
    thread.start()
    proxy = LocalModelProxy(f"http://127.0.0.1:{backend.server_port}", "test-session")
    proxy.start()
    try:
        yield proxy, calls
    finally:
        proxy.close()
        backend.shutdown()
        backend.server_close()
        thread.join(timeout=2)


def send(proxy, payload):
    request = Request(
        proxy.base_url + "/v1/messages",
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer test-session", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=5) as response:
        body = response.read().decode()
    events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
    assert any(event["type"] == "message_stop" for event in events), body
    assert not any(event["type"] == "error" for event in events), body
    return "".join(
        event["delta"]["text"]
        for event in events
        if event["type"] == "content_block_delta" and event["delta"]["type"] == "text_delta"
    )


def test_identical_retry_replays_response_and_preserves_next_turn(proxy):
    proxy, calls = proxy
    payload = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8}
    assert send(proxy, payload) == "reply-1"
    assert send(proxy, payload) == "reply-1"
    assert len(calls) == 1
    continuation = {
        "messages": [
            *payload["messages"],
            {"role": "assistant", "content": "reply-1"},
            {"role": "user", "content": "next"},
        ],
        "max_tokens": 8,
    }
    assert send(proxy, continuation) == "reply-2"
    assert len(calls) == 2
    exports = proxy.capture.export(1.0)
    assert len(exports) == 1
    assert exports[0]["messages"] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "reply-1"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "reply-2"},
    ]


def test_changed_generation_options_are_not_replayed_as_an_identical_request(proxy):
    proxy, calls = proxy
    payload = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8}
    assert send(proxy, payload) == "reply-1"
    assert send(proxy, {**payload, "max_tokens": 16}) == "reply-2"
    assert len(calls) == 2
    assert [call["max_tokens"] for call in calls] == [8, 16]
    assert len(proxy.capture.export(1.0)) == 2


@pytest.mark.parametrize("selected", [1, 2])
def test_continuation_extends_the_branch_the_client_selected(proxy, selected):
    proxy, calls = proxy
    prompt = {"role": "user", "content": "hello"}
    assert send(proxy, {"messages": [prompt], "max_tokens": 8}) == "reply-1"
    assert send(proxy, {"messages": [prompt], "max_tokens": 16}) == "reply-2"
    selected_reply = {"role": "assistant", "content": f"reply-{selected}"}
    continuation = {"messages": [prompt, selected_reply, {"role": "user", "content": "next"}], "max_tokens": 16}
    assert send(proxy, continuation) == "reply-3"
    assert calls[-1]["messages"] == continuation["messages"]
    exports = proxy.capture.export(1.0)
    assert len(exports) == 2
    by_name = {record["name"]: record for record in exports}
    assert by_name[f"context_{selected - 1}"]["messages"] == [
        *continuation["messages"],
        {"role": "assistant", "content": "reply-3"},
    ]
    assert by_name[f"context_{2 - selected}"]["messages"] == [
        prompt,
        {"role": "assistant", "content": f"reply-{3 - selected}"},
    ]
    # Agent Eval and final verifier reward consume the last exported record.
    assert exports[-1]["name"] == f"context_{selected - 1}"


def test_unknown_assistant_starts_a_branch_with_the_actual_client_history(proxy):
    proxy, calls = proxy
    prompt = {"role": "user", "content": "hello"}
    assert send(proxy, {"messages": [prompt], "max_tokens": 8}) == "reply-1"
    continuation = {
        "messages": [prompt, {"role": "assistant", "content": "external reply"}, {"role": "user", "content": "next"}],
        "max_tokens": 16,
    }
    assert send(proxy, continuation) == "reply-2"
    assert calls[-1]["messages"] == continuation["messages"]
    exports = proxy.capture.export(1.0)
    assert len(exports) == 2
    assert exports[0]["messages"] == [prompt, {"role": "assistant", "content": "reply-1"}]
    assert exports[1]["messages"] == [*continuation["messages"], {"role": "assistant", "content": "reply-2"}]


@pytest.mark.parametrize("selected", [1, 2])
def test_tool_continuation_matches_call_identity_and_canonical_arguments(proxy, model_replies, selected):
    proxy, calls = proxy
    prompt = {"role": "user", "content": "run a tool"}
    replies = [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": f"thinking-{index}",
            "tool_calls": [
                {
                    "id": f"call-{index}",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"right": 2.0, "left": 1}'},
                }
            ],
        }
        for index in (1, 2)
    ]
    model_replies.extend(replies)
    assert send(proxy, {"messages": [prompt], "max_tokens": 8}) == ""
    assert send(proxy, {"messages": [prompt], "max_tokens": 16}) == ""
    continuation = {
        "messages": [
            prompt,
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": f"thinking-{selected}"},
                    {
                        "type": "tool_use",
                        "id": f"call-{selected}",
                        "name": "lookup",
                        "input": {"left": 1.0, "right": 2},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": f"call-{selected}", "content": "result"},
                ],
            },
        ],
        "max_tokens": 16,
    }
    assert send(proxy, continuation) == "reply-3"
    expected = [
        prompt,
        replies[selected - 1],
        {"role": "tool", "tool_call_id": f"call-{selected}", "content": "result"},
        {"role": "assistant", "content": "reply-3"},
    ]
    assert calls[-1]["messages"] == expected[:-1]
    exports = proxy.capture.export(1.0)
    assert len(exports) == 2
    by_name = {record["name"]: record for record in exports}
    assert by_name[f"context_{selected - 1}"]["messages"] == expected
    assert by_name[f"context_{2 - selected}"]["messages"] == [prompt, replies[2 - selected]]
    assert exports[-1]["name"] == f"context_{selected - 1}"


@pytest.mark.parametrize("mismatch", ["id", "arguments"])
def test_unmatched_tool_call_preserves_client_history_as_a_new_branch(proxy, model_replies, mismatch):
    proxy, calls = proxy
    prompt = {"role": "user", "content": "run a tool"}
    model_replies.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "stored-call", "type": "function", "function": {"name": "lookup", "arguments": '{"x":1}'}}
            ],
        }
    )
    assert send(proxy, {"messages": [prompt], "max_tokens": 8}) == ""
    call_id = "different-call" if mismatch == "id" else "stored-call"
    value = 2 if mismatch == "arguments" else 1
    continuation = {
        "messages": [
            prompt,
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": call_id, "name": "lookup", "input": {"x": value}}],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": "result"}]},
        ],
        "max_tokens": 16,
    }
    assert send(proxy, continuation) == "reply-2"
    actual = calls[-1]["messages"]
    assert actual[1]["tool_calls"][0]["id"] == call_id
    assert json.loads(actual[1]["tool_calls"][0]["function"]["arguments"]) == {"x": value}
    assert actual[2] == {"role": "tool", "tool_call_id": call_id, "content": "result"}
    exports = proxy.capture.export(1.0)
    assert len(exports) == 2
    assert exports[-1]["messages"] == [*actual, {"role": "assistant", "content": "reply-2"}]


def test_continuation_preserves_all_intermediate_client_turns(proxy):
    proxy, calls = proxy
    prompt = {"role": "user", "content": "hello"}
    assert send(proxy, {"messages": [prompt], "max_tokens": 8}) == "reply-1"
    continuation = {
        "messages": [
            prompt,
            {"role": "assistant", "content": "reply-1"},
            {"role": "user", "content": "another question"},
            {"role": "assistant", "content": "client supplied reply"},
            {"role": "user", "content": "next"},
        ],
        "max_tokens": 16,
    }
    assert send(proxy, continuation) == "reply-2"
    assert calls[-1]["messages"] == continuation["messages"]
    exports = proxy.capture.export(1.0)
    assert len(exports) == 1
    assert exports[0]["messages"] == [*continuation["messages"], {"role": "assistant", "content": "reply-2"}]


def test_deepest_matching_history_wins_over_a_later_short_branch(proxy, model_replies):
    proxy, calls = proxy
    prompt = {"role": "user", "content": "hello"}
    model_replies.extend({"role": "assistant", "content": text} for text in ("A", "B", "A", "C"))
    assert send(proxy, {"messages": [prompt], "max_tokens": 8}) == "A"
    first_turn = [prompt, {"role": "assistant", "content": "A"}, {"role": "user", "content": "next"}]
    assert send(proxy, {"messages": first_turn, "max_tokens": 8}) == "B"
    assert send(proxy, {"messages": [prompt], "max_tokens": 16}) == "A"
    final_turn = [*first_turn, {"role": "assistant", "content": "B"}, {"role": "user", "content": "last"}]
    assert send(proxy, {"messages": final_turn, "max_tokens": 16}) == "C"
    assert calls[-1]["messages"] == final_turn
    exports = proxy.capture.export(1.0)
    assert len(exports) == 2
    by_name = {record["name"]: record for record in exports}
    assert by_name["context_0"]["messages"] == [*final_turn, {"role": "assistant", "content": "C"}]
    assert by_name["context_1"]["messages"] == [prompt, {"role": "assistant", "content": "A"}]
    assert (
        sum(message == {"role": "assistant", "content": "B"} for record in exports for message in record["messages"])
        == 1
    )
    assert exports[-1]["name"] == "context_0"
