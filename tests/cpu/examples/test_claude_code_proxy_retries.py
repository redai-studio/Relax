# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Use the real Session proxy and a loopback model transport."""

import copy
import json
import threading
from contextlib import ExitStack
from functools import partialmethod
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen

import pytest

from examples.claude_code_harbor import proxy as proxy_module
from examples.claude_code_harbor.proxy import LocalModelProxy


@pytest.fixture
def model_replies():
    return []


def _stop_server(server: ThreadingHTTPServer, thread: threading.Thread) -> None:
    if thread.is_alive():
        server.shutdown()
        thread.join(timeout=2)


def _close_proxy(proxy: LocalModelProxy) -> None:
    try:
        proxy.close()
    except Exception:
        # close() can fail before stopping the proxy's HTTP server.
        with proxy._server:
            _stop_server(proxy._server, proxy._thread)
        raise


@pytest.fixture
def proxy(model_replies, monkeypatch):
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

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as backend, ExitStack() as cleanup:
        # Both threads capture serve_forever at construction.
        with monkeypatch.context() as patch:
            serve = partialmethod(ThreadingHTTPServer.serve_forever, poll_interval=0.01)
            patch.setattr(ThreadingHTTPServer, "serve_forever", serve)
            thread = threading.Thread(target=backend.serve_forever, daemon=True)
            proxy = LocalModelProxy(f"http://127.0.0.1:{backend.server_port}", "test-session")

        cleanup.callback(_stop_server, backend, thread)
        cleanup.callback(_close_proxy, proxy)
        thread.start()
        proxy.start()
        yield proxy, calls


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


def _fragmented_exchange(proxy, model_replies, *, mutation=None, tail=None):
    proxy, calls = proxy
    prompt = {"role": "user", "content": "inspect both tools"}
    reply = {
        "role": "assistant",
        "content": "Ready.",
        "reasoning_content": "Inspect carefully.",
        "tool_calls": [
            {
                "id": f"call-{i}",
                "type": "function",
                "function": {"name": f"lookup{i}", "arguments": '{"right":2,"left":1}'},
            }
            for i in (1, 2)
        ],
    }
    model_replies.append(copy.deepcopy(reply))
    assert send(proxy, {"messages": [prompt], "max_tokens": 8}) == "Ready."
    fragments = [
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "Inspect carefully."}]},
        {"role": "assistant", "content": "Re"},
        {"role": "assistant", "content": [{"type": "text", "text": "ady."}]},
        *[
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": f"call-{i}", "name": f"lookup{i}", "input": {"left": 1.0, "right": 2}}
                ],
            }
            for i in (1, 2)
        ],
    ]
    if mutation:
        mutation(fragments)
    results = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": f"call-{i}", "content": f"result-{i}"} for i in (1, 2)],
    }
    payload = {"messages": [prompt, *fragments, *(tail or []), results], "max_tokens": 16}
    assert send(proxy, payload) == "reply-2"
    return proxy, calls, prompt, reply, payload


def test_proxy_capture_split_reply_continues_one_capture_without_losing_blocks(proxy, model_replies):
    proxy, calls, prompt, reply, payload = _fragmented_exchange(proxy, model_replies)
    expected = [
        prompt,
        reply,
        *[{"role": "tool", "tool_call_id": f"call-{i}", "content": f"result-{i}"} for i in (1, 2)],
    ]
    assert calls[-1]["messages"] == expected
    records = proxy.capture.export(1.0)
    assert len(records) == 1
    assert records[0]["messages"] == [*expected, {"role": "assistant", "content": "reply-2"}]
    # The exact raw retry must replay without adding a model request or another row.
    assert send(proxy, payload) == "reply-2"
    assert len(calls) == 2
    assert proxy.capture.export(1.0) == records


def test_proxy_capture_split_reply_preserves_subsequent_external_assistant_turn(proxy, model_replies):
    tail = [{"role": "assistant", "content": "client supplied follow-up"}]
    proxy, calls, prompt, reply, _ = _fragmented_exchange(proxy, model_replies, tail=tail)
    assert calls[-1]["messages"][:3] == [prompt, reply, *tail]
    assert len(proxy.capture.export(1.0)) == 1


@pytest.mark.parametrize("mismatch", ["text", "thinking", "tool_id", "tool_name", "arguments", "order", "whitespace"])
def test_proxy_capture_different_split_reply_preserves_the_actual_client_branch(proxy, model_replies, mismatch):
    def change(fragments):
        if mismatch == "text":
            fragments[1]["content"] = "Changed"
        elif mismatch == "thinking":
            fragments[0]["content"][0]["thinking"] = "Changed reasoning."
        elif mismatch == "whitespace":
            fragments[1]["content"] = " Re"
        elif mismatch == "order":
            fragments[3], fragments[4] = fragments[4], fragments[3]
        else:
            call = fragments[3]["content"][0]
            if mismatch == "tool_id":
                call["id"] = "changed-id"
            elif mismatch == "tool_name":
                call["name"] = "changed-name"
            else:
                call["input"]["left"] = 9

    proxy, calls, prompt, reply, payload = _fragmented_exchange(proxy, model_replies, mutation=change)
    assert calls[-1]["messages"] == proxy_module._chat_messages(payload["messages"])
    records = proxy.capture.export(1.0)
    assert len(records) == 2
    assert records[0]["messages"] == [prompt, reply]
    assert records[-1]["messages"] == [*calls[-1]["messages"], {"role": "assistant", "content": "reply-2"}]


@pytest.mark.parametrize("whitespace_only", [False, True], ids=["visible-text", "dropped-whitespace"])
def test_proxy_capture_twenty_four_fragmented_tool_turns_export_one_complete_record(
    proxy, model_replies, whitespace_only
):
    proxy, calls = proxy
    history = [{"role": "user", "content": "continue inspecting"}]
    expected = [history[0]]
    for turn in range(24):
        text = "\n\n" if whitespace_only else f"Step {turn}."
        reply = {
            "role": "assistant",
            "content": text,
            "reasoning_content": f"Check {turn}.",
            "tool_calls": [
                {
                    "id": f"call-{turn}",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": f'{{"index":{turn}}}'},
                }
            ],
        }
        model_replies.append(copy.deepcopy(reply))
        payload = {"messages": copy.deepcopy(history), "max_tokens": 32}
        assert send(proxy, payload) == text
        assert calls[-1]["messages"] == expected
        expected.append(reply)
        records = proxy.capture.export(1.0)
        assert len(records) == 1, f"Redundant capture at turn {turn}"
        assert records[0]["messages"] == expected
        if turn % 4 == 0:
            assert send(proxy, payload) == text
            assert len(calls) == turn + 1
        history.extend(
            [
                {"role": "assistant", "content": [{"type": "thinking", "thinking": f"Check {turn}."}]},
                *([] if whitespace_only else [{"role": "assistant", "content": text}]),
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": f"call-{turn}", "name": "lookup", "input": {"index": turn}}
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": f"call-{turn}", "content": f"result-{turn}"}],
                },
            ]
        )
        expected.append({"role": "tool", "tool_call_id": f"call-{turn}", "content": f"result-{turn}"})
    assert len(calls) == 24
    assert len(records[0]["messages"]) == 48


@pytest.mark.parametrize("historical_change", ["drop_whitespace", "visible_text", "thinking", "arguments"])
def test_proxy_capture_late_historical_cleanup_preserves_only_equivalent_history(
    proxy, model_replies, historical_change
):
    proxy, calls = proxy
    history = [{"role": "user", "content": "inspect sequentially"}]
    committed = [history[0]]
    for turn in range(3):
        reply = {
            "role": "assistant",
            "content": "\n\n",
            "reasoning_content": f"Check {turn}.",
            "tool_calls": [
                {
                    "id": f"call-{turn}",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": f'{{"index":{turn}}}'},
                }
            ],
        }
        model_replies.append(copy.deepcopy(reply))
        assert send(proxy, {"messages": copy.deepcopy(history), "max_tokens": 32}) == "\n\n"
        assert calls[-1]["messages"] == committed
        committed.append(reply)
        history.extend(
            [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": f"Check {turn}."},
                        {"type": "text", "text": "\n\n"},
                        {"type": "tool_use", "id": f"call-{turn}", "name": "lookup", "input": {"index": turn}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": f"call-{turn}", "content": f"result-{turn}"},
                    ],
                },
            ]
        )
        committed.append({"role": "tool", "tool_call_id": f"call-{turn}", "content": f"result-{turn}"})
    expected = copy.deepcopy(committed)
    if historical_change == "drop_whitespace":
        # This block was present in multiple earlier requests, then the SDK drops it.
        del history[1]["content"][1]
    elif historical_change == "visible_text":
        history[1]["content"][1]["text"] = "Actual edit."
        expected[1]["content"] = "Actual edit."
    elif historical_change == "thinking":
        history[1]["content"][0]["thinking"] = "Changed reasoning."
        expected[1]["reasoning_content"] = "Changed reasoning."
    else:
        history[1]["content"][2]["input"]["index"] = 999
        expected[1]["tool_calls"][0]["function"]["arguments"] = '{"index":999}'
    model_replies.append({"role": "assistant", "content": "done"})
    payload = {"messages": history, "max_tokens": 32}
    assert send(proxy, payload) == "done"
    assert calls[-1]["messages"] == expected
    records = proxy.capture.export(1.0)
    assert len(records) == (1 if historical_change == "drop_whitespace" else 2)
    assert records[-1]["messages"] == [*expected, {"role": "assistant", "content": "done"}]
    assert send(proxy, payload) == "done"
    assert len(calls) == 4
    assert proxy.capture.export(1.0) == records
