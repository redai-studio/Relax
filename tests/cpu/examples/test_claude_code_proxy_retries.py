# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Use the real Session proxy and a loopback model transport."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen

import pytest

from examples.claude_code_harbor.proxy import LocalModelProxy


@pytest.fixture
def proxy():
    calls = []

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            payload = {
                "choices": [
                    {"message": {"role": "assistant", "content": f"reply-{len(calls)}"}, "finish_reason": "stop"}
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
