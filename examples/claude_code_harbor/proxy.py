# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Session-local Anthropic-to-Chat transport for Claude Code.

The source wrapper requires a loopback model endpoint. This proxy preserves the
Relax route prefix and credential, captures complete successful contexts, and
keeps streaming clients alive while a resident request is held across steps.
"""

from __future__ import annotations

import concurrent.futures
import hmac
import http.client
import json
import select
import socket
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4


_MODEL = "relax_model"


def _tool_arguments(value: Any) -> str:
    def canonical(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: canonical(part) for key, part in item.items()}
        if isinstance(item, list):
            return [canonical(part) for part in item]
        if isinstance(item, float) and item.is_integer() and abs(item) <= 2**53 - 1:
            return int(item)
        return item

    return json.dumps(canonical(value), ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _text_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    return "".join(block["text"] for block in value if block.get("type") == "text")


def _chat_messages(
    raw_messages: list[dict[str, Any]], system: str | list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    # shortcut: this MiMo code recipe is text-only; vision tasks need image block projection.
    messages = []
    if system is not None:
        text = system if isinstance(system, str) else "\n\n".join(block["text"] for block in system)
        if text:
            messages.append({"role": "system", "content": text})

    for raw in raw_messages:
        role = raw["role"]
        content = raw["content"]
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if role == "assistant":
            text_parts, thinking_parts, calls = [], [], []
            for block in content:
                if block.get("type") == "text":
                    text_parts.append(block["text"])
                elif block.get("type") == "thinking" and block["thinking"]:
                    thinking_parts.append(block["thinking"])
                elif block.get("type") == "tool_use":
                    calls.append(
                        {
                            "id": block["id"],
                            "type": "function",
                            "function": {"name": block["name"], "arguments": _tool_arguments(block["input"])},
                        }
                    )
            message = {"role": "assistant", "content": "".join(text_parts)}
            if thinking_parts:
                message["reasoning_content"] = "\n\n".join(thinking_parts)
            if calls:
                message["tool_calls"] = calls
            messages.append(message)
            continue

        parts: list[str] = []

        def flush_user() -> None:
            if parts:
                messages.append({"role": "user", "content": "".join(parts)})
                parts.clear()

        for block in content:
            if block.get("type") == "text":
                parts.append(block["text"])
            elif block.get("type") == "tool_result":
                flush_user()
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": block["tool_use_id"],
                        "content": _text_content(block.get("content", "")),
                    }
                )
        flush_user()
    return messages


def _chat_request(payload: dict[str, Any], raw_messages: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    tools = []
    for tool in payload.get("tools") or []:
        function = {"name": tool["name"], "parameters": tool["input_schema"]}
        if tool.get("description") is not None:
            function["description"] = tool["description"]
        tools.append({"type": "function", "function": function})
    thinking_type = (payload.get("thinking") or {}).get("type")
    request = {
        "model": _MODEL,
        "messages": _chat_messages(
            payload["messages"] if raw_messages is None else raw_messages,
            payload.get("system"),
        ),
        "tools": tools,
        "chat_template_kwargs": (
            {"enable_thinking": thinking_type != "disabled"}
            if thinking_type in {"disabled", "enabled", "adaptive"}
            else {}
        ),
        "max_tokens": payload["max_tokens"],
        "stream": False,
    }
    if "stop_sequences" in payload:
        request["stop"] = payload["stop_sequences"]
    return request


def _assistant_identity(message: dict[str, Any]) -> tuple[Any, ...]:
    content = message.get("content") or ""
    # Claude Code drops whitespace-only text blocks from tool replies. Match that
    # representation while prepare() reuses the original committed message.
    if message.get("tool_calls") and isinstance(content, str) and content.isspace():
        content = ""
    return (
        content,
        message.get("reasoning_content") or "",
        tuple(
            (
                call["id"],
                call["function"]["name"],
                _tool_arguments(json.loads(call["function"]["arguments"])),
            )
            for call in message.get("tool_calls") or []
        ),
    )


def _source_context_identity(context: dict[str, Any]) -> dict[str, Any]:
    # The SDK may clean a whitespace text block from an older tool reply too.
    # This key only matches client histories; the committed messages stay exact.
    messages = []
    for message in context["messages"]:
        content = message.get("content")
        if (
            message.get("role") == "assistant"
            and message.get("tool_calls")
            and isinstance(content, str)
            and content.isspace()
        ):
            message = {**message, "content": ""}
        messages.append(message)
    return {**context, "messages": messages}


@dataclass(frozen=True)
class _CapturedSegment:
    source_context: dict[str, Any]
    source_message_count: int
    context: dict[str, Any]


class ContextCapture:
    """Keep the final complete context of each sequential CC history
    segment."""

    def __init__(self) -> None:
        self._segments: list[_CapturedSegment] = []
        self._latest_segment: _CapturedSegment | None = None
        self._last_request: dict[str, Any] | None = None
        self._last_response: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self._sealed = False

    def prepare(
        self, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], int, dict[str, Any], _CapturedSegment | None, dict[str, Any] | None]:
        raw_messages = payload["messages"]
        source_message_count = len(raw_messages)
        source_request = _chat_request(payload)
        source_context = {
            "messages": source_request["messages"],
            "tools": source_request["tools"],
            "chat_template_kwargs": source_request["chat_template_kwargs"],
        }
        with self._lock:
            if self._sealed:
                raise RuntimeError("Context capture is closed")
            if source_request == self._last_request and self._last_response is not None:
                return source_context, source_message_count, source_request, None, self._last_response
            candidates = sorted(self._segments, key=lambda item: item.source_message_count)
            for segment in reversed(candidates):
                boundary = segment.source_message_count
                if boundary >= len(raw_messages) or raw_messages[boundary]["role"] != "assistant":
                    continue
                prefix_request = _chat_request(payload, raw_messages[:boundary])
                prefix_context = {
                    "messages": prefix_request["messages"],
                    "tools": prefix_request["tools"],
                    "chat_template_kwargs": prefix_request["chat_template_kwargs"],
                }
                if _source_context_identity(prefix_context) != _source_context_identity(segment.source_context):
                    continue
                committed_messages = segment.context["messages"]
                committed_identity = _assistant_identity(committed_messages[-1])
                blocks: list[dict[str, Any]] = []
                for assistant_end in range(boundary, len(raw_messages)):
                    fragment = raw_messages[assistant_end]
                    if fragment["role"] != "assistant":
                        break
                    content = fragment["content"]
                    blocks.extend([{"type": "text", "text": content}] if isinstance(content, str) else content)
                    client_assistant = _chat_messages([{"role": "assistant", "content": blocks}])[0]
                    if _assistant_identity(client_assistant) != committed_identity:
                        continue
                    # One reply may arrive as consecutive assistant fragments. Match
                    # their complete identity, then preserve every later client turn.
                    source_request["messages"] = [
                        *committed_messages,
                        *_chat_messages(raw_messages[assistant_end + 1 :]),
                    ]
                    return source_context, source_message_count, source_request, segment, None
            # Compacted, edited or unknown histories retain the actual client branch.
            return source_context, source_message_count, source_request, None, None

    def record(
        self,
        source_context: dict[str, Any],
        source_message_count: int,
        request: dict[str, Any],
        response: dict[str, Any],
        selected: _CapturedSegment | None,
    ) -> None:
        assistant = response["choices"][0]["message"]
        context = {
            "messages": [*request["messages"], assistant],
            "tools": request["tools"],
            "chat_template_kwargs": request["chat_template_kwargs"],
        }
        captured = _CapturedSegment(source_context, source_message_count, context)
        with self._lock:
            if self._sealed:
                raise RuntimeError("Context capture is closed")
            for index, segment in enumerate(self._segments):
                if segment is selected:
                    self._segments[index] = captured
                    break
            else:
                # Another continuation may already have advanced the same head.
                self._segments.append(captured)
            self._latest_segment = captured
            self._last_request = {**request, **source_context}
            self._last_response = response

    def seal(self) -> None:
        with self._lock:
            self._sealed = True

    def export(self, outcome: float) -> list[dict[str, Any]]:
        with self._lock:
            records = [
                {
                    "name": f"context_{index}",
                    **segment.context,
                    "metadata": {"outcome_reward": outcome},
                }
                for index, segment in enumerate(self._segments)
            ]
            # Eval and verifier reward consume the last record. Keep stable
            # capture names while ordering the latest completed branch last.
            if self._latest_segment is not None:
                latest = next(index for index, segment in enumerate(self._segments) if segment is self._latest_segment)
                records.append(records.pop(latest))
            return records


def _terminal_sse(response: dict[str, Any]) -> bytes:
    def event(name: str, payload: dict[str, Any]) -> str:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return f"event: {name}\ndata: {data}\n\n"

    choice = response["choices"][0]
    message = choice["message"]
    blocks = []
    if message.get("reasoning_content"):
        blocks.append(
            {
                "type": "thinking",
                "thinking": message["reasoning_content"],
                "signature": f"sig_{uuid4().hex}",
            }
        )
    if message.get("content"):
        blocks.append({"type": "text", "text": message["content"]})
    for tool_call in message.get("tool_calls") or []:
        function = tool_call["function"]
        blocks.append(
            {
                "type": "tool_use",
                "id": tool_call["id"],
                "name": function["name"],
                "input": json.loads(function["arguments"]),
            }
        )

    usage = response["usage"]
    start = {
        "id": f"msg_{uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": _MODEL,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": usage["prompt_tokens"], "output_tokens": 0},
    }
    frames = [event("message_start", {"type": "message_start", "message": start})]
    for index, block in enumerate(blocks):
        kind = block["type"]
        if kind == "text":
            initial = {"type": "text", "text": ""}
            deltas = [{"type": "text_delta", "text": block["text"]}]
        elif kind == "thinking":
            initial = {"type": "thinking", "thinking": "", "signature": ""}
            deltas = [
                {"type": "thinking_delta", "thinking": block["thinking"]},
                {"type": "signature_delta", "signature": block["signature"]},
            ]
        else:
            initial = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            deltas = [
                {
                    "type": "input_json_delta",
                    "partial_json": json.dumps(block["input"], ensure_ascii=False, separators=(",", ":")),
                }
            ]
        frames.append(
            event("content_block_start", {"type": "content_block_start", "index": index, "content_block": initial})
        )
        frames.extend(
            event("content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta})
            for delta in deltas
        )
        frames.append(event("content_block_stop", {"type": "content_block_stop", "index": index}))
    stop_reason = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
    }[choice["finish_reason"]]
    frames.append(
        event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": None,
                },
                "usage": {"output_tokens": usage["completion_tokens"]},
            },
        )
    )
    frames.append(event("message_stop", {"type": "message_stop"}))
    return "".join(frames).encode("utf-8")


class _ModelRequest:
    def __init__(self) -> None:
        self.future: concurrent.futures.Future[tuple[int, dict[str, Any]]] = concurrent.futures.Future()
        self.cancelled = threading.Event()
        self._socket: socket.socket | None = None
        self._lock = threading.Lock()

    def bind(self, active: socket.socket) -> None:
        with self._lock:
            if self.cancelled.is_set():
                active.close()
                raise RuntimeError("Model request cancelled")
            self._socket = active

    def cancel(self) -> None:
        self.cancelled.set()
        with self._lock:
            active = self._socket
        if active is not None:
            try:
                active.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class LocalModelProxy:
    """One owned proxy per Session; close it before the adapter exits."""

    def __init__(self, base_url: str, session_id: str) -> None:
        upstream = urlsplit(base_url.rstrip("/") + "/v1/chat/completions")
        self.capture = ContextCapture()
        self._upstream = upstream
        self._session_id = session_id
        self._tasks: set[_ModelRequest] = set()
        self._lock = threading.Lock()
        self._closed = False
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                stream_started = False
                task: _ModelRequest | None = None
                try:
                    supplied = self.headers.get("Authorization", "")
                    if supplied.lower().startswith("bearer "):
                        supplied = supplied[7:]
                    if not hmac.compare_digest(supplied, proxy._session_id):
                        self._json(401, {"type": "error", "error": {"type": "authentication_error"}})
                        return
                    payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    if urlsplit(self.path).path == "/v1/messages/count_tokens":
                        self._json(
                            404,
                            {
                                "type": "error",
                                "error": {"type": "not_found_error", "message": "Token counting is unavailable"},
                            },
                        )
                        return
                    task = proxy._submit(payload)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    stream_started = True
                    self.wfile.write(b'event: ping\ndata: {"type":"ping"}\n\n')
                    self.wfile.flush()
                    last_heartbeat = time.monotonic()
                    while True:
                        try:
                            status, response = task.future.result(timeout=0.1)
                            break
                        except concurrent.futures.TimeoutError:
                            if task.cancelled.is_set():
                                raise ConnectionResetError("Model request cancelled")
                            readable, _, _ = select.select([self.connection], [], [], 0)
                            if readable and not self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT):
                                raise ConnectionResetError("Model client disconnected")
                            if time.monotonic() - last_heartbeat >= 15.0:
                                self.wfile.write(b'event: ping\ndata: {"type":"ping"}\n\n')
                                self.wfile.flush()
                                last_heartbeat = time.monotonic()
                    if status == 200:
                        self.wfile.write(_terminal_sse(response))
                    else:
                        upstream_error = response.get("error") or {}
                        error = {
                            "type": "error",
                            "error": {
                                "type": upstream_error.get("type", "api_error"),
                                "message": upstream_error.get("message", "Upstream model request failed"),
                            },
                        }
                        self.wfile.write(b"event: error\ndata: " + json.dumps(error).encode() + b"\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
                except Exception as error:
                    frame = traceback.extract_tb(error.__traceback__)[-1]
                    sys.stderr.write(
                        f"Local model proxy failed: {type(error).__name__} at {frame.filename}:{frame.lineno}\n"
                    )
                    sys.stderr.flush()
                    # Error bodies intentionally exclude exception strings that
                    # could contain a routed URL or Session credential.
                    error = {"type": "error", "error": {"type": "api_error", "message": "Local model proxy failed"}}
                    if stream_started:
                        try:
                            self.wfile.write(b"event: error\ndata: " + json.dumps(error).encode() + b"\n\n")
                            self.wfile.flush()
                        except OSError:
                            pass
                    else:
                        self._json(502, error)
                finally:
                    if task is not None:
                        task.cancel()

            def _json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, name="cc-proxy", daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}"

    def start(self) -> None:
        self._thread.start()

    def _submit(self, payload: dict[str, Any]) -> _ModelRequest:
        task = _ModelRequest()
        with self._lock:
            if self._closed:
                raise RuntimeError("Proxy closed")
            self._tasks.add(task)

        def run() -> None:
            try:
                if task.cancelled.is_set():
                    raise RuntimeError("Model request cancelled")
                task.future.set_result(self._complete(payload, task))
            except Exception as error:
                task.future.set_exception(error)
            finally:
                with self._lock:
                    self._tasks.discard(task)

        # A Session-owned daemon thread keeps interpreter exit independent from
        # DNS resolution; cancellation fences late connections before they send
        # credentials or a model request.
        threading.Thread(target=run, name="cc-model", daemon=True).start()
        return task

    def _complete(self, payload: dict[str, Any], task: _ModelRequest) -> tuple[int, dict[str, Any]]:
        upstream = self._upstream
        source_context, source_message_count, request, selected, replay = self.capture.prepare(payload)
        if replay is not None:
            return 200, replay
        connection = http.client.HTTPConnection(upstream.hostname, upstream.port, timeout=10)
        active_socket: socket.socket | None = None
        try:
            connection.connect()
            active_socket = connection.sock
            active_socket.settimeout(None)
            task.bind(active_socket)
            connection.request(
                "POST",
                upstream.path,
                body=json.dumps(request, ensure_ascii=False).encode("utf-8"),
                headers={"Authorization": f"Bearer {self._session_id}", "Content-Type": "application/json"},
            )
            result = connection.getresponse()
            response = json.loads(result.read())
            if result.status == 200:
                if task.cancelled.is_set():
                    raise RuntimeError("Model request cancelled")
                self.capture.record(source_context, source_message_count, request, response, selected)
            return result.status, response
        finally:
            if active_socket is not None:
                active_socket.close()
            connection.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            active = list(self._tasks)
        for pending in active:
            pending.cancel()
        self.capture.seal()
        if self._thread.is_alive():
            self._server.shutdown()
            self._thread.join(timeout=2)
        self._server.server_close()
