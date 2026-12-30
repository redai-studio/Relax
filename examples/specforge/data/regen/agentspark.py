# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""One AgentSpark Eden session per prepared row, one capture sample per model
callback."""

from __future__ import annotations

import asyncio
import json
import secrets
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

import httpx
from aiohttp import web

from examples.specforge.config import GenerationServerError
from examples.specforge.data.io import fingerprint
from examples.specforge.data.regen.config import RejectedCompletion
from examples.specforge.relax_adapter.corpus import validate_canonical_row


if TYPE_CHECKING:
    from examples.specforge.data.regen.adapter import ModelAdapter


_SEND = "/diandian/chat/sse-send-protocol"
_CHAT = "/v1/chat/completions"
Generate = Callable[[str, list[int], int | None], Awaitable[dict]]


def session_event(row: dict, source: str, index: int, run_id: str) -> dict:
    """Accept Harness prepared JSONL.

    Never infer an Eden envelope from just the query.
    """
    meta = row.get("metadata") or {}
    envelope = meta.get("agentspark")
    if not isinstance(envelope, dict) or envelope.get("schema_version") != 1:
        raise ValueError(f"Row {index} requires Harness-prepared metadata.agentspark v1")
    if not all(envelope.get(key) for key in ("inputs", "tools", "prompt_spec")):
        raise ValueError(f"Row {index} lacks AgentSpark inputs, tool names or prompt_spec")
    if any(item.get("type") not in {"TEXT", "NOTE", "POI"} for item in envelope["inputs"]) or (
        meta.get("agentspark_media") or {}
    ).get("assets"):
        raise ValueError(f"Row {index} requires multimodal capture")
    replay = envelope.get("replay_spec")
    if replay is not None and (
        not isinstance(replay, dict) or set(replay) != {"messages", "attributes"} or not replay["messages"]
    ):
        raise ValueError(f"Row {index} has invalid AgentSpark replay_spec")
    source_id = row.get("id")
    if source_id is None:
        source_id = meta.get("query_id") or meta.get("agentspark_prepare", {}).get("source_line") or index
    source_id = str(source_id)
    key = fingerprint([source, source_id])
    return {
        "id": fingerprint([run_id, key]),
        "envelope": envelope,
        "metadata": {
            "source_dataset": source,
            "row_index": index,
            "specforge_regen": {
                "policy": "agentspark",
                "source_key": key,
                "source_id": source_id,
                "run_fingerprint": run_id,
            },
        },
    }


async def _send(client: httpx.AsyncClient, body: dict) -> str | None:
    """Read through EOF.

    A partial stream or an error after an ACK is not success.
    """
    replay = "replay_spec" in body
    session_id = None
    ended = False
    async with client.stream("POST", _SEND, json=body, headers={"Accept": "text/event-stream"}) as response:
        response.raise_for_status()
        name, data = "", []
        async for line in response.aiter_lines():
            if line:
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    data.append(line[5:].lstrip())
                continue
            if not name and not data:
                continue
            payload = json.loads("\n".join(data)) if data else {}
            kind = payload.get("type") if isinstance(payload, dict) else None
            if {name, kind} & {"error", "agent.stream.error"}:
                raise RuntimeError("AgentSpark reported a stream error")
            if replay:
                if (kind or name) != "link.up.ack" or payload.get("code") != 0 or session_id:
                    raise RuntimeError("Invalid AgentSpark replay acknowledgement")
                session_id = payload["data"]["session_id"]
            elif "agent.stream.end" in (name, kind):
                ended = True
            name, data = "", []
    if name or data or not (session_id if replay else ended):
        raise RuntimeError("Incomplete AgentSpark stream")
    return session_id


def _message(raw: dict) -> dict:
    message = {**raw, "learn": False}
    if message.get("content") is None and message.get("tool_calls"):
        message["content"] = ""
    return message


def _reply(payload: dict, row: dict) -> web.Response:
    message = row["messages"][-1].copy()
    message.pop("learn")
    calls = message.get("tool_calls")
    stream = payload.get("stream", False)
    if stream and calls:
        message["tool_calls"] = [dict(call, index=i) for i, call in enumerate(calls)]
    meta = row["metadata"]["specforge_regen"]
    result = {
        "id": "chatcmpl-" + row["id"],
        "model": payload["model"],
        "object": "chat.completion.chunk" if stream else "chat.completion",
        "choices": [
            {"index": 0, "delta" if stream else "message": message, "finish_reason": "tool_calls" if calls else "stop"}
        ],
        "usage": {
            "prompt_tokens": meta["prompt_tokens"],
            "completion_tokens": meta["completion_tokens"],
            "total_tokens": meta["captured_tokens"],
        },
    }
    if stream:
        return web.Response(text=f"data: {json.dumps(result)}\n\ndata: [DONE]\n\n", content_type="text/event-stream")
    return web.json_response(result)


class _Session:
    def __init__(self, adapter: ModelAdapter, event: dict, generate: Generate):
        self.adapter = adapter
        self.event = event
        self.generate = generate
        self.settings = adapter.config.agentspark
        self.secret = secrets.token_urlsafe(32)
        self.rows: list[dict] = []
        self.records: list[dict] = []
        self.error: Exception | None = None
        self.active = False

    async def chat(self, request: web.Request) -> web.Response:
        auth = request.headers.get("Authorization", "").encode()
        if not secrets.compare_digest(auth, f"Bearer {self.secret}".encode()):
            raise web.HTTPUnauthorized
        if self.error is not None:
            raise web.HTTPConflict
        if self.active or len(self.rows) >= self.settings.max_turns:
            self.error = RuntimeError("Concurrent, failed or over-budget callback")
            raise web.HTTPConflict
        self.active = True
        try:
            body = await request.read()
            if self.secret.encode() in body:
                raise ValueError("Unexpected callback credential")
            payload = json.loads(body)
            return await self.complete(payload)
        except Exception as exc:
            if self.error is None or isinstance(exc, GenerationServerError):
                self.error = exc
            return web.json_response({"error": {"message": "generation failed"}}, status=400)
        finally:
            self.active = False

    async def complete(self, payload: dict) -> web.Response:
        messages = [_message(message) for message in payload["messages"]]
        tools = payload.get("tools") or []
        if not messages or payload.get("model") != self.settings.model:
            raise ValueError("Invalid AgentSpark model request")
        if self.rows:
            _restore_prefix(self.rows[-1], messages, tools)
        turn = len(self.rows)
        meta = self.event["metadata"]
        event = {
            "id": fingerprint([self.event["id"], turn]),
            "messages": messages,
            "tools": tools,
            "metadata": {
                **meta,
                "specforge_regen": {**meta["specforge_regen"], "turn": turn, "target_message_index": len(messages)},
            },
        }
        validate_canonical_row(event)
        event = self.adapter.prepare_event(event)
        tokenizer = self.adapter.tokenizer
        # K3 resolves tool_call_id and role-specific fields in its native template.
        options = dict(tools=tools, tokenize=True, **self.adapter.template_kwargs)
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **options)
        if self.rows:
            # The checkpoint may normalize argument literals. Keep the exact sampled
            # prefix and append only the newly encoded observations.
            prefix = tokenizer.apply_chat_template(self.rows[-1]["messages"], add_generation_prompt=False, **options)
            if ids[: len(prefix)] != prefix:
                raise ValueError("Changed Kimi history prefix")
            ids = self.records[-1]["input_ids"] + ids[len(prefix) :]
        limit = payload.get("max_completion_tokens")
        if limit is None:
            limit = payload.get("max_tokens")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("Invalid callback token budget")
        result = await self.generate(event["id"], ids, limit)
        row, record = self.adapter.complete(event, "", ids, result)
        self.rows.append(row)
        self.records.append(record)
        return _reply(payload, row)

    async def execute(self, client: httpx.AsyncClient, port: int) -> None:
        cfg = self.settings
        envelope = self.event["envelope"]
        uid = secrets.token_hex(16)
        user = {"user_id": "eden_relax_" + uid}
        if "bound_user_id" in envelope:
            user["bound_user_id"] = envelope["bound_user_id"]
        request = {"agent": cfg.agent, "source": "eden", "type": "send", "user": user, "request_id": "relax-" + uid}
        if "replay_spec" in envelope:
            restore = {
                **request,
                "request_id": request["request_id"] + "-restore",
                "replay_spec": {"replay_type": "restore_only", **envelope["replay_spec"]},
            }
            session_id = await _send(client, restore)
        else:
            response = await client.get("/diandian/session", params={"user_id": user["user_id"], "source": "eden"})
            response.raise_for_status()
            session_id = response.json()["session_id"]
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("Missing AgentSpark session ID")
        request["session_id"] = session_id
        request["llm_config"] = {
            "provider": "openai",
            "base_url": f"http://{cfg.callback_host}:{port}",
            "endpoint_path": _CHAT,
            "auth_mode": "bearer",
            "api_key": self.secret,
            "model": cfg.model,
            "max_tokens": self.adapter.config.max_new_tokens or self.adapter.config.max_length,
        }
        for name in ("inputs", "tools", "tool_versions", "capabilities", "skills_name_list", "prompt_spec"):
            if name in envelope:
                request[name] = envelope[name]
        await _send(client, request)


def _restore_prefix(previous: dict, messages: list[dict], tools: list[dict]) -> None:
    """Allow remapped call IDs and omitted reasoning, never an unrelated tool
    observation."""
    prefix = previous["messages"]
    if previous["tools"] != tools or len(messages) <= len(prefix):
        raise ValueError("AgentSpark history changed")
    mapping = {}
    for i, stored in enumerate(prefix):
        incoming = messages[i]
        if stored.get("tool_calls"):
            old, new = stored["tool_calls"], incoming.get("tool_calls")
            if not new or len(old) != len(new) or incoming["role"] != "assistant":
                raise ValueError("AgentSpark dropped a tool call")
            for field in ("content", "reasoning_content"):
                if incoming.get(field) and incoming[field] != stored.get(field):
                    raise ValueError("AgentSpark changed assistant content")
            for before, after in zip(old, new, strict=True):
                a, b = before["function"], after["function"]
                if a["name"] != b["name"] or _arguments(a) != _arguments(b):
                    raise ValueError("AgentSpark changed a tool call")
                if after["id"] in mapping:
                    raise ValueError("Duplicate tool call ID")
                mapping[after["id"]] = before["id"]
            messages[i] = {**stored, "learn": False}
        else:
            if incoming["role"] == "tool" and mapping:
                incoming["tool_call_id"] = mapping.pop(incoming["tool_call_id"])
            if incoming != stored:
                raise ValueError("AgentSpark history changed")
    if not prefix[-1].get("tool_calls"):
        raise ValueError("Unexpected callback after a final answer")
    for result in messages[len(prefix) :]:
        if result["role"] == "tool":
            result["tool_call_id"] = mapping.pop(result["tool_call_id"])
        elif result["role"] not in {"user", "system"}:
            raise ValueError("Expected an observation")
    if mapping:
        raise ValueError("Missing AgentSpark tool results")


def _arguments(function: dict) -> dict:
    arguments = function["arguments"]
    return json.loads(arguments) if isinstance(arguments, str) else arguments


async def run_session(adapter: ModelAdapter, event: dict, generate: Generate) -> dict:
    session = _Session(adapter, event, generate)
    cfg = session.settings
    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.router.add_post(_CHAT, session.chat)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=2)
    await runner.setup()
    try:
        async with (
            asyncio.timeout(cfg.session_timeout),
            httpx.AsyncClient(base_url=cfg.base_url, trust_env=False, timeout=cfg.session_timeout) as client,
        ):
            await web.TCPSite(runner, cfg.callback_host, 0).start()
            await session.execute(client, runner.addresses[0][1])
    except (TimeoutError, httpx.HTTPError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        if session.error is None:
            raise RuntimeError(f"AgentSpark session failed ({type(exc).__name__})") from exc
    finally:
        await runner.cleanup()
    if isinstance(session.error, (GenerationServerError, RejectedCompletion)):
        raise session.error
    if session.error or not session.rows or session.rows[-1]["messages"][-1].get("tool_calls"):
        raise RuntimeError(f"Incomplete AgentSpark callbacks ({type(session.error).__name__})")
    return {"canonical": session.rows, "rendered": session.records}
