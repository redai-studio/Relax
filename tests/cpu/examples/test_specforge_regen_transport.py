# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Transport failures must preserve progress without starving healthy work."""

import asyncio
import json
import sqlite3
from collections import Counter, defaultdict

import httpx
import pytest

from examples.specforge.regen import runner
from examples.specforge.regen.adapter import ModelAdapter
from examples.specforge.regen.managed import GenerationServerError, ServerConfig
from tests.cpu.examples.test_specforge_regeneration import (
    config as config,
)
from tests.cpu.examples.test_specforge_regeneration import (
    managed_server as managed_server,
)
from tests.cpu.examples.test_specforge_regeneration import (
    response_body,
    source,
    write_rows,
)
from tests.cpu.examples.test_specforge_regeneration import (
    tokenizer as tokenizer,
)


def ledger(output):
    with sqlite3.connect(output / "regen_state/state.sqlite3") as connection:
        return connection.execute("SELECT id, status, attempts, error FROM events ORDER BY ordinal").fetchall()


async def test_exhausted_event_leaves_healthy_work_and_resumes_without_duplicates(config, tokenizer, tmp_path):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(path, [source("broken", "broken-question"), source("a", "healthy-a"), source("b", "healthy-b")])
    fail = True
    calls = Counter()

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        ids = json.loads(request.content)["input_ids"]
        prompt = tokenizer.decode(ids)
        key = next(key for key in ("broken-question", "healthy-a", "healthy-b") if key in prompt)
        calls[key] += 1
        if fail and key == "broken-question":
            raise httpx.ReadError("", request=request)
        return httpx.Response(200, json=response_body(prompt_tokens=len(ids)))

    kwargs = dict(concurrency=1, max_attempts=2, transport=httpx.MockTransport(handler))
    adapter = ModelAdapter(config, tokenizer)
    with pytest.raises(GenerationServerError, match="exhausted retries"):
        await runner.regenerate(config, adapter, path, output, ServerConfig(1), **kwargs)

    rows = ledger(output)
    assert [row[1] for row in rows] == ["running", "success", "success"]
    assert [row[2] for row in rows] == [2, 1, 1]
    assert rows[0][3] and "ReadError" in rows[0][3]
    assert not (output / "regen_state/report.json").exists()
    assert not (output / "input_regen.jsonl").exists()

    fail = False
    report = await runner.regenerate(config, adapter, path, output, ServerConfig(1), resume=True, **kwargs)
    assert report["success"] == 3
    assert calls == {"broken-question": 3, "healthy-a": 1, "healthy-b": 1}
    assert all(row[1] == "success" and row[3] is None for row in ledger(output))


async def test_retry_rotates_replicas_without_exceeding_uneven_capacity(config, tokenizer, tmp_path):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(path, [source(str(index), f"question-{index}") for index in range(12)])
    active, maximum, calls = Counter(), Counter(), defaultdict(list)
    total_maximum = 0

    async def handler(request):
        nonlocal total_maximum
        if request.method == "GET":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        ids = json.loads(request.content)["input_ids"]
        key, host = tuple(ids), request.url.host
        calls[key].append(host)
        first_attempt = len(calls[key]) == 1
        active[host] += 1
        maximum[host] = max(maximum[host], active[host])
        total_maximum = max(total_maximum, sum(active.values()))
        try:
            await asyncio.sleep(0.005 if host == "test-0" else 0.02)
            if first_attempt:
                raise httpx.ReadError("connection lost", request=request)
            return httpx.Response(200, json=response_body(prompt_tokens=len(ids)))
        finally:
            active[host] -= 1

    report = await runner.regenerate(
        config,
        ModelAdapter(config, tokenizer),
        path,
        output,
        ServerConfig(1, num_replicas=2),
        concurrency=5,
        max_attempts=2,
        transport=httpx.MockTransport(handler),
    )
    assert report["success"] == 12
    assert len(calls) == 12
    assert all(len(hosts) == 2 and hosts[0] != hosts[1] for hosts in calls.values())
    assert set(maximum) == {"test-0", "test-1"}
    assert maximum["test-0"] <= 3 and maximum["test-1"] <= 2
    assert total_maximum <= 5 and not any(active.values())


async def test_pool_wide_transport_failure_stops_before_consuming_pending_work(config, tokenizer, tmp_path):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(path, [source(str(index)) for index in range(100)])
    calls = []

    async def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        calls.append(request.url.host)
        await asyncio.sleep(0.001)
        raise httpx.ConnectError("all endpoints unavailable", request=request)

    with pytest.raises(GenerationServerError):
        await runner.regenerate(
            config,
            ModelAdapter(config, tokenizer),
            path,
            output,
            ServerConfig(1, num_replicas=2),
            concurrency=2,
            max_attempts=1,
            transport=httpx.MockTransport(handler),
        )
    assert set(calls) == {"test-0", "test-1"}
    assert 2 <= len(calls) <= 6
    statuses = Counter(row[1] for row in ledger(output))
    assert statuses["pending"] > 0 and statuses["success"] == 0
    assert not (output / "regen_state/report.json").exists()


async def test_retry_warning_identifies_request_and_cause_without_prompt(config, tokenizer, tmp_path, monkeypatch):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    private_prompt = "private-prompt-content-must-not-appear-in-retry-log"
    write_rows(path, [source(question=private_prompt)])
    warnings, calls = [], 0
    monkeypatch.setattr(runner.logger, "warning", lambda message, *args, **kwargs: warnings.append(str(message)))

    def handler(request):
        nonlocal calls
        if request.method == "GET":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        calls += 1
        if calls == 1:
            raise httpx.ReadError("", request=request) from ConnectionResetError(104, "peer reset")
        ids = json.loads(request.content)["input_ids"]
        return httpx.Response(200, json=response_body(prompt_tokens=len(ids)))

    await runner.regenerate(
        config,
        ModelAdapter(config, tokenizer),
        path,
        output,
        ServerConfig(1),
        concurrency=1,
        max_attempts=2,
        transport=httpx.MockTransport(handler),
    )
    event_id = ledger(output)[0][0]
    warning = next(message for message in warnings if "Generation request failed" in message)
    assert f"event_id={event_id}" in warning and "url=http://test" in warning
    assert "attempt=1/2" in warning and "elapsed_seconds=" in warning
    assert "ReadError('')" in warning and "ConnectionResetError" in warning and "peer reset" in warning
    assert private_prompt not in warning


async def test_generation_client_disables_idle_connection_reuse(config, tokenizer, tmp_path, monkeypatch):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(path, [source()])
    original_client = httpx.AsyncClient
    options = []

    def client(*args, **kwargs):
        options.append(kwargs)
        return original_client(*args, **kwargs)

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        ids = json.loads(request.content)["input_ids"]
        return httpx.Response(200, json=response_body(prompt_tokens=len(ids)))

    monkeypatch.setattr(runner.httpx, "AsyncClient", client)
    await runner.regenerate(
        config,
        ModelAdapter(config, tokenizer),
        path,
        output,
        ServerConfig(1),
        concurrency=3,
        transport=httpx.MockTransport(handler),
    )
    assert options
    assert options[0]["limits"].max_connections == 3
    assert options[0]["limits"].max_keepalive_connections == 0
    assert options[0]["trust_env"] is False
