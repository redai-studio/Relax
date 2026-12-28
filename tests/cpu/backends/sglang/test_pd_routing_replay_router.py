# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise the built Rust router over HTTP; no model or GPU is required."""

import base64
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from functools import partial
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest


pytest.importorskip("sglang_router")


def encode(values):
    return base64.b64encode(struct.pack(f"<{len(values)}i", *values)).decode()


def decode(value):
    data = base64.b64decode(value)
    return list(struct.unpack(f"<{len(data) // 4}i", data))


def response(prompt, completion, routes, *, index=None, finish="length"):
    value = {
        "text": "中文",
        "meta_info": {"prompt_tokens": prompt, "completion_tokens": completion, "finish_reason": {"type": finish}},
    }
    if routes is not None:
        value["meta_info"]["routed_experts"] = encode(routes)
    if index is not None:
        value["index"] = index
    return value


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def end_headers(self):
        if getattr(self.server, "close_connections", False):
            self.send_header("Connection", "close")
            self.close_connection = True
        super().end_headers()

    def log_message(self, *_):
        pass

    def reply(self, body, status=200, *, location=None):
        payload = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if location is not None:
            self.send_header("Location", location)
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        self.reply(
            {
                "model_path": self.server.model_path,
                "is_generation": True,
                **self.server.parallel_info,
                "tp_size": self.server.num_ranks,
                "enable_dp_attention": self.server.num_ranks > 1,
                "disaggregation_mode": self.server.role,
                "max_total_num_tokens": 65536,
                "internal_states": [{}] * self.server.num_ranks,
                "version": "1.0.0" if "attn_dp_size" in self.server.parallel_info else "0.5.21",
            }
        )

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        fault = getattr(self.server, "fault", None)
        if fault is not None and self.path in ("/generate", "/abort_request"):
            fault.handle(self, request)
            return
        if self.path != "/generate":
            self.server.controls.append((self.path, request))
            self.reply({"success": True})
            return
        self.server.wire_attempts.append((self.client_address, request))
        previous = getattr(self, "last_generate_finished", None)
        if (
            self.server.stale_after_s is not None
            and previous is not None
            and time.monotonic() - previous >= self.server.stale_after_s
        ):
            # A controlled idle-close race: the old connection accepts the wire
            # request but resets before application dispatch. A new socket works.
            self.server.stale_resets.append(self.client_address)
            self.close_connection = True
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            self.connection.close()
            return
        self.server.received.append(request)
        gate = getattr(self.server, "response_gates", {}).get(request.get("routed_dp_rank"), self.server.response_gate)
        if gate is not None:
            gate.wait(timeout=8)
        if self.server.disconnect:
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
            self.connection.close()
            return
        if self.server.response_status != 200:
            self.reply(
                {"error": {"message": f"{self.server.role} rejected request"}},
                self.server.response_status,
                location=self.server.redirect_url,
            )
            return
        body = self.server.result
        if isinstance(body, list) and body and isinstance(body[0], bytes):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for chunk in body:
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
        else:
            self.reply(body)
        self.last_generate_finished = time.monotonic()
        self.server.response_finished.set()


def _stop_worker(worker: ThreadingHTTPServer, thread: threading.Thread) -> None:
    # The connection-refused case closes its listener before teardown.
    if worker.fileno() != -1:
        if thread.is_alive():
            worker.shutdown()
        worker.server_close()
    if thread.ident is not None:
        thread.join(timeout=2)


@pytest.fixture
def router(tmp_path, request):
    regular = getattr(request, "param", None) == "regular"
    session_policy = getattr(request, "param", None) == "session"
    empty_prefill = getattr(request, "param", None) == "pd-empty-prefill"
    pd_retry = getattr(request, "param", None) in ("pd-retry", "session", "pd-empty-prefill")
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "truncation": None,
                "padding": None,
                "added_tokens": [],
                "normalizer": None,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": None,
                "decoder": None,
                "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "x": 1}, "unk_token": "[UNK]"},
            }
        )
    )
    workers = []
    for role in ("null", "null") if regular else ("prefill", "decode"):
        worker = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=worker.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        request.addfinalizer(partial(_stop_worker, worker, thread))
        worker.daemon_threads = True
        worker.num_ranks = 2 if pd_retry else 1
        # Exercise both server_info contracts in the existing DP routing tests.
        worker.parallel_info = {"dp_size": 1, "attn_dp_size": 2} if session_policy else {"dp_size": worker.num_ranks}
        worker.session_policy = session_policy
        worker.response_finished = threading.Event()
        worker.close_connections = regular
        worker.role, worker.model_path, worker.received = role, str(tokenizer), []
        worker.response_status, worker.response_gate, worker.disconnect = 200, None, False
        worker.redirect_url = None
        worker.stale_after_s, worker.wire_attempts, worker.stale_resets = None, [], []
        worker.controls = []
        worker.result = response(3, 1, [1] * 12)
        worker.url = f"http://127.0.0.1:{worker.server_port}"
        thread.start()
        workers.append(worker)
    log_path = tmp_path / "router.log"
    for worker in workers:
        worker.router_log_path = log_path
    worker_args = [
        "--pd-disaggregation",
        "--prefill",
        workers[0].url,
        "--decode",
        workers[1].url,
        "--disable-circuit-breaker",
        "--disable-retries",
    ]
    if regular:
        worker_args = ["--worker-urls", workers[0].url, workers[1].url, "--cb-failure-threshold", "1"]
    elif pd_retry:
        worker_args.remove("--disable-retries")
        worker_args.extend(["--dp-aware", "--retry-max-retries", "5"])
    if empty_prefill:
        position = worker_args.index("--prefill")
        del worker_args[position : position + 2]
        worker_args.append("--disable-retries")
    if session_policy:
        worker_args.extend(["--decode-policy", "session_least_load"])
    command = [
        sys.executable,
        "-m",
        "sglang_router.launch_router",
        "--host",
        "127.0.0.1",
        *worker_args,
        "--policy",
        "consistent_hashing" if pd_retry else "round_robin",
        "--worker-startup-timeout-secs",
        "8",
        "--worker-startup-check-interval",
        "1",
        "--request-timeout-secs",
        "10",
        "--disable-health-check",
        "--log-level",
        "debug",
        "--prometheus-host",
        "127.0.0.1",
    ]
    expected_workers = 4 if pd_retry and not empty_prefill else 2
    worker_urls = tuple(worker.url for worker in workers)
    # The router CLI rejects port 0. Another worker can take either port before the child binds.
    for attempt in range(3):
        with socket.socket() as reservation, socket.socket() as metrics_reservation:
            reservation.bind(("127.0.0.1", 0))
            metrics_reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
            metrics_port = metrics_reservation.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        with log_path.open("wb") as log:
            process = subprocess.Popen(
                [*command, "--port", str(port), "--prometheus-port", str(metrics_port)],
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "HF_ENDPOINT": workers[0].url},
                stdin=subprocess.DEVNULL,
            )
        try:
            for _ in range(100):
                if process.poll() is not None:
                    output = log_path.read_text()
                    if attempt < 2 and "Address already in use" in output:
                        break
                    pytest.fail(output)
                # A competing listener (e.g. Prometheus) may answer before the child reports a bind failure.
                try:
                    with urlopen(url + "/workers", timeout=0.2) as reply:
                        payload = json.load(reply)
                    registered = payload.get("workers", []) if isinstance(payload, dict) else []
                except (URLError, HTTPException, TimeoutError, ConnectionResetError, ValueError):
                    registered = []
                if len(registered) == expected_workers and all(
                    w["is_healthy"] and w["url"].startswith(worker_urls) for w in registered
                ):
                    yield url, workers
                    return
                time.sleep(0.1)
            else:
                pytest.fail(log_path.read_text())
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)


def generate(router, *, start=0, stream=False, batch=False, rid=None, session=None):
    url, _ = router
    payload = {
        "input_ids": [[1, 2, 3], [1, 2, 3, 4, 5]] if batch else [1, 2, 3],
        "sampling_params": {"max_new_tokens": 4},
        "return_routed_experts": True,
        "routed_experts_start_len": start,
        "stream": stream,
    }
    if rid is not None:
        payload["rid"] = rid
    headers = {"Content-Type": "application/json"}
    if session is None and getattr(router[1][0], "session_policy", False):
        session = "fault-session"
    if session:
        headers["X-SMG-Routing-Key"] = session
        payload["session_id"] = session
    return urlopen(
        Request(url + "/generate", data=json.dumps(payload).encode(), headers=headers),
        timeout=12,
    )


@pytest.mark.parametrize("router", ["regular"], indirect=True)
def test_regular_router_preserves_replay_request_fields(router):
    _, workers = router
    with generate(router, start=1, rid="r3-passthrough") as result:
        assert result.status == 200
    received = [request for worker in workers for request in worker.received]
    assert len(received) == 1
    assert received[0]["rid"] == "r3-passthrough"
    assert received[0]["return_routed_experts"] is True
    assert received[0]["routed_experts_start_len"] == 1


@pytest.mark.parametrize("router", ["regular"], indirect=True)
@pytest.mark.parametrize("failure", ["connection-refused", "response-lost", "redirect"])
def test_regular_router_only_retries_before_dispatch(router, failure):
    _, workers = router
    with generate(router, rid="warmup") as response:
        assert response.status == 200
    # Round robin selects the other worker next. All its earlier HTTP
    # connections are closed so shutting the listener gives a TCP refusal.
    target, healthy = sorted(workers, key=lambda worker: len(worker.received))
    assert len(target.received) == 0 and len(healthy.received) == 1
    if failure == "connection-refused":
        target.shutdown()
        target.server_close()
        with generate(router, rid="request") as response:
            assert response.status == 200
        assert [item["rid"] for item in healthy.received] == ["warmup", "request"]
        assert f"Failed to send typed request worker_url={target.url}" in target.router_log_path.read_text()
    else:
        if failure == "redirect":
            target.response_status, target.redirect_url = 307, healthy.url + "/generate"
        else:
            target.disconnect = True
        with pytest.raises(HTTPError) as error:
            generate(router, rid="request")
        with error.value as response:
            if failure == "redirect":
                assert response.code == 502
                assert response.headers.get("Location") is None
                assert b"redirect" in response.read().lower()
            else:
                assert response.code in (500, 502, 503)
                assert b"no_available_workers" not in response.read()
        assert [item["rid"] for item in target.received] == ["request"]
        assert [item["rid"] for item in healthy.received] == ["warmup"]


def test_pd_retires_idle_connections_before_backend_close(router):
    _, workers = router
    prefill, decode_worker = workers
    prefill.stale_after_s = 5
    prefill.result = response(3, 1, [1] * 12)
    decode_worker.result = response(3, 1, [0] * 12)
    with generate(router, rid="idle-first") as result:
        assert decode(json.load(result)["meta_info"]["routed_experts"]) == [1] * 12
    time.sleep(5.5)
    with generate(router, rid="idle-second") as result:
        assert decode(json.load(result)["meta_info"]["routed_experts"]) == [1] * 12
    assert prefill.stale_resets == []
    for worker in workers:
        assert len(worker.wire_attempts) == len(worker.received) == 2
        assert worker.wire_attempts[0][0] != worker.wire_attempts[1][0]
        assert [request["rid"] for request in worker.received] == ["idle-first", "idle-second"]
    rooms = [request["bootstrap_room"] for request in prefill.received]
    assert len(set(rooms)) == 2
    assert rooms == [request["bootstrap_room"] for request in decode_worker.received]


@pytest.mark.parametrize("completion,start,missing", [(4, 1, False), (1, 0, True), (0, 0, True)])
def test_pd_native_routes_cover_prompt_once(router, completion, start, missing):
    _, (prefill, worker) = router
    p = [10] * ((3 - start) * 4)
    d = [99] * (max(0, 3 + completion - 1 - start) * 4)
    if completion > 1:
        d[len(p) :] = [20] * ((completion - 1) * 4)
    prefill.result = response(3, 1, p)
    worker.result = response(3, completion, None if missing else d)
    with generate(router, start=start) as result:
        raw = result.read()
        assert int(result.headers["Content-Length"]) == len(raw)
        actual = decode(json.loads(raw)["meta_info"]["routed_experts"])
    expected = p[: max(0, 3 + completion - 1 - start) * 4] + ([20] * ((completion - 1) * 4) if completion > 1 else [])
    assert actual == expected
    assert prefill.received[-1]["return_routed_experts"] is True
    assert worker.received[-1]["routed_experts_start_len"] == start


@pytest.mark.parametrize("corruption", ["missing"])
def test_pd_router_rejects_incomplete_success_routes(router, corruption):
    _, (_, worker) = router
    worker.result = response(3, 3, [99] * 12 + [20] * 8)
    meta = worker.result["meta_info"]
    if corruption == "base64":
        meta["routed_experts"] = "!"
    elif corruption == "shape":
        meta["routed_experts"] = encode([1])
    elif corruption == "missing":
        del meta["routed_experts"]
    else:
        meta["prompt_tokens"] = 5
    with pytest.raises(HTTPError) as error:
        generate(router)
    assert error.value.code == 502
    assert "routing" in error.value.read().decode().lower()


@pytest.mark.parametrize("split", [True])
def test_pd_sse_handles_split_utf8_crlf_and_final_with_done(router, split):
    _, (prefill, worker) = router
    prefill.result = response(3, 1, [10] * 12)
    final = response(3, 3, [99] * 12 + [20] * 8)
    body = ("id: route\r\ndata: " + json.dumps(final, ensure_ascii=False) + "\r\n\r\ndata: [DONE]\r\n\r\n").encode()
    worker.result = [bytes([b]) for b in body] if split else [body]
    with generate(router, stream=True) as result:
        assert result.headers.get("Content-Length") is None
        raw = result.read().decode()
    assert "id: route" in raw and "中文" in raw and "[DONE]" in raw
    data = next(line[6:] for line in raw.splitlines() if line.startswith("data: {"))
    assert decode(json.loads(data)["meta_info"]["routed_experts"]) == [10] * 12 + [20] * 8
    assert prefill.received[-1]["stream"] is False
    assert worker.received[-1]["stream"] is True


@pytest.mark.parametrize("stream,prefill_status", [(True, 503)])
def test_pd_prefill_failure_is_not_hidden_by_decode_error(router, stream, prefill_status):
    _, (prefill, worker) = router
    prefill.disconnect = prefill_status is None
    prefill.response_status = prefill_status or 200
    worker.response_status, worker.response_gate = 500, threading.Event()
    outcome = {}

    def request():
        try:
            with generate(router, stream=stream) as result:
                outcome.update(code=result.status, body=result.read().decode())
        except HTTPError as error:
            outcome.update(code=error.code, body=error.read().decode())
        except Exception as error:
            outcome["exception"] = repr(error)

    client = threading.Thread(target=request, daemon=True)
    client.start()
    try:
        marker = "Prefill HTTP request failed" if prefill_status is None else "Prefill HTTP error response"
        deadline = time.monotonic() + 3
        while marker not in prefill.router_log_path.read_text() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker in prefill.router_log_path.read_text()
        assert client.is_alive(), "The pending D response must settle before the same rid can be retried"
    finally:
        worker.response_gate.set()
        client.join(timeout=5)
    assert not client.is_alive()
    assert outcome.get("code") == (prefill_status or 502), outcome
    body = outcome["body"].lower()
    assert "prefill" in body
    assert len(prefill.received) == len(worker.received) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("router", ["pd-empty-prefill"], indirect=True)
async def test_pd_worker_recovery_uses_the_native_predispatch_receipt(router, monkeypatch):
    import asyncio
    from argparse import Namespace
    from types import SimpleNamespace

    import httpx

    from relax.engine.rollout.sglang_rollout import _post_generation
    from relax.utils import http_utils

    url, (p, d) = router
    first_failure = asyncio.Event()
    errors = []

    async def observe(response):
        if response.status_code == 503:
            await response.aread()
            errors.append(response.json())
            first_failure.set()

    def register_prefill():
        with urlopen(
            Request(
                url + "/workers",
                data=json.dumps({"url": p.url, "worker_type": "prefill", "bootstrap_port": 1}).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=5,
        ) as response:
            assert response.status == 202
        deadline = time.monotonic() + 6
        while True:
            with urlopen(url + "/workers", timeout=2) as response:
                workers = json.load(response)["workers"]
            if len(workers) == 4 and all(worker["is_healthy"] for worker in workers):
                return
            assert time.monotonic() < deadline, workers
            time.sleep(0.01)

    async with httpx.AsyncClient(event_hooks={"response": [observe]}) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
        task = asyncio.create_task(
            _post_generation(
                Namespace(fully_async=True, router_cb_timeout_duration_secs=0),
                SimpleNamespace(abort_event=asyncio.Event()),
                url + "/generate",
                {"input_ids": [1, 2, 3], "sampling_params": {"max_new_tokens": 1}},
                None,
                False,
            )
        )
        try:
            await asyncio.wait_for(first_failure.wait(), timeout=5)
            assert errors[0]["error"]["code"] == "no_available_workers"
            assert not p.received and not d.received
            await asyncio.to_thread(register_prefill)
            result = await asyncio.wait_for(task, timeout=10)
            assert result["text"] == "中文"
            assert len(p.received) == len(d.received) == 1
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
