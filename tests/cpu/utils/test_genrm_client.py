# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from relax.utils.genrm_client import genrm_request_lease


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("host", "expected_host"),
    [
        ("2001:db8::1", "2001:db8::1"),
        ("[2001:db8::1]", "2001:db8::1"),
        ("192.0.2.1", "192.0.2.1"),
        ("judge.example.org", "judge.example.org"),
    ],
)
async def test_genrm_lease_sends_requests_to_admitted_endpoint(host: str, expected_host: str) -> None:
    manager = Mock()
    manager.admit_genrm_request.remote = AsyncMock(return_value=(host, 30000))
    manager.finish_genrm_request.remote = AsyncMock(return_value=False)
    requests: list[httpx.Request] = []

    def engine(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"text": "PASS", "meta_info": {"finish_reason": {"type": "stop"}}})

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(engine), trust_env=False) as client,
        genrm_request_lease(manager) as lease,
    ):
        lease.dispatched = True
        response = await client.post(
            f"{lease.url}/generate",
            json={"rid": lease.request_id},
            headers={"x-relax-genrm-rid": lease.request_id},
        )
        response.raise_for_status()
        output = response.json()
        lease.observe_response(output)

    (sent,) = requests
    assert (sent.url.scheme, sent.url.host, sent.url.port, sent.url.path) == (
        "http",
        expected_host,
        30000,
        "/generate",
    )
    assert sent.headers["host"] == sent.url.netloc.decode("ascii")
    assert json.loads(sent.content)["rid"] == sent.headers["x-relax-genrm-rid"] == lease.request_id
    assert output["text"] == "PASS"
    manager.finish_genrm_request.remote.assert_awaited_once_with(lease.request_id, False)
