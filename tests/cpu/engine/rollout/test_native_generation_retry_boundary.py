# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Native generation uses one wire attempt after dispatch uncertainty."""

import asyncio
from argparse import Namespace
from functools import partial
from types import SimpleNamespace

import httpx
import pytest

from relax.distributed.replay_manager.backend.sglang import post_generation_request
from relax.utils import http_utils


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["http", "body"])
async def test_anonymous_generation_never_masks_uncertain_dispatch_with_a_resend(failure):
    sent = []

    async def transport(request):
        sent.append(request)
        if len(sent) == 1:
            if failure == "body":
                raise httpx.ReadError("response lost after dispatch", request=request)
            return httpx.Response(502, headers={"x-sglang-pd-cleanup": "unconfirmed"}, json={"error": "decode failed"})
        return httpx.Response(200, json={"meta_info": {}, "text": "another generation"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(httpx.ReadError if failure == "body" else httpx.HTTPStatusError):
            await post_generation_request(
                None,
                partial(http_utils.post, client=client),
                "http://router/generate",
                {"input_ids": [1]},
                headers=None,
                fail_fast_no_workers=False,
            )
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_native_generation_retains_recovery_after_explicit_predispatch_no_workers(monkeypatch):
    from relax.engine.rollout.sglang_rollout import _post_generation

    sent = []

    async def transport(request):
        sent.append(request)
        if len(sent) == 1:
            return httpx.Response(503, json={"error": {"code": "no_available_workers"}})
        return httpx.Response(200, json={"meta_info": {}, "text": "one generation"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
        result = await _post_generation(
            Namespace(fully_async=True, router_cb_timeout_duration_secs=0),
            SimpleNamespace(abort_event=asyncio.Event()),
            "http://router/generate",
            {"input_ids": [1]},
            None,
            False,
        )
    assert result["text"] == "one generation" and len(sent) == 2
