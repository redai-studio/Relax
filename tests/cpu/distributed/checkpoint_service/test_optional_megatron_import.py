# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Checkpoint-service imports must not require the optional Megatron stack."""

from __future__ import annotations

import subprocess
import sys
import textwrap


_BLOCK_MEGATRON = """
import importlib.abc
import sys

class BlockMegatron(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "megatron" or fullname.startswith("megatron."):
            raise ModuleNotFoundError("blocked for test", name=fullname)
        return None

sys.meta_path.insert(0, BlockMegatron())
"""


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_BLOCK_MEGATRON + code)],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


def test_checkpoint_service_imports_without_megatron():
    result = _run("\nimport relax.distributed.checkpoint_service\n")
    assert result.returncode == 0, result.stderr


def test_device_direct_use_reports_clear_missing_megatron_dependency():
    result = _run(
        """
from relax.distributed.checkpoint_service.backends.device_direct import _load_megatron_dependencies

try:
    _load_megatron_dependencies()
except ModuleNotFoundError as exc:
    assert "requires the optional Megatron dependencies" in str(exc)
else:
    raise AssertionError("DeviceDirect dependency load unexpectedly succeeded")
"""
    )
    assert result.returncode == 0, result.stderr


def _exercise_rollout_registration():
    import asyncio
    import json
    from argparse import Namespace
    from unittest.mock import patch

    import httpx
    import torch

    from relax.distributed.checkpoint_service.backends import device_direct
    from relax.distributed.checkpoint_service.client.engine import create_client

    requests = []

    def respond(request):
        requests.append(request)
        if request.method == "DELETE" and sum(r.method == "DELETE" for r in requests) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"rank": 3})

    async def lifecycle():
        session = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        metadata = {"actor_id": "rollout-owner", "num_gpus_per_engine": 2}
        with (
            patch.object(httpx, "AsyncClient", return_value=session),
            patch.object(device_direct, "device_module", torch.cpu),
        ):
            client = await create_client(
                Namespace(megatron_to_hf_mode="bridge"), "http://coordinator", "rollout", 3, metadata=metadata
            )
        backend = client.backend
        try:
            assert client.is_registered and client.rank == 3
            assert isinstance(backend, device_direct.DeviceDirectBackend)
            assert backend._rollout_bucket_splitter is None
            await client.unregister()
            assert client.is_registered
            await client.unregister()
            assert not client.is_registered
            assert [r.method for r in requests] == ["POST", "DELETE", "DELETE"]
            assert [r.url.path for r in requests] == ["/register", "/unregister", "/unregister"]
            assert json.loads(requests[0].content)["metadata"] == metadata
            assert dict(requests[1].url.params) == {"role": "rollout", "rank": "3"}
            # An actual export operation must still load the original optional implementation.
            try:
                list(backend._named_params_and_buffers())
            except ModuleNotFoundError as exc:
                assert "requires the optional Megatron dependencies" in str(exc)
            else:
                raise AssertionError("Weight enumeration did not request Megatron")
            # The optional Bridge buffer path must also request its original backend.
            try:
                backend._should_sync_tensor("model.buffer", torch.zeros(1))
            except ModuleNotFoundError as exc:
                assert exc.name.startswith("megatron")
            else:
                raise AssertionError("Buffer conversion did not request Bridge")
        finally:
            await session.aclose()
            backend.http_client.close()
            backend._thread_pool.shutdown()

    asyncio.run(lifecycle())


def test_rollout_registers_and_unregisters_without_loading_training_dependencies():
    result = _run(f"\nimport runpy\nrunpy.run_path({__file__!r})['_exercise_rollout_registration']()\n")
    assert result.returncode == 0, result.stderr
