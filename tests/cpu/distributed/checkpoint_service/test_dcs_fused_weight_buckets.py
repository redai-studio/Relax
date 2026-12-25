# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""DCS bucket failures release the update lock without hiding the original
error."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch

from relax.distributed.checkpoint_service.backends import device_direct


@pytest.mark.parametrize("transport", ["ray", "local_future"])
@pytest.mark.parametrize("release_fails", [False, True])
def test_http_failure_releases_dcs_lock_preserves_error_and_does_not_advance_progress(
    monkeypatch, transport, release_fails
):
    calls = []
    original_error = RuntimeError("HTTP 400: partial weights")

    def fake_ray_get(value):
        if value == ["http"]:
            raise original_error
        if value == "release":
            calls.append("release")
            if release_fails:
                raise RuntimeError("lock actor stopped")
        return value

    monkeypatch.setattr(device_direct.ray, "get", fake_ray_get)
    monkeypatch.setattr(device_direct.dist, "broadcast", lambda *args, **kwargs: SimpleNamespace(wait=lambda: None))

    backend = object.__new__(device_direct.DeviceDirectBackend)
    backend._group_name = "slime-pp_7"
    backend._model_update_groups = object()
    backend.weight_version = 1
    backend.lock = SimpleNamespace(
        acquire=SimpleNamespace(remote=lambda: True), release=SimpleNamespace(remote=lambda: "release")
    )
    backend.rollout_topology = {"0": {}}

    if transport == "ray":
        backend._batch_request = lambda *args, **kwargs: ["http"]
    else:
        failed_fut: Future = Future()
        failed_fut.set_exception(original_error)
        backend._batch_request = lambda *args, **kwargs: [failed_fut]

    progress = SimpleNamespace(update=lambda count: calls.append("progress"))
    with pytest.raises(RuntimeError) as error:
        backend._update_bucket_weights_from_distributed([("weight", torch.ones(1))], progress)
    assert error.value is original_error
    assert calls == ["release"]
