# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""DCS bucket failures release the update lock without hiding the original
error."""

from types import SimpleNamespace

import pytest
import torch

from relax.distributed.checkpoint_service.backends import device_direct


@pytest.mark.parametrize("release_fails", [False, True])
@pytest.mark.parametrize("receiver_flat, sender_flat", [(False, True), (True, True), (True, False)])
def test_http_failure_releases_dcs_lock_preserves_error_and_does_not_advance_progress(
    monkeypatch, release_fails, receiver_flat, sender_flat
):
    from relax.backends.megatron.sglang import FlattenedTensorBucket

    monkeypatch.setattr(FlattenedTensorBucket, "supports_multi_dtypes", sender_flat)
    calls = []
    original_error = RuntimeError("HTTP 400: partial weights")

    def get(value):
        if value == "http":
            raise original_error
        if value == "release":
            calls.append("release")
            if release_fails:
                raise RuntimeError("lock actor stopped")
        return value

    monkeypatch.setattr(device_direct.ray, "get", get)
    monkeypatch.setattr(device_direct.dist, "broadcast", lambda *args, **kwargs: SimpleNamespace(wait=lambda: None))
    state = SimpleNamespace(
        _group_name="slime-pp_7",
        _model_update_groups=object(),
        weight_version=1,
        lock=SimpleNamespace(
            acquire=SimpleNamespace(remote=lambda: True), release=SimpleNamespace(remote=lambda: "release")
        ),
        rollout_topology={"0": {}},
        _batch_request=lambda *args, **kwargs: "http",
    )
    progress = SimpleNamespace(update=lambda count: calls.append("progress"))
    shard = SimpleNamespace(native_flat_bucket=True, observe_native=lambda values: None) if receiver_flat else None
    with pytest.raises(RuntimeError) as error:
        device_direct.DeviceDirectBackend._update_bucket_weights_from_distributed(
            state, [("weight", torch.ones(2)), ("scale", torch.ones(1))], progress, shard=shard
        )
    assert error.value is original_error
    assert calls == ["release"]
    assert isinstance(getattr(state, "_failed_native_flat_bucket", None), torch.Tensor) == (
        receiver_flat and sender_flat
    )
