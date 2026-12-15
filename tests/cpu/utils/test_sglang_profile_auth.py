# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from relax.utils import http_utils, profile_utils


@pytest.mark.asyncio
async def test_profile_start_stop_send_worker_admin_credentials(monkeypatch, tmp_path):
    key = tmp_path / "admin.key"
    key.write_text("profile-test-key")
    key.chmod(0o600)
    monkeypatch.setenv("FSDPTURBO_ADMIN_KEY_FILE", str(key))
    args = SimpleNamespace(
        train_backend="fsdp_turbo",
        sglang_profile=True,
        sglang_profile_steps=None,
        sglang_profile_step_start=None,
        sglang_profile_step_end=None,
        sglang_profile_output_dir=str(tmp_path),
        sglang_profile_num_steps=0,
        sglang_profile_activities=["CPU"],
        sglang_profile_by_stage=False,
        sglang_profile_with_stack=False,
        sglang_profile_record_shapes=False,
    )
    monkeypatch.setattr(profile_utils, "_get_sglang_worker_urls", AsyncMock(return_value=["http://worker"]))
    requests = []

    async def post(url, payload, **kwargs):
        requests.append((url, kwargs.get("headers")))
        if kwargs.get("headers") != {"Authorization": "Bearer profile-test-key"}:
            raise RuntimeError("unauthorized")
        return {}

    monkeypatch.setattr(http_utils, "post", post)
    await profile_utils.start_sglang_profile(args, 0)
    await profile_utils.stop_sglang_profile(args, 0)
    assert requests == [
        ("http://worker/start_profile", {"Authorization": "Bearer profile-test-key"}),
        ("http://worker/stop_profile", {"Authorization": "Bearer profile-test-key"}),
    ]
