# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from relax.distributed.ray import shared_task_startup as module


def test_partial_startup_retains_owner_on_config_until_cleanup_confirmed(monkeypatch):
    args = SimpleNamespace(num_gpus_per_node=1)
    rollout = Mock()
    rollout.close_managed.remote.side_effect = TimeoutError("cleanup unconfirmed")
    monkeypatch.setattr(module.ray, "get", lambda ref, **kwargs: ref)
    monkeypatch.setattr(module.ray, "kill", Mock())
    item = ("teacher", args, {"phase": "teacher"})
    monkeypatch.setattr(
        module, "create_static_inference_manager", Mock(side_effect=RuntimeError("teacher start failed"))
    )

    def start_rollout():
        args._rollout_engine_manager = rollout
        args._shared_startup_pending_owners.append(rollout)
        return rollout

    with pytest.raises(RuntimeError, match="teacher start failed"):
        module.start_shared_task(args, None, [item], start_rollout)
    assert args._shared_startup_pending_owners == [rollout]
    with pytest.raises(TimeoutError, match="cleanup unconfirmed"):
        module.retry_shared_startup_cleanup(args)
    assert args._shared_startup_pending_owners == [rollout]
    with pytest.raises(RuntimeError, match="unconfirmed cleanup owners"):
        module.prepare_shared_task(args, None)
    rollout.close_managed.remote.side_effect = None
    assert module.retry_shared_startup_cleanup(args)
    module.ray.kill.assert_called_once_with(rollout)
    assert not hasattr(args, "_shared_startup_pending_owners")
