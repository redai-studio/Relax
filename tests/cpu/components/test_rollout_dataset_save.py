# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import errno
import io
import threading
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from ray.exceptions import RayError, RayTaskError

from relax.components.recovery import RecoveryGate
from relax.components.rollout import Rollout
from relax.core.controller import Controller
from relax.engine.rollout.data_source import RolloutDataSource


@pytest.fixture
def rollout(tmp_path):
    component = object.__new__(Rollout.func_or_class.__mro__[1])
    component.config = Namespace(
        use_health_check=True,
        inference_recovery=False,
        eval_interval=None,
        num_rollout=1,
        offload_rollout=False,
        save=str(tmp_path),
        save_interval=100,
        rotate_ckpt=False,
        rollout_global_dataset=False,
    )
    component._recovery_gate = RecoveryGate(component.config, "rollout")
    component.healthy = SimpleNamespace(
        update_heartbeat=SimpleNamespace(remote=Mock()), report_error=SimpleNamespace(remote=Mock())
    )
    component.rollout_manager = SimpleNamespace(generate=SimpleNamespace(remote=AsyncMock(return_value=True)))
    component.data_system_client = SimpleNamespace(async_get_partition_list=AsyncMock(return_value=[]))
    component.data_source = SimpleNamespace(save=SimpleNamespace(remote=AsyncMock()))
    component.step = 0
    component.status = "running"
    component._logger_instance = None
    component._run_task = None
    component._stop_event = asyncio.Event()
    component._eval_error = None
    component._eval_handlers = {}
    return component


@pytest.mark.parametrize("inference_recovery", [False, True])
@pytest.mark.parametrize("storage_errno", [errno.EDQUOT, errno.ENOSPC])
async def test_partial_cursor_write_bypasses_recovery(
    rollout, tmp_path, monkeypatch, storage_errno, inference_recovery
):
    class PartialWriter(io.BufferedWriter):
        def write(self, data):
            if self.tell():
                super().write(data[:1])
                raise OSError(storage_errno, "partial cursor write")
            return super().write(data)

    source = object.__new__(RolloutDataSource)
    source.args = Namespace(rollout_global_dataset=True, save=str(tmp_path), sampling_config=None)
    source.sample_offset = source.epoch_id = source.sample_group_index = source.sample_index = 0
    source.metadata = {}
    source._use_streaming = False
    with monkeypatch.context() as patch:
        patch.setattr("os.fdopen", lambda fd, mode: PartialWriter(io.FileIO(fd, mode)))
        with pytest.raises((OSError, RuntimeError)) as failed:
            source.save(rollout_id=0)
    assert not list((tmp_path / "dataset").iterdir())

    # torch.save can replace the write error while closing the ZIP archive.
    # Send only what the driver actually receives from Ray.
    envelope = RayTaskError("save", "cursor save failed", failed.value)
    error = RayError.from_bytes(envelope.to_bytes()).as_instanceof_cause()
    rollout.data_source.save.remote.side_effect = error
    rollout.config.inference_recovery = inference_recovery
    controller = object.__new__(Controller)
    controller._inference_recovery = object() if inference_recovery else None
    controller._restart_lock = threading.Lock()
    controller._restarting = False
    controller._terminal_service_error = None
    controller._health_check_enabled = True
    controller._recover_inference = Mock()

    with pytest.raises(type(error)) as failure:
        await controller._supervise_service("rollout", rollout.run(), asyncio.Lock())

    assert failure.value is error
    assert rollout.step == 0
    controller._recover_inference.assert_not_called()
    rollout.healthy.report_error.remote.assert_not_called()
