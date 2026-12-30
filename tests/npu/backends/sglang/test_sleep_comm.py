# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check the patched SGLang scheduler's sleep-comm protocol over CPU Gloo."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.distributed import communication_op
from sglang.srt.hardware_backend.npu import sleep_comm
from sglang.srt.managers.scheduler_components import weight_updater
from sglang.srt.utils.sleep_comm import register_sleep_comm_backend


def _retry_resume(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        with pytest.MonkeyPatch.context() as patch:
            group = SimpleNamespace(cpu_group=dist.group.WORLD, world_size=2)
            patch.setattr(weight_updater, "get_parallel", lambda: SimpleNamespace(tp_group=group))
            patch.setattr(communication_op, "_control_request_groups", lambda: [group])
            patch.setattr(sleep_comm, "_world_cpu_group", lambda: group.cpu_group)
            patch.setattr(torch, "get_device_module", lambda: torch.cpu)

            # Only replace device operations. The scheduler and backend votes use real collectives.
            backend = sleep_comm.NPUSleepCommBackend
            register_sleep_comm_backend(backend)
            patch.setattr(backend, "unsupported_reason", Mock(return_value=None))
            patch.setattr(backend, "release", Mock())
            failure = RuntimeError("injected final sync failure") if rank == 1 else None
            resume = Mock(side_effect=[failure, None])
            patch.setattr(backend, "resume", resume)
            adapter = Mock()
            manager = weight_updater.SchedulerWeightUpdaterManager(
                tp_worker=None,
                draft_worker=None,
                memory_saver_adapter=adapter,
                flush_cache=lambda **kwargs: True,
                is_fully_idle=lambda **kwargs: True,
            )
            tags = [GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH, backend.tag]
            released = manager.release_memory_occupation(SimpleNamespace(tags=tags))
            assert released.success, released.message

            request = SimpleNamespace(tags=None)
            first = manager.resume_memory_occupation(request)
            pending = manager.offload_tags.copy()
            retry = manager.resume_memory_occupation(request)
            dist.barrier()

            assert not first.success
            assert pending == {backend.tag, GPU_MEMORY_TYPE_CUDA_GRAPH}
            assert retry.success, retry.message
            assert not manager.offload_tags
            adapter.resume.assert_called_once_with(GPU_MEMORY_TYPE_KV_CACHE)
            assert resume.call_count == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_sleep_comm_retry_after_one_rank_fails(tmp_path):
    torch.multiprocessing.spawn(_retry_resume, args=((tmp_path / "store").as_uri(),), nprocs=2)
