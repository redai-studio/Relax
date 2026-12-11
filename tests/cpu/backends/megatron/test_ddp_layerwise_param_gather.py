# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def _pending_bucket(buffers, gathered_value):
    buffer = object.__new__(buffers._ParamAndGradBuffer)
    buffer.grad_data = torch.tensor([2.0, gathered_value], dtype=torch.bfloat16)
    buffer.extra_main_grads = []
    local_param = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.bfloat16))
    remote_param = torch.nn.Parameter(torch.tensor([-1.0], dtype=torch.bfloat16))

    # Communication has filled the shared receive buffer, while the parameter
    # still holds its pre-gather value until Megatron completes the work handle.
    work = Mock()
    group = object.__new__(buffers._ParamAndGradBucketGroup)
    group.ddp_config = buffers.DistributedDataParallelConfig(
        use_distributed_optimizer=False,
        overlap_param_gather=True,
        fp8_param_gather=True,
        reuse_grad_buf_for_mxfp8_param_ag=True,
    )
    group.param_gather_handle = buffers._LayerwiseAllGatherHandle([work])
    group.intra_distributed_optimizer_instance_rank = 0
    group.is_first_batch = False
    group.buckets = [
        SimpleNamespace(
            grad_data=buffer.grad_data,
            param_data=None,
            layerwise_params_list=[[local_param], [remote_param]],
            layerwise_gather_list=list(buffer.grad_data.split(1)),
        )
    ]
    return group, buffer, work, remote_param


def test_zero_grad_publishes_pending_layerwise_params_before_resetting_buffers():
    ddp = pytest.importorskip("megatron.core.distributed.distributed_data_parallel")
    buffers = pytest.importorskip("megatron.core.distributed.param_and_grad_buffer")
    dense = _pending_bucket(buffers, 5.0)
    expert = _pending_bucket(buffers, 7.0)

    idle = Mock(param_gather_handle=None, ddp_config=SimpleNamespace(use_distributed_optimizer=False))
    distopt = Mock(param_gather_handle=Mock(), ddp_config=SimpleNamespace(use_distributed_optimizer=True))
    model = SimpleNamespace(
        config=SimpleNamespace(),
        params_with_grad=(),
        bucket_groups=[dense[0], idle, distopt],
        expert_parallel_bucket_groups=[expert[0]],
        buffers=[dense[1]],
        expert_parallel_buffers=[expert[1]],
    )
    # Use DDP directly with no Relax training step or packing settings.
    for _ in range(2):
        ddp.DistributedDataParallel.zero_grad_buffer(model)
    for (group, buffer, work, remote_param), value in ((dense, 5.0), (expert, 7.0)):
        torch.testing.assert_close(remote_param, torch.full_like(remote_param, value))
        torch.testing.assert_close(buffer.grad_data, torch.zeros_like(buffer.grad_data))
        assert group.param_gather_handle is None
        work.wait.assert_called_once()
    idle.start_param_sync.assert_not_called()
    distopt.start_param_sync.assert_not_called()
