# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist


@pytest.mark.skipif(not torch.cuda.is_available() or not dist.is_nccl_available(), reason="requires one GPU and NCCL")
def test_deepep_buffer_initializes_once_on_first_use(monkeypatch):
    from megatron.core.transformer.moe import fused_a2a

    allocations = []

    class Buffer:
        @staticmethod
        def get_buffer_size_hint(group, **kwargs):
            return 64

        def __init__(self, group, **kwargs):
            self.group = group
            self.__dict__.update(kwargs)
            allocations.append(self)

    monkeypatch.setitem(sys.modules, "_relax_deep_ep_v2", SimpleNamespace(ElasticBuffer=Buffer))
    monkeypatch.setattr(fused_a2a, "ElasticBuffer", None, raising=False)
    monkeypatch.setattr(fused_a2a, "_elastic_buffer", None)
    if dist.is_initialized():
        group = dist.new_group([dist.get_rank()], backend="nccl", use_local_synchronization=True)
    else:
        monkeypatch.setattr(sys, "excepthook", sys.excepthook)
        dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1)
        group = dist.group.WORLD
    try:
        buffer = fused_a2a.get_elastic_buffer(group, 256, 2048, 8)
        assert buffer is fused_a2a.get_elastic_buffer(group, 256, 2048, 8)
        assert allocations == [buffer]
    finally:
        dist.destroy_process_group(group)
