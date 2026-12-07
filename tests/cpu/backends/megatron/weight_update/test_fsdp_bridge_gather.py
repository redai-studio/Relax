# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Checked Bridge export across two DP owners and two PP receivers."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


pytest.importorskip("megatron.core", exc_type=ImportError)


def _export_on_rank(rank, rendezvous):
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Shard

    from relax.backends.megatron.weight_update import hf_weight_iterator_bridge as bridge
    from relax.distributed.weight_sync.source_io import agree_errors
    from relax.utils.types import ParamInfo

    timeout = timedelta(seconds=30)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=rendezvous, timeout=timeout)
    try:
        dp = dist.new_group([0, 1], timeout=timeout)
        pp_groups = [dist.new_group(ranks, timeout=timeout) for ranks in ([0, 2], [1, 3])]
        source_rank = rank % 2
        full = torch.arange(3, dtype=torch.bfloat16)
        weights = {}
        if rank < 2:
            mesh = DeviceMesh.from_group(dp, "cpu", mesh_dim_names=("dp_shard",))
            weights["local"] = DTensor.from_local(
                full.chunk(2)[rank].clone(), mesh, [Shard(0)], shape=full.shape, stride=full.stride()
            )

        def agree(error):
            for message in agree_errors(error, dist.group.WORLD):
                if message is not None:
                    raise RuntimeError(message)

        iterator = object.__new__(bridge.HfWeightIteratorBridge)
        iterator.args = SimpleNamespace(use_megatron_fsdp=True, update_weight_buffer_size=1024)
        iterator.lora_merge_mode = False
        iterator._async_weight_gather = False
        iterator.quantization_config = None
        iterator._hf_weight_fusion_groups = ()
        iterator._expert_router = None
        iterator._bridge_converter = SimpleNamespace(
            init_tasks=lambda: None,
            broadcast_and_apply_configs=lambda **kwargs: None,
            convert=lambda name, tensor: [(name, tensor)],
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(bridge.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
            patch.setattr(bridge, "device_module", torch.cpu)
            patch.setattr(bridge.mpu, "get_pipeline_model_parallel_world_size", lambda: 2)
            patch.setattr(bridge.mpu, "get_pipeline_model_parallel_group", lambda: pp_groups[source_rank])
            patch.setattr(bridge.mpu, "get_expert_model_parallel_world_size", lambda: 1)

            for expert in (False, True):
                name = "mlp.experts.test.weight" if expert else "dense.weight"
                info = ParamInfo(name, full.dtype, full.shape, {"tensor_model_parallel": False}, 6, source_rank)
                iterator._vanilla_key_map = {name: "local"}
                iterator._non_expert_buckets = [] if expert else [[info]]
                iterator._expert_buckets = [[info]] if expert else []
                iterator._expert_broadcast_caches = [({}, {})] if expert else []

                # The short shard has exchanged its size before allocating the DP receive buffers.
                real_empty = torch.empty_like

                def allocate(tensor, *args, **kwargs):
                    if rank == 1 and tensor.dtype == full.dtype and tensor.shape == (2,):
                        raise torch.OutOfMemoryError("injected DP receive allocation failure")
                    return real_empty(tensor, *args, **kwargs)

                with pytest.MonkeyPatch.context() as fault:
                    fault.setattr(torch, "empty_like", allocate)
                    with pytest.raises(RuntimeError, match="injected DP receive allocation failure"):
                        list(iterator.get_hf_weight_chunks_checked(weights, agree))

                [(key, result)] = [
                    item for chunk in iterator.get_hf_weight_chunks_checked(weights, agree) for item in chunk
                ]
                assert key == name
                assert torch.equal(result, full)
    finally:
        dist.destroy_process_group()


def test_checked_fsdp_export_recovers_from_one_dp_allocation_failure(tmp_path):
    mp.spawn(_export_on_rank, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=4)
