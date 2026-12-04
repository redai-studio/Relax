# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Real FSDP buffers/Gloo reductions; CUDA stream scheduling is outside CPU
scope."""

import json
import multiprocessing
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist


def _worker(rank, rendezvous, output):
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
    from megatron.core.distributed.fsdp.src.megatron_fsdp import param_and_grad_buffer as fsdp
    from megatron.core.distributed.fsdp.src.megatron_fsdp.mixed_precision import MixedPrecisionPolicy

    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        singletons = [dist.new_group([r], backend="gloo") for r in range(2)]
        event = SimpleNamespace(wait=lambda: None)
        stream = SimpleNamespace(wait_stream=lambda other: None, record_event=lambda: event)
        results = []
        cases = [
            ([False], torch.bfloat16),
            ([False], torch.float32),
            ([True], torch.bfloat16),
            ([False, True], torch.bfloat16),
            ([True, False], torch.bfloat16),
        ]
        # Gloo lacks the NCCL coalesced API. Only batching/stream boundaries are
        # replaced; each production reduce_scatter_tensor executes over Gloo.
        with (
            patch.object(torch.cuda, "current_stream", return_value=stream),
            patch.object(torch.cuda, "stream", side_effect=lambda _: nullcontext()),
            patch.object(fsdp, "_coalescing_manager", side_effect=lambda _: nullcontext()),
        ):
            for sharding, comm_dtype in cases:
                config = DistributedDataParallelConfig(data_parallel_sharding_strategy="optim_grads_params")
                groups = []
                for bucket_id, sharded in enumerate(sharding):
                    params = [torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))]
                    buffer = fsdp.DataParallelBuffer(
                        config,
                        params,
                        is_data_distributed=sharded,
                        bucket_id=bucket_id,
                        dtype=torch.float32,
                        device=torch.device("cpu"),
                        data_parallel_group=dist.group.WORLD if sharded else singletons[rank],
                        gradient_scaling_factor=None,
                    )
                    buffer.init_data(torch.zeros(buffer.data_size, dtype=torch.float32))
                    groups.append(SimpleNamespace(main_grad_buffer=buffer, params=params, hsdp_comm_gbuf=None))
                container = SimpleNamespace(
                    ddp_config=config,
                    mp_policy=MixedPrecisionPolicy(grad_comm_dtype=comm_dtype),
                    parameter_groups=groups,
                    num_buckets=len(groups),
                    dist_index=SimpleNamespace(use_hybrid_fsdp=False),
                )
                pipeline = fsdp.GradReducePipeline(container)
                for microbatch in range(1, 5):
                    for group, sharded in zip(groups, sharding, strict=True):
                        buffer = group.main_grad_buffer
                        if sharded:
                            buffer.fetch_bucket(dtype=comm_dtype).data.fill_(microbatch * (rank + 1))
                        else:
                            buffer.data.add_(microbatch)
                    pipeline._bucket_group_gradient_reduce(list(range(len(groups))), async_op=False)
                results.append(
                    [
                        {"sharded": sharded, "values": group.main_grad_buffer.data.tolist()}
                        for group, sharded in zip(groups, sharding, strict=True)
                    ]
                )
        Path(output, f"rank-{rank}.json").write_text(json.dumps(results))
    finally:
        dist.destroy_process_group()


def test_fsdp_mixed_dtype_gradient_accumulation_uses_each_bucket_sharding(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=_worker, args=(rank, str(tmp_path / "rdzv"), str(tmp_path))) for rank in range(2)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=90)
        assert all(not worker.is_alive() and worker.exitcode == 0 for worker in workers)
        for rank in range(2):
            for case in json.loads((tmp_path / f"rank-{rank}.json").read_text()):
                for bucket in case:
                    # EDP1: 1+2+3+4=10. EDP2: each microbatch sums j+2j, total30.
                    expected = 30.0 if bucket["sharded"] else 10.0
                    assert bucket["values"] and all(value == expected for value in bucket["values"]), bucket
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=5)
