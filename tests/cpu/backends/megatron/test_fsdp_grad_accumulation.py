# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Real FSDP buffers/Gloo reductions; CUDA scheduling is tested on GPUs."""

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
            ("singleton_bf16", False, torch.bfloat16, [1, 2, 3, 4], None, False, False),
            ("singleton_fp32", False, torch.float32, [1, 2, 3, 4], None, False, False),
            ("sharded", True, torch.bfloat16, [1, 2, 3, 4], None, False, False),
            ("scaled_bf16", False, torch.bfloat16, [1, 2], 0.25, False, False),
            ("scaled_fp32", False, torch.float32, [1, 2], 0.25, False, False),
            ("fractional", False, torch.bfloat16, [1, 1 / 512], None, False, False),
            ("average", False, torch.bfloat16, [1, 2], 0.25, True, False),
            ("outer_dp", False, torch.float32, [1, 2], 0.25, False, True),
        ]
        # Gloo lacks NCCL coalescing. Only CUDA/batching boundaries are replaced;
        # production reduce-scatter and outer all-reduce execute over Gloo.
        with (
            patch.object(torch.cuda, "current_stream", return_value=stream),
            patch.object(torch.cuda, "Stream", return_value=stream),
            patch.object(torch.cuda, "stream", side_effect=lambda _: nullcontext()),
            patch.object(fsdp, "_coalescing_manager", side_effect=lambda _: nullcontext()),
        ):
            for name, sharded, comm_dtype, increments, scale, average, outer in cases:
                config = DistributedDataParallelConfig(
                    data_parallel_sharding_strategy="optim_grads_params",
                    average_in_collective=average,
                    gradient_reduce_div_fusion=True,
                )
                params = [torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))]
                buffer = fsdp.DataParallelBuffer(
                    config,
                    params,
                    is_data_distributed=sharded,
                    bucket_id=0,
                    dtype=torch.float32,
                    device=torch.device("cpu"),
                    data_parallel_group=dist.group.WORLD if sharded else singletons[rank],
                    gradient_scaling_factor=scale,
                )
                buffer.init_data(torch.zeros(buffer.data_size, dtype=torch.float32))
                container = SimpleNamespace(
                    ddp_config=config,
                    mp_policy=MixedPrecisionPolicy(grad_comm_dtype=comm_dtype),
                    parameter_groups=[
                        SimpleNamespace(
                            main_grad_buffer=buffer,
                            params=params,
                            hsdp_comm_gbuf=None,
                            hfsdp_helper_gbuf=None,
                            sharding_strategy=config.data_parallel_sharding_strategy,
                            is_expert_param=False,
                        )
                    ],
                    num_buckets=1,
                    dist_index=SimpleNamespace(
                        use_hybrid_fsdp=outer, get_outer_fsdp_group=lambda **kwargs: dist.group.WORLD
                    ),
                )
                pipeline = fsdp.GradReducePipeline(container)
                prefixes = []
                for index, increment in enumerate(increments):
                    value = increment * (rank + 1 if sharded or outer else 1)
                    if sharded:
                        buffer.fetch_bucket(dtype=comm_dtype).data.fill_(value)
                    else:
                        buffer.data.add_(value)
                    final = index == len(increments) - 1
                    pipeline._bucket_group_gradient_reduce(
                        [0], async_op=False, outer_fsdp_group_grad_reduce=outer and final, is_last_microbatch=final
                    )
                    prefixes.append(buffer.data.tolist())
                results.append({"case": name, "prefixes": prefixes})
        Path(output, f"rank-{rank}.json").write_text(json.dumps(results))
    finally:
        dist.destroy_process_group()


def test_fsdp_singleton_accumulation_preserves_precision_and_scales_at_boundary(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=_worker, args=(rank, str(tmp_path / "rdzv"), str(tmp_path))) for rank in range(2)]
    expected = {
        "singleton_bf16": [1, 3, 6, 10],
        "singleton_fp32": [1, 3, 6, 10],
        "sharded": [3, 9, 18, 30],
        "scaled_bf16": [1, 0.75],
        "scaled_fp32": [1, 0.75],
        "fractional": [1, 1 + 1 / 512],
        "average": [1, 3],
    }
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=90)
        assert all(not worker.is_alive() and worker.exitcode == 0 for worker in workers)
        for rank in range(2):
            for case in json.loads((tmp_path / f"rank-{rank}.json").read_text()):
                values = [rank + 1, 2.25] if case["case"] == "outer_dp" else expected[case["case"]]
                for actual, reference in zip(case["prefixes"], values, strict=True):
                    assert actual and all(value == reference for value in actual), case
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=5)
