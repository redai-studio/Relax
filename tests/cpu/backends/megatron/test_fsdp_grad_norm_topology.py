# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise actual FSDP factory and norm reductions across dense/expert
topologies."""

from datetime import timedelta
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_topology(rank, url):
    import megatron.core.optimizer as factory
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
    from megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer import (
        BucketingPolicy,
        ParamAndGradBuffer,
        _get_parameter_groups,
    )
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.optimizer.optimizer import ChainedOptimizer
    from megatron.core.process_groups_config import ProcessGroupCollection
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Replicate, Shard

    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=4, timeout=timedelta(seconds=90))
    try:
        groups = {}
        for ranks in [(0,), (1,), (2,), (3,), (0, 1), (2, 3), (0, 2), (1, 3), (0, 1, 2, 3)]:
            groups[ranks] = dist.new_group(list(ranks), backend="gloo")

        def group(partition):
            return groups[next(tuple(r) for r in partition if rank in r)]

        single = [(0,), (1,), (2,), (3,)]
        allr = [(0, 1, 2, 3)]
        pairs = [(0, 1), (2, 3)]
        cross = [(0, 2), (1, 3)]

        # These replacements isolate GPU optimizer allocation only. Product parameter
        # grouping, factory group selection, filtering and DTensor conversion remain real.
        def adam(**kwargs):
            return SimpleNamespace(param_groups=kwargs["params"])

        def wrapper(opt, config, scaler, init_state_fn, **kwargs):
            result = object.__new__(DistributedOptimizer)
            result.optimizer = opt
            result.config = config
            return result

        factory.Adam = adam
        factory.USING_PYTORCH_OPTIMIZER = False
        factory.DistributedOptimizer = wrapper
        results = []
        for layout, tp, dp, ep, etp, edp in [
            ("tp4_ep2_etp1", allr, single, pairs, single, cross),
            ("tp1_ep4_etp1", single, allr, allr, single, single),
            ("tp2_ep2_etp2", pairs, cross, cross, pairs, single),
            ("tp1_ep1_etp2", single, allr, single, pairs, cross),
        ]:
            for strategy in ("no_shard", "optim", "optim_grads_params"):
                pg = ProcessGroupCollection()
                for name, part in [
                    ("tp", tp),
                    ("mp", tp),
                    ("dp", dp),
                    ("dp_cp", dp),
                    ("ep", ep),
                    ("expt_tp", etp),
                    ("expt_dp", edp),
                ]:
                    setattr(pg, name, group(part))
                pg.tp_ep_pp = group(allr if layout != "tp4_ep2_etp1" else pairs)
                pg.intra_dist_opt = groups[(0, 1, 2, 3)]
                ddp = DistributedDataParallelConfig(
                    use_megatron_fsdp=True, use_distributed_optimizer=True, data_parallel_sharding_strategy=strategy
                )
                config = factory.OptimizerConfig(lr=0.001, use_distributed_optimizer=True)
                if layout == "tp1_ep1_etp2":
                    # EP1 TE experts retain allreduce=True, but FSDP uses the expert mesh.
                    # ETP weight shards 7,8 have EDP copies; bias 3 is ETP replicated.
                    dense = 1.0 if strategy == "no_shard" else float(rank + 1)
                    eb = 3.0 if strategy == "no_shard" else float(3 + 2 * (rank // 2))
                    ew = float(7 + rank % 2) if strategy == "no_shard" else float(7 + rank)
                    expected = {
                        "dense_shard": 1.0 if strategy == "no_shard" else 30.0,
                        "dense_replica": 25.0 if strategy == "no_shard" else 100.0,
                        "expert_bias": 9.0 if strategy == "no_shard" else 34.0,
                        "expert_weight": 113.0 if strategy == "no_shard" else 294.0,
                    }
                elif strategy == "no_shard":
                    dense = float(
                        rank + 1 if layout == "tp4_ep2_etp1" else (1 if layout == "tp1_ep4_etp1" else rank % 2 + 1)
                    )
                    eb = float(
                        3 + rank % 2
                        if layout == "tp4_ep2_etp1"
                        else (3 + rank if layout == "tp1_ep4_etp1" else 3 + rank // 2)
                    )
                    ew = float(7 + rank % 2 if layout == "tp4_ep2_etp1" else 7 + rank)
                    expected = {
                        "dense_shard": 30.0
                        if layout == "tp4_ep2_etp1"
                        else (1.0 if layout == "tp1_ep4_etp1" else 5.0),
                        "dense_replica": 25.0,
                        "expert_bias": 25.0 if layout != "tp1_ep4_etp1" else 86.0,
                        "expert_weight": 113.0 if layout == "tp4_ep2_etp1" else 294.0,
                    }
                else:
                    dense = float(rank + 1)
                    eb = float(3 + 2 * (rank // 2) if layout == "tp2_ep2_etp2" else rank + 3)
                    ew = float(rank + 7)
                    # Every DP optimizer shard contributes; only TP replicas are excluded.
                    expected = {
                        "dense_shard": 30.0,
                        "dense_replica": {"tp4_ep2_etp1": 25.0, "tp1_ep4_etp1": 100.0, "tp2_ep2_etp2": 50.0}[layout],
                        "expert_bias": 34.0 if layout == "tp2_ep2_etp2" else 86.0,
                        "expert_weight": 294.0,
                    }
                values = {"dense_shard": dense, "dense_replica": 5.0, "expert_bias": eb, "expert_weight": ew}
                model = torch.nn.Module()
                model.block = torch.nn.Module()
                model.block.experts = torch.nn.Module()
                originals = {}
                for name in values:
                    p = torch.nn.Parameter(torch.zeros(2))
                    p.allreduce = name.startswith("dense") or layout == "tp1_ep1_etp2"
                    p.tensor_model_parallel = name == "dense_shard" or (
                        name == "expert_weight" and layout in ("tp2_ep2_etp2", "tp1_ep1_etp2")
                    )
                    p.shared = False
                    originals[name] = p
                    owner = model.block.experts if name.startswith("expert") else model
                    owner.register_parameter(name, p)
                meshes = {
                    True: DeviceMesh.from_group(pg.dp_cp, "cpu"),
                    False: DeviceMesh.from_group(pg.expt_dp, "cpu"),
                }

                def dt(value, expert):
                    return DTensor.from_local(
                        torch.tensor([value, 0.0]),
                        meshes[not expert],
                        [Replicate() if strategy == "no_shard" else Shard(0)],
                        run_check=False,
                    )

                buffer = object.__new__(ParamAndGradBuffer)
                buffer.parameter_groups, _, _ = _get_parameter_groups(
                    model, BucketingPolicy(data_parallel_sharding_strategy=strategy), {}
                )
                buffer.param_to_name = {p: n for n, p in model.named_parameters()}
                buffer.dist_main_weight = {
                    buffer.param_to_name[p]: dt(0.0, pg.is_expert_param)
                    for pg in buffer.parameter_groups
                    for p in pg.params
                }
                buffer.dist_index = None
                converted = {n.rsplit(".", 1)[-1]: p for n, p in buffer._init_optimizer_named_parameters()}
                model.ddp_config = ddp
                model.config = SimpleNamespace(context_parallel_size=1)
                for name, p in converted.items():
                    p.__fsdp_param__ = True
                    # Restore after all mixed buckets have been converted: catch late-bound
                    # reset closures and preserve TE's original communication attribute.
                    p._megatron_fsdp_is_expert = not name.startswith("expert")
                    p.reset_attribute()
                    assert p.allreduce == originals[name].allreduce
                    p.grad = dt(values[name], name.startswith("expert"))
                    owner = model.block.experts if name.startswith("expert") else model
                    owner.register_parameter(name, p)
                optimizer = factory.get_megatron_optimizer(
                    config, [model], config_overrides={}, use_gloo_process_groups=False, pg_collection=pg
                )
                actual = {}
                for name, p in converted.items():
                    grads = optimizer._filter_grads_for_norm([p])
                    sq = sum((g.double().square().sum() for g in grads), torch.zeros((), dtype=torch.float64))
                    dist.all_reduce(sq, group=optimizer.get_grad_stats_parallel_group())
                    actual[name] = sq.item()
                # Only redirect the CUDA scalar allocation. Execute real zero counting
                # and Gloo reduction to protect its pre-existing policy while norms change.
                original_zeros = torch.zeros

                def cpu_zeros(*args, **kwargs):
                    if kwargs.get("device") == "cuda":
                        kwargs["device"] = "cpu"
                    return original_zeros(*args, **kwargs)

                with patch.object(torch, "zeros", cpu_zeros):
                    zero_count = optimizer.count_zeros()
                    chained_zero_count = ChainedOptimizer([optimizer]).count_zeros()
                expected_zeros = (
                    (16 if layout == "tp4_ep2_etp1" else (4 if layout in ("tp1_ep4_etp1", "tp1_ep1_etp2") else 8))
                    if strategy == "no_shard"
                    else 16
                )
                assert zero_count == chained_zero_count == expected_zeros
                result = {
                    "layout": layout,
                    "strategy": strategy,
                    "rank": rank,
                    "expected": expected,
                    "actual": actual,
                    "pass": actual == expected,
                    "norm_group": dist.get_process_group_ranks(optimizer.get_grad_stats_parallel_group()),
                    "zero_group": dist.get_process_group_ranks(
                        getattr(optimizer, "grad_zero_count_parallel_group", optimizer.get_grad_stats_parallel_group())
                    ),
                }
                results.append(result)
        gathered = [None] * 4 if rank == 0 else None
        dist.gather_object(results, gathered, dst=0)
        if rank == 0:
            failures = [result for worker_results in gathered for result in worker_results if not result["pass"]]
            assert not failures, failures
    finally:
        dist.destroy_process_group()


def test_fsdp_norm_counts_each_model_shard_once(tmp_path):
    pytest.importorskip("megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer")
    if not dist.is_gloo_available():
        pytest.skip("Requires the CPU Gloo backend")
    context = mp.spawn(_check_topology, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4, join=False)
    try:
        deadline = monotonic() + 150
        while not context.join(timeout=1):
            if monotonic() >= deadline:
                pytest.fail("FSDP topology CPU workers exceeded 150 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
