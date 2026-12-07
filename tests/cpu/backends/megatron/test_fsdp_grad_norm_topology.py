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
        make_fsdp_dtensor,
    )
    from megatron.core.distributed.fsdp.src.megatron_fsdp.utils import FSDPDistributedIndex
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.optimizer.optimizer import ChainedOptimizer
    from megatron.core.process_groups_config import ProcessGroupCollection
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Shard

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
                dense_ranks = {
                    "tp4_ep2_etp1": [[0, 1, 2, 3]],
                    "tp1_ep4_etp1": [[0], [1], [2], [3]],
                    "tp2_ep2_etp2": [[0, 1], [2, 3]],
                    "tp1_ep1_etp2": [[0], [1], [2], [3]],
                }[layout]
                expert_ranks = {
                    "tp4_ep2_etp1": [[rank % 2], [rank % 2 + 2]],
                    "tp1_ep4_etp1": [[rank]],
                    "tp2_ep2_etp2": [[rank // 2 * 2, rank // 2 * 2 + 1]],
                    "tp1_ep1_etp2": [[0, 1], [2, 3]],
                }[layout]
                dense_mesh = DeviceMesh.from_group(
                    [pg.dp_cp, pg.tp], "cpu", mesh=torch.tensor(dense_ranks), mesh_dim_names=("dp", "tp")
                )
                expert_mesh = DeviceMesh.from_group(
                    [pg.expt_dp, pg.expt_tp], "cpu", mesh=torch.tensor(expert_ranks), mesh_dim_names=("dp", "tp")
                )
                index = FSDPDistributedIndex(dense_mesh, dp_shard_dim="dp", tp_dim="tp", expt_device_mesh=expert_mesh)
                originals = {}
                for name in values:
                    dp_size = dist.get_world_size(pg.expt_dp if name.startswith("expert") else pg.dp_cp)
                    p = torch.nn.Parameter(torch.zeros(2 if strategy == "no_shard" else 2 * dp_size))
                    p.allreduce = name.startswith("dense") or layout == "tp1_ep1_etp2"
                    p.tensor_model_parallel = name == "dense_shard" or (
                        name == "expert_weight" and layout in ("tp2_ep2_etp2", "tp1_ep1_etp2")
                    )
                    p.partition_dim = 0 if p.tensor_model_parallel else -1
                    p.shared = False
                    originals[name] = p
                    owner = model.block.experts if name.startswith("expert") else model
                    owner.register_parameter(name, p)

                def dt(value, param, expert):
                    return make_fsdp_dtensor(
                        torch.tensor([value, 0.0]),
                        param,
                        index,
                        is_sharded_param=strategy != "no_shard",
                        is_expert_param=expert,
                    )

                buffer = object.__new__(ParamAndGradBuffer)
                buffer.parameter_groups, _, _ = _get_parameter_groups(
                    model, BucketingPolicy(data_parallel_sharding_strategy=strategy), {}
                )
                buffer.param_to_name = {p: n for n, p in model.named_parameters()}
                buffer.dist_main_weight = {
                    buffer.param_to_name[p]: dt(0.0, p, pg.is_expert_param)
                    for pg in buffer.parameter_groups
                    for p in pg.params
                }
                buffer.dist_index = index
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
                    p.grad = dt(values[name], originals[name], name.startswith("expert"))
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
        # TE split weights and pre-distributed parameters can disagree with legacy
        # tensor_model_parallel flags. Exercise the actual FSDP layout constructor.
        # Select TP1/EP1/ETP2 explicitly; this case is independent of table order.
        pg = ProcessGroupCollection()
        for name, part in (
            ("tp", single),
            ("mp", single),
            ("dp", allr),
            ("dp_cp", allr),
            ("ep", single),
            ("expt_tp", pairs),
            ("expt_dp", cross),
            ("tp_ep_pp", allr),
        ):
            setattr(pg, name, group(part))
        pg.intra_dist_opt = groups[(0, 1, 2, 3)]
        config = factory.OptimizerConfig(lr=0.001, use_distributed_optimizer=True)
        dense_mesh = DeviceMesh.from_group(
            [pg.dp_cp, pg.tp], "cpu", mesh=torch.arange(4).reshape(4, 1), mesh_dim_names=("dp", "tp")
        )
        expert_mesh = DeviceMesh.from_group(
            [pg.expt_dp, pg.expt_tp], "cpu", mesh=torch.arange(4).reshape(2, 2), mesh_dim_names=("dp", "tp")
        )
        index = FSDPDistributedIndex(dense_mesh, dp_shard_dim="dp", tp_dim="tp", expt_device_mesh=expert_mesh)
        for metadata in ("column_false", "row_absent", "true_invalid_dim", "true_no_dim", "already_dtensor"):
            for sharded in (False, True):
                if metadata == "already_dtensor" and not sharded:
                    continue  # This input has a global shape, unlike no_shard's local template.
                raw = torch.nn.Parameter(torch.zeros(2, 2))
                if metadata == "column_false":
                    raw._tensor_parallel_mode = "column"
                    raw.tensor_model_parallel = False
                elif metadata == "row_absent":
                    raw._tensor_parallel_mode = "row"
                elif metadata == "true_invalid_dim":
                    raw.tensor_model_parallel = True
                    raw.partition_dim = -1
                elif metadata == "true_no_dim":
                    raw.tensor_model_parallel = True
                else:
                    raw = torch.nn.Parameter(
                        DTensor.from_local(torch.zeros(2, 2), expert_mesh["tp"], [Shard(0)], run_check=False)
                    )
                raw.allreduce = True
                raw.shared = False
                real_shard = metadata in ("column_false", "row_absent", "already_dtensor")
                value = (rank + 3 if sharded else rank % 2 + 3) if real_shard else (rank // 2 + 5 if sharded else 5)
                grad = make_fsdp_dtensor(
                    torch.full((1 if sharded else 2, 2), float(value)),
                    raw,
                    index,
                    is_sharded_param=sharded,
                    is_expert_param=True,
                )
                model = torch.nn.Module()
                model.block = torch.nn.Module()
                model.block.experts = torch.nn.Module()
                model.block.experts.register_parameter("weight", raw)
                buffer = object.__new__(ParamAndGradBuffer)
                strategy = "optim" if sharded else "no_shard"
                buffer.parameter_groups, _, _ = _get_parameter_groups(
                    model, BucketingPolicy(data_parallel_sharding_strategy=strategy), {}
                )
                buffer.param_to_name = {raw: "block.experts.weight"}
                buffer.dist_main_weight = {"block.experts.weight": grad.detach().clone()}
                buffer.dist_index = index
                param = dict(buffer._init_optimizer_named_parameters())["block.experts.weight"]
                param.__fsdp_param__ = True
                param._megatron_fsdp_is_tp_sharded = not real_shard
                param.reset_attribute()
                param.grad = grad
                model.block.experts.weight = param
                model.ddp_config = DistributedDataParallelConfig(
                    use_megatron_fsdp=True,
                    use_distributed_optimizer=True,
                    data_parallel_sharding_strategy=strategy,
                )
                model.config = SimpleNamespace(context_parallel_size=1)
                optimizer = factory.get_megatron_optimizer(
                    config, [model], config_overrides={}, use_gloo_process_groups=False, pg_collection=pg
                )
                grads = optimizer._filter_grads_for_norm([param])
                squared = sum((g.double().square().sum() for g in grads), torch.zeros((), dtype=torch.float64))
                dist.all_reduce(squared, group=optimizer.get_grad_stats_parallel_group())
                # Each unsharded TP weight has four elements, shards 3 and 4:
                # 4*(3**2+4**2)=100. DP shards have two elements on all ranks:
                # 2*(3**2+4**2+5**2+6**2)=172. Replicas contribute once per EDP
                # shard: 4*5**2=100 or 2*(5**2+6**2)=122.
                expected = (172 if sharded else 100) if real_shard else (122 if sharded else 100)
                results.append(
                    {
                        "metadata": metadata,
                        "strategy": strategy,
                        "rank": rank,
                        "actual": squared.item(),
                        "expected": expected,
                        "pass": squared.item() == expected,
                    }
                )
        # The older ROCm pin is unchanged. On the newer Core the outer
        # strategy has no effect unless the adapter creates an outer axis.
        if hasattr(factory, "FullyShardedDataParallelV2"):
            tp_ranks = torch.arange(4).reshape(2, 2)
            pp_ranks = torch.tensor(pairs[rank // 2]).reshape(2, 1)
            for layout, tp, dp, pp, ranks, instances in [
                ("outer_tp2", pairs, cross, single, tp_ranks, 2),
                ("outer_pp2", single, pairs, cross, pp_ranks, 2),
                ("outer_subworld", single, pairs, single, pp_ranks, 2),
                ("single_instance_tp2", pairs, cross, single, tp_ranks, 1),
                ("single_instance_pp2", single, pairs, cross, pp_ranks, 1),
            ]:
                tp_sharded = tp == pairs
                model_parallel = tp if tp_sharded else pp
                hybrid = instances > 1
                pg = ProcessGroupCollection(
                    tp=group(tp),
                    mp=group(model_parallel),
                    dp=group(dp),
                    dp_cp=group(dp),
                    ep=group(single),
                    expt_tp=group(tp),
                    expt_dp=group(dp),
                    tp_ep_pp=group(model_parallel),
                    intra_dist_opt=group(model_parallel if hybrid else allr),
                    intra_dp_cp=group(single if hybrid else dp),
                    intra_expt_dp=group(single if hybrid else dp),
                    inter_dist_opt=group(dp) if hybrid else None,
                )
                mesh = DeviceMesh.from_group(
                    ([pg.inter_dist_opt] if hybrid else []) + [pg.intra_dp_cp, pg.tp],
                    "cpu",
                    mesh=ranks.unsqueeze(1) if hybrid else ranks,
                    mesh_dim_names=("outer", "dp", "tp") if hybrid else ("dp", "tp"),
                )
                index = FSDPDistributedIndex(
                    mesh,
                    dp_shard_dim="dp",
                    dp_outer_dim="outer" if hybrid else None,
                    tp_dim="tp",
                    hybrid_fsdp_group=pg.dp_cp if hybrid else None,
                    hsdp_outer_dp_shard=hybrid,
                )
                raw = torch.nn.Parameter(torch.zeros(2))
                raw.allreduce = True
                raw.tensor_model_parallel = tp_sharded
                raw.partition_dim = 0 if raw.tensor_model_parallel else -1
                grad = make_fsdp_dtensor(torch.tensor([float(rank + 1)]), raw, index)
                model = torch.nn.Module()
                model.register_parameter("weight", raw)
                buffer = object.__new__(ParamAndGradBuffer)
                buffer.parameter_groups, _, _ = _get_parameter_groups(
                    model, BucketingPolicy(data_parallel_sharding_strategy="optim_grads_params"), {}
                )
                buffer.param_to_name = {raw: "weight"}
                buffer.dist_main_weight = {"weight": grad.detach().clone()}
                buffer.dist_index = index
                param = dict(buffer._init_optimizer_named_parameters())["weight"]
                param.__fsdp_param__ = True
                param.grad = grad
                model.weight = param
                model.ddp_config = DistributedDataParallelConfig(
                    use_megatron_fsdp=True,
                    use_distributed_optimizer=True,
                    data_parallel_sharding_strategy="optim_grads_params",
                    outer_dp_sharding_strategy="optim",
                    num_distributed_optimizer_instances=instances,
                )
                model.config = SimpleNamespace(context_parallel_size=1)
                options = dict(config_overrides={}, use_gloo_process_groups=False, pg_collection=pg)
                if layout == "outer_subworld":
                    try:
                        factory.get_megatron_optimizer(config, [model], **options)
                    except ValueError as err:
                        rejected_world = "full model process group" in str(err)
                    else:
                        rejected_world = False
                    results.append({"layout": layout, "rank": rank, "pass": rejected_world})
                    options["param_group_process_group"] = pg.dp_cp
                optimizer = factory.get_megatron_optimizer(config, [model], **options)
                grads = optimizer._filter_grads_for_norm([param])
                squared = sum((g.double().square().sum() for g in grads), torch.zeros((), dtype=torch.float64))
                dist.all_reduce(squared, group=optimizer.get_grad_stats_parallel_group())
                # Shards contain 1, 2, 3, 4. Only separate models have separate totals.
                expected = (5 if rank < 2 else 25) if layout == "outer_subworld" else 30
                results.append(
                    {
                        "layout": layout,
                        "rank": rank,
                        "expected": expected,
                        "actual": squared.item(),
                        "pass": squared.item() == expected,
                    }
                )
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
