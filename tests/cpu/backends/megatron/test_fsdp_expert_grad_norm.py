# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Protect expert contributions to FSDP norms with real CPU DTensors and
groups."""

from datetime import timedelta
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_fsdp_norm(rank: int, rendezvous: str, collection_kind: str) -> None:
    from megatron.core import optimizer as factory
    from megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer import ParamAndGradBuffer
    from megatron.core.optimizer.optimizer import FP32Optimizer, MegatronOptimizer
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Shard

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        singleton_groups = [dist.new_group([member], backend="gloo") for member in range(2)]
        mesh = DeviceMesh.from_group(singleton_groups[rank], "cpu")

        def distributed_tensor(value: float) -> DTensor:
            return DTensor.from_local(torch.tensor([value]), mesh, [Shard(0)], run_check=False)

        for expert_tp_size in (1, 2):
            # TP shards: 1,2. TP replica: 3. Expert weights: 4,5.
            # Expert biases: independent 6,7 for ETP1, replicated 6 for ETP2.
            specs = [
                ("dense_shard", True, True, False, float(rank + 1)),
                ("dense_replica", True, False, False, 3.0),
                ("expert_weight", False, expert_tp_size == 2, False, float(rank + 4)),
                ("expert_bias", False, False, False, float(rank + 6) if expert_tp_size == 1 else 6.0),
                ("shared", False, True, True, 100.0),
                ("unused", False, True, False, None),
            ]
            originals = {}
            for name, allreduce, tp_sharded, shared, _ in specs:
                param = torch.nn.Parameter(torch.zeros(1))
                param.allreduce = allreduce
                param.tensor_model_parallel = tp_sharded
                param.shared = shared
                originals[name] = param
            # These are the inputs to the actual buffer's parameter conversion;
            # no buffer allocation or GPU optimizer constructor is needed here.
            buffer = object.__new__(ParamAndGradBuffer)
            buffer.parameter_groups = [
                SimpleNamespace(params=[p], model_weight_buffer=None, is_expert_param=not p.allreduce)
                for p in originals.values()
            ]
            buffer.param_to_name = {param: name for name, param in originals.items()}
            buffer.dist_main_weight = {name: distributed_tensor(0.0) for name in originals}
            buffer.dist_index = None
            converted = dict(buffer._init_optimizer_named_parameters())
            for decoupled in (False, True):
                expert_group = singleton_groups[rank] if expert_tp_size == 1 else dist.group.WORLD
                collection = SimpleNamespace(tp=dist.group.WORLD, expt_tp=expert_group)
                if collection_kind == "legacy":
                    collection = None
                elif collection_kind == "missing_expert_group":
                    collection = SimpleNamespace(tp=dist.group.WORLD)

                def legacy_expert_group(check_initialized=True):
                    assert collection_kind == "legacy", "Explicit collections must not borrow global expert groups"
                    assert not check_initialized
                    return expert_group

                def cpu_wrapper(_optimizer, config, _init_state_fn):
                    # Isolate the CUDA-only constructor, retaining actual wrapper methods.
                    wrapper = object.__new__(FP32Optimizer)
                    wrapper.config = config
                    return wrapper

                with (
                    patch.object(factory, "FP32Optimizer", cpu_wrapper),
                    patch.object(
                        factory.parallel_state, "get_tensor_model_parallel_group", return_value=dist.group.WORLD
                    ),
                    patch.object(factory.parallel_state, "get_expert_tensor_parallel_group", legacy_expert_group),
                ):
                    optimizer = factory._get_megatron_optimizer_based_on_param_groups(
                        config=factory.OptimizerConfig(), model_chunks=[], param_groups=[], pg_collection=collection
                    )
                optimizer.config.use_precision_aware_optimizer = decoupled
                for name, _, _, _, value in specs:
                    param = converted[name]
                    # MegatronFSDP marks converted parameters when replacing the model's parameters.
                    param.__fsdp_param__ = True
                    grad = None if value is None else distributed_tensor(value)
                    param.grad = None if decoupled else grad
                    param.decoupled_grad = grad if decoupled else None
                # Missing ETP preserves the existing no-dedup fallback (127 for ETP2).
                full_norm = (
                    140.0 if expert_tp_size == 1 else (127.0 if collection_kind == "missing_expert_group" else 91.0)
                )
                for exclude_bias, expected in ((False, full_norm), (True, 55.0)):
                    grads = MegatronOptimizer._filter_grads_for_norm(
                        optimizer,
                        list(converted.values()),
                        param_filter=(lambda p: p is not converted["expert_bias"]) if exclude_bias else None,
                    )
                    squared_norm = sum(
                        (grad.double().square().sum() for grad in grads), torch.zeros((), dtype=torch.float64)
                    )
                    dist.all_reduce(squared_norm, group=dist.group.WORLD)
                    assert squared_norm.item() == expected, (expert_tp_size, decoupled, exclude_bias, squared_norm)
                # Attribute restoration after parameter materialization must preserve expert identity too.
                converted["expert_weight"].allreduce = True
                converted["expert_weight"].reset_attribute()
                assert converted["expert_weight"].allreduce is False
                # Ordinary optimizers retain their existing expert norm policy;
                # only FSDP parameters opt into the explicit expert TP group.
                for name, _, _, _, value in specs:
                    originals[name].grad = None if value is None else torch.tensor([value])
                ordinary_grads = MegatronOptimizer._filter_grads_for_norm(optimizer, list(originals.values()))
                ordinary_squared_norm = sum(
                    (grad.double().square().sum() for grad in ordinary_grads), torch.zeros((), dtype=torch.float64)
                )
                dist.all_reduce(ordinary_squared_norm, group=dist.group.WORLD)
                assert ordinary_squared_norm.item() == (140.0 if expert_tp_size == 1 else 127.0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("collection_kind", ["explicit", "legacy", "missing_expert_group"])
def test_fsdp_expert_grad_norm_counts_independent_experts_and_deduplicates_replicas(tmp_path, collection_kind) -> None:
    pytest.importorskip("megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer")
    if not dist.is_gloo_available():
        pytest.skip("Requires the CPU Gloo backend")
    context = mp.spawn(
        _check_fsdp_norm, args=((tmp_path / "rendezvous").as_uri(), collection_kind), nprocs=2, join=False
    )
    try:
        deadline = monotonic() + 120
        while not context.join(timeout=1):
            if monotonic() >= deadline:
                pytest.fail("FSDP norm CPU workers exceeded 120 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
