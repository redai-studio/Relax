# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Retire and rebuild one Megatron worker at a coordinated trial boundary."""

import gc
import os
import sys
import time
import weakref
from argparse import Namespace
from collections import Counter
from typing import Any

import ray
import torch
import torch.distributed as dist
from megatron.core import mpu


def _detach_training_hooks(chunks: list) -> None:
    from megatron.core.transformer.moe.moe_layer import MoELayer

    from relax.backends.megatron.model import detach_training_callbacks

    detach_training_callbacks(chunks)

    # The dispatcher's last routing probabilities retain a C++ autograd graph
    # whose AccumulateGrad hooks point back to DDP. GC alone cannot break it.
    for chunk in chunks:
        for module in chunk.modules():
            if isinstance(module, MoELayer):
                module.token_dispatcher = None
        if getattr(chunk, "remove_forward_pre_hook_handles", None):
            chunk.disable_forward_pre_hook(param_sync=False)
        # AccumulateGrad can hold C++ references to a Python closure over DDP.
        # The retired wrapper will never execute another forward or backward.
        if hasattr(chunk, "grad_accs"):
            chunk.grad_accs.clear()
        del chunk.module


def release_training_state(actor: Any, *, keep_groups: bool = False) -> dict[str, int]:
    """Keep the Ray process, world and control groups. Retire only the old model runtime."""
    from megatron.core.transformer.moe import fused_a2a
    from megatron.training import global_vars

    from relax.utils.distributed_utils import get_gloo_group
    from relax.utils.straggler import release_straggler_profiler

    session = actor._sft_update_session
    if actor._sft_train_prefetch is not None or (session and (session.history or session.trial or session.verifying)):
        raise RuntimeError("Actor replay needs an idle worker with no outstanding updates or prefetch")
    torch.cuda.synchronize()
    old = [weakref.ref(chunk) for chunk in actor.model]
    old.extend(weakref.ref(p) for chunk in actor.model for p in chunk.parameters())
    old.extend(
        weakref.ref(b)
        for chunk in actor.model
        for _, b in chunk.named_buffers()
        if b.device.type == "cpu" and b.is_pinned()
    )
    old.append(weakref.ref(actor.optimizer))
    # HDO's CPU Adam post-step hooks capture HDO itself. The outer chained
    # optimizer can die while the child still pins every master and gradient.
    old.extend(
        weakref.ref(inner.optimizer)
        for inner in getattr(actor.optimizer, "chained_optimizers", (actor.optimizer,))
        if getattr(inner, "optimizer", None) is not None
    )
    release_straggler_profiler()
    _detach_training_hooks(actor.model)
    actor._sft_update_session = actor.data_iterator = actor._train_state_offloader = None
    actor.opt_param_scheduler = actor.optimizer = actor.model = None
    del session
    # DeepEP retains buffers and a group reference outside the module tree.
    fused_a2a._buffer = fused_a2a._elastic_buffer = None
    if hasattr(fused_a2a, "reset_hybrid_ep_buffer"):
        fused_a2a.reset_hybrid_ep_buffer()
    global_vars.unset_global_variables()
    if any(ref() is not None for ref in old):
        gc.collect()
    retained = Counter(type(obj).__name__ for ref in old if (obj := ref()) is not None)
    group = get_gloo_group()
    retained_by_rank = [None] * dist.get_world_size(group)
    dist.all_gather_object(retained_by_rank, dict(retained), group=group)
    if any(retained_by_rank):
        # No rank may destroy communicators while a peer still owns the old runtime.
        if getattr(actor.args, "_actor_replay_directory", None):
            raise RuntimeError(f"Actor replay retained training state on one or more ranks: {retained_by_rank}")
        return dict(retained)
    if not keep_groups:
        destroy_parallel_groups(actor.args.offload_train)
    torch.cuda.empty_cache()
    # Retire all tensors, but let the next CPU optimizer reuse the pinned blocks.
    if not getattr(actor.args, "optimizer_cpu_offload", False):
        torch._C._host_emptyCache()
    return {}


def destroy_parallel_groups(offload_train: bool) -> None:
    # MCore's list contains None for WORLD. It destroys some Gloo groups itself.
    groups = tuple(mpu._global_process_group_list)
    mpu.destroy_model_parallel()
    if offload_train:
        from relax.utils.distributed_utils import get_gloo_group
        from relax.utils.reloadable_process_group import retire_process_groups

        retire_process_groups(groups, metadata_group=get_gloo_group())
    for group in reversed(groups):
        if group is not None and group is not dist.group.WORLD and group in dist.distributed_c10d._world.pg_map:
            dist.destroy_process_group(group)


def group_sizes() -> dict[str, int]:
    return {
        "tp": mpu.get_tensor_model_parallel_world_size(),
        "dp": mpu.get_data_parallel_world_size(with_context_parallel=False),
        "pp": mpu.get_pipeline_model_parallel_world_size(),
        "cp": mpu.get_context_parallel_world_size(),
        "ep": mpu.get_expert_model_parallel_world_size(),
        "etp": mpu.get_expert_tensor_parallel_world_size(),
    }


def verify_layout(expected: dict[str, int]) -> None:
    actual = group_sizes()
    if actual != expected:
        raise RuntimeError(f"Effective Megatron rank layout {actual} differs from the topology plan {expected}")


def rebuild_training_state(actor: Any, args: Namespace) -> None:
    from relax.backends.megatron.initialize import init, is_megatron_main_rank
    from relax.backends.megatron.model import initialize_model_and_optimizer
    from relax.backends.megatron.resident_shared_expert import verify_resident_shared_readiness
    from relax.backends.megatron.weight_update.train_offload import MegatronTrainStateOffloader
    from relax.hot_tune.megatron.parallel.state import ParallelTrial
    from relax.hot_tune.megatron.parallel.topology import parallel_layout
    from relax.hot_tune.sft.session import create_sft_session
    from relax.utils.distributed_utils import get_gloo_group
    from relax.utils.env import Envs
    from relax.utils.record_function_tags import install_record_function_tags
    from relax.utils.straggler import install_straggler_profiler
    from relax.utils.tracking_utils import init_tracking

    expected = parallel_layout(args)
    args.rank, args.world_size = actor._rank, actor._world_size
    args._sft_trial = ParallelTrial.from_args(args)
    actor._configure_vocab(args)
    if actor.args.optimizer_cpu_offload and not args.optimizer_cpu_offload:
        torch._C._host_emptyCache()
    actor.args = args
    actor._sft_image_prefetch.args = args
    actor.train_parallel_config = {"dp_size": args.data_parallel_size}
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    same_layout = group_sizes() == expected
    if not same_layout:
        destroy_parallel_groups(args.offload_train)
    init(args, reuse_parallel_groups=same_layout)
    install_straggler_profiler(actor.role, args)
    # PP can move the last stage's logging rank into a different process.
    if not actor._tracking_initialized and is_megatron_main_rank():
        init_tracking(args, primary=False)
        actor._tracking_initialized = True
    args._sft_trial.timings["reused_parallel_groups"] = same_layout
    verify_layout(expected)
    args._sft_trial.timings["groups_and_runtime"] = time.monotonic() - started
    actor.model, actor.optimizer, actor.opt_param_scheduler, _ = initialize_model_and_optimizer(
        args, actor.role, initial_weights=actor._initial_weights
    )
    if getattr(args, "sft_updates", None):
        actor._sft_update_session = create_sft_session(actor, get_gloo_group())
    install_record_function_tags(args, actor.model)
    if Envs.RELAX_QWEN38_RETAIN_QSA_ATTENTION:
        from relax.models.qwen3_8.qsa_attention_recompute import configure as configure_qsa_attention_retention

        configure_qsa_attention_retention(args, actor.model)
    verify_resident_shared_readiness(args, actor.model)
    actor._train_state_offloader = MegatronTrainStateOffloader(actor.model, actor.optimizer, args)


def rebuild_rl_state(actor: Any, args: Namespace) -> dict:
    """Rebuild from the launch image. Keep only the transport version monotonic."""
    from relax.backends.megatron.weight_update.train_offload import configure_train_process_group_retention
    from relax.hot_tune import operators
    from relax.utils.async_utils import run
    from relax.utils.device import device_module
    from relax.utils.distributed_utils import get_gloo_group
    from relax.utils.reloadable_process_group import reload_process_groups

    if not getattr(actor.args, "_actor_replay_directory", None):
        raise RuntimeError("Actor replay was not initialized")
    started = time.monotonic()
    version = actor._restart_weight_sender().weight_version
    if getattr(actor, "_training_state_parked", False):
        # Selective offload has already freed the old GPU storage. Only
        # a process-wide VMM pause needs a reload before new allocations.
        if actor._train_state_offloader.uses_tms:
            actor._train_state_offloader.reload()
        reload_process_groups(timeout_minutes=actor.args.distributed_timeout_minutes)
        actor._training_state_parked = False
    if actor.args.hybrid:
        run(actor.checkpoint_engine_client.stop())
        actor.checkpoint_engine_client = None
    else:
        actor.weight_updater.retire_for_replay()
        actor.weight_updater = None
    actor.weights_backuper = None
    actor._grpo_update_session = None
    release_training_state(actor, keep_groups=True)
    released = time.monotonic()
    rebuild_training_state(actor, args)
    actor._keep_train_process_groups = configure_train_process_group_retention(
        args, actor._train_state_offloader, get_gloo_group()
    )
    actor._actor_weights_pending_sync = False
    actor._init_weight_management(
        with_ref=actor.with_ref,
        with_opd_teacher=actor.with_opd_teacher,
        resumed_from_megatron=False,
        loaded_rollout_id=-1,
    )
    if operators.enabled(args, actor.role):
        from relax.hot_tune.grpo import create_session

        actor._grpo_update_session = create_session(actor, get_gloo_group())
    actor._restart_weight_sender().weight_version = version
    args._sft_trial.timings["release"] = released - started
    # Colocated sleep unloads the groups that supply the physical layout.
    snapshot = actor.sft_topology_snapshot()
    if args.offload_train:
        actor.sleep()
    device_module.synchronize()
    return dict(snapshot, weight_version=version)


def topology_snapshot(args: Namespace) -> dict:
    pinned = torch.cuda.memory.host_memory_stats() if hasattr(torch.cuda.memory, "host_memory_stats") else {}
    dynamo = sys.modules.get("torch._dynamo.utils")
    counters = getattr(dynamo, "counters", {})
    inductor = counters.get("inductor", {})
    return {
        **{f"{axis}_size": size for axis, size in group_sizes().items()},
        "rank": args.rank,
        "pid": os.getpid(),
        "node": ray.get_runtime_context().get_node_id(),
        "device": torch.cuda.current_device(),
        "tp": mpu.get_tensor_model_parallel_rank(),
        "dp": mpu.get_data_parallel_rank(with_context_parallel=False),
        "pp": mpu.get_pipeline_model_parallel_rank(),
        "cp": mpu.get_context_parallel_rank(),
        "ep": mpu.get_expert_model_parallel_rank(),
        "etp": mpu.get_expert_tensor_parallel_rank(),
        "expert_dp": mpu.get_expert_data_parallel_rank(),
        "expert_dp_size": mpu.get_expert_data_parallel_world_size(),
        "metrics": args._sft_trial.metrics,
        "optimizer_updated": args._sft_trial.optimizer_ok is True,
        "init": args._sft_trial.timings,
        "torch_compile": {
            "graphs": counters.get("stats", {}).get("unique_graphs", 0),
            "inductor_hits": inductor.get("fxgraph_cache_hit", 0),
            "inductor_misses": inductor.get("fxgraph_cache_miss", 0),
        },
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "pinned_reserved_bytes": pinned.get("allocated_bytes.current"),
        "pinned_active_bytes": pinned.get("active_bytes.current"),
    }
