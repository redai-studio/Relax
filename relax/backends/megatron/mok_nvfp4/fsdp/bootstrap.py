# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Install once at the real cache entry; bridge explicit native reader
aliases."""

from __future__ import annotations

import functools
from types import SimpleNamespace


def _pipeline_snapshot(owner):
    pipeline = owner.all_gather_pipeline
    return {
        "bucket_status": {str(key): str(value) for key, value in pipeline.bucket_status.items()},
        "pending_events": [list(key) for key in pipeline.param_gather_event_map],
    }


def ensure_owner_policy(model, optimizer, *, expected_topology: dict[str, int]):
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as ps
    from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallelV1
    from megatron.core.distributed.fsdp.src.megatron_fsdp.megatron_fsdp import MegatronFSDP
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel

    from .. import runtime
    from .gather import install as install_gather
    from .policy import install

    chunks = tuple(model) if isinstance(model, (list, tuple)) else (model,)
    existing = getattr(optimizer, "_nvfp4_native_owner_policy", None)
    modules = tuple(module for chunk in chunks for module in chunk.modules() if isinstance(module, MoKMegakernel))
    if existing is not None:
        if chunks != (existing.outer,) or optimizer is not existing.arm.optimizer:
            raise RuntimeError("Existing owner policy belongs to another native optimizer/chunk")
        existing.validate_before_step(modules)
        existing.bootstrap_receipt["reused_at_before_step"] += 1
        return existing
    if (
        len(chunks) != 1
        or not isinstance(chunks[0], FullyShardedDataParallelV1)
        or not isinstance(chunks[0].module, MegatronFSDP)
        or not isinstance(optimizer, DistributedOptimizer)
        or optimizer.model_chunks != list(chunks)
    ):
        raise RuntimeError("Owner bootstrap supports one actual MFSDP/native DistributedOptimizer per rank")
    if hasattr(optimizer, "_mok_nvfp4_update_cache_modules"):
        raise RuntimeError("Owner bootstrap must precede the first generic cache installation")
    if any(
        getattr(module, "_nvfp4_cached_gather", None) is not None
        or getattr(module, "_nvfp4_native_owner_policy", None) is not None
        for module in modules
    ):
        raise RuntimeError("Candidate bootstrap cannot inherit manually preinstalled module controllers/policies")
    groups = {
        "TP": ps.get_tensor_model_parallel_group(),
        "PP": ps.get_pipeline_model_parallel_group(),
        "CP": ps.get_context_parallel_group(),
        "EP": ps.get_expert_model_parallel_group(),
        "EDP": ps.get_expert_data_parallel_group(),
        "DP": ps.get_data_parallel_group(),
    }
    topology = {name: dist.get_world_size(group=group) for name, group in groups.items()}
    config = chunks[0].module.config
    layout = config.pipeline_model_parallel_layout
    if topology != expected_topology:
        raise RuntimeError(f"MoK owner topology {topology} does not match the model policy {expected_topology}")
    count = layout.get_num_layers_to_build() if layout is not None else config.num_layers // topology["PP"]
    if ps.is_pipeline_last_stage():
        count += getattr(config, "mtp_num_layers", 0) or 0
    if len(modules) != count or any(not module.fsdp_nvfp4_compute for module in modules):
        raise RuntimeError("Owner bootstrap found an unexpected MoK layer count or precision")
    outer, owner = chunks[0], chunks[0].module
    from .ownership import verify_ownership

    ownership = verify_ownership(owner, optimizer, report_label="bootstrap-before-install")
    before = _pipeline_snapshot(owner)
    # Native reset waits outstanding NCCL work, preserves ordinary bucket
    # storage and reshards Unit buffers. Never assign a native bucket status.
    outer.synchronize_param_gather()
    after = _pipeline_snapshot(owner)
    (controller,) = install_gather(chunks, modules)
    context = SimpleNamespace(
        wrapped=outer,
        owner=owner,
        config=owner.config,
        modules=modules,
        runtime=runtime,
        optimizer=optimizer,
        controller=controller,
    )
    policy = install(torch, dist, context)
    outer._nvfp4_native_owner_policy = policy
    owner._nvfp4_native_owner_policy = policy
    policy.bootstrap_receipt = {
        "native_parameter_ownership": ownership,
        "topology": topology,
        "actual_modules": count,
        "candidate_preinstalled_policy": False,
        "candidate_preinstalled_controller": False,
        "native_pipeline_before_drain": before,
        "native_pipeline_after_drain": after,
        "native_drain_called": True,
        "native_bucket_status_written_by_bootstrap": False,
        "reused_at_before_step": 0,
        "startup_BF16_materialization_is_not_steady_state_elimination": True,
    }
    _install_reader_boundaries(policy)
    return policy


def _install_reader_boundaries(policy):
    native_finish = policy.outer.finish_grad_sync
    if getattr(native_finish, "__self__", None) is not policy.native:
        raise RuntimeError("Actual finish_grad_sync alias is not the native owner method")
    policy.completed_backward_generation = None
    policy.reader_count = 0

    @functools.wraps(native_finish)
    def finish_grad_sync(*args, **kwargs):
        result = native_finish(*args, **kwargs)
        if policy.state == "ACTIVE":
            policy.completed_backward_generation = policy.controller.generation
            policy.event("actual_native_finish_grad_sync_return")
        return result

    policy.outer.finish_grad_sync = finish_grad_sync
    policy.native.finish_grad_sync = finish_grad_sync
    for target, label in (
        (policy.outer, "outer.state_dict_for_save_checkpoint"),
        (policy.native, "inner.state_dict_for_save_checkpoint"),
    ):
        native_save = target.state_dict_for_save_checkpoint

        @functools.wraps(native_save)
        def save_state(*args, _native=native_save, _label=label, **kwargs):
            prepare_for_reader(policy, _label)
            return _native(*args, **kwargs)

        target.state_dict_for_save_checkpoint = save_state


def prepare_for_reader(policy, kind):
    before = policy.state
    generation = policy.controller.generation
    if before == "ACTIVE" and policy.completed_backward_generation != generation:
        raise RuntimeError("An explicit NVFP4 reader requires actual native finish_grad_sync for this generation")
    native_event_start = len(policy.native_events)
    owner_epoch_before, load_epoch_before = policy.owner_install_epoch, policy.load_epoch
    policy.prepare_full_state()
    event = {
        "kind": kind,
        "state_before": before,
        "generation": generation,
        "actual_finish_grad_sync_completed": policy.completed_backward_generation == generation,
        "state_after": policy.state,
        "actual_native_full_state_boundary_completed": True,
    }
    # This exports existing CPU metadata only, after the original native
    # full-state boundary. It does not establish completion of the later reader.
    import hashlib
    import json
    import os
    from pathlib import Path

    import torch.distributed as dist

    rank = dist.get_rank(group=dist.group.WORLD)
    sequence = policy.reader_count + 1
    event.update(
        rank=rank,
        sequence=sequence,
        generation_after=policy.controller.generation,
        native_owner_install_epoch_before=owner_epoch_before,
        native_owner_install_epoch=policy.owner_install_epoch,
        native_load_epoch_before=load_epoch_before,
        native_load_epoch=policy.load_epoch,
        actual_native_events=[dict(entry) for entry in policy.native_events[native_event_start:]],
        reader_operation_completion_verified=False,
        GPU_scalar_readback_or_new_synchronization=False,
        scope="Actual reader preparation/native materialization only; eval/save completion needs its real result",
    )
    folder = Path(os.environ["QWEN38_RUN_DIR"]) / "owner-reader-audit"
    folder.mkdir(exist_ok=True)
    path = folder / f"rank-{rank}-reader-{sequence}.json"
    if path.exists():
        raise RuntimeError("A fresh native owner policy cannot overwrite a prior reader receipt")
    data = json.dumps(event, indent=2, sort_keys=True) + "\n"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(data)
    temporary.replace(path)
    event["metadata_file"] = {"path": str(path), "sha256": hashlib.sha256(data.encode()).hexdigest()}
    policy.reader_count = sequence
    return event


def before_eval(args, model, store_prefix):
    """Existing custom-before-log-prob signature, invoked after actual
    eval()."""
    from .window import end_update

    chunks = tuple(model) if isinstance(model, (list, tuple)) else (model,)
    records = []
    for outer in chunks:
        policy = getattr(outer, "_nvfp4_native_owner_policy", None)
        if policy is not None:
            records.append(prepare_for_reader(policy, "actual_before_log_prob_hook:" + store_prefix))
        else:
            # Baseline/current pre-bootstrap evaluation keeps real BF16
            # synchronization and closes an existing baseline cache, if any.
            modules = tuple(module for module in outer.modules() if hasattr(module, "_nvfp4_cached_gather"))
            if modules:
                end_update(modules)
            outer.synchronize_param_gather()
            outer.start_param_sync(force_sync=True)
            records.append(
                {
                    "kind": "baseline_or_prebootstrap_before_log_prob",
                    "actual_native_full_state_boundary_completed": True,
                }
            )
    return records
