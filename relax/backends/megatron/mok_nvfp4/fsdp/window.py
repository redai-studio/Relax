# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exactly one MoK cache window per optimizer update, including native
prefetch."""

from typing import Any


def begin_update(policy: Any) -> None:
    policy.controller.begin()
    for module in policy.modules:
        policy.preserve_module_at_begin(module)
        module._nvfp4_update = getattr(module, "_nvfp4_update", 0) + 1


def end_update(modules: tuple) -> None:
    modules = tuple(modules)
    for controller in {m._nvfp4_cached_gather for m in modules}:
        controller.end()
    for module in modules:
        module._fsdp_nvfp4_cache_enabled = False
        module._routed_weight_view_cache = None


def snapshot_before_native_step(optimizer) -> dict:
    """CPU metadata before native step replaces the current controller
    records."""
    policy = optimizer._nvfp4_native_owner_policy
    generation = policy.controller.generation
    prepared = [dict(entry) for entry in policy.preparations if entry["generation"] == generation]
    gather = policy.controller.report()
    gather.pop("sequence")
    if (
        policy.state != "ACTIVE"
        or len(prepared) != len(policy.modules)
        or {entry["bucket_id"] for entry in prepared} != set(policy.buckets)
        or gather["true_expert_gathers"] != 0
    ):
        raise RuntimeError("Expected one owner preparation per local MoK layer")
    return {
        "generation": generation,
        "owner_install_epoch": policy.owner_install_epoch,
        "state": policy.state,
        "gather_counts_for_completed_window": gather,
        "actual_wire_preparations_for_completed_window": prepared,
        "native_event_offset": len(policy.native_events),
        "source": "CPU records from actual controller/transport calls before native optimizer.step",
    }


def snapshot_after_native_step(optimizer, previous, success) -> dict:
    policy = optimizer._nvfp4_native_owner_policy
    generation = policy.controller.generation
    prepared = [dict(entry) for entry in policy.preparations if entry["generation"] == generation]
    events = policy.native_events[previous["native_event_offset"] :]
    policy.native_events.clear()
    if success and (
        policy.state != "PENDING"
        or generation != previous["generation"] + 1
        or policy.owner_install_epoch != previous["owner_install_epoch"] + 1
        or len(prepared) != len(policy.modules)
        or {entry["bucket_id"] for entry in prepared} != set(policy.buckets)
    ):
        raise RuntimeError("Native optimizer did not prepare the next owner generation for all layers")
    return {
        "previous_window": previous,
        "state_after_native_step": policy.state,
        "generation_after_native_step": generation,
        "owner_install_epoch_after_native_step": policy.owner_install_epoch,
        "actual_next_generation_wire_preparations": prepared,
        "actual_native_events": events,
        "GPU_scalar_readback_or_evidence_called": False,
        "scope": "Completed-window counts and actual native post-copy next-generation prep; startup/readers accounted separately",
    }
