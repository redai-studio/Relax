# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Discover call sites on live model instances.

Never import a class supplied by an HTTP client.
"""

import sys
from collections import defaultdict
from collections.abc import Callable
from functools import partial, wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from torch.nn import Module

    from .megatron.operators.bindings import RuntimeMethodPatch


METHOD_ABI = "module-method-v1"


def enabled(args: Any, role: str) -> bool:
    settings = getattr(args, "_hot_tune", None)
    return settings is not None and ("actor" if role == "actor_fwd" else role) in settings.operator_roles


def hybrid_trials_enabled(args: Any, role: str) -> bool:
    """Use the same trial requirements before DDP setup and during Actor
    registration."""
    from relax.engine.sft.runtime import is_offline_mode
    from relax.utils.training.nonfinite_grad import validate_nonfinite_guard

    if not (
        role == "actor"
        and enabled(args, role)
        and args._hot_tune.mode == "benchmark"
        and not is_offline_mode(args)
        and args.hybrid
        and args.advantage_estimator == "grpo"
        and getattr(args, "bf16", False)
        and args.context_parallel_size == 1
        and not args.use_routing_replay
        and not getattr(args, "use_rollout_indexer_replay", False)
        and not args.reset_optimizer_states
        and not args.overlap_param_gather
        and not args.enable_mtp_training
        and not args.custom_megatron_before_train_step_hook_path
    ):
        return False
    try:
        validate_nonfinite_guard(args)
    except ValueError as error:
        from relax.utils.logging_utils import get_logger

        get_logger(__name__).warning("Hybrid optimizer and fusion trials unavailable: %s", error)
        return False
    return True


# Only pure computation inside attention is eligible. Leave CP collectives, routing caches and loss hooks intact.
_ATTENTION = "megatron.core.transformer.experimental_attention_variant"
_KERNEL_METHODS = {
    "sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer": ("select_prefill_tokens", "select_decode_tokens"),
    f"{_ATTENTION}.qsa.QSACoreAttention": ("_id_sparse_forward", "_flex_forward", "_dense_masked_forward"),
    f"{_ATTENTION}.qsa.QSAIndexer": ("_pool_keys",),
    f"{_ATTENTION}.dsa.DSAIndexer": ("_project_indexer_weights", "_apply_rope"),
    "megatron.core.ssm.gated_delta_net.gdn.GatedDeltaNet": ("_compute_gates", "_apply_gated_norm", "gated_delta_rule"),
}


def discover_methods(
    model: list["Module"], directory: Path, inbox: Path, *, exclude: set[tuple[int, str]] | None = None
) -> dict[str, "RuntimeMethodPatch"]:
    from torch import nn

    from .megatron.operators.bindings import RuntimeMethodPatch

    if not inbox.is_dir() or inbox.is_symlink():
        raise ValueError("Create a private, shared artifact directory before enabling operator updates")
    by_type = defaultdict(list)
    for chunk in model:
        for module in chunk.modules():
            by_type[type(module)].append(module)
    targets = {}
    for cls, instances in by_type.items():
        # Limit discovery to computation methods, excluding lifecycle, state and serialization hooks.
        names = sorted(name for name in dir(cls) if name == "forward" or name.startswith("forward_"))
        qualified = f"{cls.__module__}.{cls.__qualname__}"
        if qualified in (
            "sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer",
            "sglang.srt.layers.attention.dsa.dsa_indexer.Indexer",
        ):
            # The outer indexer writes live cache slots. Probe only pure selectors and inner launches.
            names = []
        if qualified == f"{_ATTENTION}.dsa.DSAttention":
            # Megatron dispatches both absorbed and standard MLA through this module function.
            owner = sys.modules[cls.__module__]
            method = "_run_sparse_attention"
            if callable(getattr(owner, method, None)) and (not exclude or (id(owner), method) not in exclude):
                site = "megatron.dsa.sparse_attention"
                targets[site] = RuntimeMethodPatch(
                    None,
                    inbox,
                    directory,
                    [owner],
                    call_site=site,
                    abi=METHOD_ABI,
                    method=method,
                    entry_point="invoke",
                )
        for method in [*names, *_KERNEL_METHODS.get(qualified, ())]:
            if getattr(cls, method, None) is nn.Module.forward or not all(
                callable(getattr(layer, method, None)) for layer in instances
            ):
                continue
            if exclude and any((id(layer), method) in exclude for layer in instances):
                continue
            name = f"method.{cls.__module__}.{cls.__qualname__}.{method}"
            if name in targets:
                raise ValueError(f"Ambiguous operator type: {name}")
            targets[name] = RuntimeMethodPatch(
                None, inbox, directory, instances, call_site=name, abi=METHOD_ABI, method=method, entry_point="invoke"
            )
    from .kernels import discover_kernels

    targets.update(discover_kernels(by_type, directory, inbox, exclude))
    return targets


def describe_methods(targets: dict[str, "RuntimeMethodPatch"]) -> dict[str, dict[str, Any]]:
    return {
        key: {
            "abi": target.abi,
            "method": target.method,
            "modules": len(target.modules),
            "entry_point": target.entry_point,
            **target.metadata,
        }
        for key, target in targets.items()
    }


def train_step(
    actor: Any, train: Callable, step: int, num_microbatches: list, rollout_data: dict, *, rewindable: bool
) -> None:
    """Run SFT and Hybrid trials at the same batch boundary."""
    from .megatron.trial_step import run_training_step

    session = getattr(actor, "_sft_update_session", None)
    if session is None:
        session = actor._grpo_update_session
        if session.packing:
            session.packing.calls += 1
        train = partial(session.fusions.run, train)

    single = len(num_microbatches) == 1
    run_training_step(
        session,
        actor.args,
        actor.optimizer,
        train,
        step=step,
        single_update=single,
        rewindable=single and rewindable,
        total_lengths=rollout_data["total_lengths"],
        profiler_active=actor.prof.is_collecting(),
    )


def train_options(actor: Any) -> dict:
    session = getattr(actor, "_grpo_update_session", None)
    if session and session.capture and session.capture.request and session.rank in session.capture.request["ranks"]:
        return {"input_capture": session.capture.record}
    return {}


def operator_boundary(function: Callable) -> Callable:
    @wraps(function)
    def run(actor, rollout_id, *args, **kwargs):
        session = getattr(actor, "_grpo_update_session", None)
        if session is None:
            return function(actor, rollout_id, *args, **kwargs)
        if not session.paired or session.profile:
            session.before_step(rollout_id, profile_only=session.paired)
        if session.measure_trials:
            # Measured Hybrid calls enter the shared train_step after building a rewindable iterator.
            return function(actor, rollout_id, *args, **kwargs)
        if session.profile:
            session.capture.start(rollout_id, session.revision)
            with session.profile.capture(rollout_id):
                result = function(actor, rollout_id, *args, **kwargs)
            session.capture.finish()
        else:
            result = function(actor, rollout_id, *args, **kwargs)
        if session.packing is not None:
            session.packing.calls += 1
        # Initial synchronization and the first training step can both use rollout_id zero.
        session.final_step = rollout_id + 1 == getattr(actor.args, "num_rollout", None)
        if not session.paired:
            session.after_step(step=rollout_id)
            if session.final_step:
                session.close()
        return result

    return run
