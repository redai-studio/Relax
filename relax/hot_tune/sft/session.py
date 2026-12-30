# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Construct the SFT target catalog and attach job-specific training hooks."""

from argparse import Namespace
from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist

from relax.engine.sft.runtime import is_sft_mode, resident_sft_param_overlap_enabled
from relax.hot_tune.megatron.session import MegatronUpdateSession, run_on_leader
from relax.hot_tune.megatron.state import artifact_inbox, control_directory
from relax.hot_tune.operators import describe_methods, discover_methods, enabled
from relax.hot_tune.protocol import RECONFIGURE_TARGET, Target
from relax.hot_tune.state import publish_json
from relax.utils.misc import load_function


def build_sft_session(
    args: Namespace,
    model: Sequence[torch.nn.Module],
    group: dist.ProcessGroup,
) -> MegatronUpdateSession | None:
    directory = control_directory(args)
    if directory is None:
        return None
    if not is_sft_mode(args) or args.offload_train or resident_sft_param_overlap_enabled(args):
        raise ValueError("sft_updates requires resident Megatron SFT without parameter overlap")
    settings = args.sft_updates
    cadence = settings.get("poll_every", 1)
    if type(cadence) is not int or cadence < 1:
        raise ValueError("sft_updates.poll_every must be a positive integer")
    from relax.hot_tune.megatron.targets import PackingTarget, TrainingRegion, outer_artifact_level

    packing = PackingTarget(args, model)
    if initial_packing := settings.get("initial_packing"):
        if not packing.plan(initial_packing).supported:
            raise ValueError("The initial training packing override is unsupported")
        packing.prepare(initial_packing).commit()
    targets: dict[str, Target] = {"sft.packing": packing}
    if factory := settings.get("target_factory"):
        extra = load_function(factory)(args, model)
        if targets.keys() & extra.keys():
            raise ValueError("SFT update target names must be unique")
        if any(isinstance(adapter, TrainingRegion) for adapter in extra.values()) and outer_artifact_level(model):
            raise ValueError("TrainingRegion requires an eager outer dispatch")
        targets.update(extra)
    depth = settings.get("rollback_depth", 1)
    if type(depth) is not int or depth < 1:
        raise ValueError("sft_updates.rollback_depth must be a positive integer")
    session = MegatronUpdateSession(
        directory,
        group,
        targets,
        cadence,
        depth,
        join_revision=getattr(args, "_sft_join_revision", None),
        topology_enabled=bool(settings.get("parallel_topology")),
    )
    session.packing = packing
    inbox = artifact_inbox(args)
    if packing.runtime:
        sites = {"sft.packing": packing.describe()} if packing.supported else {}
        run_on_leader(group, lambda: publish_json(directory / "call-sites.json", sites))
        return session
    call_sites = {}

    def register(name: str, target: Target, **metadata: Any) -> None:
        if name in targets:
            raise ValueError(f"Duplicate SFT update target {name}")
        targets[name] = target
        call_sites[name] = metadata

    gdn_cp = settings.get("runtime_gdn_cp", False)
    method_patches = settings.get("runtime_method_patches", [])
    if not isinstance(method_patches, list):
        raise ValueError("runtime_method_patches must be a list")
    discover = enabled(args, "actor")
    has_declared_patches = bool(discover or gdn_cp or method_patches or settings.get("runtime_optimizer"))
    ce_enabled = settings.get("runtime_ce", not has_declared_patches or args.context_parallel_size == 1)
    ce_options = ("runtime_linear_ce", "runtime_linear_ce_levels", "runtime_swiglu_levels")
    if not ce_enabled and any(settings.get(key) for key in ce_options):
        raise ValueError("CE and activation region options require runtime_ce")
    # Declared instance methods retain the job's existing CP group. Their
    # registered ABI owns any collectives.
    # CE and the built-in fusion adapters are still qualified only at CP1.
    if has_declared_patches and (
        inbox is None
        or args.context_parallel_size < 1
        or getattr(args, "dynamic_context_parallel", False)
        or session.topology_enabled
        or (args.context_parallel_size != 1 and (ce_enabled or settings.get("megatron_fusions")))
    ):
        raise ValueError("Runtime method patches require a trusted inbox and fixed supported parallel groups")
    if inbox is not None or settings.get("megatron_fusions"):
        if (
            not args.bf16
            or args.reset_optimizer_states
            or args.overlap_param_gather
            or not args.calculate_per_token_loss
            or args.use_routing_replay
            or getattr(args, "use_rollout_indexer_replay", False)
            or args.custom_megatron_before_train_step_hook_path
            or (args.context_parallel_size != 1 and not has_declared_patches)
            or args.rollout_temperature != 1.0
            or args.enable_mtp_training
            or outer_artifact_level(model)
        ):
            raise ValueError("Runtime trials require resident eager BF16 per-token SFT with supported CP")
        session.measure_trials = True
    if inbox is not None and not inbox.is_dir():
        raise ValueError("The trusted artifact inbox must be created by the job operator")
    if has_declared_patches:
        from relax.hot_tune.megatron.operators.bindings import RuntimeMethodPatch
        from relax.hot_tune.megatron.operators.gdn import gdn_cp_patch

        patches = [RuntimeMethodPatch.from_config(args, inbox, directory, model, config) for config in method_patches]
        if gdn_cp:
            patches.append(gdn_cp_patch(args, inbox, directory, model))
        patches = [patch for patch in patches if patch is not None]
        bindings = set()
        for patch in patches:
            if patch.call_site in targets or bindings & patch.binding_keys:
                raise ValueError(f"Duplicate runtime patch target or method: {patch.call_site}")
            bindings.update(patch.binding_keys)
            targets[patch.call_site] = patch
            call_sites[patch.call_site] = {
                "abi": patch.abi,
                "level": patch.level,
                "method": patch.method,
                "modules": len(patch.modules),
                **patch.metadata,
            }
        if discover:
            methods = discover_methods(model, directory, inbox, exclude=bindings)
            if methods.keys() & targets.keys():
                raise ValueError("Discovered method conflicts with a declared SFT target")
            targets.update(methods)
            call_sites.update(describe_methods(methods))
    if settings.get("runtime_optimizer"):
        from relax.hot_tune.megatron.operators.optimizer import RuntimeOptimizerPatch

        if inbox is None:
            raise ValueError("Optimizer runtime patches require a trusted artifact inbox")
        target = RuntimeOptimizerPatch(args, inbox, directory)
        register(target.call_site, target, abi=target.abi, level=target.level)
    if inbox is not None and ce_enabled:
        from relax.hot_tune.megatron.operators.ce import ABI, CALL_SITE, RuntimeCrossEntropy

        if not args.sft_chunked_logits:
            raise ValueError("Runtime CE requires chunked SFT")
        register(CALL_SITE, RuntimeCrossEntropy(args, inbox, directory, model), abi=ABI, level=1)
        if settings.get("runtime_linear_ce"):
            from relax.hot_tune.megatron.operators.linear_ce import (
                LINEAR_CE_ABI,
                LINEAR_CE_SITE,
                RuntimeLinearCrossEntropy,
            )

            register(
                LINEAR_CE_SITE, RuntimeLinearCrossEntropy(args, inbox, directory, model), abi=LINEAR_CE_ABI, level=2
            )
        if levels := settings.get("runtime_linear_ce_levels"):
            from relax.hot_tune.megatron.operators.linear_ce import RuntimeLinearCERegion

            if levels not in ([3], [4], [3, 4]):
                raise ValueError("runtime_linear_ce_levels must be [3], [4] or [3, 4]")
            for level in levels:
                target = RuntimeLinearCERegion(args, inbox, directory, model, level)
                register(target.call_site, target, abi=target.abi, level=level)
        if levels := settings.get("runtime_swiglu_levels"):
            from relax.hot_tune.megatron.operators.swiglu import RuntimeSwiGLU

            if levels not in ([3], [4], [3, 4]):
                raise ValueError("runtime_swiglu_levels must be [3], [4] or [3, 4]")
            for level in levels:
                target = RuntimeSwiGLU(args, inbox, directory, level)
                register(target.call_site, target, abi=target.abi, level=level)

    if settings.get("megatron_fusions"):
        from relax.hot_tune.megatron.operators.fusions import OPTIONS, TARGET, MegatronFusions

        register(
            TARGET,
            MegatronFusions(model, unfused_bda_baseline=settings.get("unfused_bda_baseline", False)),
            level=1,
            options=OPTIONS,
        )
    if settings.get("megatron_recompute"):
        from relax.hot_tune.megatron.operators.recompute import GDN, TARGET, MegatronRecompute

        if getattr(args, "dynamic_context_parallel", False) or outer_artifact_level(model) or session.topology_enabled:
            raise ValueError("Native recompute updates require an eager executor with fixed parallel groups")
        register(TARGET, MegatronRecompute(model), level=1, options=[GDN])
    if getattr(args, "pipeline_model_parallel_size", 1) > 1:
        for name in list(call_sites):
            target = targets[name]
            if getattr(target, "head", True) is None or not getattr(target, "layers", True):
                del targets[name], call_sites[name]
        from megatron.core import mpu

        call_sites = session.pipeline_sites(call_sites, mpu.get_pipeline_model_parallel_rank())
        required = {config["call_site"] for config in method_patches}
        if gdn_cp:
            required.add("megatron.gdn_cp")
        if missing := required - call_sites.keys():
            raise ValueError(f"No pipeline stage owns {missing}")
    if session.topology_enabled:
        from relax.hot_tune.megatron.reconfigure import configurable_fields

        call_sites[RECONFIGURE_TARGET] = {
            "fields": configurable_fields(args, "actor", sft=True),
            "rebuild": ["actor"],
            "preserves_weights": False,
            "preserves_optimizer": False,
        }
    if reset := settings.get("resident_reset"):
        from relax.hot_tune.megatron.resident_reset import TARGET as reset_target

        call_sites[reset_target] = {"level": 1, "rebuilds_training_state": True, **reset}
    run_on_leader(group, lambda: publish_json(directory / "call-sites.json", call_sites) if call_sites else None)
    if settings.get("capture_model_inputs", False):
        from relax.hot_tune.megatron.input_capture import TrainingInputCapture

        if getattr(args, "dynamic_context_parallel", False):
            raise ValueError("Model-input capture currently requires static context parallelism")
        session.capture = TrainingInputCapture(directory, group, args.num_rollout)
    if settings.get("runtime_profiling"):
        from relax.hot_tune.megatron.profile import TrainingProfile

        capabilities = ["straggler"]
        if not args.use_pytorch_profiler:
            capabilities.append("torch")
        session.profile = TrainingProfile(session, args.num_rollout, capabilities, settings.get("nsys_ranks", []))
    return session


def create_sft_session(actor: Any, group: Any) -> MegatronUpdateSession:
    args = actor.args
    session = build_sft_session(args, actor.model, group)
    if "resident_reset" in args.sft_updates:
        from megatron.core.optimizer.optimizer import ChainedOptimizer

        from relax.hot_tune.megatron.resident_reset import TARGET, ResidentReset

        if TARGET in session.targets:
            raise ValueError(f"Duplicate update target {TARGET}")
        session.resident_reset = ResidentReset(actor, session, args.sft_updates["resident_reset"])
        if type(actor.optimizer) is not ChainedOptimizer:
            session.resident_reset.unavailable = "Requires measurable Megatron ChainedOptimizer updates"
        session.targets[TARGET] = session.resident_reset
    return session
