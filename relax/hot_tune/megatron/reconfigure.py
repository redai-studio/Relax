# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Megatron configuration and checkpoint constraints for role replacement."""

from argparse import Namespace

from relax.utils.data.packing import validate_token_budgets

from ..mode import actor_replay
from ..rollout import shares_rollout_gpus
from .parallel.topology import parallel_layout, resolve_parallel_layout
from .state import TOPOLOGY_TARGET


PARALLEL_FIELDS = {
    "tensor_model_parallel_size": "tp",
    "pipeline_model_parallel_size": "pp",
    "context_parallel_size": "cp",
    "expert_model_parallel_size": "ep",
    "expert_tensor_parallel_size": "etp",
}
RECOMPUTE = ("recompute_granularity", "recompute_method", "recompute_num_layers")
OVERLAP = ("overlap_grad_reduce", "overlap_param_gather")
FUSIONS = ("bias_dropout_fusion", "bias_swiglu_fusion", "moe_permute_fusion", "gradient_accumulation_fusion")
LAYOUT_FIELDS = {
    *PARALLEL_FIELDS,
    "data_parallel_size",
    "transformer_pipeline_model_parallel_size",
    "sequence_parallel",
}


def supports_layout(args: Namespace) -> bool:
    return (
        (shares_rollout_gpus(args) or ((args.hybrid or args.fully_async) and not args.offload_train))
        and not args.dynamic_context_parallel
        and not args.lora_rank
        and not args.use_routing_replay
        and args.use_distributed_optimizer
        and (actor_replay(args) or args.ckpt_fully_parallel_save)
    )


def configurable_fields(args: Namespace, role: str, *, sft: bool = False) -> list[str]:
    fields = []
    if role == "actor":
        if sft or supports_layout(args):
            fields.extend(PARALLEL_FIELDS)
            if not getattr(args, "num_experts", None):
                fields.remove("expert_tensor_parallel_size")
        fields.extend((*RECOMPUTE, *OVERLAP))
        fields.extend(name for name in FUSIONS if hasattr(args, name))
        if (
            getattr(args, "use_precision_aware_optimizer", False)
            and args.use_distributed_optimizer
            and args.optimizer == "adam"
        ):
            fields.append("optimizer_cpu_offload")
        if getattr(args, "use_dynamic_batch_size", False) and not args.dynamic_context_parallel:
            if not sft or "max_tokens_per_gpu" not in (args.sft_updates.get("initial_packing") or {}):
                fields.append("max_tokens_per_gpu")
    elif role == "actor_fwd":
        reference = getattr(args, "ref_actor_config", None) or {}
        if getattr(args, "use_dynamic_batch_size", False) and "log_probs_max_tokens_per_gpu" not in reference:
            fields.append("log_probs_max_tokens_per_gpu")
    return [key for key in fields if key in PARALLEL_FIELDS or hasattr(args, key)]


def describe(args: Namespace, overrides: dict) -> dict:
    """Expose the original HTTP layout and settings fields without storing two configurations."""
    if not supports_layout(args):
        return {"settings": overrides}
    effective = Namespace(**(vars(args) | overrides))
    return {
        "layout": parallel_layout(effective),
        "settings": {k: v for k, v in overrides.items() if k not in LAYOUT_FIELDS},
    }


def describe_change(args: Namespace, previous: dict, overrides: dict, rejected: dict | None) -> dict:
    before = describe(args, previous)
    after = describe(args, overrides)
    result = dict(settings=after["settings"], previous_settings=before["settings"])
    if rejected is not None:
        failed = describe(args, rejected)
        result["rejected_settings"] = failed["settings"]
        if failed.get("layout") != after.get("layout"):
            result["rejected_layout"] = failed["layout"]
    if before.get("layout") != after.get("layout") or "rejected_layout" in result:
        result.update(previous=before["layout"], layout=after["layout"])
        result["restore_rng"] = not actor_replay(args) and all(
            before["layout"][k] == after["layout"][k] for k in ("tp", "pp")
        )
    return result


def _split_candidate(target: str, candidate: dict) -> tuple[dict, dict]:
    if not isinstance(candidate, dict) or not candidate:
        raise ValueError("Expected nonempty configuration changes")
    if target == TOPOLOGY_TARGET:
        return candidate, {}
    axes = {PARALLEL_FIELDS[k]: v for k, v in candidate.items() if k in PARALLEL_FIELDS}
    return axes, {k: v for k, v in candidate.items() if k not in PARALLEL_FIELDS}


def sft_changes(args: Namespace, target: str, candidate: dict) -> tuple[dict, dict]:
    """SFT builds a fresh optimizer, so no checkpoint representation needs to survive."""
    axes, patch = _split_candidate(target, candidate)
    if target != TOPOLOGY_TARGET:
        unknown = candidate.keys() - set(configurable_fields(args, "actor", sft=True))
        if unknown:
            raise ValueError(f"Unsupported SFT configuration fields: {sorted(unknown)}")
        _validate_settings(args, patch)
    return axes, patch


def resolve(args: Namespace, role: str, target: str, candidate: dict, previous: dict) -> dict:
    axes, patch = _split_candidate(target, candidate)
    overrides = previous | patch
    _validate_settings(args, overrides)
    if "optimizer_cpu_offload" in patch and not actor_replay(args):
        overrides.pop("store_param_remainders", None)
        if patch["optimizer_cpu_offload"] != args.optimizer_cpu_offload:
            _resolve_optimizer_offload(args, overrides)
    if axes:
        if role != "actor" or not supports_layout(args):
            raise ValueError("Actor topology changes are unavailable")
        effective = Namespace(**(vars(args) | previous))
        current = parallel_layout(effective)
        if not args.num_experts and axes.get("etp", current["etp"]) != current["etp"]:
            raise ValueError("ETP changes require routed experts")
        # A previous TP=1 trial may have temporarily disabled sequence parallelism.
        effective.sequence_parallel = getattr(args, "sequence_parallel", False)
        resolved = resolve_parallel_layout(effective, axes, args.world_size)
        layout = parallel_layout(resolved)
        if (
            any(layout[k] != current[k] for k in ("tp", "pp", "ep", "etp"))
            and not actor_replay(args)
            and not args.dist_ckpt_optim_fully_reshardable
        ):
            raise ValueError("TP, PP, EP or ETP changes require --dist-ckpt-optim-fully-reshardable")
        overrides = {k: v for k, v in overrides.items() if k not in LAYOUT_FIELDS}
        if layout != parallel_layout(args):
            overrides.update({k: getattr(resolved, k) for k in LAYOUT_FIELDS})
    effective = Namespace(**(vars(args) | overrides))
    if role == "actor_fwd":
        from relax.utils.utils import process_args

        process_args(effective, role)
    validate_token_budgets(effective)
    return {k: v for k, v in overrides.items() if v != getattr(args, k, None)}


def _resolve_optimizer_offload(args: Namespace, overrides: dict) -> None:
    """Keep the master tensor representation identical on both sides of the checkpoint."""
    import torch

    if args.main_params_dtype != torch.float32:
        raise ValueError(f"optimizer_cpu_offload requires FP32 master weights, got {args.main_params_dtype}")
    if args.bf16 and args.store_param_remainders:
        if not args.optimizer_cpu_offload:
            raise ValueError(
                "Cannot restore BF16 optimizer remainders as FP32 masters. Start with --no-store-param-remainders"
            )
        # HybridDeviceOptimizer always owns full FP32 masters, even when the
        # launch default would make TE store only the low 16 bits on GPU.
        overrides["store_param_remainders"] = False


def _validate_settings(args: Namespace, settings: dict) -> None:
    if settings.get("optimizer_cpu_offload") is True:
        if args.fp8_param_gather and args.fp8_recipe != "delayed":
            raise ValueError("optimizer_cpu_offload with FP8 parameter gather requires delayed scaling")
        if getattr(args, "chunked_optimizer_state_offload", False) or getattr(args, "offload_optimizer_states", False):
            raise ValueError("optimizer_cpu_offload conflicts with chunked optimizer state offload")
        if not getattr(args, "decoupled_weight_decay", True):
            raise ValueError("optimizer_cpu_offload requires decoupled weight decay")
    for key, value in settings.items():
        if key in (*OVERLAP, *FUSIONS, "optimizer_cpu_offload") and type(value) is not bool:
            raise ValueError(f"{key} must be a boolean")
        if key in ("max_tokens_per_gpu", "log_probs_max_tokens_per_gpu") and (type(value) is not int or value <= 0):
            raise ValueError(f"{key} must be a positive integer")
    if settings.keys() & OVERLAP:
        if settings.get("overlap_param_gather", args.overlap_param_gather):
            if not args.use_distributed_optimizer or not settings.get("overlap_grad_reduce", args.overlap_grad_reduce):
                raise ValueError("overlap_param_gather requires distributed optimizer and overlap_grad_reduce")
        elif getattr(args, "overlap_param_gather_with_optimizer_step", False):
            raise ValueError("Optimizer step overlap requires overlap_param_gather")
    if settings.keys() & RECOMPUTE:
        granularity, method, count = (settings.get(key, getattr(args, key)) for key in RECOMPUTE)
        if granularity is not None and getattr(args, "cpu_offloading", False):
            raise ValueError("Activation recompute is incompatible with CPU offloading")
        if granularity == "full":
            if method not in ("uniform", "block") or type(count) is not int or count < 1:
                raise ValueError(
                    "Full recompute needs uniform or block recompute_method and positive recompute_num_layers"
                )
        elif granularity not in (None, "selective") or method is not None or count is not None:
            raise ValueError(
                "Use full, selective or null recompute_granularity. Only full accepts method and layer count"
            )
