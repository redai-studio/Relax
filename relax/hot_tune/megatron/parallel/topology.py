# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from copy import copy
from math import prod

from relax.engine.sft.runtime import is_sft_mode
from relax.utils.data.wholepack import enabled as wholepack_enabled


def validate_topology_session(args: Namespace) -> None:
    if (
        not is_sft_mode(args)
        or args.train_backend != "megatron"
        or args.fully_async
        or args.hybrid
        or args.offload_train
        or args.kl_coef
        or args.use_kl_loss
        or args.opd_teacher_load
        or getattr(args, "inference_recovery", False)
        or args.save
        or args.megatron_to_hf_mode != "bridge"
        or not args.hf_checkpoint
        or args.load != args.hf_checkpoint
        or getattr(args, "dynamic_context_parallel", False)
        or wholepack_enabled(args)
        or args.sft_updates.get("capture_model_inputs")
    ):
        raise ValueError(
            "Parallel trials require synchronous checkpoint-free Megatron SFT with fixed HF weights, "
            "standard balanced sampling, static CP and no input capture"
        )


def sft_topology_layout(args: Namespace) -> dict[str, int]:
    return {
        "tp": args.tensor_model_parallel_size,
        "dp": args.data_parallel_size,
        "pp": getattr(args, "pipeline_model_parallel_size", 1),
        "cp": getattr(args, "context_parallel_size", 1),
        "ep": getattr(args, "expert_model_parallel_size", 1),
        "etp": getattr(args, "expert_tensor_parallel_size", None) or args.tensor_model_parallel_size,
    }


def resolve_sft_topology(args: Namespace, candidate: object, world_size: int) -> Namespace:
    resolved = resolve_parallel_layout(args, candidate, world_size)
    resolved._sft_sequence_parallel = getattr(
        args, "_sft_sequence_parallel", getattr(args, "sequence_parallel", False)
    )
    resolved.sequence_parallel = resolved.tensor_model_parallel_size > 1 and resolved._sft_sequence_parallel
    resolved.finetune = True
    resolved.no_load_optim = True
    resolved.no_load_rng = True
    return resolved


def resolve_parallel_layout(args: Namespace, candidate: object, world_size: int) -> Namespace:
    """Check the layout without changing checkpoint restore semantics."""
    current = sft_topology_layout(args)
    if not isinstance(candidate, dict) or not candidate or candidate.keys() - current.keys():
        raise ValueError("Expected a layout with tp, cp, ep, etp, dp or fixed pp")
    if any(type(value) is not int or value < 1 for value in candidate.values()):
        raise ValueError("Parallel sizes must be positive integers")
    target = current | candidate
    tp, cp, pp = target["tp"], target["cp"], target["pp"]
    ep, etp = target["ep"], target["etp"]
    if pp != current["pp"]:
        raise ValueError("Pipeline parallel size is fixed for the trial session")
    dense_size, expert_size = tp * cp * pp, ep * etp * pp
    if world_size % dense_size or world_size % expert_size:
        raise ValueError("GPU count must be divisible by both TP × CP × PP and ETP × EP × PP")
    dp, expert_dp = world_size // dense_size, world_size // expert_size
    if candidate.get("dp", dp) != dp:
        raise ValueError(f"Expected DP={dp} for the requested TP and CP")
    if args.global_batch_size % (dp * args.micro_batch_size):
        raise ValueError("Global batch size must be divisible by DP times micro batch size")
    instances = getattr(args, "num_distributed_optimizer_instances", 1)
    if dp * cp % instances or expert_dp % instances:
        raise ValueError("Dense DP × CP and expert DP must divide into distributed optimizer instances")
    if cp > 1:
        if not getattr(args, "calculate_per_token_loss", False):
            raise ValueError("CP > 1 requires per-token loss")
        if args.seq_length % (2 * cp):
            raise ValueError("Sequence length must be divisible by twice CP")
    hierarchy = getattr(args, "hierarchical_context_parallel_sizes", None)
    if hierarchy and prod(hierarchy) != cp:
        raise ValueError("CP must match the configured hierarchical CP sizes")
    experts = getattr(args, "num_experts", None)
    if (ep > 1 and not experts) or (experts and experts % ep):
        raise ValueError("EP must divide the number of routed experts")
    if pp > 1 and getattr(args, "use_tp_pp_dp_mapping", False) and expert_dp != dp:
        raise ValueError("The configured pipeline rank ordering requires equal dense and expert DP sizes")
    for name in ("hidden_size", "num_attention_heads"):
        size = getattr(args, name, None)
        if size is not None and size % tp:
            raise ValueError(f"{name}={size} is not divisible by TP={tp}")
    groups = getattr(args, "num_query_groups", None)
    if groups and groups % tp and tp % groups:
        raise ValueError("Query groups must divide TP or be divisible by TP")

    expert_hidden = getattr(args, "moe_ffn_hidden_size", None)
    if experts and expert_hidden is not None and expert_hidden % etp:
        raise ValueError("MoE FFN hidden size must be divisible by ETP")

    resolved = copy(args)
    resolved.tensor_model_parallel_size = tp
    resolved.context_parallel_size = cp
    resolved.expert_model_parallel_size = ep
    resolved.expert_tensor_parallel_size = etp
    resolved.data_parallel_size = dp
    resolved.world_size = world_size
    resolved.sequence_parallel = tp > 1 and getattr(args, "sequence_parallel", False)
    return resolved
