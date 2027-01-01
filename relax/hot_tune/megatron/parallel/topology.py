# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from copy import copy
from math import prod

from relax.engine.sft.runtime import is_sft_mode
from relax.hot_tune.megatron.parallel.state import snapshot_directory
from relax.utils.data.wholepack_policy import enabled as wholepack_enabled


def validate_topology_session(args: Namespace) -> None:
    topology = args.sft_updates["parallel_topology"]
    if "replay_steps" in topology:
        steps = topology["replay_steps"]
        if type(steps) is not int or steps < 1:
            raise ValueError(f"Expected a positive replay_steps, got {steps!r}")
        if args.sft_async_prepack or args.start_rollout_id or args.sft_updates.get("resident_reset"):
            raise ValueError("Topology replay needs a fresh global batch prefix without prepack or rank-local replay")
        if snapshot_directory(args):
            if not args.bf16 or getattr(args, "fp8_param_gather", False) or getattr(args, "use_megatron_fsdp", False):
                raise ValueError("File-backed replay needs BF16 DDP without FP8 parameter storage")
            if topology.get("prestart_workers"):
                raise ValueError("In-process replay reuses the workers and cannot prestart another group")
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


def parallel_layout(args: Namespace) -> dict[str, int]:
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
    current = parallel_layout(args)
    if not isinstance(candidate, dict) or not candidate or candidate.keys() - current.keys():
        raise ValueError("Expected a layout with tp, cp, ep, etp, dp or pp")
    if any(type(value) is not int or value < 1 for value in candidate.values()):
        raise ValueError("Parallel sizes must be positive integers")
    target = current | candidate
    tp, cp, pp = target["tp"], target["cp"], target["pp"]
    experts = getattr(args, "num_experts", None)
    pp_before_dp = pp > 1 and getattr(args, "use_tp_pp_dp_mapping", False)
    if not experts and "etp" not in candidate and (tp != current["tp"] or pp_before_dp):
        # Dense models have EP=1. With PP before DP, both rank generators must produce the same DP.
        target["etp"] = tp * cp if pp_before_dp else tp
    ep, etp = target["ep"], target["etp"]
    dense_size, expert_size = tp * cp * pp, ep * etp * pp
    if world_size % dense_size or world_size % expert_size:
        raise ValueError("GPU count must be divisible by both TP × CP × PP and ETP × EP × PP")
    dp, expert_dp = world_size // dense_size, world_size // expert_size
    if candidate.get("dp", dp) != dp:
        raise ValueError(f"Expected DP={dp} for the requested TP, PP and CP")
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
    if (ep > 1 and not experts) or (experts and experts % ep):
        raise ValueError("EP must divide the number of routed experts")
    if pp_before_dp and expert_dp != dp:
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

    if pp != current["pp"]:
        _validate_pipeline(args, pp)
    resolved = copy(args)
    resolved.pipeline_model_parallel_size = pp
    resolved.transformer_pipeline_model_parallel_size = pp
    resolved.tensor_model_parallel_size = tp
    resolved.context_parallel_size = cp
    resolved.expert_model_parallel_size = ep
    resolved.expert_tensor_parallel_size = etp
    resolved.data_parallel_size = dp
    resolved.world_size = world_size
    resolved.sequence_parallel = tp > 1 and getattr(args, "sequence_parallel", False)
    return resolved


def _validate_pipeline(args: Namespace, pp: int) -> None:
    """Validate the existing layer partition against a new pipeline width."""
    first = getattr(args, "decoder_first_pipeline_num_layers", None)
    last = getattr(args, "decoder_last_pipeline_num_layers", None)
    vpp = getattr(args, "virtual_pipeline_model_parallel_size", None)
    if pp == 1 and (first is not None or last is not None):
        raise ValueError(f"PP=1 cannot preserve first/last stage sizes {first}/{last}")
    if vpp and (pp == 1 or (pp == 2 and not getattr(args, "overlap_p2p_comm", False))):
        raise ValueError(f"PP={pp} is incompatible with VPP={vpp} and the configured P2P overlap")
    layout = getattr(args, "pipeline_model_parallel_layout", None)
    if layout is not None:
        from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout

        stages = (
            PipelineParallelLayerLayout.get_num_stages_from_str(layout) if isinstance(layout, str) else len(layout)
        )
        if stages != pp * (vpp or 1):
            raise ValueError(f"Explicit pipeline layout has {stages} stages, incompatible with PP={pp}, VPP={vpp}")
        return
    layers = getattr(args, "num_layers", None)
    if layers is None or getattr(args, "hybrid_layer_pattern", None):
        return
    layers += int(getattr(args, "account_for_embedding_in_pipeline_split", False))
    layers += int(getattr(args, "account_for_loss_in_pipeline_split", False))
    remaining = layers - (first or 0) - (last or 0)
    stages = pp - (first is not None) - (last is not None)
    fits = remaining == 0 if stages == 0 else remaining >= 0 and remaining % (stages * (vpp or 1)) == 0
    if not fits:
        raise ValueError(f"Cannot distribute {layers} layers over PP={pp}, VPP={vpp}, first={first}, last={last}")
