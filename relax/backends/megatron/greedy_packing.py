# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Translate public greedy_fill plans to Megatron THD microbatch indices."""

from argparse import Namespace

from relax.utils.data.greedy_packing import PackingPlan
from relax.utils.data.packed_length_rounds import PLAN_KEY, packed_microbatches, restore_packed_plans


def geometry(args: Namespace) -> dict[str, int]:
    cp = int(args.context_parallel_size)
    pad = int(args.tensor_model_parallel_size) * int(args.data_pad_size_multiplier)
    # CP zigzag aligns each sequence to 2*CP. Reserve the final TP pad up front.
    limit = args.max_tokens_per_gpu // pad * pad * cp
    if limit < max(1, cp * 2 if cp > 1 else 1):
        raise ValueError("greedy_fill budget is smaller than Megatron alignment")
    return dict(limit=limit, cp=cp, ratio=2, mbs=1)


def validate(args: Namespace) -> None:
    from relax.algorithms import algorithm_needs_critic
    from relax.utils.utils import compute_dp_size

    PackingPlan(args.greedy_fill_packing_window)
    if not args.use_dynamic_batch_size or args.qkv_format != "thd" or not args.max_tokens_per_gpu:
        raise ValueError("Megatron greedy_fill requires dynamic THD and a positive token budget")
    if (
        args.pipeline_model_parallel_size != 1
        or (args.virtual_pipeline_model_parallel_size or 1) != 1
        or args.dynamic_context_parallel
        or args.allgather_cp
        or args.multimodal_keys
        or getattr(args, "is_vl_model", False)
        or getattr(args, "uses_unsplit_forward", False)
    ):
        raise ValueError("Megatron greedy_fill supports text THD, PP1 and fixed zigzag CP")
    if args.global_batch_size % compute_dp_size(args):
        raise ValueError("Megatron greedy_fill requires GBS divisible by DP")
    if args.debug_train_only or args.hybrid or args.fully_async or args.partial_rollout:
        raise ValueError("Megatron greedy_fill requires synchronous training through TransferQueue")
    if args.loss_type == "sft":
        if not args.calculate_per_token_loss or args.num_epoch is not None or args.custom_dataset_class_path:
            raise ValueError("greedy_fill SFT requires per-token loss, streaming data and --num-rollout")
    elif algorithm_needs_critic(args) or args.rollout_batch_size * args.n_samples_per_prompt != args.global_batch_size:
        raise ValueError("Megatron greedy_fill currently needs one actor-only update per rollout")
    geometry(args)


def rollout_options(args: Namespace, update: int) -> dict:
    return dict(
        **geometry(args),
        plan=dict(window_docs=args.greedy_fill_packing_window),
        group_size=args.n_samples_per_prompt,
        rows=args.global_batch_size,
        rounds=None,
        update_id=update,
    )


def restore_groups(args: Namespace, data: dict, dp_size: int, dp_rank: int, group) -> list[list[int]]:
    """Propagate malformed local metadata to all peers before starting model collectives."""
    import torch.distributed as dist

    options = geometry(args)
    error = None
    plans = []
    try:
        plans = restore_packed_plans(data["total_lengths"], data[PLAN_KEY], dp_rank, **options)
        if len(plans) != 1 or "sealed" not in plans[0]:
            raise ValueError("Expected one complete greedy_fill update")
        if args.loss_type == "sft" and len(plans[0]["groups"]) * dp_size != args.global_batch_size:
            raise ValueError("SFT global pack count differs from GBS")
        if args.loss_type != "sft" and plans[0]["global_count"] != args.global_batch_size:
            raise ValueError("RL sample count differs from GBS")
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        error = str(exc)
    gathered = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, (error, plans), group=group)
    errors = [message for message, _ in gathered if message is not None]
    if errors:
        raise ValueError(f"Invalid Megatron greedy_fill plan: {errors}")
    return packed_microbatches([item[1] for item in gathered], 1, dp_size)[dist.get_rank(group)]
