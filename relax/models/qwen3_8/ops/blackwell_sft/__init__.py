# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen3.8 Flash Next packed SFT on Blackwell, TP2/PP2/CP1/EP8."""

from argparse import Namespace


def initialize(args: Namespace) -> None:
    from . import expanded_dispatch, moe_tail, pooled_head

    if (
        (
            args.tensor_model_parallel_size,
            args.pipeline_model_parallel_size,
            args.context_parallel_size,
            args.expert_model_parallel_size,
            args.expert_tensor_parallel_size,
        )
        != (2, 2, 1, 8, 1)
        or args.moe_flex_dispatcher_backend != "deepepv2"
        or args.offload_train
        or not args.bf16
    ):
        raise ValueError("This packed SFT recipe requires resident BF16 TP2/PP2/CP1/EP8/ETP1 with DeepEPv2")
    expanded_dispatch.install()
    moe_tail.install(args)
    pooled_head.install(args)
    if args.use_megatron_fsdp:
        from relax.backends.megatron.fused_linear_ce import enable_mfsdp_persistent_head

        from . import expert_wgrad, fsdp_residency

        enable_mfsdp_persistent_head()
        fsdp_residency.install(args)
        expert_wgrad.initialize(args)
