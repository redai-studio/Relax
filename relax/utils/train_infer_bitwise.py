# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Resolve Qwen4 packing and numerical contracts before worker startup."""

from argparse import Namespace

from relax.utils.env import Envs, resolve_in


QWEN4_TRAIN_ENV = {
    "RELAX_QSA_FIXED_KERNEL_CONFIG": "1",
    "RELAX_QWEN38_FP32_ROUTER": "1",
    "SGLANG_QSA_DETERMINISTIC_TOPK": "1",
    "RELAX_QWEN38_QSA_COMMUNITY_BACKEND": "mixed",
    "MCORE_QSA_SPARSE_BACKEND": "id_sparse",
    "RELAX_QWEN38_QSA_FUSED_SELECTOR": "0",
    "RELAX_QWEN38_QSA_FUSED_ATTENTION": "0",
}
QWEN4_ROLLOUT_ENV = {
    "RELAX_QWEN38_FP32_ROUTER": "1",
    "SGLANG_QSA_DETERMINISTIC_TOPK": "1",
}


def _quad_zigzag(args: Namespace) -> bool:
    # Both response heads and the shared GDN assume two mirrored pieces per rank.
    return Envs.RELAX_QWEN38_CP_QUAD_ZIGZAG or resolve_in(
        "RELAX_QWEN38_CP_QUAD_ZIGZAG", (getattr(args, "train_env_vars", None) or {})
    )


def configure_qwen4_cp2_singleton(args: Namespace) -> bool:
    """Qualify an over-budget document without increasing the pack target."""
    if (
        args.train_backend != "megatron"
        or getattr(args, "context_parallel_size", 1) != 2
        or args.qkv_format != "thd"
        or args.allgather_cp
        or _quad_zigzag(args)
    ):
        return False
    if getattr(args, "train_infer_bitwise", False):
        # The shared provider reserves its own fixed-capacity dispatch buffers.
        return True

    # Native dispatch sizes its workspace independently of the pack budget.
    # Bound the vocabulary projection on both forwards to fit the larger document.
    if (
        getattr(args, "batch_invariant_mode", False)
        or args.megatron_to_hf_mode != "bridge"
        or getattr(args, "custom_model_provider_path", None)
        or args.custom_config_path
        or args.tensor_model_parallel_size != 1
        or args.pipeline_model_parallel_size != 1
        or args.linear_cp_mode != "headwise"
        or not args.bf16
        or args.enable_mtp_training
        or args.advantage_estimator != "grpo"
        or args.loss_type != "policy_loss"
        or args.use_opd
        or getattr(args, "qsa_indexer_loss_coeff", 0) != 0
        or args.log_probs_chunk_size <= 0
        or args.rollout_max_context_len > args.seq_length
        or args.rollout_max_context_len > args.log_probs_max_tokens_per_gpu * args.context_parallel_size
    ):
        return False
    from relax.utils.misc import get_hf_config

    if get_hf_config(args.hf_checkpoint).model_type != "qwen4_moe":
        return False
    args._qwen4_native_response_head = True
    return True


def uses_qwen4_policy_head(args: Namespace) -> bool:
    """Head layout is independent of the provider's policy-score backend."""
    return getattr(args, "_qwen4_native_response_head", False) or getattr(args, "_qwen4_shared_policy_scores", False)


def configure_train_infer_bitwise(args: Namespace) -> None:
    """Keep ordinary recipes unchanged; reject unsupported opt-in layouts."""
    if not getattr(args, "train_infer_bitwise", False):
        return
    if getattr(args, "batch_invariant_mode", False):
        raise ValueError(
            "--train-infer-bitwise selects its own kernels and cannot combine with --batch-invariant-mode"
        )
    if getattr(args, "custom_config_path", None):
        raise ValueError("--train-infer-bitwise does not support late custom-config overrides")
    if args.train_backend != "megatron":
        raise ValueError("--train-infer-bitwise currently requires Megatron")
    from relax.utils.misc import get_hf_config

    config = get_hf_config(args.hf_checkpoint)
    if config.model_type != "qwen4_moe":
        raise ValueError("--train-infer-bitwise currently supports the release Qwen4 MoE model")
    layout = tuple(
        getattr(args, name)
        for name in (
            "tensor_model_parallel_size",
            "context_parallel_size",
            "pipeline_model_parallel_size",
            "expert_tensor_parallel_size",
        )
    )
    if layout not in ((1, 1, 1, 1), (1, 2, 1, 1)) or args.expert_model_parallel_size not in (4, 8):
        raise ValueError("Qwen4 bitwise training requires TP1/CP1-or-2/PP1/ETP1 and EP4 or EP8")
    if args.context_parallel_size == 2 and (
        args.linear_cp_mode != "headwise" or getattr(args, "dynamic_context_parallel", False)
    ):
        raise ValueError("Qwen4 bitwise CP2 requires static headwise linear attention")
    if args.context_parallel_size == 2 and _quad_zigzag(args):
        raise ValueError("Qwen4 bitwise CP2 does not support RELAX_QWEN38_CP_QUAD_ZIGZAG")
    training_only = args.debug_train_only or args.load_debug_rollout_data is not None
    if not training_only:
        if (
            args.rollout_num_gpus_per_engine not in (1, 4)
            or args.sglang_ep_size != 1
            or (args.sglang_pp_size or 1) != 1
            or (args.sglang_dp_size or 1) != 1
            or (getattr(args, "sglang_attn_dp_size", 1) or 1) != 1
        ):
            raise ValueError("Qwen4 bitwise rollout requires TP1 or TP4 with EP1/PP1/DP1 and attention DP1")
        if args.rollout_external or args.sglang_config is not None or args.prefill_num_servers is not None:
            raise ValueError("Qwen4 bitwise requires local regular rollout engines without engine overrides")
        if (
            getattr(args, "sglang_dtype", "auto") not in ("auto", "bfloat16")
            or getattr(args, "sglang_quantization", None) is not None
        ):
            raise ValueError("Qwen4 bitwise requires unquantized BF16 rollout weights")
        if args.sglang_kv_cache_dtype not in ("auto", "bfloat16"):
            raise ValueError("Qwen4 bitwise requires BF16 KV storage")
        if getattr(args, "sglang_qsa_indexer_dtype", "auto") not in ("auto", "bfloat16"):
            raise ValueError("Qwen4 bitwise requires BF16 QSA indexer storage")
        if args.sglang_mamba_ssm_dtype not in (None, "float32"):
            raise ValueError("Qwen4 bitwise requires FP32 recurrent state")
    if args.lora_rank or not args.bf16 or args.qsa_indexer_loss_coeff != 0:
        raise ValueError("Qwen4 bitwise requires BF16 full-parameter training and a frozen QSA indexer")
    if getattr(args, "sglang_speculative_algorithm", None):
        raise ValueError("Qwen4 bitwise does not support speculative decoding")
    train_env = dict(args.train_env_vars)
    for key, value in QWEN4_TRAIN_ENV.items():
        if key in train_env and train_env[key] != value:
            raise ValueError(f"--train-infer-bitwise requires {key}={value}")
        train_env[key] = value
    args.train_env_vars = train_env
    args.sglang_enable_deterministic_inference = True
