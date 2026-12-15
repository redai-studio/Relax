# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Resolve the Qwen4 numerical contract before worker startup."""

from argparse import Namespace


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


def configure_train_infer_bitwise(args: Namespace) -> None:
    """Keep ordinary recipes unchanged; reject unsupported opt-in layouts."""
    if not getattr(args, "train_infer_bitwise", False):
        return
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
    training_only = args.debug_train_only or args.load_debug_rollout_data is not None
    if not training_only:
        if (
            args.rollout_num_gpus_per_engine not in (1, 4)
            or args.sglang_ep_size != 1
            or (args.sglang_pp_size or 1) != 1
            or (args.sglang_dp_size or 1) != 1
        ):
            raise ValueError("Qwen4 bitwise rollout requires TP1 or TP4 with EP1/PP1/DP1")
        if args.rollout_external or args.sglang_config is not None or args.prefill_num_servers is not None:
            raise ValueError("Qwen4 bitwise requires local regular rollout engines without engine overrides")
        if (
            getattr(args, "sglang_dtype", "auto") not in ("auto", "bfloat16")
            or getattr(args, "sglang_quantization", None) is not None
        ):
            raise ValueError("Qwen4 bitwise requires unquantized BF16 rollout weights")
        if args.sglang_kv_cache_dtype not in ("auto", "bfloat16"):
            raise ValueError("Qwen4 bitwise requires BF16 KV storage")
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
    args.batch_invariant_mode = True
    args.sglang_enable_deterministic_inference = True
