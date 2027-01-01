# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import argparse

import pytest

from relax.utils.arguments import get_slime_extra_args_provider, validate_adaptive_offload


def test_switch():
    parser = get_slime_extra_args_provider()(argparse.ArgumentParser(allow_abbrev=False))
    assert parser.get_default("activation_gpu_pool_gib") == 10
    assert not parser.get_default("adaptive_activation_offload")
    args = parser.parse_args(
        ["--adaptive-activation-offload", "--activation-gpu-pool-gib", "7", "--checkpoint-offload-mib", "12288"]
    )
    assert args.checkpoint_offload_mib == 12288
    assert args.activation_gpu_pool_gib == 7 and args.adaptive_activation_offload


def test_fractional_budget():
    parser = get_slime_extra_args_provider()(argparse.ArgumentParser(allow_abbrev=False))
    args = parser.parse_args(["--adaptive-activation-offload", "--activation-gpu-pool-gib", "1.75"])
    assert args.activation_gpu_pool_gib == 1.75


def test_two_layer_checkpoint_only_for_native_tp1_mok_mixed_cute():
    config = dict(
        activation_gpu_pool_gib=2,
        moe_megakernel_backend="mok",
        train_env_vars={"RELAX_QWEN38_QSA_COMMUNITY_BACKEND": "mixed", "RELAX_QWEN38_QSA_MIXED_LONG_BACKEND": "cute"},
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        micro_batch_size=1,
        recompute_method="uniform",
        recompute_num_layers=2,
    )
    validate_adaptive_offload(argparse.Namespace(**config))
    for field, value in (
        ("moe_megakernel_backend", None),
        ("tensor_model_parallel_size", 2),
        ("pipeline_model_parallel_size", 2),
        ("context_parallel_size", 2),
        ("micro_batch_size", 2),
        ("recompute_method", "block"),
        ("recompute_num_layers", 3),
        ("train_env_vars", dict(config["train_env_vars"], RELAX_QWEN38_QSA_MIXED_LONG_BACKEND="triton")),
    ):
        with pytest.raises(ValueError, match="Adaptive offload"):
            validate_adaptive_offload(argparse.Namespace(**{**config, field: value}))
