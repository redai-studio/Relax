# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

import pytest

from relax.distributed.ray.dyna_hybrid import validate_dyna_hybrid


@pytest.fixture
def native_hybrid_args() -> Namespace:
    return Namespace(
        hybrid=True,
        fully_async=True,
        enable_weights_backuper=True,
        compute_advantages_and_returns=True,
        train_backend="megatron",
        advantage_estimator="grpo",
        offload_train=True,
        offload_rollout=False,
        use_dynamic_batch_size=True,
        rollout_num_gpus_per_engine=4,
        num_gpus_per_node=8,
        sglang_dp_size=1,
        sglang_pp_size=1,
        eval_interval=None,
        lora_rank=0,
        lora_adapter_mode=False,
    )


@pytest.mark.parametrize("required_flag", ["fully_async", "enable_weights_backuper", "compute_advantages_and_returns"])
def test_dyna_hybrid_validates_final_config(native_hybrid_args, required_flag):
    resources = {"actor": 4, "rollout": 4}
    validate_dyna_hybrid(native_hybrid_args, resources)
    setattr(native_hybrid_args, required_flag, False)
    with pytest.raises(ValueError, match=required_flag):
        validate_dyna_hybrid(native_hybrid_args, resources)


def test_dyna_hybrid_rejects_runtime_lora_adapters(native_hybrid_args):
    resources = {"actor": 4, "rollout": 4}
    native_hybrid_args.lora_rank = 8
    native_hybrid_args.lora_merge_mode = True
    validate_dyna_hybrid(native_hybrid_args, resources)
    native_hybrid_args.lora_merge_mode = False
    native_hybrid_args.lora_adapter_mode = True
    with pytest.raises(ValueError, match="--lora-adapter-mode"):
        validate_dyna_hybrid(native_hybrid_args, resources)
