# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check that process groups and the FSDP wrapper agree on the replica count."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from megatron.core.distributed.fsdp.src.megatron_fsdp.megatron_fsdp import MegatronFSDP
from megatron.training.training import get_megatron_ddp_config

from relax.backends.megatron import fused_linear_ce, initialize
from relax.backends.megatron.arguments import megatron_parse_args
from relax.utils.arguments import get_slime_extra_args_provider


_FULL_SHARD = ["--use-megatron-fsdp", "--data-parallel-sharding-strategy", "optim_grads_params"]


def _training_args(monkeypatch, tmp_path, model_type, world, extra):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    argv = [
        "train",
        "--hf-checkpoint",
        str(tmp_path),
        "--actor-num-nodes",
        str(world // 8),
        "--actor-num-gpus-per-node",
        "8",
        "--expert-model-parallel-size",
        "8",
        "--expert-tensor-parallel-size",
        "1",
        *([] if extra is None else _FULL_SHARD + extra),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    args = megatron_parse_args(get_slime_extra_args_provider(), skip_hf_validate=True)
    args.virtual_pipeline_model_parallel_size = None
    return args


@pytest.mark.parametrize(
    ("model_type", "world", "extra", "replicas"),
    [
        ("qwen4_exp", 64, [], 1),
        ("qwen4_moe", 128, None, 1),  # Plain DDP.
        ("qwen4_moe", 128, ["--context-parallel-size", "2", "--calculate-per-token-loss"], 2),
        ("qwen4_exp_text", 256, ["--tensor-model-parallel-size", "2"], 2),
        ("qwen4_moe_text", 128, ["--pipeline-model-parallel-size", "2"], 1),
        ("qwen4_moe", 160, [], 4),  # Three replicas cannot evenly split 160 ranks.
        ("qwen4_exp", 192, ["--expert-model-parallel-size", "3"], 4),  # 64 expert ranks cannot split three ways.
        ("qwen4_moe", 128, ["--num-distributed-optimizer-instances", "1"], 1),
        ("qwen4_exp", 128, ["--num-distributed-optimizer-instances", "4"], 4),
        ("qwen3_5_moe", 128, [], 1),
    ],
)
def test_qwen_fsdp_replica_count(monkeypatch, tmp_path, model_type, world, extra, replicas):
    args = _training_args(monkeypatch, tmp_path, model_type, world, extra)
    create_groups = Mock(side_effect=StopIteration)
    monkeypatch.setattr(initialize.mpu, "initialize_model_parallel", create_groups)
    with pytest.raises(StopIteration):
        initialize._initialize_distributed(args)
    assert create_groups.call_args.kwargs["num_distributed_optimizer_instances"] == replicas
    config = get_megatron_ddp_config(args)
    assert config.num_distributed_optimizer_instances == replicas
    assert config.outer_dp_sharding_strategy == "no_shard"


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--expert-model-parallel-size", "128"], "expert DP=1"),
        (["--calculate-per-token-loss", "--ddp-average-in-collective"], "gradient sums across replicas"),
    ],
)
def test_invalid_auto_hsdp_fails_before_collectives(monkeypatch, tmp_path, extra, message):
    args = _training_args(monkeypatch, tmp_path, "qwen4_moe", 128, extra)
    create_groups = Mock()
    monkeypatch.setattr(initialize.mpu, "initialize_model_parallel", create_groups)
    with pytest.raises(ValueError, match=message):
        initialize._initialize_distributed(args)
    create_groups.assert_not_called()


def test_fused_ce_gathers_a_replicated_hsdp_head_only(monkeypatch):
    weight = torch.nn.Parameter(torch.empty(8, 8, dtype=torch.bfloat16))
    owner = Mock(spec=MegatronFSDP)
    owner.dist_index = SimpleNamespace(use_hybrid_fsdp=True, hsdp_outer_dp_shard=False)
    owner.enable_fine_grained_param_gather_backward_hook = False
    owner.data_parallel_sharding_strategy = "optim_grads_params"
    owner.param_and_grad_buffer = SimpleNamespace(
        param_to_param_group={weight: 0}, parameter_groups=[SimpleNamespace(fsdp_unit_id=None)]
    )
    owner.all_gather_pipeline = Mock()
    weight._megatron_fsdp_model = owner
    monkeypatch.setattr(fused_linear_ce, "_mfsdp_persistent_head_enabled", True)

    fused_linear_ce._ensure_mfsdp_weight_ready(weight, accumulate=False)
    owner.dist_index.hsdp_outer_dp_shard = True
    with pytest.raises(ValueError, match="persistent non-unit bucket"):
        fused_linear_ce._ensure_mfsdp_weight_ready(weight, accumulate=False)
    owner.all_gather_pipeline.all_gather_params.assert_called_once_with([weight], prefetch=False, bwd=False)
    owner.all_gather_pipeline.wait_bucket_ready.assert_called_once_with(0, bwd=False)
