# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Tests for ``validate_fsdp_turbo_args`` engine-parallelism acceptance.

The validator gates the fsdp_turbo RL configuration before any engine or
training process starts. Attention-DP engines (``--sglang-attn-dp-size > 1``)
are supported by the weight-sync implementation - replicated dense streams
reach every engine slot, expert blocks follow the [MoE DP, EP, MoE TP]
worker ordering, and PLE shards map via ``_ple_shard_range(dp_attention)`` -
so the validator must accept them, while still rejecting engine data and
pipeline parallelism, whose colocated sync paths are not implemented.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from relax.backends.fsdp_turbo.turbo_config_utils import validate_fsdp_turbo_args


def _rl_args(**overrides):
    args = dict(
        loss_type="policy_loss",
        task_type="causal_lm",
        colocate=True,
        fully_async=False,
        hybrid=False,
        sft_predict_interval=None,
        kl_coef=0.0,
        use_kl_loss=False,
        advantage_estimator="grpo",
        rollout_external=False,
        sglang_pp_size=1,
        sglang_dp_size=1,
        sglang_attn_dp_size=1,
        rollout_batch_size=8,
        n_samples_per_prompt=8,
        global_batch_size=64,
        normalize_advantages=False,
        use_tis=False,
        use_opd=False,
        use_opsm=False,
        custom_pg_loss_reducer_function_path=None,
        entropy_coef=0.0,
        rollout_temperature=1.0,
        turbo_config="configs/turbo_config/qwen3_8_flash_next_rl.yaml",
        use_routing_replay=False,
        use_rollout_routing_replay=False,
        save_interval=100,
        max_actor_ckpt_to_keep=2,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def test_validate_fsdp_turbo_args_allows_attention_dp_engines():
    args = _rl_args(sglang_attn_dp_size=2)
    validate_fsdp_turbo_args(args)


def test_validate_fsdp_turbo_args_rejects_engine_dp_and_pp():
    with pytest.raises(ValueError, match=r"requires --sglang-dp-size 1"):
        validate_fsdp_turbo_args(_rl_args(sglang_dp_size=2))
    with pytest.raises(ValueError, match=r"requires --sglang-pp-size 1"):
        validate_fsdp_turbo_args(_rl_args(sglang_pp_size=2))
