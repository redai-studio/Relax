# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""FSDPTurbo training worker setup and engine parallelism validation."""

from __future__ import annotations

import os
import shlex
import subprocess
from types import SimpleNamespace

import pytest

from relax.backends.fsdp_turbo.turbo_config_utils import validate_fsdp_turbo_args
from relax.backends.fsdp_turbo.worker import train_worker_runtime_env


def test_ascendc_mhc_filters_only_the_conflicting_worker_vendor(monkeypatch):
    key = "ASCEND_CUSTOM_OPP_PATH"
    monkeypatch.setenv(key, "/submit/vendor")
    runtime = train_worker_runtime_env('{"ops":{"mhc_pre_sinkhorn_premix":"ascendc"}}', {})
    assert key not in runtime["env_vars"]
    assert os.environ[key] == "/submit/vendor"

    # The submitter and worker may have different custom operators and search order.
    monkeypatch.setenv(key, "/worker/qsa:/worker/hyper_multicore_nn/:/other/hyper_multicore_nn_v2")
    probe = "import os, sys; sys.stdout.write(os.environ[sys.argv[1]])"
    result = subprocess.check_output([*shlex.split(runtime["py_executable"]), "-c", probe, key], text=True, timeout=15)
    assert result == "/worker/qsa:/other/hyper_multicore_nn_v2"
    assert "py_executable" not in train_worker_runtime_env('{"ops":{"mhc_pre_sinkhorn_premix":"eager"}}', {})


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
