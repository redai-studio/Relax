# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Tests for the driver-side FSDPTurbo validator.

The args validator must accept attention-DP engines (``--sglang-attn-dp-size > 1``)
and still reject engine-level data and pipeline parallelism; RL runs also keep
the training plan at data/tensor parallel 1, checked at parse time from the raw
config payload. The plan validator no longer gates DP/TP: that contract lives
here, so a multi-rank plan is not rejected by ``validate_turbo_config``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from relax.backends.fsdp_turbo.turbo_config_utils import validate_fsdp_turbo_args, validate_turbo_config
from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture


if TYPE_CHECKING:
    from pathlib import Path


arguments_module = _arguments_module_fixture


def _args(**overrides):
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
    args = _args(sglang_attn_dp_size=2)
    validate_fsdp_turbo_args(args)


def test_validate_fsdp_turbo_args_rejects_engine_dp_and_pp():
    with pytest.raises(ValueError, match=r"requires --sglang-dp-size 1"):
        validate_fsdp_turbo_args(_args(sglang_dp_size=2))
    with pytest.raises(ValueError, match=r"requires --sglang-pp-size 1"):
        validate_fsdp_turbo_args(_args(sglang_pp_size=2))


def test_turbo_v41_resume_protects_published_steps(tmp_path: Path, arguments_module) -> None:
    save = tmp_path / "checkpoints" / "experiment"
    for number in ("24", "49"):
        step = save / number
        step.mkdir(parents=True)
        (step / ".metadata").touch()
        (step / "config.json").write_text("{}")
        (step / "latest_checkpointed_iteration.txt").write_text(number)
    # A stale root pointer must not make an older step safe to overwrite.
    (save / "latest_checkpointed_iteration.txt").write_text("24")
    alias = tmp_path / "latest"
    alias.symlink_to(save / "49", target_is_directory=True)

    (tmp_path / "config.json").write_text('{"model_type":"deepseek_v41"}')
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    args = _args(
        loss_type="sft",
        prompt_data=str(tmp_path),
        hf_checkpoint=str(tmp_path),
        turbo_config="configs/turbo_config/deepseek_v41_flash.yaml",
        sft_oversize_strategy="skip",
        max_tokens_per_gpu=9216,
        context_parallel_size=4,
        save=str(save),
    )
    for source in (save, save / "49", alias):
        args.load = str(source)
        validate_fsdp_turbo_args(args)

    args.load = str(save / "24")
    # The submitted CLI points to a fresh root, but the final configuration targets a published step.
    config = tmp_path / "override.yaml"
    args.custom_config_path = str(config)
    args.save = str(tmp_path / "fresh")
    validate_fsdp_turbo_args(args)
    for source, dest in ((save / "24", save / "24"), (save / "49", alias), (save / "24", save)):
        args.load = str(source)
        config.write_text(f"save: {dest}\n")
        arguments_module.apply_custom_config_overrides(args)
        with pytest.raises(ValueError, match="--save"):
            validate_fsdp_turbo_args(args)


def test_validate_fsdp_turbo_args_rejects_multi_rank_train_plan_for_rl():
    args = _args(turbo_config=json.dumps({"distributed": {"tensor_parallel_size": 2}}))
    with pytest.raises(ValueError, match="RL currently requires distributed.tensor_parallel_size=1"):
        validate_fsdp_turbo_args(args)


def test_validate_fsdp_turbo_args_allows_multi_rank_train_plan_for_sft():
    args = _args(
        loss_type="sft",
        turbo_config=json.dumps({"distributed": {"data_parallel_size": 2}}),
    )
    validate_fsdp_turbo_args(args)


def _turbo_plan(**distributed):
    base = dict(
        kda_p2p_parallel_size=1,
        data_parallel_size=1,
        tensor_parallel_size=1,
        kcp_parallel_size=1,
        kv_allgather_parallel_size=1,
        ulysses_parallel_size=1,
    )
    base.update(distributed)
    return SimpleNamespace(
        distributed=SimpleNamespace(**base),
        memory=SimpleNamespace(chunk_loss=False),
        model=SimpleNamespace(mtp_num_layers=0),
        module_patches=None,
    )


def test_validate_turbo_config_no_longer_gates_dp_tp_on_the_loss_path():
    # The DP=TP=1 restriction lives in validate_fsdp_turbo_args (the RL args
    # contract at parse time); the plan validator judges module capabilities,
    # so a multi-rank plan is not rejected here.
    config = _turbo_plan(data_parallel_size=4, tensor_parallel_size=2)
    validate_turbo_config(config, single_replica_only=True, native_cp=False)
