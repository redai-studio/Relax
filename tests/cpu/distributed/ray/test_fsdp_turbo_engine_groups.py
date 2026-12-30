# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Tests for ``_validate_fsdp_turbo_engine_groups``.

Only Kimi GRPO supports PP2. Attention DP must be enabled through
the CLI flag: a YAML-only ``attn_dp_size`` override is rejected because the PLE
shard sync follows the CLI-derived ``sglang_enable_dp_attention`` and would
silently miss shards.
"""

from types import SimpleNamespace

import pytest

from relax.distributed.ray.rollout import _validate_fsdp_turbo_engine_groups


def _group(overrides=None, num_gpus_per_engine=16, worker_type="default"):
    return SimpleNamespace(overrides=overrides or {}, num_gpus_per_engine=num_gpus_per_engine, worker_type=worker_type)


def _model_cfg(*groups):
    return SimpleNamespace(engine_groups=list(groups))


def _args(**overrides):
    args = dict(
        sglang_dp_size=1,
        sglang_pp_size=1,
        sglang_attn_dp_size=1,
        sglang_enable_dp_attention=False,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def test_engine_group_rejects_engine_dp_and_pp():
    with pytest.raises(ValueError, match=r"dp_size=1"):
        _validate_fsdp_turbo_engine_groups(_args(), _model_cfg(_group({"dp_size": 2})))
    with pytest.raises(ValueError, match=r"requires final SGLang pp_size=1"):
        _validate_fsdp_turbo_engine_groups(_args(), _model_cfg(_group({"pp_size": 2})))


def test_engine_group_rejects_yaml_only_attention_dp():
    # The PLE shard sync reads the CLI-derived flag: a YAML-only
    # attn_dp_size override would silently miss shards.
    with pytest.raises(ValueError, match=r"requires --sglang-attn-dp-size"):
        _validate_fsdp_turbo_engine_groups(_args(), _model_cfg(_group({"attn_dp_size": 2})))


def test_engine_group_accepts_cli_enabled_attention_dp():
    _validate_fsdp_turbo_engine_groups(
        _args(sglang_attn_dp_size=2, sglang_enable_dp_attention=True),
        _model_cfg(_group({"attn_dp_size": 2})),
    )
    # CLI default without overrides passes through.
    _validate_fsdp_turbo_engine_groups(_args(), _model_cfg(_group()))


def test_engine_group_rejects_tp_size_mismatch():
    with pytest.raises(ValueError, match=r"tp_size.*must match"):
        _validate_fsdp_turbo_engine_groups(_args(), _model_cfg(_group({"tp_size": 8}, num_gpus_per_engine=16)))


def test_engine_group_skips_placeholder_workers():
    _validate_fsdp_turbo_engine_groups(_args(), _model_cfg(_group({"dp_size": 2}, worker_type="placeholder")))


def test_kimi_pp2_attention_dp8_engine_groups():
    args = _args(
        sglang_pp_size=2,
        sglang_ep_size=128,
        rollout_num_gpus=512,
        num_gpus_per_node=16,
        sglang_attn_dp_size=8,
        sglang_enable_dp_attention=True,
    )
    group = _group({"pp_size": 2, "tp_size": 128, "attn_dp_size": 8}, num_gpus_per_engine=256)
    _validate_fsdp_turbo_engine_groups(args, _model_cfg(group))
    group.overrides["ep_size"] = 64
    with pytest.raises(ValueError, match="EP128"):
        _validate_fsdp_turbo_engine_groups(args, _model_cfg(group))


@pytest.mark.parametrize("override", [1, None, 0, "2", True])
def test_pp2_rejects_inconsistent_or_invalid_engine_pp(override):
    args = _args(sglang_pp_size=2, sglang_ep_size=128, rollout_num_gpus=512, num_gpus_per_node=16)
    group = _group({"pp_size": override}, num_gpus_per_engine=256)
    with pytest.raises(ValueError, match="pp_size"):
        _validate_fsdp_turbo_engine_groups(args, _model_cfg(group))
