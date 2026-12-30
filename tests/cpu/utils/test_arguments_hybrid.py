# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse
import json
from argparse import Namespace
from unittest.mock import Mock

import pytest

from relax.utils.arguments import get_slime_extra_args_provider


def test_hybrid_parser_needs_no_backend_flag():
    parser = argparse.ArgumentParser()
    get_slime_extra_args_provider()(parser)
    args = parser.parse_args(["--hybrid", "--autoscaler-config", "elastic.yaml"])
    assert args.hybrid
    assert args.autoscaler_config == "elastic.yaml"
    assert not hasattr(args, "hybrid_weight_sync_backend")


def _validate_rollout_args(*flags):
    from relax.utils.arguments import relax_validate_args
    from tests.cpu.utils.test_arguments_opd_teacher_colocate import _opd_args

    parser = argparse.ArgumentParser()
    get_slime_extra_args_provider()(parser)
    args = parser.parse_args(flags, namespace=Namespace(**vars(_opd_args())))
    relax_validate_args(args)
    return args


@pytest.mark.parametrize(
    ("mode", "config", "message"),
    [
        ("--fully-async", {"num_gpus_per_engine": 4}, "synchronous colocate RL"),
        ("--colocate", {"num_gpus_per_engine": 10}, "whole nodes"),
        ("--colocate", {"num_gpus_per_engine": 0}, "positive integer"),
        ("--colocate", {"engine_config": {"tp_size": 4}}, "tp_size"),
        ("--colocate", {"engine_config": {"pp_size": 2}}, "PP=DP=1"),
        ("--colocate", {"engine_config": {"model_path": "/other-policy"}}, "model_path"),
        ("--colocate", {"engine_config": {"quantization": "fp8"}}, "quantization"),
        ("--colocate", {"engine_config": {"torchao_config": "int8wo"}}, "torchao_config"),
        (
            "--colocate",
            {"engine_config": {"preferred_sampling_params": {"logit_bias": {"0": 2}}}},
            "preferred_sampling_params",
        ),
        ("--colocate", {"engine_config": {"enable_fp32_lm_head": False}}, "enable_fp32_lm_head"),
    ],
)
def test_rollout_elastic_config_rejects_incompatible_launch(mode, config, message):
    with pytest.raises(ValueError, match=message):
        _validate_rollout_args(mode, "--num-gpus-per-node", "8", "--rollout-elastic-config", json.dumps(config))


@pytest.mark.parametrize(
    ("replay", "key", "value"),
    [
        ("sampling", "sampling_mask_max_tokens", 32),
        ("sampling", "sampling_backend", "flashinfer"),
        ("sampling", "speculative_algorithm", "EAGLE"),
        ("routing", "enable_return_routed_experts", False),
        ("indexer", "enable_return_indexer_topk", False),
    ],
)
def test_rollout_elastic_config_preserves_replay(replay, key, value):
    from relax.utils.arguments import _validate_rollout_elastic_config

    config = json.dumps({"engine_config": {key: value}})
    args = _validate_rollout_args("--colocate", "--rollout-elastic-config", config)
    setattr(args, f"use_rollout_{replay}_replay", True)
    with pytest.raises(ValueError, match=key):
        _validate_rollout_elastic_config(args)


def test_rollout_elastic_config_validates_final_yaml_overrides(tmp_path):
    path = tmp_path / "rollout.yaml"
    flags = ["--colocate", "--rollout-elastic-config", '{"num_gpus_per_engine":8}', "--custom-config-path", str(path)]
    path.write_text("rollout_elastic_config:\n  num_gpus_per_engine: 4\n")
    assert _validate_rollout_args(*flags).rollout_elastic_config == {"num_gpus_per_engine": 4}

    path.write_text("rollout_elastic_config:\n  engine_config: {tp_size: 8}\n")
    with pytest.raises(ValueError, match="tp_size"):
        _validate_rollout_args(*flags)
    path.write_text("fully_async: true\n")
    with pytest.raises(ValueError, match="synchronous colocate RL"):
        _validate_rollout_args(*flags)


@pytest.mark.parametrize("variable", ["RELAX_COLOCATE_NCCL_TIMEOUT_SECS", "RELAX_COLOCATE_EVICTION_GRACE_SECS"])
@pytest.mark.parametrize("value", ["nan", "inf", "0", "-1"])
def test_colocate_timeouts_reject_invalid_values_at_startup(variable, value):
    from relax.utils.env import validate_env

    with pytest.raises(ValueError, match=variable):
        validate_env({variable: value})


@pytest.mark.parametrize("offload_flag", ["--offload-rollout", "--offload"])
@pytest.mark.parametrize("elastic", [False, True])
def test_hybrid_accepts_rollout_offload(offload_flag, elastic):
    from relax.utils.arguments import relax_validate_args
    from tests.cpu.utils.test_arguments_opd_teacher_colocate import _opd_args

    parser = argparse.ArgumentParser()
    get_slime_extra_args_provider()(parser)
    args = parser.parse_args(
        ["--hybrid", offload_flag],
        namespace=Namespace(**vars(_opd_args())),
    )
    args.autoscaler_config = "elastic.yaml" if elastic else None
    relax_validate_args(args)
    assert args.offload_rollout is True
    assert args.offload_train is (offload_flag == "--offload")


@pytest.mark.parametrize("extra_flags", [[], ["--offload-train"], ["--no-offload-rollout"]])
def test_hybrid_accepts_training_only_offload(extra_flags):
    from relax.utils.arguments import relax_validate_args
    from tests.cpu.utils.test_arguments_opd_teacher_colocate import _opd_args

    parser = argparse.ArgumentParser()
    get_slime_extra_args_provider()(parser)
    args = parser.parse_args(
        ["--hybrid", *extra_flags],
        namespace=Namespace(**vars(_opd_args())),
    )
    relax_validate_args(args)
    assert args.offload_rollout is False
    assert args.offload_train is ("--offload-train" in extra_flags)


@pytest.mark.parametrize("offload_flag", ["--offload-rollout", "--offload"])
def test_colocate_still_accepts_rollout_offload(offload_flag):
    from relax.utils.arguments import relax_validate_args
    from tests.cpu.utils.test_arguments_opd_teacher_colocate import _opd_args

    parser = argparse.ArgumentParser()
    get_slime_extra_args_provider()(parser)
    args = parser.parse_args(
        ["--colocate", offload_flag],
        namespace=Namespace(**vars(_opd_args())),
    )
    relax_validate_args(args)
    assert args.offload_rollout is True


@pytest.mark.parametrize("enabled", [None, False, True])
@pytest.mark.parametrize("loss_type", ["policy_loss", "sft", "dpo"])
def test_hybrid_init_weight_sync_routes_elastic_and_skips_offline(enabled, loss_type, tmp_path, monkeypatch):
    from relax.components.actor import Actor

    cls = Actor.func_or_class
    actor = cls.__new__(cls)
    config_path = None
    if enabled is not None:
        config_path = tmp_path / "elastic.yaml"
        config_path.write_text(f"enabled: {str(enabled).lower()}\n")
    actor.config = Namespace(
        hybrid=True, fully_async=True, autoscaler_config=config_path, loss_type=loss_type, train_backend="megatron"
    )
    actor.actor_model = Mock()
    manager = Mock()
    manager.get_lora_training_config.remote.return_value = None
    monkeypatch.setattr("ray.get", lambda value: value)
    actor.set_rollout_manager(manager)
    actor.actor_model.set_rollout_manager.assert_called_once_with(manager)
    if loss_type != "policy_loss":
        actor.actor_model.update_weights.assert_not_called()
        actor.actor_model.update_weights_fully_async.assert_not_called()
    else:
        actor.actor_model.update_weights.assert_called_once_with()
        actor.actor_model.update_weights_fully_async.assert_not_called()


@pytest.mark.parametrize("elastic", [False, True])
def test_hybrid_requires_real_weights_backuper(elastic):
    from relax.utils.arguments import relax_validate_args
    from tests.cpu.utils.test_arguments_opd_teacher_colocate import _opd_args

    parser = argparse.ArgumentParser()
    get_slime_extra_args_provider()(parser)
    args = parser.parse_args([])
    vars(args).update(vars(_opd_args()))
    args.hybrid = True
    args.enable_weights_backuper = False
    args.autoscaler_config = "elastic.yaml" if elastic else None
    with pytest.raises(ValueError, match="Hybrid training requires the weights backuper"):
        relax_validate_args(args)


@pytest.mark.parametrize("config_path", [None, "elastic.yaml"])
def test_full_async_does_not_add_hybrid_init_sync(config_path, monkeypatch):
    from relax.components.actor import Actor

    actor = Actor.func_or_class.__new__(Actor.func_or_class)
    actor.config = Namespace(
        hybrid=False,
        fully_async=True,
        autoscaler_config=config_path,
        loss_type="policy_loss",
        train_backend="megatron",
    )
    actor.actor_model = Mock()
    manager = Mock()
    manager.get_lora_training_config.remote.return_value = None
    monkeypatch.setattr("ray.get", lambda value: value)
    actor.set_rollout_manager(manager)
    actor.actor_model.update_weights.assert_not_called()
    actor.actor_model.update_weights_fully_async.assert_not_called()
