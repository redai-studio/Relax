# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse
from types import SimpleNamespace

import pytest

from tests.cpu.utils.test_arguments_opd_teacher_colocate import (
    _opd_args,
)
from tests.cpu.utils.test_arguments_opd_teacher_colocate import (
    arguments_module as _arguments_module_fixture,
)


arguments_module = _arguments_module_fixture


def test_sft_lpt_requires_dynamic_batching(arguments_module, static_bshd_sft_args):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    parser = arguments_module.get_slime_extra_args_provider()(argparse.ArgumentParser())
    assert parser.parse_args([]).sft_dp_balance_strategy == "kk"
    args = static_bshd_sft_args
    args.sft_dp_balance_strategy = parser.parse_args(["--sft-dp-balance-strategy", "lpt"]).sft_dp_balance_strategy
    with pytest.raises(ValueError, match="--sft-dp-balance-strategy lpt"):
        arguments_module.relax_validate_args(SimpleNamespace(**vars(args)))
    args.use_dynamic_batch_size = True
    args.qkv_format = "thd"
    arguments_module.relax_validate_args(args)


def test_sft_reasoning_mask_is_opt_in(arguments_module):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    parser = arguments_module.get_slime_extra_args_provider()(argparse.ArgumentParser())
    assert parser.parse_args([]).sft_mask_reasoning is False
    args = parser.parse_args(["--loss-type", "sft", "--sft-mask-reasoning"])
    assert args.sft_mask_reasoning is True
    arguments_module._validate_sft_mask_reasoning_args(args)


def test_sft_legacy_prepack_allows_single_in_flight_step(arguments_module):
    args = SimpleNamespace(
        sft_max_in_flight_steps=1,
        sft_async_prepack=True,
        max_staleness=0,
        data_pad_size_multiplier=128,
    )

    arguments_module._normalize_sft_max_in_flight_steps(args, is_offline=True)
    assert args.max_staleness == 0


def test_sft_legacy_prepack_allows_zero_max_staleness_without_alias(arguments_module):
    args = SimpleNamespace(
        sft_max_in_flight_steps=None,
        sft_async_prepack=True,
        max_staleness=0,
        data_pad_size_multiplier=128,
    )

    arguments_module._normalize_sft_max_in_flight_steps(args, is_offline=True)
    assert args.max_staleness == 0


def test_sft_async_prepack_maps_two_in_flight_steps_to_one_stale_step(arguments_module):
    args = SimpleNamespace(
        sft_max_in_flight_steps=2,
        sft_async_prepack=True,
        max_staleness=0,
        data_pad_size_multiplier=128,
    )

    arguments_module._normalize_sft_max_in_flight_steps(args, is_offline=True)

    assert args.max_staleness == 1


def test_sft_without_async_prepack_allows_one_in_flight_step(arguments_module):
    args = SimpleNamespace(
        sft_max_in_flight_steps=1,
        sft_async_prepack=False,
        max_staleness=0,
        data_pad_size_multiplier=128,
    )

    arguments_module._normalize_sft_max_in_flight_steps(args, is_offline=True)

    assert args.max_staleness == 0


def test_sft_rejects_zero_in_flight_steps(arguments_module):
    args = SimpleNamespace(sft_max_in_flight_steps=0, max_staleness=0, data_pad_size_multiplier=128)
    with pytest.raises(ValueError, match="must be >= 1"):
        arguments_module._normalize_sft_max_in_flight_steps(args, is_offline=True)


@pytest.mark.parametrize("loss_type", ["sft", "sft_loss", "sft-loss", "dpo", "rm"])
def test_offline_loss_selects_dataset_training(arguments_module, loss_type):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    parser = argparse.ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)
    parsed = parser.parse_args(["--loss-type", loss_type])
    assert not hasattr(parsed, "sft_objective")

    # Reuse the RL configuration to verify that offline selection disables
    # rollout, advantages, and the critic even when an RL estimator is set.
    args = _opd_args()
    args.loss_type = parsed.loss_type
    args.advantage_estimator = "ppo"
    args.prompt_data = ["/train.jsonl"]
    args.eval_interval = 10
    args.eval_size = 0.1
    args.use_dynamic_batch_size = True
    args.max_tokens_per_gpu = 4096
    args.sft_oversize_strategy = "drop"
    args.sft_oversize_custom_function_path = None
    args.n_samples_per_prompt = 1
    args.qkv_format = "thd"
    args.use_gloo_process_groups = True
    args.preference_max_length = parsed.preference_max_length
    args.preference_max_completion_length = parsed.preference_max_completion_length
    args.ref_load = None
    args.dpo_reference_free = loss_type == "dpo"
    args.sft_train_data_prefetch = True
    args.per_rank_fetch = True
    args.sft_max_in_flight_steps = 2

    arguments_module.relax_validate_args(args)

    assert args.loss_type == ("sft" if loss_type in {"sft_loss", "sft-loss"} else loss_type)
    assert not args.compute_advantages_and_returns
    assert not args.use_critic
    assert not args.use_opd
    assert not args.rollout_global_dataset
    assert not hasattr(args, "eval_datasets")
    assert args.balance_data
    assert args.max_staleness == 1
    assert args.sft_tq_timeout_minutes == args.distributed_timeout_minutes


@pytest.mark.parametrize("settings", ["fields: [domain]", "extractor: my_project.extract"])
def test_sft_rejects_metadata_groups_with_custom_dataset(arguments_module, tmp_path, settings):
    config = tmp_path / "groups.yaml"
    config.write_text(f"sft_metric_groups:\n  {settings}\n")
    args = _opd_args()
    vars(args).update(
        loss_type="sft",
        prompt_data=["/train.jsonl"],
        custom_dataset_class_path="examples.retool.sft_dataset.AuthorMaskedSFTDataset",
        custom_config_path=str(config),
        sft_oversize_strategy="keep",
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=4096,
    )
    with pytest.raises(ValueError, match="sft_metric_groups.*--custom-dataset-class"):
        arguments_module.relax_validate_args(args)


@pytest.mark.parametrize("argv", [["--sft-objective", "dpo"], ["--sft-objective=dpo"]])
def test_removed_sft_objective_is_rejected_before_backend_parsing(arguments_module, monkeypatch, argv):
    monkeypatch.setattr(arguments_module.sys, "argv", ["train", "--loss-type", "sft", *argv])

    with pytest.raises(ValueError, match="--sft-objective has been removed.*--loss-type"):
        arguments_module._parse_args_impl()


@pytest.mark.parametrize("source", ["hf", "megatron"])
@pytest.mark.parametrize("load_mode", ["new", "resume", "finetune"])
def test_dpo_initial_reference_and_resume_keep_separate_checkpoint_roles(
    arguments_module, tmp_path, source, load_mode
):
    reference = tmp_path / "sft"
    reference.mkdir()
    marker = "config.json" if source == "hf" else "latest_checkpointed_iteration.txt"
    (reference / marker).write_text("{}" if source == "hf" else "7")
    resume = tmp_path / "dpo"
    resume.mkdir()
    (resume / "latest_checkpointed_iteration.txt").write_text("100")
    args = _opd_args()
    vars(args).update(
        loss_type="dpo",
        prompt_data=["/train.jsonl"],
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=4096,
        n_samples_per_prompt=1,
        qkv_format="thd",
        use_gloo_process_groups=True,
        preference_max_length=1024,
        preference_max_completion_length=512,
        enable_weights_backuper=True,
        sft_oversize_strategy="keep",
        sft_oversize_custom_function_path=None,
        dpo_reference_free=False,
        ref_load=str(reference),
        ref_ckpt_step=7 if source == "megatron" else None,
        ckpt_step=100,
        load=None if load_mode == "new" else str(resume if load_mode == "resume" else reference),
        finetune=load_mode == "finetune",
        no_load_optim=load_mode == "finetune",
        no_load_rng=load_mode == "finetune",
    )

    arguments_module.relax_validate_args(args)

    assert args.ref_load == str(reference)
    assert args.load == str(resume if load_mode == "resume" else reference)
    assert args.finetune is (load_mode != "resume")
    assert args.no_load_optim is (load_mode != "resume")
    assert args.no_load_rng is (load_mode != "resume")
    assert args.dpo_reference_free is False
    assert args.ckpt_step == (7 if source == "megatron" and load_mode == "new" else 100)


@pytest.fixture
def static_bshd_sft_args():
    args = _opd_args()
    vars(args).update(
        loss_type="sft",
        prompt_data=["/train.parquet"],
        use_dynamic_batch_size=False,
        qkv_format="bshd",
        allgather_cp=False,
        micro_batch_size=1,
        max_tokens_per_gpu=4096,
        sft_oversize_strategy="skip",
        sft_oversize_custom_function_path=None,
        n_samples_per_prompt=1,
    )
    return args


@pytest.mark.parametrize("driver,worker,enabled", [("1", None, True), ("0", "1", True), ("1", "0", False)])
def test_selective_sft_defers_the_head_in_the_training_env(
    arguments_module, static_bshd_sft_args, monkeypatch, driver, worker, enabled
):
    from relax.engine.sft.runtime import should_bypass_main_output_layer, should_use_sft_selective_logits

    args = static_bshd_sft_args
    args.qkv_format = "thd"
    args.use_dynamic_batch_size = True
    monkeypatch.setenv("RELAX_SELECTIVE_LOGITS", driver)
    if worker is not None:
        args.train_env_vars["RELAX_SELECTIVE_LOGITS"] = worker
    arguments_module.relax_validate_args(args)

    if worker is not None:
        monkeypatch.setenv("RELAX_SELECTIVE_LOGITS", worker)
    assert should_bypass_main_output_layer(args) is enabled
    assert should_use_sft_selective_logits(args, args.qkv_format) is enabled


def test_static_bshd_sft_requires_bounded_samples(arguments_module, static_bshd_sft_args):
    arguments_module.relax_validate_args(static_bshd_sft_args)
    static_bshd_sft_args.sft_oversize_strategy = "keep"
    with pytest.raises(ValueError, match="requires --use-dynamic-batch-size"):
        arguments_module.relax_validate_args(static_bshd_sft_args)


@pytest.mark.parametrize(
    ("tp", "cp", "pad", "allgather", "unsafe_budget", "safe_budget"),
    [
        pytest.param(2, 2, 128, True, 256, 512, id="allgather-pad"),
        pytest.param(2, 2, 128, False, 126, 128, id="global-tp-pad"),
        pytest.param(2, 2, 1, False, 127, 128, id="zigzag-pair"),
        pytest.param(1, 1, 3, False, 128, 129, id="no-cp"),
    ],
)
def test_static_bshd_sft_budget_covers_padding(
    arguments_module, static_bshd_sft_args, tp, cp, pad, allgather, unsafe_budget, safe_budget
):
    args = static_bshd_sft_args
    args.tensor_model_parallel_size = tp
    args.context_parallel_size = cp
    args.data_pad_size_multiplier = pad
    args.allgather_cp = allgather
    args.max_tokens_per_gpu = unsafe_budget
    with pytest.raises(ValueError, match="--max-tokens-per-gpu"):
        arguments_module.relax_validate_args(args)

    args.max_tokens_per_gpu = safe_budget
    arguments_module.relax_validate_args(args)


@pytest.mark.parametrize("mode", ["bridge", "raw"])
def test_i2i_sft_preserves_native_checkpoint_and_image_batching(arguments_module, tmp_path, mode):
    args = _opd_args()
    vars(args).update(
        loss_type="sft",
        generation_task="i2i",
        train_backend="fsdp",
        prompt_data=["/train.jsonl"],
        use_dynamic_batch_size=False,
        balance_data=False,
        n_samples_per_prompt=1,
        sft_oversize_strategy="keep",
        sft_oversize_custom_function_path=None,
        load=str(tmp_path / "i2i_sft"),
        start_rollout_id=7,
        megatron_to_hf_mode=mode,
        no_load_optim=False,
        no_load_rng=False,
        finetune=False,
    )
    arguments_module.relax_validate_args(args)
    assert args.load == str(tmp_path / "i2i_sft")
    assert args.start_rollout_id == 7
    assert not args.balance_data
    assert not args.use_dynamic_batch_size
    assert not args.no_load_optim
    assert not args.no_load_rng
    assert not args.finetune


@pytest.mark.parametrize("cli,expected", [([], "balanced"), (["--sft-packing-strategy", "binpack"], "binpack")])
def test_sft_packing_preserves_default_and_archived_recipe(arguments_module, cli, expected):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    parser = argparse.ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)
    assert parser.parse_args(cli).sft_packing_strategy == expected


def test_sft_epoch_interval_overrides_native_megatron_parser_type(arguments_module):
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-interval", type=int)
    parser.add_argument("--eval-interval", type=int)
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    arguments_module.get_slime_extra_args_provider()(parser)
    args = parser.parse_args(["--loss-type", "sft", "--save-interval", "epoch", "--eval-interval", "epoch"])
    assert args.save_interval == args.eval_interval == "epoch"
    # `_parse_args_impl` merges the pre-parsed mode fields into the namespace
    # before validation; mirror that merge so this test sees the production shape.
    for key, value in vars(arguments_module._pre_parse_mode()).items():
        if key not in ("loss_type", "generation_task"):
            setattr(args, key, value)
    arguments_module._validate_sft_epoch_eval_args(args)


@pytest.mark.parametrize("mode", ["bridge", "raw"])
@pytest.mark.parametrize("configured", [None, 7])
def test_art_preserves_native_checkpoint_and_defers_the_cursor_to_its_backend(
    arguments_module, tmp_path, mode, configured
):
    args = _opd_args()
    vars(args).update(
        generation_task="i2i",
        train_backend="fsdp",
        sampling_config={"algorithm": "art"},
        use_opd=False,
        load=str(tmp_path / "art"),
        ref_load=None,
        ref_ckpt_step=None,
        start_rollout_id=configured,
        megatron_to_hf_mode=mode,
        no_load_optim=False,
        no_load_rng=False,
        finetune=False,
    )
    arguments_module.relax_validate_args(args)
    assert args.load == str(tmp_path / "art")
    assert args.start_rollout_id == configured
    assert not args.no_load_optim and not args.no_load_rng and not args.finetune


@pytest.mark.parametrize("strategy", ["lpt", "unknown"])
def test_yaml_cannot_enable_invalid_sft_balance(arguments_module, static_bshd_sft_args, tmp_path, strategy):
    config = tmp_path / "override.yaml"
    config.write_text(f"sft_dp_balance_strategy: {strategy}\n")
    static_bshd_sft_args.custom_config_path = str(config)
    with pytest.raises(ValueError, match="--sft-dp-balance-strategy"):
        arguments_module.relax_validate_args(static_bshd_sft_args)


def test_yaml_cannot_combine_lpt_and_wholepack(arguments_module, static_bshd_sft_args, tmp_path):
    config = tmp_path / "override.yaml"
    config.write_text("sft_wholepack: true\n")
    args = static_bshd_sft_args
    args.custom_config_path = str(config)
    args.sft_dp_balance_strategy = "lpt"
    args.use_dynamic_batch_size = True
    args.qkv_format = "thd"
    with pytest.raises(ValueError, match="--sft-dp-balance-strategy lpt"):
        arguments_module.relax_validate_args(args)
