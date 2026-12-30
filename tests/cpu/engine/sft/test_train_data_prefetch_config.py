# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise automatic SFT pipeline selection without importing GPU
libraries."""

import argparse
import sys
from types import SimpleNamespace

import pytest

from relax.engine.sft.data_pipeline_config import configure_sft_data_pipeline
from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as arguments_module


def make_args(**overrides):
    values = dict(
        loss_type="sft",
        task_type="causal_lm",
        train_backend="megatron",
        max_staleness=1,
        per_rank_fetch=False,
        sft_dp_balance_strategy="kk",
        sft_async_prepack=False,
        sft_train_data_prefetch=False,
        sft_wholepack=False,
        distributed_backend="nccl",
        qkv_format="thd",
        use_routing_replay=False,
        use_rollout_routing_replay=False,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        multimodal_keys=None,
    )
    values.update(overrides)
    values.setdefault("use_rollout_indexer_replay", False)
    values.setdefault("custom_megatron_before_train_step_hook_path", None)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "overrides,prepack,prefetch,image",
    [
        ({}, True, False, False),
        ({"sft_dp_balance_strategy": "lpt"}, True, False, False),
        ({"loss_type": "dpo"}, False, True, False),
        ({"loss_type": "rm"}, False, True, False),
        ({"loss_type": "dpo", "max_staleness": 0}, False, False, False),
        ({"max_staleness": 0}, False, False, False),
        ({"multimodal_keys": {"image": "images"}}, False, True, True),
        ({"pipeline_model_parallel_size": 2}, False, True, False),
        ({"context_parallel_size": 2}, False, True, False),
        ({"sft_updates": {"parallel_topology": {"timeout": 300}}}, False, True, False),
        ({"virtual_pipeline_model_parallel_size": 2}, False, True, False),
        ({"dynamic_context_parallel": True}, False, True, False),
        ({"distributed_backend": "hccl"}, False, True, False),
        ({"distributed_backend": "gloo"}, False, True, False),
        ({"qkv_format": "bshd"}, False, True, False),
        ({"use_routing_replay": True}, False, True, False),
        ({"use_rollout_routing_replay": True}, False, True, False),
        ({"use_rollout_indexer_replay": True}, False, True, False),
        ({"train_backend": "fsdp"}, False, False, False),
    ],
)
def test_pipeline_uses_capabilities_and_preserves_budget(overrides, prepack, prefetch, image):
    args = make_args(**overrides)
    configure_sft_data_pipeline(args)
    assert args.per_rank_fetch is (args.train_backend == "megatron")
    assert args.sft_async_prepack is prepack
    assert args.sft_train_data_prefetch is prefetch
    assert args.sft_image_preprocess_on_rank is image
    assert args.max_staleness == overrides.get("max_staleness", 1)


@pytest.mark.parametrize("enabled", [False, True])
def test_legacy_switches_do_not_override_automatic_selection(enabled):
    args = make_args(per_rank_fetch=enabled, sft_async_prepack=enabled, sft_train_data_prefetch=enabled)
    configure_sft_data_pipeline(args)
    assert args.per_rank_fetch and args.sft_async_prepack
    assert not args.sft_train_data_prefetch
    args.max_staleness = 0
    configure_sft_data_pipeline(args)
    assert not args.sft_async_prepack and not args.sft_train_data_prefetch


@pytest.mark.parametrize("per_rank", [False, True])
def test_rl_preserves_explicit_per_rank_fetch(per_rank):
    args = make_args(loss_type="grpo", per_rank_fetch=per_rank)
    configure_sft_data_pipeline(args)
    assert args.per_rank_fetch is per_rank
    assert not args.sft_async_prepack
    assert not args.sft_train_data_prefetch
    assert not args.sft_image_preprocess_on_rank


def test_pipeline_accepts_partial_non_sft_arguments():
    args = SimpleNamespace(
        train_backend="megatron",
        per_rank_fetch=True,
        loss_type="grpo",
    )
    configure_sft_data_pipeline(args)
    assert args.per_rank_fetch is True
    assert args.sft_train_data_prefetch is False
    assert args.sft_image_preprocess_on_rank is False
    assert args.loss_type == "grpo"
    assert not hasattr(args, "sft_async_prepack")


def test_pipeline_i2i_fsdp_does_not_require_megatron_arguments():
    args = SimpleNamespace(
        loss_type="sft",
        generation_task="i2i",
        train_backend="fsdp",
        max_staleness=1,
        multimodal_keys=None,
        sft_wholepack=False,
        custom_megatron_before_train_step_hook_path=None,
    )
    configure_sft_data_pipeline(args)
    assert not args.per_rank_fetch
    assert not args.sft_async_prepack
    assert not args.sft_train_data_prefetch
    assert not args.sft_image_preprocess_on_rank


@pytest.fixture
def sft_arguments(arguments_module):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    return arguments_module


def test_legacy_flags_are_accepted_but_hidden(sft_arguments):
    parser = sft_arguments.get_slime_extra_args_provider()(argparse.ArgumentParser())
    flags = ["--per-rank-fetch", "--sft-async-prepack", "--sft-train-data-prefetch"]
    args = parser.parse_args(flags)
    assert args.per_rank_fetch and args.sft_async_prepack and args.sft_train_data_prefetch
    help_text = parser.format_help()
    assert all(flag not in help_text for flag in flags)


@pytest.mark.parametrize(
    "steps,cp_size,staleness,prepack,prefetch",
    [
        (1, 1, 0, False, False),
        (2, 1, 1, True, False),
        (4, 1, 3, True, False),
        (2, 2, 1, False, True),
    ],
)
def test_pipeline_selection_after_custom_and_backend_validation(
    sft_arguments, monkeypatch, tmp_path, steps, cp_size, staleness, prepack, prefetch
):
    config = tmp_path / "sft.yaml"
    config.write_text(f"sft_max_in_flight_steps: {steps}\nsft_async_prepack: true\nsft_train_data_prefetch: true\n")
    argv = [
        "train",
        "--debug-train-only",
        "--loss-type=sft",
        "--prompt-data=train.jsonl",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu=4096",
        "--global-batch-size=1",
        "--num-rollout=1",
        "--max-staleness=2",
        "--sft-max-in-flight-steps=3",
        "--distributed-backend=nccl",
        "--custom-config-path",
        str(config),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    # Keep Relax parsing and validation real while isolating the Megatron CLI and runtime.
    def parse_backend(extra_args_provider, **_kwargs):
        parser = extra_args_provider(argparse.ArgumentParser())
        parser.set_defaults(pipeline_model_parallel_size=1, context_parallel_size=1)
        return parser.parse_known_args()[0]

    def validate_backend(args):
        args.context_parallel_size = cp_size
        return args

    backend = SimpleNamespace(megatron_parse_args=parse_backend, validate_args=validate_backend)
    monkeypatch.setitem(sys.modules, "relax.backends.megatron.arguments", backend)

    args = sft_arguments.parse_args()
    assert args.max_staleness == staleness
    assert args.sft_async_prepack is prepack
    assert args.sft_train_data_prefetch is prefetch


@pytest.mark.parametrize("tp,capacity", [(2, 131072), (4, 262144)])
def test_wholepack_recipe_keeps_raw_prefetch_and_valid_geometry(tp, capacity):
    from relax.utils.data.wholepack import config_contract

    args = make_args(
        sft_wholepack=True,
        tensor_model_parallel_size=tp,
        global_batch_size=1600,
        rollout_batch_size=1600,
        n_samples_per_prompt=1,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
        data_pad_size_multiplier=1024,
        max_tokens_per_gpu=capacity,
        use_dynamic_batch_size=True,
    )
    configure_sft_data_pipeline(args)
    assert args.sft_async_prepack is False
    assert args.sft_train_data_prefetch is True
    assert config_contract(args) == (capacity, tp * 1024)
