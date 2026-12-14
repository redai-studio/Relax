# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse
from types import SimpleNamespace

import pytest

from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture


arguments_module = _arguments_module_fixture


def _parsed_cpt_args(arguments_module, *extra_args):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    parser = argparse.ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)
    return parser.parse_args(
        [
            "--sft-training-mode",
            "cpt",
            "--loss-type",
            "sft",
            "--task-type",
            "causal_lm",
            "--tool-key",
            "",
            *extra_args,
        ]
    )


def test_cpt_accepts_the_sft_causal_lm_backend(arguments_module):
    arguments_module._validate_cpt_args(_parsed_cpt_args(arguments_module))


def test_multimodal_cpt_accepts_tool_definitions(arguments_module):
    args = _parsed_cpt_args(
        arguments_module,
        "--sft-cpt-template",
        "multimodal",
        "--tool-key",
        "tools",
        "--eval-tool-key",
        "tools",
        "--sft-cpt-loss-mask",
        '{"user":0,"image":1}',
    )
    arguments_module._validate_cpt_args(args)
    assert args.sft_cpt_loss_mask == {"user": 0, "image": 1}


@pytest.mark.parametrize("mode, template", [("sft", "raw"), ("cpt", "raw"), ("cpt", "qwen3_5")])
def test_cpt_role_masks_require_multimodal_cpt(arguments_module, mode, template):
    args = _parsed_cpt_args(
        arguments_module,
        "--sft-training-mode",
        mode,
        "--sft-cpt-template",
        template,
        "--sft-cpt-loss-mask",
        '{"user":0}',
    )
    with pytest.raises(ValueError, match="--sft-cpt-loss-mask requires"):
        arguments_module._validate_cpt_args(args)


def test_default_sft_and_rl_are_unchanged(arguments_module, monkeypatch):
    monkeypatch.setattr(arguments_module, "RouterArgs", SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser))
    # Parse without --sft-training-mode/--sft-cpt-template so the real defaults are exercised.
    parser = argparse.ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)
    for loss_type in ("sft", "policy_loss"):
        arguments_module._validate_cpt_args(parser.parse_args(["--loss-type", loss_type]))


def test_qwen_template_requires_cpt_mode(arguments_module):
    with pytest.raises(ValueError, match="requires --sft-training-mode cpt"):
        arguments_module._validate_cpt_args(
            SimpleNamespace(
                loss_type="sft", sft_training_mode="sft", sft_cpt_template="qwen3_5", sft_predict_interval=None
            )
        )


@pytest.mark.parametrize(
    "option, value",
    [
        ("loss_type", "policy_loss"),
        ("task_type", "seq_cls"),
        ("label_key", "answer"),
        ("eval_label_key", "answer"),
        ("multimodal_keys", {"image": "image_path"}),
        ("system_prompt", "system"),
        ("tool_key", "tools"),
        ("eval_tool_key", "tools"),
        ("conversation_key_map", {"from": "role"}),
        ("apply_chat_template_kwargs", {"enable_thinking": True}),
        ("sft_loss_last_turn_only", True),
        ("sft_ignore_empty_think", True),
        ("sft_mask_reasoning", True),
        ("sft_predict_interval", 10),
        ("custom_dataset_class_path", "custom.Dataset"),
        ("sft_oversize_strategy", "custom"),
    ],
)
def test_cpt_rejects_unsupported_options(arguments_module, option, value):
    args = _parsed_cpt_args(arguments_module)
    setattr(args, option, value)
    with pytest.raises(ValueError):
        arguments_module._validate_cpt_args(args)
