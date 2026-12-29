# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SGLang launch settings for DeepSeek V4.1 policy and judge engines."""

import argparse
import json
import os
from collections.abc import MutableMapping
from pathlib import Path

from relax.utils.model_assets import get_local_model_assets, load_model_assets


POLICY_ENV_VARS = (
    "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE",
    "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT",
    "SGLANG_DSV4_FP4_EXPERTS",
    "SGLANG_DSV4_FP4_DEQUANT",
)
MODEL_CONFIG_FIELDS = ("engram_config",)


def _engram_layout(raw: dict | str, nnodes: int):
    from sglang.srt.arg_groups.engram_config import EngramConfig

    # In v1 CPU tables default to rank-local shards even on a single node.
    config = EngramConfig.from_dict(json.loads(raw) if isinstance(raw, str) else raw)
    if config.replication == "per_node" and nnodes > 1:
        raise ValueError("engram_config replication 'per_node' requires a single node.")
    return config.placement, config.replication, config.group_size, config.group_store


def check_external_server_args(expected: dict, actual: dict) -> None:
    expected_config = expected.get("engram_config")
    if expected_config is None:
        return
    actual_config = actual.get("engram_config")
    if actual_config is None or actual.get("nnodes") is None:
        # An external service may have selected its layout through its own environment.
        raise AssertionError("External SGLang engine must report engram_config and nnodes to verify the layout.")

    expected_layout = _engram_layout(expected_config, expected["nnodes"])
    actual_layout = _engram_layout(actual_config, actual["nnodes"])
    if actual_layout != expected_layout:
        raise AssertionError(
            f"External SGLang engine argument differs: engram_config "
            f"(expected {expected_layout or 'gpu'}, got {actual_layout or 'gpu'})."
        )


def clear_policy_settings(
    args: argparse.Namespace, env: MutableMapping[str, str], *, keep_model_package: bool
) -> None:
    """Drop policy settings inherited by an auxiliary engine."""
    args.sglang_engram_config = None
    for name in POLICY_ENV_VARS:
        env.pop(name, None)
    if keep_model_package:
        return
    if args.sglang_external_model_package == __package__:
        args.sglang_external_model_package = None
    if env.get("SGLANG_EXTERNAL_MODEL_PACKAGE") == __package__:
        del env["SGLANG_EXTERNAL_MODEL_PACKAGE"]
    if env.get("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE") == __package__:
        del env["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"]
        env.pop("SGLANG_EXTERNAL_MM_MODEL_ARCH", None)


def configure_weight_reload(
    args: argparse.Namespace, server_args: dict, *, is_policy_engine: bool, external: bool
) -> None:
    if external or not is_policy_engine or args.debug_rollout_only:
        return

    # Even LoRA adapter mode pushes the base weights once.
    # SGLang v1 rejects online updates when CUDA graphs retain derived mHC weight splits.
    os.environ["SGLANG_OPT_DEEPGEMM_HC_PRENORM"] = "0"


def configure_policy(args: argparse.Namespace, kwargs: dict) -> None:
    validate_bf16_checkpoint = load_model_assets("deepseekv41", "checkpoint").validate_bf16_checkpoint

    is_v41 = validate_bf16_checkpoint(args.hf_checkpoint)
    if kwargs["model_path"] != args.hf_checkpoint:
        policy_is_v41 = validate_bf16_checkpoint(kwargs["model_path"], require_v41=is_v41)
        # Turbo never sends frozen vision or Engram weights, even on the first update.
        if is_v41 and getattr(args, "train_backend", None) == "fsdp_turbo" and not args.debug_rollout_only:
            identity = load_model_assets("deepseekv41").frozen_base_identity
            if identity(Path(args.hf_checkpoint).resolve()) != identity(Path(kwargs["model_path"]).resolve()):
                raise ValueError("DeepSeek V4.1 rollout must use the same frozen base as the FSDPTurbo actor.")
        is_v41 = policy_is_v41
    if not is_v41:
        return

    if kwargs.get("dtype") not in (None, "auto", "bfloat16"):
        raise ValueError("DeepSeek V4.1 BF16 rollout requires dtype auto or bfloat16.")
    if kwargs.get("quantization") is not None:
        raise ValueError("DeepSeek V4.1 BF16 rollout does not support a SGLang quantization override.")
    if kwargs.get("load_format") == "dummy":
        raise ValueError("DeepSeek V4.1 cannot use dummy loading: frozen Engram tables are not weight-synced.")
    if kwargs.get("enable_memory_saver") and kwargs.get("enable_weights_cpu_backup") is not True:
        _, config = get_local_model_assets(kwargs["model_path"])
        if config.get("vision_config"):
            raise ValueError(
                "DeepSeek V4.1 multimodal rollout requires --sglang-enable-weights-cpu-backup "
                "to preserve frozen vision and aligner weights during offload."
            )

        engram_config = kwargs.get("engram_config")
        if engram_config is None:
            from sglang.srt.environ import envs

            host_table = getattr(envs, "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE", None)
            cpu_table = host_table is not None and host_table.get()
        else:
            if isinstance(engram_config, str):
                engram_config = json.loads(engram_config)
            cpu_table = engram_config.get("placement") == "cpu"
        if not cpu_table:
            raise ValueError(
                "DeepSeek V4.1 memory saving requires CPU Engram placement "
                "or --sglang-enable-weights-cpu-backup to preserve frozen Engram tables."
            )
