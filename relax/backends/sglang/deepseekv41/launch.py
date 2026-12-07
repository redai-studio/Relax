# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SGLang launch settings for DeepSeek V4.1 policy and judge engines."""

import argparse
import json
from collections.abc import MutableMapping

from relax.utils.logging_utils import get_logger
from relax.utils.model_assets import get_local_model_assets, load_model_assets


logger = get_logger(__name__)
POLICY_ENV_VARS = (
    "RELAX_DSV41_CAPTURE_VISION_ROUTES",
    "RELAX_DSV41_ROUTED_FP8",
    "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE",
    "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT",
    "SGLANG_DSV4_FP4_EXPERTS",
    "SGLANG_DSV4_FP4_DEQUANT",
)
GENRM_OPTIONS = {"engram_config"}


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


def _parse_legacy_engram_config(value: object) -> dict[str, str]:
    """SGLang versions predating the native option expose only table
    placement."""
    config = json.loads(value) if isinstance(value, str) else value
    if not isinstance(config, dict) or set(config) != {"placement"} or config["placement"] not in ("cpu", "gpu"):
        raise ValueError('Engram config must be {"placement":"cpu"} or {"placement":"gpu"} on this SGLang version')
    return config


def add_cli_arguments(parser: argparse.ArgumentParser) -> None:
    if "--sglang-engram-config" not in parser._option_string_actions:
        parser.add_argument(
            "--sglang-engram-config",
            type=_parse_legacy_engram_config,
            help='DeepSeek V4.1 Engram hash-table placement, e.g. \'{"placement":"cpu"}\'.',
        )


def _configure_engram_placement(
    config: object,
    kwargs: dict,
    server_arg_fields: tuple[str, ...] | set[str],
    external_check_fields: list[str],
    engine_env: dict[str, str] | None,
) -> str | None:
    """Pass Engram placement to the engine in the format its SGLang version
    supports."""
    if config is None:
        return None
    if "engram_config" in server_arg_fields:
        kwargs["engram_config"] = config
        external_check_fields.append("engram_config")
        value = json.loads(config) if isinstance(config, str) else config
        return value.get("placement") if isinstance(value, dict) else getattr(value, "placement", None)

    from sglang.srt.environ import envs

    placement = _parse_legacy_engram_config(config)["placement"]
    kwargs.pop("engram_config", None)
    if not hasattr(envs, "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE") or not hasattr(
        envs, "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT"
    ):
        raise ValueError("The installed SGLang lacks DeepSeek V4.1 Engram table placement support.")
    if engine_env is not None:
        engine_env["SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE"] = "1" if placement == "cpu" else "0"
        if placement == "cpu":
            layout = "shared" if kwargs["nnodes"] == 1 else "per_rank"
            engine_env["SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT"] = layout
            logger.info("DeepSeek V4.1 Engram placement=cpu layout=%s (nnodes=%s)", layout, kwargs["nnodes"])
    return placement


def configure_policy(
    args: argparse.Namespace,
    kwargs: dict,
    server_arg_fields: tuple[str, ...] | set[str],
    external_check_fields: list[str],
    engine_env: dict[str, str] | None,
) -> None:
    validate_bf16_checkpoint = load_model_assets("deepseekv41", "checkpoint").validate_bf16_checkpoint

    is_v41 = validate_bf16_checkpoint(args.hf_checkpoint)
    if kwargs["model_path"] != args.hf_checkpoint:
        is_v41 = validate_bf16_checkpoint(kwargs["model_path"], require_v41=is_v41)
    if not is_v41:
        return

    engram_config = kwargs.get("engram_config", getattr(args, "sglang_engram_config", None))
    placement = _configure_engram_placement(
        engram_config, kwargs, server_arg_fields, external_check_fields, engine_env
    )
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

        from sglang.srt.environ import envs

        host_table = getattr(envs, "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE", None)
        cpu_table = placement == "cpu" if placement is not None else host_table is not None and host_table.get()
        if not cpu_table:
            raise ValueError(
                "DeepSeek V4.1 memory saving requires CPU Engram placement "
                "or --sglang-enable-weights-cpu-backup to preserve frozen Engram tables."
            )


def configure_inference(
    engine_config: dict,
    kwargs: dict,
    server_arg_fields: tuple[str, ...] | set[str],
    external_check_fields: list[str],
    engine_env: dict[str, str] | None,
) -> None:
    _configure_engram_placement(
        engine_config.get("engram_config"), kwargs, server_arg_fields, external_check_fields, engine_env
    )
