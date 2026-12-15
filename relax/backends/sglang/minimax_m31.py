# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""MiniMax SGLang engines must retain unfused parameters for weight reloads."""

import os
from argparse import Namespace

from relax.backends.sglang.adts import LOADER as ADTS_LOADER
from relax.utils.megatron_peft_utils import is_lora_enabled, is_lora_merge_mode


POLICY_ENV_VARS = ("SGLANG_OPT_FUSE_MINIMAX_QKV_INDEX",)
MODEL_CONFIG_FIELDS = ()


def configure_weight_reload(args: Namespace, server_args: dict, *, is_policy_engine: bool, external: bool) -> None:
    reload_policy = (
        is_policy_engine and not args.debug_rollout_only and (not is_lora_enabled(args) or is_lora_merge_mode(args))
    )
    if not reload_policy and ADTS_LOADER not in (server_args.get("custom_weight_loader") or ()):
        return
    if external:
        raise ValueError(
            "External MiniMax engines do not report SGLANG_OPT_FUSE_MINIMAX_QKV_INDEX. "
            "Launch the engine through Relax without --rollout-external for full-weight reloads."
        )
    # SGLang 0.5.21 drops the original QKV and indexer parameters after fusion.
    os.environ["SGLANG_OPT_FUSE_MINIMAX_QKV_INDEX"] = "0"
