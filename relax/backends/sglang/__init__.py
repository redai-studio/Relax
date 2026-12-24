# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
from importlib import import_module
from types import ModuleType

from relax.utils.model_assets import get_local_model_assets, iter_model_assets
from relax.utils.s3_model_loader import is_s3_uri


def model_launch_adapters(*checkpoints: str, hook: str | None = None) -> tuple[ModuleType, ...]:
    """Find adapters for the supplied checkpoints, or all registered adapters
    for environment setup."""
    if checkpoints:
        assets = (get_local_model_assets(path)[0] for path in dict.fromkeys(checkpoints))
    else:
        assets = iter_model_assets()
    modules = dict.fromkeys(getattr(asset, "SGLANG_LAUNCH_ADAPTER", None) for asset in assets)
    adapters = (import_module(module) for module in modules if module)
    return tuple(adapter for adapter in adapters if hook is None or hasattr(adapter, hook))


def should_preload_qwen4_ple(args) -> bool:
    if not getattr(args, "sglang_qwen4_preload_ple", False) or not args.qwen_ple_skip_frozen_sync:
        return False
    if args.sglang_load_format != "dummy" or args.rollout_external or not args.hf_checkpoint:
        return False
    model_source = getattr(args, "model_source", None)
    if is_s3_uri(args.hf_checkpoint) or (model_source and is_s3_uri(model_source.uri)):
        return False
    hf_norm = os.path.normpath(args.hf_checkpoint)
    actor_load = getattr(args, "load", None) or getattr(args, "ref_load", None)
    if actor_load and os.path.normpath(actor_load) != hf_norm:
        return False
    sglang_hf = getattr(args, "sglang_hf_checkpoint", None)
    if sglang_hf and os.path.normpath(sglang_hf) != hf_norm:
        return False
    _, config = get_local_model_assets(args.hf_checkpoint)
    return config.get("model_type") in ("qwen4_moe", "qwen4_moe_text")
