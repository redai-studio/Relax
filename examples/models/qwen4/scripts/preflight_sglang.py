#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Validate native rollout imports in a process without Megatron
registration."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()

    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    names = ("qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision")
    registered = {name: CONFIG_MAPPING[name] for name in names if name in CONFIG_MAPPING}
    original_config = (args.model / "config.json").read_bytes()

    from sglang.srt.utils.hf_transformers.config import get_config
    from sglang.srt.utils.hf_transformers.processor import get_processor

    config = get_config(str(args.model), trust_remote_code=True)
    processor = get_processor(str(args.model), model_name=str(args.model), trust_remote_code=True)
    if config.model_type != "qwen4_exp" or getattr(config, "source_model_type", None) != "qwen4_moe":
        raise ValueError("SGLang did not dispatch the original Qwen4 configuration")
    if type(processor).__name__ != "Qwen4VLProcessor":
        raise ValueError(f"expected native Qwen4VLProcessor, got {type(processor).__name__}")
    if any(name == "megatron" or name.startswith("megatron.") for name in sys.modules):
        raise RuntimeError("rollout preflight must not inherit Megatron config registration")
    if {name: CONFIG_MAPPING[name] for name in names if name in CONFIG_MAPPING} != registered:
        raise RuntimeError("SGLang changed the native Transformers config registry")
    if (args.model / "config.json").read_bytes() != original_config:
        raise RuntimeError("rollout preflight must not rewrite the source checkpoint")
    print(
        json.dumps(
            {
                "validation": "isolated SGLang config and processor loading",
                "processor": type(processor).__name__,
                "config_sha256": hashlib.sha256(original_config).hexdigest(),
                "megatron_imported": False,
                "native_registry_unchanged": True,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
