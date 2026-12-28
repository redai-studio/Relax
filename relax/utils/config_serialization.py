# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import copy
import dataclasses
import enum
import importlib
import os
from argparse import Namespace
from typing import Any

from relax.utils.model_source import resolve_actor_hf_source


@dataclasses.dataclass(frozen=True)
class _DeferredEnum:
    """Pure-Python placeholder for heavy-package Enum values across Ray RPCs.

    Prevents cloudpickle from eagerly importing ``megatron.core`` (and
    transitively ``transformer_engine`` / ``jax`` / ``diffusers`` /
    ``modelopt``) inside lightweight control-plane and inference processes that
    never inspect Megatron enum fields.
    """

    module: str
    qualname: str
    name: str

    def resolve(self) -> Any:
        obj: Any = importlib.import_module(self.module)
        for attr in self.qualname.split("."):
            obj = getattr(obj, attr)
        return obj[self.name]


@dataclasses.dataclass(frozen=True)
class _DeferredTorchDtype:
    """Pure-Python placeholder for ``torch.dtype`` values in torch-free services."""

    name: str

    def resolve(self) -> Any:
        import torch

        return getattr(torch, self.name)


def dehydrate_config(
    config: Namespace,
    *,
    strip_megatron: bool = True,
    strip_torch: bool = False,
) -> Namespace:
    """Return a shallow copy of *config* with heavy third-party types replaced.

    Safe to pass to Ray actors / Serve replicas that do not need Megatron (or
    PyTorch). Megatron workers call :func:`rehydrate_config` before reading
    Megatron-specific fields. Returns *config* unchanged when no field needs
    dehydration.
    """
    if config is None:
        return config
    replacements: dict[str, Any] = {}
    for key, value in vars(config).items():
        if value is None:
            continue
        vtype = type(value)
        mod = vtype.__module__
        if strip_megatron and isinstance(value, enum.Enum) and (mod == "megatron" or mod.startswith("megatron.")):
            replacements[key] = _DeferredEnum(mod, vtype.__qualname__, value.name)
        elif strip_torch and mod == "torch" and vtype.__name__ == "dtype":
            replacements[key] = _DeferredTorchDtype(str(value).removeprefix("torch."))
    if not replacements:
        return config
    cloned = copy.copy(config)
    for key, replacement in replacements.items():
        setattr(cloned, key, replacement)
    return cloned


def rehydrate_config(config: Namespace) -> Namespace:
    """Restore any deferred Megatron enums or ``torch.dtype`` fields in place."""
    if config is None:
        return config
    for key, value in vars(config).items():
        if isinstance(value, (_DeferredEnum, _DeferredTorchDtype)):
            setattr(config, key, value.resolve())
    return config


def can_skip_initial_colocate_weight_sync(config: Namespace | None, *, starting_step: int | None = 0) -> bool:
    """Return True when colocate startup can safely skip the redundant step-0 sync.

    In fresh colocate RL runs (step 0, no Megatron checkpoint resume, no LoRA or
    quantization transform, and SGLang loading the exact same HF checkpoint in
    bf16/auto mode), SGLang has just loaded weights identical to the Actor's
    initial HF weights. Skipping the initial offload -> onload -> identical-weight
    sync saves startup latency while preserving exact numerical equivalence; the
    first training step still connects and syncs updated weights normally.
    """
    if config is None:
        return False
    if os.environ.get("RELAX_FORCE_INITIAL_WEIGHT_SYNC", "0") == "1":
        return False
    if starting_step != 0 or getattr(config, "start_rollout_id", 0):
        return False
    if not getattr(config, "colocate", False):
        return False
    if getattr(config, "fully_async", False) or getattr(config, "hybrid", False):
        return False
    if getattr(config, "debug_train_only", False) or getattr(config, "debug_rollout_only", False):
        return False
    if getattr(config, "loss_type", None) in ("sft", "dpo", "sft_loss"):
        return False
    if getattr(config, "check_weight_update_equal", False):
        return False
    if getattr(config, "rollout_external", False) or getattr(config, "sglang_config", None) is not None:
        return False
    if getattr(config, "sglang_hf_checkpoint", None) is not None:
        return False
    if getattr(config, "sglang_load_format", "auto") not in ("auto", "safetensors"):
        return False
    if getattr(config, "sglang_quantization", None) is not None:
        return False
    if getattr(config, "fp8", False) or getattr(config, "fp8_format", None) is not None:
        return False
    if getattr(config, "weight_sync_mode", "full") != "full":
        return False
    if getattr(config, "lora_rank", 0):
        return False
    if getattr(config, "genrm_model_path", None) or getattr(config, "genrm_instances", None):
        return False
    if getattr(config, "opd_teacher_load", None) or getattr(config, "opd_teacher_model_path", None):
        return False
    if getattr(config, "train_backend", "megatron") != "megatron":
        return False
    hf_checkpoint = getattr(config, "hf_checkpoint", None)
    if not hf_checkpoint:
        return False
    # A checkpoint visible only to training workers can look like a missing --load here.
    load = config.load or config.ref_load
    if load and not os.path.isdir(load):
        return False
    actor_source = resolve_actor_hf_source(config)
    return actor_source is not None and os.path.realpath(actor_source) == os.path.realpath(hf_checkpoint)
