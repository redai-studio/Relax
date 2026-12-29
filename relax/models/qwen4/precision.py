# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Qwen4 MoE model identification and FP8 attention layout."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from relax.backends.megatron.fp8.precision import ProjectionLayout


if TYPE_CHECKING:
    from argparse import Namespace

    from torch.nn import Module


FP8_LAYOUT = ProjectionLayout(
    hidden_size=2048,
    tp_size=1,
    gdn=(8192, 4096, 32, 32),
    qsa=(2048, 2048, 256, 256),
    qsa_groups=2,
    reuse_qsa_output_proj_input=False,
)


def is_qwen4_moe(model: Module) -> bool:
    """Identify the language model even inside a multimodal Bridge wrapper."""
    config = getattr(getattr(model, "language_model", model), "config", None)
    return getattr(getattr(config, "hf_text_config", None), "model_type", None) == "qwen4_moe_text"


def install_fp8_packing(
    args: Namespace,
    layers: Sequence[Module],
    modules: dict[str, Module],
    targets: dict[str, Module],
) -> None:
    """Qwen4 DDP packs two local KV groups. MFSDP uses native TE projections."""
    FP8_LAYOUT.validate(args)
    if targets and not args.use_megatron_fsdp:
        from relax.backends.megatron.fp8.projection_join import install

        install(modules, targets, layout=FP8_LAYOUT)
