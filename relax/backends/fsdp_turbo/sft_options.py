# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Backend-internal capability flags attached by FSDPTurbo model builders."""

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import torch


NativeNLL = Callable[
    [torch.nn.Module, Mapping[str, Any], Sequence[int], torch.device], tuple[torch.Tensor, torch.Tensor]
]


@dataclass(frozen=True)
class SFTModelOptions:
    """Per-model SFT behavior options consumed by FSDPTurbo actor/loss
    paths."""

    enable_hf_checkpointing: bool = True
    frozen_visual_eval: bool = False
    megatron_weight_decay: bool = False
    use_supervised_projection: bool = False
    ce_chunk_rows: int | None = None
    visual_dtype: torch.dtype | None = None
    requires_visual_alignment: bool = False
    post_process: bool = True
    configured_swap: bool = False
    native_nll: NativeNLL | None = None
    pad_multiple: int | None = None
    empty_cache_between_packed_microbatches: bool = False


_DEFAULT_SFT_MODEL_OPTIONS = SFTModelOptions()
_SFT_OPTIONS_ATTR = "_relax_sft_options"


def get_sft_model_options(model: Any) -> SFTModelOptions:
    """Return attached ``SFTModelOptions`` for ``model`` (or its wrapped inner
    model)."""
    for candidate in (getattr(model, "model", None), model):
        options = getattr(candidate, _SFT_OPTIONS_ATTR, None)
        if isinstance(options, SFTModelOptions):
            return options
    return _DEFAULT_SFT_MODEL_OPTIONS


def set_sft_model_options(model: Any, options: SFTModelOptions) -> None:
    """Attach immutable ``SFTModelOptions`` to a built FSDPTurbo inner
    model."""
    setattr(model, _SFT_OPTIONS_ATTR, options)
