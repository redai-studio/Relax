# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""DFlash capture using the installed SGLang model's native layer hooks."""

import os
from typing import Any

from examples.specforge.data.capture import chunks as capture_chunks
from examples.specforge.data.capture.patch import _capture_dir, _layer_ids, write_capture_chunks
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_installed_model_type: str | None = None


def _model_classes(model_type: str) -> tuple[type, type]:
    if model_type == "kimi_k3":
        from sglang.srt.models.kimi_k3 import KimiK3LinearForCausalLM, KimiK3LinearModel

        return KimiK3LinearForCausalLM, KimiK3LinearModel
    if model_type == "qwen3_5":
        from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration

        return Qwen3_5ForConditionalGeneration, Qwen3_5ForCausalLM
    if model_type == "qwen3_5_moe":
        from sglang.srt.models.qwen3_5 import Qwen3_5MoeForCausalLM, Qwen3_5MoeForConditionalGeneration

        return Qwen3_5MoeForConditionalGeneration, Qwen3_5MoeForCausalLM
    raise ValueError(f"unsupported DFlash capture model type: {model_type}")


def install(model_type: str) -> None:
    """Patch one outer/inner pair once per scheduler, including inherited
    forwards."""
    global _installed_model_type
    if _installed_model_type is not None:
        if _installed_model_type != model_type:
            raise RuntimeError("a scheduler cannot switch its DFlash capture model type")
        return
    from sglang.srt.distributed import get_tp_group

    outer_cls, inner_cls = _model_classes(model_type)
    original_outer = outer_cls.forward
    original_inner = inner_cls.forward
    layer_ids = _layer_ids()
    if not layer_ids or layer_ids != sorted(set(layer_ids)) or min(layer_ids) < 0:
        raise ValueError("DFlash capture layer IDs must be nonnegative, increasing and unique")
    output_dir = _capture_dir()
    os.makedirs(output_dir, exist_ok=True)

    def outer_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, "_relax_dflash_capture_enabled", False):
            # Pass decoder output IDs unchanged. Qwen shifts them internally,
            # while K3 captures the AttnRes stream directly after each layer.
            self.set_dflash_layers_to_capture(layer_ids)
            self._relax_dflash_capture_enabled = True
        return original_outer(self, *args, **kwargs)

    def inner_forward(self: Any, input_ids: Any, positions: Any, forward_batch: Any, *args: Any, **kwargs: Any) -> Any:
        result = original_inner(self, input_ids, positions, forward_batch, *args, **kwargs)
        if forward_batch.forward_mode.is_extend():
            try:
                if get_tp_group().rank_in_group != 0:
                    return result
                if not (isinstance(result, tuple) and len(result) == 2):
                    raise RuntimeError("DFlash capture was not enabled on the target model")
                hidden, aux = result
                write_capture_chunks(hidden, aux, forward_batch, output_dir, layer_ids, model_type)
            except Exception as error:
                for rid in getattr(forward_batch, "rids", None) or []:
                    if rid.startswith(capture_chunks.RID_PREFIX):
                        capture_chunks.mark_error(output_dir, rid, str(error))
                logger.warning(f"DFlash capture stash failed: {error}")
        return result

    outer_cls.forward = outer_forward
    inner_cls.forward = inner_forward
    _installed_model_type = model_type
    logger.info(f"DFlash capture installed: model={model_type}, layers={layer_ids}, dir={output_dir}")
