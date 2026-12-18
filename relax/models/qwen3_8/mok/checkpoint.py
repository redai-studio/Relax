# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Reuse the frozen Stage-1 indexer result inside a language-decoder TE
checkpoint."""

import json
import os
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any

import torch

from relax.models.qwen3_8.qsa_cp import _active_tape, _ReplayTape
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_reported_hit = False


class _FrozenIndexerTape(_ReplayTape):
    def get(self, key: tuple[str, int], build: Callable[[], Any]) -> Any:
        if key[0] == "mok_nvfp4_x_plan":
            return super().get(key, build)
        global _reported_hit
        if key[0] != "indexer":
            return build()
        value = super().get(key, build)
        ids = value.selected_ids
        if (
            ids is None
            or ids.dtype != torch.int32
            or value.index_query is not None
            or value.compressed_key is not None
        ):
            raise RuntimeError("QSA TE indexer replay requires frozen int32 document-relative IDs")
        if self.replay and not _reported_hit:
            rank = (
                torch.distributed.get_rank(group=torch.distributed.group.WORLD)
                if torch.distributed.is_initialized()
                else None
            )
            logger.info(
                "QSA TE frozen indexer replay hit rank=%s ids_shape=%s dtype=%s storage_bytes=%d data_ptr=%d",
                rank,
                tuple(ids.shape),
                ids.dtype,
                ids.untyped_storage().nbytes(),
                ids.data_ptr(),
            )
            if rank is not None and (root := os.environ.get("QWEN38_RUN_DIR")):
                path = Path(root) / "qsa-indexer-replay" / f"rank-{rank}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                staged = path.with_suffix(f".{os.getpid()}.tmp")
                staged.write_text(
                    json.dumps(
                        {
                            "rank": rank,
                            "shape": list(ids.shape),
                            "dtype": str(ids.dtype),
                            "storage_bytes": ids.untyped_storage().nbytes(),
                        }
                    )
                    + "\n"
                )
                staged.replace(path)
            _reported_hit = True
        return value


def _with_indexer_tape(function: Callable) -> Callable:
    # Each TE autograd context owns this closure. Every replay gets a fresh cursor,
    # including repeated backward on a retained graph. No tensor is held by a module.
    recorded = None

    @wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        nonlocal recorded
        tape = _FrozenIndexerTape(entries=[] if recorded is None else recorded, replay=recorded is not None)
        scope = _active_tape.set(tape)
        try:
            result = function(*args, **kwargs)
            if tape.cursor != len(tape.entries):
                raise RuntimeError("QSA TE replay did not consume every recorded frozen indexer")
            if recorded is None:
                recorded = tape.entries
            elif not torch._C._autograd._get_current_graph_task_keep_graph():
                # A non-retained TE graph can keep ctx.run_function alive through a downstream
                # output reference. Release the metadata after its last replay, independent of GC.
                recorded.clear()
            return result
        finally:
            _active_tape.reset(scope)

    return wrapped


def active_tape() -> _FrozenIndexerTape | None:
    tape = _active_tape.get()
    return tape if isinstance(tape, _FrozenIndexerTape) else None


def install(model: Any, args: Any, local_mtp: int) -> None:
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl import transformer_block as bridge

    language = getattr(model, "language_model", model)
    decoder = getattr(language, "decoder", None)
    if decoder is None:
        return
    if not isinstance(decoder, bridge.Qwen3VLTransformerBlock):
        raise TypeError("QSA TE indexer replay requires the Qwen3VL language decoder")
    if not (
        getattr(args, "fp4", None)
        and Envs.RELAX_QWEN38_QSA_RECOMPUTE_REPLAY
        and Envs.RELAX_QWEN38_QSA_COMMUNITY_BACKEND == "mixed"
        and decoder.config.context_parallel_size == 1
        and decoder.config.qsa_indexer_loss_coeff == 0
    ):
        raise ValueError("QSA TE indexer replay requires FP4 and the frozen mixed Stage-1 indexer replay path")
    decoder._relax_checkpoint_wrapper = _with_indexer_tape
    if local_mtp:
        # The hybrid MTP block owns its checkpoint, independently of the decoder.
        (prediction,) = language.mtp.layers
        prediction.mtp_model_layer._relax_checkpoint_wrapper = _with_indexer_tape
