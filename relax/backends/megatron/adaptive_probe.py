# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Runtime probes for PP1 activation offload."""

from __future__ import annotations

import gc
import time

import torch
import torch.distributed as dist

from relax.utils.distributed_utils import get_gloo_group
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _prepare_gdn(layer, args, kwargs, output):
    """Warm the opposite checkpoint mode before the first layer's slab is
    submitted."""
    packed = kwargs.get("packed_seq_params", args[3] if len(args) > 3 else None)
    if packed is None or getattr(packed, "qkv_format", None) != "thd":
        return
    cu = getattr(packed, "cu_seqlens_q_padded", None)
    if cu is None:
        cu = packed.cu_seqlens_q
    if cu is None or getattr(packed, "_offload_gdn_warmed", None) is cu:
        return
    from flash_qla.ops.gated_delta_rule.chunk import CHUNK_SIZE, build_cp_context

    ctx = build_cp_context(
        cu,
        enable_intra=True,
        num_v_heads=layer.num_v_heads_local_tp,
        chunk_size=CHUNK_SIZE,
        is_train=not torch.is_grad_enabled(),
    )
    if ctx.is_intra:
        from flash_qla.utils import prepare_chunk_offsets

        # FlashQLA's first prepare_h otherwise reads chunk_offsets[-1] during the next slab D2H.
        prepare_chunk_offsets(ctx.intra_cp_cu_seqlens, CHUNK_SIZE)
    packed._offload_gdn_warmed = cu
    from relax.backends.megatron.sm_metadata import reads

    reads["gdn_warm"] = reads.get("gdn_warm", 0) + 1


def warm_first_gdn(layers):
    attn = getattr(layers[0], "self_attention", None)
    if getattr(attn, "gdn_backend", None) == "fla" and getattr(attn, "cp_size", None) == 1:
        attn.register_forward_hook(_prepare_gdn, with_kwargs=True)
        logger.info("GDN_PREWARM first attention=%s", type(attn).__name__)


_gc_start = 0
_long_gc = []


def _measure_gc(phase, info):
    global _gc_start
    if phase == "start":
        _gc_start = time.time_ns()
    elif _gc_start:
        elapsed_ms = (time.time_ns() - _gc_start) // 1_000_000
        if elapsed_ms >= 50:
            _long_gc.append((_gc_start // 1_000_000, elapsed_ms, info["generation"]))


def record_gc(step):
    if _measure_gc not in gc.callbacks:
        gc.callbacks.append(_measure_gc)
    elif _long_gc:
        logger.info(
            "GC_PAUSE rank=%s after_step=%s records=%s", dist.get_rank(group=dist.group.WORLD), step, list(_long_gc)
        )
        _long_gc.clear()


_previous_thresholds = None


def align_full_gc(step):
    """Run generation 2 at aligned step boundaries after calibration.

    Leave generations 0/1 alone.
    """
    global _previous_thresholds
    if step < 3 or (step - 3) % 2:
        return
    if _previous_thresholds is None:
        _previous_thresholds = gc.get_threshold()
        gc.set_threshold(*_previous_thresholds[:2], 1 << 30)
    try:
        dist.barrier(group=get_gloo_group())
        gc.collect(2)
    except BaseException:
        restore_gc()
        raise


def restore_gc():
    global _previous_thresholds
    if _previous_thresholds is not None:
        gc.set_threshold(*_previous_thresholds)
        _previous_thresholds = None
    if _measure_gc in gc.callbacks:
        gc.callbacks.remove(_measure_gc)
