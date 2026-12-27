# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Fused cuDNN FC1, SwiGLU and row amax.

Only recomputation retains G/U.
"""

from functools import lru_cache
from typing import Any

import torch

from .fc1_metadata import prepare_fc1_metadata


# All 32 ranks of the frozen update-1 audit report this capacity. It is four
# times the balanced active row estimate, not a CPU-read routing count.
MAX_AUDITED_CAPACITY = 2_621_440


def eligibility_reason(run: Any) -> str | None:
    if not getattr(run.module, "fsdp_nvfp4_compute", False):
        return "requires_mfsdp_te_all"
    if (run.h, run.f, run.e) != (2560, 640, 64):
        return "unsupported_h_f_e"
    if run.cap <= 0 or run.cap % 256 or run.cap > MAX_AUDITED_CAPACITY:
        return "capacity_outside_offline_audited_bound"
    # Ends and scheduler row coordinates are int32; linear tensor byte extents
    # are int64/TMA descriptors. Do not reject real cap merely for cap*H > 2^31.
    if run.cap >= 2**31 or run.cap * max(run.h, 2 * run.f) * 2 >= 2**63:
        return "coordinate_or_byte_extent_overflow"
    if run.ends.dtype != torch.int32 or run.ends.shape != (64,) or not run.ends.is_contiguous():
        return "unsupported_device_offsets"
    props = torch.cuda.get_device_properties(run.device)
    if (props.major, props.minor) != (10, 3):
        return "requires_sm103"
    return None


def _record(run: Any, reason: str) -> None:
    counts = getattr(run.module, "_nvfp4_cudnn_fc1_counts", None)
    if counts is None:
        counts = {}
        run.module._nvfp4_cudnn_fc1_counts = counts
    counts[reason] = counts.get(reason, 0) + 1


def _operand_reason(run: Any, activation: tuple[torch.Tensor, ...]) -> str | None:
    payload, scales, maxima = activation
    for value, dtype, elements in (
        (payload, torch.uint8, run.cap * run.h // 2),
        (scales, torch.uint8, run.cap * run.h // 16),
        (maxima, torch.float32, run.e),
    ):
        if value.dtype != dtype or value.numel() != elements or value.device != run.device:
            return "unsupported_activation_storage"
        if not value.is_contiguous() or value.data_ptr() % 16:
            return "unaligned_activation_storage"
    if len(run.w1.operands) != run.e or len(run.w1.addresses) != 3 * run.e:
        return "unsupported_weight_count"
    for value in run.w1.operands:
        if (
            value.packed.shape != (1280, 1280)
            or value.packed.dtype != torch.uint8
            or value.block_scales.numel() != 1280 * 160
            or value.block_scales.dtype != torch.uint8
            or value.amax.numel() != 1
            or value.amax.dtype != torch.float32
        ):
            return "unsupported_weight_storage"
        if any(
            t.device != run.device or not t.is_contiguous() for t in (value.packed, value.block_scales, value.amax)
        ):
            return "unsupported_weight_device_or_stride"
        if value.packed.data_ptr() % 16 or value.block_scales.data_ptr() % 16:
            return "unaligned_weight_storage"
    return None


def _weight_address_table(weights: Any, device: torch.device) -> torch.Tensor:
    # Cache belongs to the existing compact Weights object. A cache rebuild or
    # invalidation drops it with that object; no module-level weight/value cache.
    # data_ptr()/addresses are host metadata, never .item() on a device scalar.
    cache = getattr(weights, "_cudnn_fc1_address_table", None)
    stream = torch.cuda.current_stream(device)
    if cache is None or cache[0] != weights.addresses or cache[1].device != device:
        host = torch.tensor(weights.addresses, dtype=torch.int64, device="cpu", pin_memory=True)
        table = torch.empty(host.shape, dtype=torch.int64, device=device)
        table.copy_(host, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record(stream)
        # Retain the immutable pinned source with this Weights object. PyTorch's
        # copy_ also records its allocation on the copy stream, so invalidating
        # this cache cannot recycle the pinned storage before the DMA completes.
        cache = (weights.addresses, table, host, ready, stream.cuda_stream)
        weights._cudnn_fc1_address_table = cache
    elif cache[4] != stream.cuda_stream:
        # Preserve readiness when a cached table is consumed on another stream;
        # same-stream metadata/GEMM already follows the copy in stream order.
        stream.wait_event(cache[3])
        cache[1].record_stream(stream)
    return cache[1]


@lru_cache(maxsize=8)
def _compiled(capacity: int, clusters: int, write_gu: bool = True) -> tuple[Any, Any]:
    # Cache executable/host descriptors only, never tensors or BF16 gather views.
    from .cudnn_fc1.fc1_adapter import compile_adapter

    return compile_adapter(capacity, 64, clusters, options="--gpu-arch sm_103a --enable-tvm-ffi", write_gu=write_gu)


def project(
    run: Any, activation: tuple[torch.Tensor, ...], *, recompute: bool
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    reason = eligibility_reason(run) or _operand_reason(run, activation)
    if reason:
        raise RuntimeError(f"Unsupported fused MoK FC1: {reason}")
    import cuda.bindings.driver as cuda

    table = _weight_address_table(run.w1, run.device)
    b_ptrs = torch.empty(run.e, dtype=torch.int64, device=run.device)
    sf_ptrs = torch.empty_like(b_ptrs)
    alpha = torch.empty(run.e, dtype=torch.float32, device=run.device)
    prepare_fc1_metadata[(1,)](table, activation[2], b_ptrs, sf_ptrs, alpha, E=run.e, num_warps=4, num_stages=1)
    kernel, fused = _compiled(run.cap, max(run.sm // 2, 1), write_gu=recompute)
    workspace = torch.empty(max(kernel.get_workspace_bytes(), 16), dtype=torch.uint8, device=run.device)
    gu = torch.empty((run.cap, 2 * run.f), dtype=torch.bfloat16, device=run.device) if recompute else None
    hidden = torch.empty((run.cap, run.f), dtype=torch.bfloat16, device=run.device)
    rowmax = torch.zeros(run.e, dtype=torch.float32, device=run.device)
    # Broadcast a scalar one through a zero-stride CuTe view. Router probability
    # remains applied in the original FC2/combine path, never inside this FC1.
    unit_probability = torch.ones(1, dtype=torch.float32, device=run.device)
    stream = cuda.CUstream(torch.cuda.current_stream(run.device).cuda_stream)
    fused(
        activation[0].view(run.cap, run.h // 2),
        b_ptrs,
        activation[1].view(-1),
        sf_ptrs,
        workspace,
        gu,
        hidden,
        rowmax,
        run.ends,
        alpha,
        unit_probability,
        stream,
    )

    _record(run, "fused_recompute_fc1" if recompute else "fused_ordinary_fc1_without_gu")
    return gu, hidden, rowmax
