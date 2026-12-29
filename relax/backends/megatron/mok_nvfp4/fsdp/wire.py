# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Quantize complete owner matrices and gather the two GEMM layouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from .layout import OwnerBucket


@dataclass
class Prepared:
    weights: tuple
    collective_bytes: list
    local_quantized_matrices: int


def prepare(torch, dist, arm: OwnerBucket, runtime) -> Prepared:
    """Quantize complete owner matrices and exchange both ready GEMM
    directions.

    All variable-size matrices are certified whole-owner by the actual MFSDP
    item map. Both ranks exchange equally sized byte slabs with four data
    fields and aligned FP32 maxima. Cache generation and owner freshness are
    checked by the first-use integration; this function does not begin/end that
    window.
    """
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer, NVFP4Tensor

    quantizer = NVFP4Quantizer(
        rowwise=True, columnwise=True, with_2d_quantization=True, with_rht=False, stochastic_rounding=False
    )
    quantizer.internal = False
    quantizer.optimize_for_gemm = True
    owned = []
    for item in arm.owned:
        value = arm.wbuf.get_item(item["id"]).view(item["shape"])
        quantized = quantizer(value)
        if not quantized._with_gemm_swizzled_scales:
            raise RuntimeError("Dual transfer requires native GEMM-swizzled scales, not a hidden later conversion")
        owned.append((item, quantized))
    if arm.local_elements % 256 or arm.amax_bytes % 16:
        raise RuntimeError("Certified owner slab lost 16-byte field alignment")
    fields = []
    for name, size in (
        ("_rowwise_data", arm.payload_bytes),
        ("_columnwise_data", arm.payload_bytes),
        ("_rowwise_scale_inv", arm.scale_bytes),
        ("_columnwise_scale_inv", arm.scale_bytes),
    ):
        values = [getattr(q, name).view(torch.uint8).flatten() for _, q in owned]
        if sum(x.numel() for x in values) != size:
            raise RuntimeError("Native operand extent differs from the certified owner layout")
        fields.extend(values)
    if not hasattr(arm, "_dual_amax_ids"):
        arm._dual_amax_ids = torch.tensor(
            [item["id"] for item, _ in owned], device=arm.wbuf.data.device, dtype=torch.int64
        )
    for name in ("_amax_rowwise", "_amax_columnwise"):
        maximum = torch.zeros(len(arm.items), dtype=torch.float32, device=arm.wbuf.data.device)
        maximum.index_copy_(0, arm._dual_amax_ids, torch.cat([getattr(q, name).flatten() for _, q in owned]))
        fields.append(maximum.view(torch.uint8))
    # Every payload/SF boundary and both FP32 metadata blocks are 16-byte aligned.
    wire = torch.cat(fields)
    expected = arm.wire_input_bytes
    if wire.numel() != expected or wire.data_ptr() % 16:
        raise RuntimeError("Packed owner slab violates its byte-count/alignment contract")
    gathered = torch.empty(arm.wbuf.dp_world_size * expected, dtype=torch.uint8, device=wire.device)
    request = dist.all_gather_into_tensor(gathered, wire, group=arm.wbuf.data_parallel_group, async_op=True)
    request.wait()
    del owned, fields, wire, request
    tensors = []
    row_sf_base = 2 * arm.payload_bytes
    col_sf_base = row_sf_base + arm.scale_bytes
    row_amax_base = col_sf_base + arm.scale_bytes
    col_amax_base = row_amax_base + arm.amax_bytes
    for item in arm.items:
        m, k = item["shape"]
        offset = item["offset"] - item["owner"] * arm.local_elements
        n = item["elements"]
        if offset < 0 or offset + n > arm.local_elements or offset % 256:
            raise RuntimeError("A matrix is no longer wholly inside its certified owner slab")
        slab = gathered[item["owner"] * expected : (item["owner"] + 1) * expected]
        scale_row = slab[row_sf_base + offset // 16 : row_sf_base + (offset + n) // 16]
        scale_col = slab[col_sf_base + offset // 16 : col_sf_base + (offset + n) // 16]
        row_amax = slab[row_amax_base:col_amax_base].view(torch.float32)
        col_amax = slab[col_amax_base:].view(torch.float32)
        tensors.append(
            NVFP4Tensor(
                shape=(m, k),
                dtype=torch.bfloat16,
                fp4_dtype=quantizer.dtype,
                rowwise_data=slab[offset // 2 : (offset + n) // 2].view(m, k // 2),
                columnwise_data=slab[arm.payload_bytes + offset // 2 : arm.payload_bytes + (offset + n) // 2].view(
                    k, m // 2
                ),
                rowwise_scale_inv=scale_row.view(m, k // 16),
                columnwise_scale_inv=scale_col.view(k, m // 16),
                amax_rowwise=row_amax[item["id"] : item["id"] + 1],
                amax_columnwise=col_amax[item["id"] : item["id"] + 1],
                quantizer=quantizer,
                requires_grad=False,
                with_gemm_swizzled_scales=True,
                device=gathered.device,
                row_scaled_nvfp4=False,
                nvfp4_use_4over6=False,
            )
        )
    weights = tuple(
        runtime.weight_view(tensors[projection], column=axis)
        for projection in arm.projection_slices
        for axis in (False, True)
    )
    arm.mok._routed_weight_view_cache = weights
    arm.mok._fsdp_nvfp4_cache_builds += 1
    return Prepared(
        weights,
        [{"name": "dual_ready_slab", "input_bytes": expected, "output_bytes": gathered.numel()}],
        len(arm.owned),
    )
