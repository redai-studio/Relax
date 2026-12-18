# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bound TE's local indices while preserving full-expert NVFP4
scaling/layout."""

import torch
import triton
import triton.language as tl

from . import kernels


@triton.jit
def _chunk_metadata(
    Ends,
    Counts,
    Offsets,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    CAP: tl.constexpr,
    CHUNK: tl.constexpr,
    WIDTH: tl.constexpr,
):
    index = tl.arange(0, EPAD)
    start = tl.program_id(0) * CHUNK
    capacity = tl.minimum(CHUNK, CAP - start)
    end = tl.load(Ends + index, index < E, other=0).to(tl.int64)
    begin = tl.load(Ends + index - 1, (index > 0) & (index < E), other=0).to(tl.int64)
    count = tl.minimum(tl.maximum(end - start, 0), capacity) - tl.minimum(tl.maximum(begin - start, 0), capacity)
    count += ((tl.load(Ends + E - 1) <= start) & (index == E - 1)).to(tl.int64) * 256
    count = tl.where(index < E, count, 0)
    prefix = tl.cumsum(count) * WIDTH
    tl.store(Counts + tl.program_id(0) * E + index, count, index < E)
    tl.store(Offsets + tl.program_id(0) * (E + 1), 0)
    tl.store(Offsets + tl.program_id(0) * (E + 1) + index + 1, prefix, index < E)


@triton.jit
def _empty_chunk(Values, Ends, E: tl.constexpr, START: tl.constexpr, WIDTH: tl.constexpr, B: tl.constexpr):
    # A fully empty physical tail has one dummy expert for the native CuTe kernel.
    # Only unused input capacity is written; no active value is changed.
    if tl.load(Ends + E - 1) <= START:
        index = tl.program_id(0) * B + tl.arange(0, B)
        tl.store(Values + index, 0, index < 256 * WIDTH)


@triton.jit
def _merge_column(
    Data,
    Scale,
    Out,
    OutScale,
    Ends,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    START: tl.constexpr,
    CAP: tl.constexpr,
    WIDTH: tl.constexpr,
    VECTOR: tl.constexpr = False,
):
    count = tl.minimum(tl.maximum(tl.load(Ends + E - 1) - START, 0), CAP)
    for job in range(tl.program_id(0), (count // 256) * (WIDTH // 128), tl.num_programs(0)):
        row = START + (job // (WIDTH // 128)) * 256
        expert = kernels._expert(Ends, row, E, EPAD)
        begin = tl.load(Ends + expert - 1, expert > 0, other=0).to(tl.int64)
        end = tl.load(Ends + expert).to(tl.int64)
        lo, hi = tl.maximum(begin, START), tl.minimum(end, START + CAP)
        local_begin, local_length = lo - START, hi - lo
        features = (job % (WIDTH // 128)) * 128 + tl.arange(0, 128).to(tl.int64)
        if VECTOR:
            # Expert and chunk boundaries are 256-row aligned. Each 256-row
            # payload span is 128 bytes; each scale group contains four adjacent
            # bytes. Reinterpret only these aligned spans, retaining int64 indices.
            offsets = tl.arange(0, 16).to(tl.int64)
            src = (
                local_begin * WIDTH // 16
                + features[:, None] * (local_length // 16)
                + (row - lo) // 16
                + offsets[None, :]
            )
            dst = (
                begin * WIDTH // 16
                + features[:, None] * ((end - begin) // 16)
                + (row - begin) // 16
                + offsets[None, :]
            )
            tl.store(Out.to(tl.pointer_type(tl.uint64)) + dst, tl.load(Data.to(tl.pointer_type(tl.uint64)) + src))
            blocks = 4 * tl.arange(0, 4).to(tl.int64)
            src_scale = (
                local_begin * WIDTH // 64
                + kernels._sf_index(features[:, None], (row - lo) // 16 + blocks[None, :], local_length) // 4
            )
            dst_scale = (
                begin * WIDTH // 64
                + kernels._sf_index(features[:, None], (row - begin) // 16 + blocks[None, :], end - begin) // 4
            )
            tl.store(
                OutScale.to(tl.pointer_type(tl.uint32)) + dst_scale,
                tl.load(Scale.to(tl.pointer_type(tl.uint32)) + src_scale),
            )
        else:
            offsets = tl.arange(0, 128).to(tl.int64)
            src = (
                local_begin * WIDTH // 2 + features[:, None] * (local_length // 2) + (row - lo) // 2 + offsets[None, :]
            )
            dst = begin * WIDTH // 2 + features[:, None] * ((end - begin) // 2) + (row - begin) // 2 + offsets[None, :]
            tl.store(Out + dst, tl.load(Data + src))
            blocks = tl.arange(0, 16).to(tl.int64)
            src_scale = local_begin * WIDTH // 16 + kernels._sf_index(
                features[:, None], (row - lo) // 16 + blocks[None, :], local_length
            )
            dst_scale = begin * WIDTH // 16 + kernels._sf_index(
                features[:, None], (row - begin) // 16 + blocks[None, :], end - begin
            )
            tl.store(OutScale + dst_scale, tl.load(Scale + src_scale))


def cast_chunks(run, values, width, quantizer, chunk_rows, maximum, *, direct_column):
    from transformer_engine_torch import nvfp4_group_quantize_with_amax

    from .direct_output import direct_output
    from .runtime import _Cast

    if chunk_rows % 256 or chunk_rows < 256 or chunk_rows * width > 2147483647:
        raise ValueError("TE chunks require 256-aligned rows and a signed-int-safe local shape")
    row_amax, col_amax = maximum

    def plane(maximum):
        return (
            torch.empty(run.cap * width // 2, dtype=torch.uint8, device=run.device),
            torch.empty(run.cap * width // 16, dtype=torch.uint8, device=run.device),
            maximum,
        )

    row, col = plane(row_amax), plane(col_amax)
    metadata = getattr(run, "_nvfp4_chunk_metadata", None)
    if metadata is None:
        metadata = {}
        run._nvfp4_chunk_metadata = metadata
    key = (width, chunk_rows)
    if key not in metadata:
        count_chunks = triton.cdiv(run.cap, chunk_rows)
        counts_all = torch.empty((count_chunks, run.e), dtype=torch.int64, device=run.device)
        offsets_all = torch.empty((count_chunks, run.e + 1), dtype=torch.int64, device=run.device)
        _chunk_metadata[(count_chunks,)](
            run.ends,
            counts_all,
            offsets_all,
            E=run.e,
            EPAD=triton.next_power_of_2(run.e),
            CAP=run.cap,
            CHUNK=chunk_rows,
            WIDTH=width,
            num_warps=4,
        )
        metadata[key] = counts_all, offsets_all
    counts_all, offsets_all = metadata[key]
    for start in range(0, run.cap, chunk_rows):
        capacity = min(chunk_rows, run.cap - start)
        values_chunk = values[start : start + capacity]
        counts, offsets = counts_all[start // chunk_rows], offsets_all[start // chunk_rows]
        _empty_chunk[(triton.cdiv(256 * width, 4096),)](
            values_chunk, run.ends, E=run.e, START=start, WIDTH=width, B=4096
        )
        with direct_output(row, col if direct_column else None, run.ends, values_chunk, start, capacity, width):
            grouped = nvfp4_group_quantize_with_amax(
                values_chunk, quantizer, run.e, counts, None, row_amax, col_amax, offsets
            )

        if not direct_column:
            _merge_column[(run.sm * 4,)](
                grouped.columnwise_data,
                grouped.columnwise_scale_inv.view(torch.uint8),
                col[0],
                col[1],
                run.ends,
                E=run.e,
                EPAD=triton.next_power_of_2(run.e),
                START=start,
                CAP=capacity,
                WIDTH=width,
                VECTOR=True,
                num_warps=8,
                num_stages=1,
            )
        del grouped
    return _Cast(row, col)
