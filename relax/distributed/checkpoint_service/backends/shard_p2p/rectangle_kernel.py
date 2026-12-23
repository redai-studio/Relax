# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Optional Triton batched copies into current native expert allocations."""

import torch
import triton
import triton.language as tl


BLOCK_SIZE = 8192
NPU_BLOCK_COL = 2048
NPU_NUM_PROGRAMS = 48
_ELEMENT_TYPES = {1: tl.uint8, 2: tl.uint16, 4: tl.uint32, 8: tl.uint64}


def check_slots_per_rect(device, elements: int, columns: int) -> int:
    """Number of per-rectangle `int32` check sentinels required by `launch(..., checks=...)`."""
    del columns
    return 1 if getattr(device, "type", None) == "npu" else (elements + BLOCK_SIZE - 1) // BLOCK_SIZE


@triton.jit
def _copy(
    metadata,
    checks,
    N: tl.int64,
    COLUMNS: tl.int64,
    BLOCK: tl.constexpr,
    VERIFY: tl.constexpr,
    ELEMENT: tl.constexpr,
):
    descriptor = metadata + tl.program_id(1) * 7
    source = tl.load(descriptor).to(tl.pointer_type(ELEMENT))
    target = tl.load(descriptor + 1).to(tl.pointer_type(ELEMENT))
    source_offset, target_offset = tl.load(descriptor + 2), tl.load(descriptor + 3)
    source_stride, target_stride = tl.load(descriptor + 5), tl.load(descriptor + 6)
    position = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    row, column = position // COLUMNS, position % COLUMNS
    value = tl.load(source + source_offset + row * source_stride + column, mask=position < N, other=0)
    destination = target + target_offset + row * target_stride + column
    if VERIFY:
        native = tl.load(destination, mask=position < N, other=0)
        mismatch = tl.sum(((value != native) & (position < N)).to(tl.int32), 0) > 0
    tl.store(destination, value, mask=position < N)
    if VERIFY:
        # Every tile must replace its failure sentinel, including matching
        # tiles. A skipped launch must never appear to have passed validation.
        tiles_per_rect = (N + BLOCK - 1) // BLOCK
        tl.store(checks + tl.program_id(1).to(tl.int64) * tiles_per_rect + tl.program_id(0), mismatch.to(tl.int32))


@triton.jit
def _copy_npu_2d_general(
    metadata,
    NUM_RECTS: tl.int64,
    BLOCK_COL: tl.constexpr,
    ELEMENT: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    """Shape-agnostic Ascend 910C persistent 2D burst DMA for `(N, 8)` descriptors."""
    pid = tl.program_id(0).to(tl.int64)
    task_base = tl.full([], 0, tl.int64)
    for rect_idx in range(0, NUM_RECTS):
        desc = metadata + rect_idx * 8
        rows = tl.load(desc + 4)
        cols = tl.load(desc + 5)
        col_tiles = (cols + BLOCK_COL - 1) // BLOCK_COL
        n_tasks = rows * col_tiles
        rem = (pid - task_base + NUM_PROGRAMS) % NUM_PROGRAMS
        if rem < n_tasks:
            source = tl.load(desc).to(tl.pointer_type(ELEMENT))
            target = tl.load(desc + 1).to(tl.pointer_type(ELEMENT))
            src_off, dst_off = tl.load(desc + 2), tl.load(desc + 3)
            src_stride, dst_stride = tl.load(desc + 6), tl.load(desc + 7)
            for local_t in range(rem, n_tasks, NUM_PROGRAMS):
                r, col_tile = local_t // col_tiles, local_t % col_tiles
                offs = col_tile * BLOCK_COL + tl.arange(0, BLOCK_COL).to(tl.int64)
                mask = offs < cols
                val = tl.load(source + src_off + r * src_stride + offs, mask=mask, other=0)
                tl.store(target + dst_off + r * dst_stride + offs, val, mask=mask)
        task_base = (task_base + n_tasks) % NUM_PROGRAMS


@triton.jit
def _copy_npu_2d_verify(
    metadata,
    checks,
    NUM_RECTS: tl.int64,
    BLOCK_COL: tl.constexpr,
    ELEMENT: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    """Fail-closed verify kernel for Ascend 910C `(N, 8)` descriptors."""
    pid = tl.program_id(0).to(tl.int64)
    for rect_idx in range(pid, NUM_RECTS, NUM_PROGRAMS):
        desc = metadata + rect_idx * 8
        source = tl.load(desc).to(tl.pointer_type(ELEMENT))
        target = tl.load(desc + 1).to(tl.pointer_type(ELEMENT))
        src_off, dst_off = tl.load(desc + 2), tl.load(desc + 3)
        rows, cols = tl.load(desc + 4), tl.load(desc + 5)
        src_stride, dst_stride = tl.load(desc + 6), tl.load(desc + 7)
        col_tiles = (cols + BLOCK_COL - 1) // BLOCK_COL
        rect_bad = tl.full([], 0, tl.int32)
        for r in range(0, rows):
            for col_tile in range(0, col_tiles):
                offs = col_tile * BLOCK_COL + tl.arange(0, BLOCK_COL).to(tl.int64)
                mask = offs < cols
                val = tl.load(source + src_off + r * src_stride + offs, mask=mask, other=0)
                dst_ptr = target + dst_off + r * dst_stride + offs
                native = tl.load(dst_ptr, mask=mask, other=0)
                rect_bad = rect_bad | (tl.sum(((val != native) & mask).to(tl.int32), 0) > 0).to(tl.int32)
                tl.store(dst_ptr, val, mask=mask)
        tl.store(checks + rect_idx, rect_bad)


def launch_general(metadata, checks=None, *, itemsize: int) -> None:
    """Launch shape-agnostic Ascend NPU 2D copy for `(N, 8)` int64 descriptors."""
    total_rects = int(metadata.shape[0])
    if total_rects <= 0:
        return
    if int(metadata.shape[1]) != 8:
        raise ValueError(f"launch_general requires (N, 8) metadata tensor, got shape={tuple(metadata.shape)}")
    element = _ELEMENT_TYPES[itemsize]
    block_col = 1024 if itemsize >= 8 else NPU_BLOCK_COL
    if checks is None:
        _copy_npu_2d_general[(NPU_NUM_PROGRAMS,)](metadata, total_rects, block_col, element, NPU_NUM_PROGRAMS)
    else:
        _copy_npu_2d_verify[(NPU_NUM_PROGRAMS,)](metadata, checks, total_rects, block_col, element, NPU_NUM_PROGRAMS)


def launch(metadata, elements: int, columns: int, checks=None, *, itemsize: int) -> None:
    total_rects = int(metadata.shape[0])
    if total_rects <= 0 or elements <= 0:
        return
    if getattr(getattr(metadata, "device", None), "type", None) != "npu":
        element = _ELEMENT_TYPES[itemsize]
        _copy[(triton.cdiv(elements, BLOCK_SIZE), total_rects)](
            metadata,
            checks if checks is not None else 0,
            elements,
            columns,
            BLOCK_SIZE,
            checks is not None,
            element,
            num_warps=4,
        )
        return
    if columns <= 0 or elements % columns != 0:
        raise ValueError(f"rectangle_kernel requires elements ({elements}) divisible by columns ({columns})")
    rows_col = torch.full((total_rects, 1), elements // columns, dtype=torch.int64, device=metadata.device)
    meta8 = torch.cat((metadata[:, :4], rows_col, metadata[:, 4:7]), dim=1).contiguous()
    launch_general(meta8, checks=checks, itemsize=itemsize)
