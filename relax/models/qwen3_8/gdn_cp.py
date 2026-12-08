# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from NVIDIA/Megatron-LM#8161, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.

"""Fused Triton kernels for GDN CP head/sequence reorder, A2A pack/unpack, and
4-way QKV/gate split."""

import inspect
import threading
from functools import lru_cache

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm import gated_delta_net as mcore_gdn
from megatron.core.utils import nvtx_range_pop, nvtx_range_push
from torch.distributed import ProcessGroup


_LAST_DIM_TILE = 256
_DEFERRED_PERM_STATE = threading.local()


@triton.jit
def _pack_runs_a2a_kernel(
    x_ptr,
    a2a_ptr,
    src_starts_ptr,
    dst_ranks_ptr,
    dst_cols_ptr,
    lengths_ptr,
    num_rows,
    C: tl.constexpr,
    C_HP: tl.constexpr,
    PACK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Bijective fused last-dim run permute + CP-block A2A pack/unpack."""
    pid_row = tl.program_id(0).to(tl.int64)
    pid_tile = tl.program_id(1)

    src_start = tl.load(src_starts_ptr + pid_tile).to(tl.int64)
    dst_rank = tl.load(dst_ranks_ptr + pid_tile).to(tl.int64)
    dst_col = tl.load(dst_cols_ptr + pid_tile).to(tl.int64)
    tile_len = tl.load(lengths_ptr + pid_tile).to(tl.int64)

    num_rows_i64 = num_rows.to(tl.int64)
    row_offs = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    row_mask = row_offs < num_rows_i64
    col_offs = tl.arange(0, BLOCK_C).to(tl.int64)
    col_mask = col_offs < tile_len
    mask = row_mask[:, None] & col_mask[None, :]

    x_offs = row_offs[:, None] * C + (src_start + col_offs[None, :])
    a2a_offs = (dst_rank * num_rows_i64 + row_offs[:, None]) * C_HP + (dst_col + col_offs[None, :])

    if PACK:
        vals = tl.load(x_ptr + x_offs, mask=mask)
        tl.store(a2a_ptr + a2a_offs, vals, mask=mask)
    else:
        vals = tl.load(a2a_ptr + a2a_offs, mask=mask)
        tl.store(x_ptr + x_offs, vals, mask=mask)


@triton.jit
def _cp_blocks_transpose_kernel(
    blocks_ptr,
    flat_ptr,
    num_rows,
    CP_SIZE: tl.constexpr,
    C_HP: tl.constexpr,
    COL_TILES: tl.constexpr,
    IS_EXACT_C: tl.constexpr,
    TO_FLAT: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Transpose [CP_SIZE, num_rows, C_HP] <-> [num_rows, CP_SIZE * C_HP]."""
    pid_row = tl.program_id(0).to(tl.int64)
    pid_blk = tl.program_id(1).to(tl.int64)

    rank = pid_blk // COL_TILES
    col_tile = pid_blk % COL_TILES

    num_rows_i64 = num_rows.to(tl.int64)
    row_offs = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    row_mask = row_offs < num_rows_i64

    col_offs = tl.max_contiguous(
        tl.multiple_of(col_tile * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64), BLOCK_C),
        BLOCK_C,
    )
    if IS_EXACT_C:
        mask = row_mask[:, None]
    else:
        mask = row_mask[:, None] & (col_offs[None, :] < C_HP)

    C_FULL: tl.constexpr = CP_SIZE * C_HP
    blk_offs = (rank * num_rows_i64 + row_offs[:, None]) * C_HP + col_offs[None, :]
    flat_offs = row_offs[:, None] * C_FULL + (rank * C_HP + col_offs[None, :])

    if TO_FLAT:
        vals = tl.load(blocks_ptr + blk_offs, mask=mask)
        tl.store(flat_ptr + flat_offs, vals, mask=mask)
    else:
        vals = tl.load(flat_ptr + flat_offs, mask=mask)
        tl.store(blocks_ptr + blk_offs, vals, mask=mask)


@triton.jit
def _gather_rows_kernel(
    x_ptr,
    out_ptr,
    idx_ptr,
    num_rows,
    C: tl.constexpr,
    IS_EXACT_C: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_row = tl.program_id(0).to(tl.int64)
    pid_col = tl.program_id(1).to(tl.int64)

    num_rows_i64 = num_rows.to(tl.int64)
    row_offs = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    row_mask = row_offs < num_rows_i64
    src_rows = tl.load(idx_ptr + row_offs, mask=row_mask, other=0).to(tl.int64)

    col_offs = tl.max_contiguous(
        tl.multiple_of(pid_col * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64), BLOCK_C),
        BLOCK_C,
    )
    if IS_EXACT_C:
        mask = row_mask[:, None]
    else:
        mask = row_mask[:, None] & (col_offs[None, :] < C)

    vals = tl.load(x_ptr + src_rows[:, None] * C + col_offs[None, :], mask=mask)
    tl.store(out_ptr + row_offs[:, None] * C + col_offs[None, :], vals, mask=mask)


@triton.jit
def _gather_rows_split4_kernel(
    x_ptr,
    y0_ptr,
    y1_ptr,
    y2_ptr,
    y3_ptr,
    idx_ptr,
    num_rows,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    C3: tl.constexpr,
    N0: tl.constexpr,
    N1: tl.constexpr,
    N2: tl.constexpr,
    SPLIT_MODE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused row-gather + 4-way contiguous last-dim split (forward) or inverse
    merge (backward).

    SPLIT_MODE=True:
      y_k[row, :] = x[idx[row], offset_k : offset_k + C_k]   for k in {0, 1, 2, 3}
    SPLIT_MODE=False:
      x[row, offset_k : offset_k + C_k] = y_k[idx[row], :]   for k in {0, 1, 2, 3}
    """
    pid_row = tl.program_id(0).to(tl.int64)
    pid_col = tl.program_id(1)

    num_rows_i64 = num_rows.to(tl.int64)
    row_offs = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    row_mask = row_offs < num_rows_i64
    src_rows = tl.load(idx_ptr + row_offs, mask=row_mask, other=0).to(tl.int64)

    C_TOTAL: tl.constexpr = C0 + C1 + C2 + C3
    c_arange = tl.arange(0, BLOCK_C).to(tl.int64)

    if pid_col < N0:
        col_offs = pid_col * BLOCK_C + c_arange
        mask = row_mask[:, None] & (col_offs[None, :] < C0)
        if SPLIT_MODE:
            vals = tl.load(x_ptr + src_rows[:, None] * C_TOTAL + col_offs[None, :], mask=mask)
            tl.store(y0_ptr + row_offs[:, None] * C0 + col_offs[None, :], vals, mask=mask)
        else:
            vals = tl.load(y0_ptr + src_rows[:, None] * C0 + col_offs[None, :], mask=mask)
            tl.store(x_ptr + row_offs[:, None] * C_TOTAL + col_offs[None, :], vals, mask=mask)
    elif pid_col < N0 + N1:
        col_offs = (pid_col - N0) * BLOCK_C + c_arange
        mask = row_mask[:, None] & (col_offs[None, :] < C1)
        if SPLIT_MODE:
            vals = tl.load(x_ptr + src_rows[:, None] * C_TOTAL + (C0 + col_offs[None, :]), mask=mask)
            tl.store(y1_ptr + row_offs[:, None] * C1 + col_offs[None, :], vals, mask=mask)
        else:
            vals = tl.load(y1_ptr + src_rows[:, None] * C1 + col_offs[None, :], mask=mask)
            tl.store(x_ptr + row_offs[:, None] * C_TOTAL + (C0 + col_offs[None, :]), vals, mask=mask)
    elif pid_col < N0 + N1 + N2:
        col_offs = (pid_col - N0 - N1) * BLOCK_C + c_arange
        mask = row_mask[:, None] & (col_offs[None, :] < C2)
        if SPLIT_MODE:
            vals = tl.load(x_ptr + src_rows[:, None] * C_TOTAL + (C0 + C1 + col_offs[None, :]), mask=mask)
            tl.store(y2_ptr + row_offs[:, None] * C2 + col_offs[None, :], vals, mask=mask)
        else:
            vals = tl.load(y2_ptr + src_rows[:, None] * C2 + col_offs[None, :], mask=mask)
            tl.store(x_ptr + row_offs[:, None] * C_TOTAL + (C0 + C1 + col_offs[None, :]), vals, mask=mask)
    else:
        col_offs = (pid_col - N0 - N1 - N2) * BLOCK_C + c_arange
        mask = row_mask[:, None] & (col_offs[None, :] < C3)
        if SPLIT_MODE:
            vals = tl.load(x_ptr + src_rows[:, None] * C_TOTAL + (C0 + C1 + C2 + col_offs[None, :]), mask=mask)
            tl.store(y3_ptr + row_offs[:, None] * C3 + col_offs[None, :], vals, mask=mask)
        else:
            vals = tl.load(y3_ptr + src_rows[:, None] * C3 + col_offs[None, :], mask=mask)
            tl.store(x_ptr + row_offs[:, None] * C_TOTAL + (C0 + C1 + C2 + col_offs[None, :]), vals, mask=mask)


def _build_a2a_tiled_runs(
    perm_cpu: list[int], c_hp: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compress perm into contiguous (src_start, dst_rank, dst_col, length)
    tiles not crossing c_hp boundaries."""
    src_starts: list[int] = []
    dst_ranks: list[int] = []
    dst_cols: list[int] = []
    lengths: list[int] = []
    n = len(perm_cpu)
    i = 0
    while i < n:
        s0 = perm_cpu[i]
        r = i // c_hp
        d0 = i % c_hp
        j = i + 1
        while j < n and (j // c_hp) == r and perm_cpu[j] == s0 + (j - i) and (j - i) < _LAST_DIM_TILE:
            j += 1
        src_starts.append(s0)
        dst_ranks.append(r)
        dst_cols.append(d0)
        lengths.append(j - i)
        i = j
    return (
        torch.tensor(src_starts, dtype=torch.int32, device=device),
        torch.tensor(dst_ranks, dtype=torch.int32, device=device),
        torch.tensor(dst_cols, dtype=torch.int32, device=device),
        torch.tensor(lengths, dtype=torch.int32, device=device),
    )


def _pack_runs_to_a2a_triton(
    x: torch.Tensor,
    a2a_runs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    cp_size: int,
) -> torch.Tensor:
    src_starts, dst_ranks, dst_cols, lengths = a2a_runs
    x_c = x if x.is_contiguous() else x.contiguous()
    c = x_c.shape[-1]
    c_hp = c // cp_size
    num_rows = x_c.numel() // c
    out = x_c.new_empty((cp_size * num_rows, c_hp))
    if num_rows == 0 or c == 0:
        return out
    block_rows = 8
    grid = (triton.cdiv(num_rows, block_rows), src_starts.numel())
    _pack_runs_a2a_kernel[grid](
        x_c,
        out,
        src_starts,
        dst_ranks,
        dst_cols,
        lengths,
        num_rows,
        C=c,
        C_HP=c_hp,
        PACK=True,
        BLOCK_ROWS=block_rows,
        BLOCK_C=_LAST_DIM_TILE,
        num_warps=4,
    )
    return out


def _unpack_a2a_to_runs_triton(
    grad_a2a: torch.Tensor,
    a2a_runs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    cp_size: int,
    orig_shape: tuple[int, ...],
) -> torch.Tensor:
    src_starts, dst_ranks, dst_cols, lengths = a2a_runs
    g_c = grad_a2a if grad_a2a.is_contiguous() else grad_a2a.contiguous()
    c = orig_shape[-1]
    c_hp = c // cp_size
    num_rows = g_c.shape[0] // cp_size
    out = g_c.new_empty(orig_shape)
    if num_rows == 0 or c == 0:
        return out
    block_rows = 8
    grid = (triton.cdiv(num_rows, block_rows), src_starts.numel())
    _pack_runs_a2a_kernel[grid](
        out,
        g_c,
        src_starts,
        dst_ranks,
        dst_cols,
        lengths,
        num_rows,
        C=c,
        C_HP=c_hp,
        PACK=False,
        BLOCK_ROWS=block_rows,
        BLOCK_C=_LAST_DIM_TILE,
        num_warps=4,
    )
    return out


def _cp_blocks_to_last_dim_triton(blocks: torch.Tensor, cp_size: int, out_shape: tuple[int, ...]) -> torch.Tensor:
    b_c = blocks if blocks.is_contiguous() else blocks.contiguous()
    c_hp = b_c.shape[-1]
    num_rows = b_c.shape[0] // cp_size
    out = b_c.new_empty(out_shape)
    if num_rows == 0 or c_hp == 0:
        return out
    block_c = min(256, triton.next_power_of_2(max(16, c_hp)))
    col_tiles = triton.cdiv(c_hp, block_c)
    block_rows = 8
    grid = (triton.cdiv(num_rows, block_rows), cp_size * col_tiles)
    _cp_blocks_transpose_kernel[grid](
        b_c,
        out,
        num_rows,
        CP_SIZE=cp_size,
        C_HP=c_hp,
        COL_TILES=col_tiles,
        IS_EXACT_C=(c_hp % block_c == 0),
        TO_FLAT=True,
        BLOCK_ROWS=block_rows,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


def _last_dim_to_cp_blocks_triton(flat: torch.Tensor, cp_size: int) -> torch.Tensor:
    f_c = flat if flat.is_contiguous() else flat.contiguous()
    c_full = f_c.shape[-1]
    c_hp = c_full // cp_size
    num_rows = f_c.numel() // c_full
    out = f_c.new_empty((cp_size * num_rows, c_hp))
    if num_rows == 0 or c_hp == 0:
        return out
    block_c = min(256, triton.next_power_of_2(max(16, c_hp)))
    col_tiles = triton.cdiv(c_hp, block_c)
    block_rows = 8
    grid = (triton.cdiv(num_rows, block_rows), cp_size * col_tiles)
    _cp_blocks_transpose_kernel[grid](
        out,
        f_c,
        num_rows,
        CP_SIZE=cp_size,
        C_HP=c_hp,
        COL_TILES=col_tiles,
        IS_EXACT_C=(c_hp % block_c == 0),
        TO_FLAT=False,
        BLOCK_ROWS=block_rows,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


def _permute_dim0_triton(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    x_c = x if x.is_contiguous() else x.contiguous()
    idx_c = idx if idx.is_contiguous() else idx.contiguous()
    num_rows = idx_c.shape[0]
    if num_rows == 0 or x_c.numel() == 0:
        return x_c.new_empty((num_rows, *x_c.shape[1:]))
    c = x_c.numel() // x_c.shape[0]
    out = x_c.new_empty((num_rows, *x_c.shape[1:]))
    block_c = min(512, triton.next_power_of_2(max(16, c)))
    block_rows = 4 if block_c >= 512 else 8
    grid = (triton.cdiv(num_rows, block_rows), triton.cdiv(c, block_c))
    _gather_rows_kernel[grid](
        x_c,
        out,
        idx_c,
        num_rows,
        C=c,
        IS_EXACT_C=(c % block_c == 0),
        BLOCK_ROWS=block_rows,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


def _gather_rows_split4_triton(
    x: torch.Tensor, idx: torch.Tensor, sections: tuple[int, int, int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused row-gather on [S, 1, C] -> 4 contiguous [1, S, c_k] tensors."""
    x_c = x if x.is_contiguous() else x.contiguous()
    idx_c = idx if idx.is_contiguous() else idx.contiguous()
    c0, c1, c2, c3 = sections
    num_rows = idx_c.shape[0]
    y0 = x_c.new_empty((1, num_rows, c0))
    y1 = x_c.new_empty((1, num_rows, c1))
    y2 = x_c.new_empty((1, num_rows, c2))
    y3 = x_c.new_empty((1, num_rows, c3))
    if num_rows == 0:
        return y0, y1, y2, y3
    block_c = 256
    block_rows = 8
    n0 = triton.cdiv(c0, block_c)
    n1 = triton.cdiv(c1, block_c)
    n2 = triton.cdiv(c2, block_c)
    n3 = triton.cdiv(c3, block_c)
    grid = (triton.cdiv(num_rows, block_rows), n0 + n1 + n2 + n3)
    _gather_rows_split4_kernel[grid](
        x_c,
        y0,
        y1,
        y2,
        y3,
        idx_c,
        num_rows,
        C0=c0,
        C1=c1,
        C2=c2,
        C3=c3,
        N0=n0,
        N1=n1,
        N2=n2,
        SPLIT_MODE=True,
        BLOCK_ROWS=block_rows,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return y0, y1, y2, y3


def _gather_split4_to_rows_triton(
    dy0: torch.Tensor,
    dy1: torch.Tensor,
    dy2: torch.Tensor,
    dy3: torch.Tensor,
    inv: torch.Tensor,
    sections: tuple[int, int, int, int],
) -> torch.Tensor:
    """Inverse of _gather_rows_split4_triton: 4 [1, S, c_k] grads -> [S, 1,
    sum(c_k)]."""
    c0, c1, c2, c3 = sections
    num_rows = inv.shape[0]
    inv_c = inv if inv.is_contiguous() else inv.contiguous()
    dy0_c = dy0 if dy0.is_contiguous() else dy0.contiguous()
    dy1_c = dy1 if dy1.is_contiguous() else dy1.contiguous()
    dy2_c = dy2 if dy2.is_contiguous() else dy2.contiguous()
    dy3_c = dy3 if dy3.is_contiguous() else dy3.contiguous()
    dx = dy0_c.new_empty((num_rows, 1, c0 + c1 + c2 + c3))
    if num_rows == 0:
        return dx
    block_c = 256
    block_rows = 8
    n0 = triton.cdiv(c0, block_c)
    n1 = triton.cdiv(c1, block_c)
    n2 = triton.cdiv(c2, block_c)
    n3 = triton.cdiv(c3, block_c)
    grid = (triton.cdiv(num_rows, block_rows), n0 + n1 + n2 + n3)
    _gather_rows_split4_kernel[grid](
        dx,
        dy0_c,
        dy1_c,
        dy2_c,
        dy3_c,
        inv_c,
        num_rows,
        C0=c0,
        C1=c1,
        C2=c2,
        C3=c3,
        N0=n0,
        N1=n1,
        N2=n2,
        SPLIT_MODE=False,
        BLOCK_ROWS=block_rows,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return dx


class _FusedGatherRowsAndSplit4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, inv, sections):
        ctx.sections = sections
        ctx.dtype = x.dtype
        ctx.device = x.device
        ctx.save_for_backward(inv)
        if x.is_cuda:
            return _gather_rows_split4_triton(x, idx, sections)
        reordered = x.index_select(0, idx).transpose(0, 1)
        return tuple(t.contiguous() for t in torch.split(reordered, sections, dim=-1))

    @staticmethod
    def backward(ctx, dy0, dy1, dy2, dy3):
        (inv,) = ctx.saved_tensors
        c0, c1, c2, c3 = ctx.sections
        num_rows = inv.shape[0]
        if dy0 is None:
            dy0 = torch.zeros((1, num_rows, c0), dtype=ctx.dtype, device=ctx.device)
        if dy1 is None:
            dy1 = torch.zeros((1, num_rows, c1), dtype=ctx.dtype, device=ctx.device)
        if dy2 is None:
            dy2 = torch.zeros((1, num_rows, c2), dtype=ctx.dtype, device=ctx.device)
        if dy3 is None:
            dy3 = torch.zeros((1, num_rows, c3), dtype=ctx.dtype, device=ctx.device)
        if dy0.is_cuda:
            dx = _gather_split4_to_rows_triton(dy0, dy1, dy2, dy3, inv, ctx.sections)
        else:
            merged = torch.cat((dy0, dy1, dy2, dy3), dim=-1).transpose(0, 1)
            dx = merged.index_select(0, inv)
        return dx, None, None, None


class _FusedPermuteAndA2ACp2Hp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a2a_runs, perm, inverse, cp_size, cp_group):
        ctx.a2a_runs = a2a_runs
        ctx.cp_size = cp_size
        ctx.cp_group = cp_group
        ctx.orig_shape = tuple(x.shape)
        ctx.save_for_backward(inverse)

        s_in, b_in, h_in = x.shape
        h_out = h_in // cp_size
        if x.is_cuda:
            send = _pack_runs_to_a2a_triton(x, a2a_runs, cp_size)
        else:
            x_perm = x.index_select(-1, perm).reshape(-1, h_in)
            send = torch.cat(torch.split(x_perm, h_out, dim=1), dim=0).contiguous()

        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=cp_group)
        return recv.reshape(s_in * cp_size, b_in, h_out)

    @staticmethod
    def backward(ctx, grad_output):
        (inverse,) = ctx.saved_tensors
        cp_size = ctx.cp_size
        cp_group = ctx.cp_group
        orig_shape = ctx.orig_shape
        h_out = orig_shape[-1] // cp_size

        grad_recv = grad_output.reshape(-1, h_out).contiguous()
        grad_send = torch.empty_like(grad_recv)
        dist.all_to_all_single(grad_send, grad_recv, group=cp_group)

        if grad_send.is_cuda:
            grad_x = _unpack_a2a_to_runs_triton(grad_send, ctx.a2a_runs, cp_size, orig_shape)
        else:
            num_rows = grad_send.shape[0] // cp_size
            grad_perm = torch.cat(torch.split(grad_send, num_rows, dim=0), dim=-1).reshape(orig_shape)
            grad_x = grad_perm.index_select(-1, inverse)
        return grad_x, None, None, None, None, None


class _FusedA2AHp2CpAndUnpack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cp_size, cp_group):
        ctx.cp_size = cp_size
        ctx.cp_group = cp_group
        s_in, b_in, h_in = x.shape
        ctx.in_shape = (s_in, b_in, h_in)
        s_out = s_in // cp_size
        h_out = h_in * cp_size

        send = x.reshape(-1, h_in).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=cp_group)

        if recv.is_cuda:
            return _cp_blocks_to_last_dim_triton(recv, cp_size, (s_out, b_in, h_out))
        num_rows = recv.shape[0] // cp_size
        return torch.cat(torch.split(recv, num_rows, dim=0), dim=-1).reshape(s_out, b_in, h_out)

    @staticmethod
    def backward(ctx, grad_output):
        cp_size = ctx.cp_size
        cp_group = ctx.cp_group
        in_shape = ctx.in_shape

        if grad_output.is_cuda:
            grad_recv = _last_dim_to_cp_blocks_triton(grad_output, cp_size)
        else:
            h_in = in_shape[-1]
            g2 = grad_output.reshape(-1, h_in * cp_size)
            grad_recv = torch.cat(torch.split(g2, h_in, dim=1), dim=0).contiguous()

        grad_send = torch.empty_like(grad_recv)
        dist.all_to_all_single(grad_send, grad_recv, group=cp_group)
        return grad_send.reshape(in_shape), None, None


class _PermuteAlongDim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, perm, inverse, dim):
        ctx.dim = dim
        ctx.save_for_backward(inverse)
        if x.is_cuda and (dim == 0 or dim == -x.ndim):
            return _permute_dim0_triton(x, perm)
        return x.index_select(dim, perm)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        if grad.is_cuda and (ctx.dim == 0 or ctx.dim == -grad.ndim):
            return _permute_dim0_triton(grad, inverse), None, None, None
        return grad.index_select(ctx.dim, inverse), None, None, None


@lru_cache(maxsize=8)
def _head_permutations(
    sections: tuple[int, ...], cp_size: int, device: torch.device
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    perm = mcore_gdn.common._build_head_perm_for_split_sections(sections, cp_size, device)
    inv = perm.argsort()
    c_hp = perm.numel() // cp_size
    a2a_runs = _build_a2a_tiled_runs(perm.cpu().tolist(), c_hp, device)
    return perm, inv, a2a_runs


def _get_thd_cp_a2a_perm(
    cu_seqlens_q: torch.Tensor,
    cp_size: int,
    seq_len: int,
    packed_seq_params: PackedSeqParams | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cacheable = packed_seq_params is not None and not cu_seqlens_q.is_inference()
    version = cu_seqlens_q._version if cacheable else None
    if cacheable:
        cached = getattr(packed_seq_params, "_relax_gdn_thd_cp_perm", None)
        if cached is not None:
            c_meta, c_cu, c_ver, c_idx, c_inv = cached
            if c_meta == (cp_size, seq_len) and c_cu is cu_seqlens_q and c_ver == version:
                return c_idx, c_inv
    idx, inv = mcore_gdn.common._build_thd_cp_a2a_perm(cu_seqlens_q, cp_size, seq_len)
    inv._relax_fwd_idx = idx
    if cacheable:
        packed_seq_params._relax_gdn_thd_cp_perm = ((cp_size, seq_len), cu_seqlens_q, version, idx, inv)
    return idx, inv


def _cp_to_hp(
    qkvzba: torch.Tensor,
    in_proj_split_sections: tuple[int, ...],
    cp_size: int,
    cp_group: ProcessGroup,
    cu_seqlens_q: torch.Tensor | None,
    seq_len: int,
    packed_seq_params: PackedSeqParams | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    common = mcore_gdn.common
    if cp_size == 1:
        return common.a2a_cp_to_hp(
            qkvzba, in_proj_split_sections, cp_size, cp_group, cu_seqlens_q, seq_len, packed_seq_params
        )
    perm, inverse, a2a_runs = _head_permutations(in_proj_split_sections, cp_size, qkvzba.device)
    packed = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
    qkvzba = _FusedPermuteAndA2ACp2Hp.apply(qkvzba, a2a_runs, perm, inverse, cp_size, cp_group)
    if not packed:
        return common._undo_attention_load_balancing(qkvzba, cp_size), None
    idx, inv = _get_thd_cp_a2a_perm(cu_seqlens_q, cp_size, seq_len, packed_seq_params)
    if qkvzba.is_cuda and getattr(_DEFERRED_PERM_STATE, "allow", False):
        _DEFERRED_PERM_STATE.allow = False
        _DEFERRED_PERM_STATE.pending = (qkvzba, idx, inv)
        return qkvzba, inv
    return _PermuteAlongDim.apply(qkvzba, idx, inv, 0), inv


def _hp_to_cp(
    norm_out: torch.Tensor,
    cp_size: int,
    cp_group: ProcessGroup,
    packed_seq_params: PackedSeqParams | None,
    thd_cp_a2a_inv: torch.Tensor | None,
) -> torch.Tensor:
    common = mcore_gdn.common
    if cp_size == 1 or packed_seq_params is None or packed_seq_params.qkv_format != "thd":
        return common.a2a_hp_to_cp(norm_out, cp_size, cp_group, packed_seq_params, thd_cp_a2a_inv)
    assert thd_cp_a2a_inv is not None
    idx = getattr(thd_cp_a2a_inv, "_relax_fwd_idx", None)
    if idx is None or idx.shape != thd_cp_a2a_inv.shape or idx.device != thd_cp_a2a_inv.device:
        idx = torch.empty_like(thd_cp_a2a_inv)
        idx[thd_cp_a2a_inv] = torch.arange(idx.numel(), device=idx.device)
    norm_out = _PermuteAlongDim.apply(norm_out, thd_cp_a2a_inv, idx, 0)
    return _FusedA2AHp2CpAndUnpack.apply(norm_out, cp_size, cp_group)


def _is_blackwell_cuda_tensor(tensor: object) -> bool:
    if not getattr(tensor, "is_cuda", False):
        return False
    return torch.cuda.get_device_capability(tensor.device)[0] == 10


def _inspect_accepts_grouped_qk(prepare_fn: object) -> bool:
    try:
        params = inspect.signature(prepare_fn).parameters
    except (TypeError, ValueError):
        return False
    return "grouped_qk" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


@lru_cache(maxsize=32)
def _prepare_accepts_grouped_qk_cached(prepare_fn: object) -> bool:
    return _inspect_accepts_grouped_qk(prepare_fn)


def _supports_blackwell_fused_split4(module: object, tensor: object) -> bool:
    if not _is_blackwell_cuda_tensor(tensor) or not hasattr(module, "grouped_qk"):
        return False
    prepare = getattr(module, "_prepare_input_for_gated_delta_rule", None)
    if prepare is None:
        return False
    target = getattr(prepare, "__func__", prepare)
    try:
        return _prepare_accepts_grouped_qk_cached(target)
    except TypeError:
        return _inspect_accepts_grouped_qk(target)


def _make_pre_gated_delta_rule_wrapper(orig_pre):
    common = mcore_gdn.common

    def _wrapped_pre_gated_delta_rule(
        self,
        qkvzba,
        batch,
        seq_len,
        cp_size_headwise,
        cp_group_headwise,
        cu_seqlens_q=None,
        chunkwise_cp_context=None,
        packed_seq_params=None,
    ):
        pending = getattr(_DEFERRED_PERM_STATE, "pending", None)
        if pending is None or pending[0] is not qkvzba:
            return orig_pre(
                self,
                qkvzba,
                batch,
                seq_len,
                cp_size_headwise,
                cp_group_headwise,
                cu_seqlens_q=cu_seqlens_q,
                chunkwise_cp_context=chunkwise_cp_context,
                packed_seq_params=packed_seq_params,
            )

        _DEFERRED_PERM_STATE.pending = None
        _, idx, inv = pending
        sections = tuple(self._get_feat_dim_split(cp_size_headwise))
        if (
            len(sections) != 4
            or any(section <= 0 for section in sections)
            or batch != 1
            or qkvzba.ndim != 3
            or qkvzba.shape[1] != 1
            or qkvzba.shape[-1] != sum(sections)
            or idx.shape[0] != qkvzba.shape[0]
            or not _supports_blackwell_fused_split4(self, qkvzba)
            or self.config.deterministic_mode
            or getattr(self.config, "_relax_qwen35_optimized", False)
        ):
            qkvzba = _PermuteAlongDim.apply(qkvzba, idx, inv, 0)
            return orig_pre(
                self,
                qkvzba,
                batch,
                seq_len,
                cp_size_headwise,
                cp_group_headwise,
                cu_seqlens_q=cu_seqlens_q,
                chunkwise_cp_context=chunkwise_cp_context,
                packed_seq_params=packed_seq_params,
            )

        qkv, gate, beta, alpha = _FusedGatherRowsAndSplit4.apply(qkvzba, idx, inv, sections)
        gate = gate.reshape(batch, seq_len, -1, self.value_head_dim)

        nvtx_range_push(suffix="conv1d")
        kernel_seq_len = qkv.shape[1]
        qkv_channels_split_sections = [
            self.qk_dim_local_tp,
            self.qk_dim_local_tp,
            self.v_dim_local_tp,
        ]
        get_param_local_cp = getattr(mcore_gdn.gdn, "get_parameter_local_cp", common.get_parameter_local_cp)
        causal_conv1d_fn = getattr(mcore_gdn.gdn, "causal_conv1d", common.causal_conv1d)
        conv1d_weight = get_param_local_cp(
            self.conv1d.weight,
            dim=0,
            cp_group=cp_group_headwise,
            split_sections=qkv_channels_split_sections,
        )
        conv1d_bias = (
            get_param_local_cp(
                self.conv1d.bias,
                dim=0,
                cp_group=cp_group_headwise,
                split_sections=qkv_channels_split_sections,
            )
            if self.conv_bias
            else None
        )
        assert self.activation in ["silu", "swish"]
        orig_seq = qkv.shape[1]
        pad_n = 0
        conv_input = qkv  # Already contiguous from _FusedGatherRowsAndSplit4!
        conv_cu_seqlens = cu_seqlens_q
        conv_cp_context = chunkwise_cp_context
        conv_pad_alignment = getattr(self.config, "gdn_conv_pad_alignment", None)
        if conv_pad_alignment is not None:
            if packed_seq_params is None or cu_seqlens_q is None:
                raise ValueError(
                    "gdn_conv_pad_alignment is only supported with packed sequence "
                    "parameters in THD format. SBHD inputs do not need causal-conv padding."
                )
            if chunkwise_cp_context is not None:
                raise ValueError(
                    "gdn_conv_pad_alignment is incompatible with GDN chunkwise CP. Padding "
                    "chunk-local causal-conv inputs can change later chunk numerics."
                )
            pad_n = -orig_seq % conv_pad_alignment
        if pad_n > 0:
            conv_input = F.pad(conv_input, (0, 0, 0, pad_n))
            conv_cu_seqlens = cu_seqlens_q.clone()
            conv_cu_seqlens[-1] += pad_n
        qkv, _ = causal_conv1d_fn(
            x=conv_input,
            weight=conv1d_weight.squeeze(1),
            bias=conv1d_bias,
            activation=self.activation,
            initial_state=None,
            output_final_state=False,
            cu_seqlens=conv_cu_seqlens,
            cp_context=conv_cp_context,
        )
        if pad_n > 0:
            qkv = qkv[:, :orig_seq, :]
        nvtx_range_pop(suffix="conv1d")

        A_log_local_cp = get_param_local_cp(self.A_log, dim=0, cp_group=cp_group_headwise)
        dt_bias_local_cp = get_param_local_cp(self.dt_bias, dim=0, cp_group=cp_group_headwise)

        nvtx_range_push(suffix="prepare_input_for_gated_delta_rule")
        kernel_inputs = self._prepare_input_for_gated_delta_rule(
            qkv,
            gate,
            A_log_local_cp,
            dt_bias_local_cp,
            batch,
            kernel_seq_len,
            beta,
            alpha,
            cp_size_headwise=cp_size_headwise,
            grouped_qk=self.grouped_qk,
        )
        nvtx_range_pop(suffix="prepare_input_for_gated_delta_rule")

        gate = kernel_inputs.pop("gate")
        return (
            kernel_inputs["q"],
            kernel_inputs["k"],
            kernel_inputs["v"],
            gate,
            kernel_inputs["beta"],
            kernel_inputs["g"],
        )

    return _wrapped_pre_gated_delta_rule


def _make_forward_compute_wrapper(orig_fc):
    def _wrapped_forward_compute(
        self,
        hidden_states,
        batch,
        seq_len_post_headwise,
        cp_size_headwise,
        cp_group_headwise,
        cp_size_chunkwise,
        cp_group_chunkwise,
        cu_seqlens_q,
        packed_seq_params,
        chunkwise_cp_context,
    ):
        can_defer = (
            not self.gdn_pre_gated_delta_rule_fusion
            and not getattr(self.config, "_relax_qwen35_optimized", False)
            and not self.config.deterministic_mode
            and cp_size_headwise > 1
            and batch == 1
            and packed_seq_params is not None
            and packed_seq_params.qkv_format == "thd"
            and _supports_blackwell_fused_split4(self, hidden_states)
        )
        prev_allow = getattr(_DEFERRED_PERM_STATE, "allow", False)
        prev_pending = getattr(_DEFERRED_PERM_STATE, "pending", None)
        _DEFERRED_PERM_STATE.allow = can_defer
        _DEFERRED_PERM_STATE.pending = None
        try:
            return orig_fc(
                self,
                hidden_states,
                batch,
                seq_len_post_headwise,
                cp_size_headwise,
                cp_group_headwise,
                cp_size_chunkwise,
                cp_group_chunkwise,
                cu_seqlens_q,
                packed_seq_params,
                chunkwise_cp_context,
            )
        finally:
            _DEFERRED_PERM_STATE.allow = prev_allow
            _DEFERRED_PERM_STATE.pending = prev_pending

    return _wrapped_forward_compute


def install() -> None:
    """Install on the GDN consumer when MCore lacks inverse-gather backward."""
    common = getattr(mcore_gdn, "common", None)
    if common is None or hasattr(common, "_PermuteAlongDim"):
        return
    gdn = mcore_gdn.gdn
    if gdn.a2a_cp_to_hp is common.a2a_cp_to_hp and gdn.a2a_hp_to_cp is common.a2a_hp_to_cp:
        gdn.a2a_cp_to_hp = _cp_to_hp
        gdn.a2a_hp_to_cp = _hp_to_cp
        gdn_cls = getattr(gdn, "GatedDeltaNet", None)
        if gdn_cls is not None and not getattr(gdn_cls, "_relax_fused_split4_installed", False):
            gdn_cls.pre_gated_delta_rule = _make_pre_gated_delta_rule_wrapper(gdn_cls.pre_gated_delta_rule)
            gdn_cls._forward_compute = _make_forward_compute_wrapper(gdn_cls._forward_compute)
            gdn_cls._relax_fused_split4_installed = True
