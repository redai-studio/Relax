# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from NVIDIA/Megatron-LM#8161, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.

"""Fused Triton kernels and autograd ops for GDN CP layout transitions."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl


LAST_DIM_TILE = 256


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


def build_a2a_tiled_runs(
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
        while j < n and (j // c_hp) == r and perm_cpu[j] == s0 + (j - i) and (j - i) < LAST_DIM_TILE:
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


def pack_runs_to_a2a_triton(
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
        BLOCK_C=LAST_DIM_TILE,
        num_warps=4,
    )
    return out


def unpack_a2a_to_runs_triton(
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
        BLOCK_C=LAST_DIM_TILE,
        num_warps=4,
    )
    return out


def cp_blocks_to_last_dim_triton(blocks: torch.Tensor, cp_size: int, out_shape: tuple[int, ...]) -> torch.Tensor:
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


def last_dim_to_cp_blocks_triton(flat: torch.Tensor, cp_size: int) -> torch.Tensor:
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


def permute_dim0_triton(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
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


def gather_rows_split4_triton(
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


def gather_split4_to_rows_triton(
    dy0: torch.Tensor,
    dy1: torch.Tensor,
    dy2: torch.Tensor,
    dy3: torch.Tensor,
    inv: torch.Tensor,
    sections: tuple[int, int, int, int],
) -> torch.Tensor:
    """Inverse of gather_rows_split4_triton: 4 [1, S, c_k] grads -> [S, 1,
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


class FusedGatherRowsAndSplit4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, inv, sections):
        ctx.sections = sections
        ctx.dtype = x.dtype
        ctx.device = x.device
        ctx.save_for_backward(inv)
        if x.is_cuda:
            return gather_rows_split4_triton(x, idx, sections)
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
            dx = gather_split4_to_rows_triton(dy0, dy1, dy2, dy3, inv, ctx.sections)
        else:
            merged = torch.cat((dy0, dy1, dy2, dy3), dim=-1).transpose(0, 1)
            dx = merged.index_select(0, inv)
        return dx, None, None, None


class FusedPermuteAndA2ACp2Hp(torch.autograd.Function):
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
            send = pack_runs_to_a2a_triton(x, a2a_runs, cp_size)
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
            grad_x = unpack_a2a_to_runs_triton(grad_send, ctx.a2a_runs, cp_size, orig_shape)
        else:
            num_rows = grad_send.shape[0] // cp_size
            grad_perm = torch.cat(torch.split(grad_send, num_rows, dim=0), dim=-1).reshape(orig_shape)
            grad_x = grad_perm.index_select(-1, inverse)
        return grad_x, None, None, None, None, None


class FusedA2AHp2CpAndUnpack(torch.autograd.Function):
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
            return cp_blocks_to_last_dim_triton(recv, cp_size, (s_out, b_in, h_out))
        num_rows = recv.shape[0] // cp_size
        return torch.cat(torch.split(recv, num_rows, dim=0), dim=-1).reshape(s_out, b_in, h_out)

    @staticmethod
    def backward(ctx, grad_output):
        cp_size = ctx.cp_size
        cp_group = ctx.cp_group
        in_shape = ctx.in_shape

        if grad_output.is_cuda:
            grad_recv = last_dim_to_cp_blocks_triton(grad_output, cp_size)
        else:
            h_in = in_shape[-1]
            g2 = grad_output.reshape(-1, h_in * cp_size)
            grad_recv = torch.cat(torch.split(g2, h_in, dim=1), dim=0).contiguous()

        grad_send = torch.empty_like(grad_recv)
        dist.all_to_all_single(grad_send, grad_recv, group=cp_group)
        return grad_send.reshape(in_shape), None, None


class PermuteAlongDim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, perm, inverse, dim):
        ctx.dim = dim
        ctx.save_for_backward(inverse)
        if x.is_cuda and (dim == 0 or dim == -x.ndim):
            return permute_dim0_triton(x, perm)
        return x.index_select(dim, perm)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        if grad.is_cuda and (ctx.dim == 0 or ctx.dim == -grad.ndim):
            return permute_dim0_triton(grad, inverse), None, None, None
        return grad.index_select(ctx.dim, inverse), None, None, None
