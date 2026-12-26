# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Optional SM10x kernels from the pinned Relax FA4 image."""

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from _relax_fa4_pr2968.cute import utils
from _relax_fa4_pr2968.cute.block_sparsity import BlockSparseTensorsTorch
from _relax_fa4_pr2968.cute.interface import _flash_attn_bwd, _flash_attn_fwd


@cute.jit
def _selected(batch, head, query, key, info, aux):
    i = utils.ssa_to_scalar(query)
    j = utils.ssa_to_scalar(key)
    return utils.scalar_to_ssa((i >= j) & (aux[0][i, j // 4] != 0), cutlass.Boolean)


@cute.jit
def _selected_word(batch, head, query, key, info, aux):
    i = utils.ssa_to_scalar(query)
    j = utils.ssa_to_scalar(key)
    return utils.scalar_to_ssa(cutlass.Uint32(aux[0][i, j // 32]), cutlass.Uint32)


_selected_word.__vec_size__ = 32


@triton.jit
def _pack_selection(X, Y, N, STRIDE):
    i = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * 128 + tl.arange(0, 128)
    g = tl.arange(0, 8)
    bits = tl.load(X + i * STRIDE + j[:, None] * 8 + g[None, :], j[:, None] * 32 < N, 0).to(tl.int32)
    # Each selected group enables four keys. Clip both the diagonal word
    # and any later words in the same causal tile.
    packed = tl.sum((bits * 15) << (g[None, :] * 4), 1)
    ones = tl.full((), -1, tl.int32).to(tl.uint32)
    diagonal = ones >> (31 - i % 32).to(tl.uint32)
    causal = tl.where(j == i // 32, diagonal, ones)
    tl.store(Y + i * (N // 32) + j, tl.where(j <= i // 32, packed & causal, 0), j * 32 < N)


def _causal_blocks(length: int, device: torch.device, backward: bool) -> BlockSparseTensorsTorch:
    """Visit only causal tiles. Every tile still applies the exact group mask.

    Forward lists KV blocks 0..i per query block. Backward transposes this
    traversal, visiting query blocks i..last per KV block.
    """
    n = (length + 127) // 128
    rows = torch.arange(n, device=device, dtype=torch.int32)
    if backward:
        counts = n - rows
        cols = (rows[:, None] + rows[None, :]) % n
    else:
        counts = rows + 1
        cols = rows[None, :].expand(n, n).contiguous()
    # The pinned kernel also expects storage for the empty unmasked list.
    counts = counts[None, None]
    cols = cols[None, None]
    return BlockSparseTensorsTorch(counts, cols, torch.zeros_like(counts), cols, block_size=(128, 128))


def _options(mask, cu_q, cu_k, longest, window, backward):
    if mask is not None:
        n = len(mask)
        select, aux = _selected, mask.view(torch.uint8)
        if not backward and n % 32 == 0 and mask.stride(1) == 1:
            select = _selected_word
            aux = mask.new_empty((n, n // 32), dtype=torch.int32)
            _pack_selection[(n, triton.cdiv(n, 4096))](mask, aux, n, mask.stride(0))
        return dict(
            mask_mod=select,
            aux_tensors=[aux],
            block_sparse_tensors=_causal_blocks(len(mask), mask.device, backward),
        )
    return dict(
        causal=True,
        window_size_left=None if window is None else window - 1,
        window_size_right=None if window is None else 0,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=longest,
        max_seqlen_k=longest,
    )


class Flash4(torch.autograd.Function):
    """Document-local R4 selection or packed varlen attention with native
    sinks."""

    @staticmethod
    def forward(ctx, q, k, v, sink, cu, longest, window, mask, cache, doc):
        cu_q, cu_k = cu if isinstance(cu, tuple) else (cu, cu)
        key = ("fa4", doc)
        if mask is not None:
            q, k, v = q[None], k[None], v[None]
        if cache is not None and key in cache:
            out, lse = cache.pop(key)
        else:
            out, lse, *_ = _flash_attn_fwd(
                q, k, v, learnable_sink=sink, return_lse=True, **_options(mask, cu_q, cu_k, longest, window, False)
            )
            if cache is not None:
                cache[key] = out, lse
        ctx.save_for_backward(q, k, v, sink, out, lse, mask, cu_q, cu_k)
        ctx.longest, ctx.window = longest, window
        return out[0] if mask is not None else out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, sink, out, lse, mask, cu_q, cu_k = ctx.saved_tensors
        dq, dk, dv, ds = _flash_attn_bwd(
            q,
            k,
            v,
            out,
            grad.contiguous().view_as(out),
            lse,
            learnable_sink=sink,
            **_options(mask, cu_q, cu_k, ctx.longest, ctx.window, True),
        )
        if mask is not None:
            dq, dk, dv = dq[0], dk[0], dv[0]
        return dq, dk, dv, ds, None, None, None, None, None, None
