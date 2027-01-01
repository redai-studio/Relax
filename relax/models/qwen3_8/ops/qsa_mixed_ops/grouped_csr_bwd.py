# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Atomic-free KV-tile CSR backward for grouped sparse GQA.

Eliminates the global FP32 ``tl.atomic_add`` contention in ``grouped._backward``
by splitting backward into:
1. A host-sync-free two-pass Triton CSR builder that maps token-level
   ``indices[T_q, S]`` into 32-token KV tiles ``(tile_offsets, entry_query,
   entry_mask)`` using a Blelloch segmented-OR scan over tile runs.
2. A query-parallel ``_dq_backward_kernel`` that computes ``dQ`` and per-head
   ``delta = sum(dO * O)`` with zero atomics.
3. A KV-tile-parallel ``_dkv_backward_kernel`` that keeps ``K, V, dK, dV``
   resident per 32-token KV tile, batches ``BQ`` queries into 32- or 64-row MMA
   tiles, writes directly via ``tl.store`` for normal tiles, and uses bounded
   Split-Q only for hot sink tiles exceeding ``split_threshold`` queries.
   Optional query windows build separate CSR ranges for locality, accumulating
   each window into the same FP32 dK/dV with atomics.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import torch

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

TILE_KV = 32
_CSR_SCAN_BK = 128
_CSR_BWD_LOGGED = False


class TokenKVTileCSR(NamedTuple):
    """32-token KV-tile inverted CSR built from token-level ``indices[T_q,
    S]``."""

    tile_offsets: torch.Tensor  # [n_tiles + 1] int64
    entry_query: torch.Tensor  # [E_cap] int32
    entry_mask: torch.Tensor  # [E_cap] int32 (bit r -> token tile*32 + r)
    n_tiles: int


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def _dkv_tile_geometry(group_size: int) -> tuple[int, int, bool]:
    """Choose ``(bq_entries, bm_rows, exact_group)`` for
    ``_dkv_backward_kernel``.

    Targeting ``BM=32`` (with 4 warps) keeps the Hopper/Ampere register file
    spill-free (``<=254`` regs, ``~68 KB`` smem) while still issuing full
    32-row MMA tiles across GQA groups.
    """
    if group_size <= 32 and 32 % group_size == 0:
        return 32 // group_size, 32, True
    if group_size <= 64 and 64 % group_size == 0:
        return 64 // group_size, 64, True
    bm = 16
    while bm < group_size:
        bm <<= 1
    return 1, bm, False


def build_token_kv_tile_csr_torch(
    indices: torch.Tensor,
    num_kv_tokens: int,
) -> TokenKVTileCSR:
    """Pure-PyTorch reference matching the Triton Blelloch segmented-OR CSR
    builder.

    Preserves exact chunk-boundary run coalescing semantics for both sorted and
    unsorted ``indices[T_q, S]`` with ``-1`` padding.
    """
    t_q, s = indices.shape
    device = indices.device
    n_tiles = max(1, (num_kv_tokens + TILE_KV - 1) // TILE_KV)
    if t_q == 0 or s == 0:
        return TokenKVTileCSR(
            tile_offsets=torch.zeros(n_tiles + 1, dtype=torch.int64, device=device),
            entry_query=torch.empty(0, dtype=torch.int32, device=device),
            entry_mask=torch.empty(0, dtype=torch.int32, device=device),
            n_tiles=n_tiles,
        )

    idx_cpu = indices.detach().to(device="cpu", dtype=torch.int64).tolist()
    per_tile: list[list[tuple[int, int]]] = [[] for _ in range(n_tiles)]
    for q_row, row_vals in enumerate(idx_cpu):
        cur_tile = -1
        cur_mask = 0
        for tok in row_vals:
            if tok < 0 or tok >= num_kv_tokens:
                if cur_tile >= 0:
                    per_tile[cur_tile].append((q_row, cur_mask))
                    cur_tile = -1
                    cur_mask = 0
                continue
            tile = tok >> 5
            bit = 1 << (tok & 31)
            if tile == cur_tile:
                cur_mask |= bit
            else:
                if cur_tile >= 0:
                    per_tile[cur_tile].append((q_row, cur_mask))
                cur_tile = tile
                cur_mask = bit
        if cur_tile >= 0:
            per_tile[cur_tile].append((q_row, cur_mask))

    offsets = [0] * (n_tiles + 1)
    flat_q: list[int] = []
    flat_m: list[int] = []
    for tile_id, entries in enumerate(per_tile):
        offsets[tile_id + 1] = offsets[tile_id] + len(entries)
        for q_row, mask_u32 in entries:
            flat_q.append(q_row)
            # Reinterpret unsigned 32-bit pattern as signed int32.
            flat_m.append(mask_u32 - (1 << 32) if mask_u32 >= (1 << 31) else mask_u32)

    return TokenKVTileCSR(
        tile_offsets=torch.tensor(offsets, dtype=torch.int64, device=device),
        entry_query=torch.tensor(flat_q, dtype=torch.int32, device=device),
        entry_mask=torch.tensor(flat_m, dtype=torch.int32, device=device),
        n_tiles=n_tiles,
    )


@lru_cache(maxsize=1)
def _load_triton_kernels():
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _seg_or_combine(f1, m1, f2, m2):
        # Standard associative Blelloch segmented-OR combine.
        return f1 | f2, tl.where(f2, m2, m1 | m2)

    @triton.jit
    def _csr_build_pass_kernel(
        INDICES,
        TILE_COUNTS,
        WRITE_PTRS,
        ENTRY_QUERY,
        ENTRY_MASK,
        S,
        T_KV,
        BK: tl.constexpr,
        IS_SCATTER: tl.constexpr,
        PACKED: tl.constexpr,
        QUERY_WINDOW: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_i32 = row.to(tl.int32)
        row_base = row * S
        ar = tl.arange(0, BK)
        is_first = ar == 0
        is_last = ar == (BK - 1)

        carry_tile = tl.full((), -1, tl.int32)
        carry_mask = tl.zeros((), tl.int32)

        n_chunks = tl.cdiv(S, BK)
        for chunk_id in range(n_chunks):
            offs = chunk_id * BK + ar
            in_row = offs < S

            idx_cur = tl.load(INDICES + row_base + offs, mask=in_row, other=-1).to(tl.int32)
            valid = in_row & (idx_cur >= 0) & (idx_cur < T_KV)
            tile_cur = tl.where(valid, idx_cur >> 5, -1)

            prev_offs = offs - 1
            has_prev = in_row & (prev_offs >= 0)
            idx_prev = tl.load(INDICES + row_base + prev_offs, mask=has_prev, other=-1).to(tl.int32)
            valid_prev = has_prev & (idx_prev >= 0) & (idx_prev < T_KV)
            tile_prev = tl.where(valid_prev, idx_prev >> 5, -1)

            next_offs = offs + 1
            has_next = next_offs < S
            idx_next = tl.load(INDICES + row_base + next_offs, mask=has_next, other=-1).to(tl.int32)
            valid_next = has_next & (idx_next >= 0) & (idx_next < T_KV)
            tile_next = tl.where(valid_next, idx_next >> 5, -1)

            bit_u32 = tl.full((BK,), 1, tl.uint32) << (idx_cur & 31).to(tl.uint32)
            bit = tl.where(valid, bit_u32.to(tl.int32, bitcast=True), 0)
            same_prev = tile_cur == tile_prev
            same_next = tile_cur == tile_next
            if PACKED:
                # The bitmap recovers slot order only within ascending runs.
                same_prev &= idx_prev < idx_cur
                same_next &= idx_cur < idx_next
            merge_carry = is_first & valid & same_prev & (tile_cur == carry_tile)
            bit_in = tl.where(merge_carry, bit | carry_mask, bit)
            is_head = is_first | ~same_prev

            _, scan_mask = tl.associative_scan((is_head, bit_in), axis=0, combine_fn=_seg_or_combine)

            is_tail = valid & ~same_next
            safe_tile = tl.where(is_tail, tile_cur, 0).to(tl.int64)
            if QUERY_WINDOW:
                safe_tile += (row // QUERY_WINDOW) * tl.cdiv(T_KV, 32)
            if IS_SCATTER:
                ones_i64 = tl.full((BK,), 1, tl.int64)
                pos = tl.atomic_add(WRITE_PTRS + safe_tile, ones_i64, mask=is_tail, sem="relaxed")
                # Reuse the query field for the flat slot of the last token in this run.
                entry = (row_base + offs).to(tl.int32) if PACKED else row_i32
                tl.store(ENTRY_QUERY + pos, entry, mask=is_tail)
                tl.store(ENTRY_MASK + pos, scan_mask, mask=is_tail)
            else:
                tl.atomic_add(TILE_COUNTS + safe_tile, 1, mask=is_tail, sem="relaxed")

            # Propagate an unfinished run across the chunk boundary.
            carry_tile = tl.sum(tl.where(is_last, tile_cur, 0), axis=0)
            carry_mask = tl.sum(tl.where(is_last, scan_mask, 0), axis=0)

    @triton.jit
    def _dq_backward_kernel(
        Q,
        K,
        V,
        I,
        O,
        L,
        DO,
        DQ,
        DELTA,
        PACK,
        HQ: tl.constexpr,
        HK: tl.constexpr,
        D: tl.constexpr,
        S: tl.constexpr,
        G: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        SCALE: tl.constexpr,
        BF16_PRODUCTS: tl.constexpr,
        OFFSET_DTYPE: tl.constexpr,
    ):
        t = tl.program_id(0).to(OFFSET_DTYPE)
        kh = tl.program_id(1).to(OFFSET_DTYPE)
        h = tl.arange(0, BH)
        d = tl.arange(0, D)
        b = tl.arange(0, BK)

        qptr = (t * HQ + kh * G + h[:, None]) * D + d[None, :]
        q = tl.load(Q + qptr, h[:, None] < G, other=0)
        do = tl.load(DO + qptr, h[:, None] < G, other=0)
        out = tl.load(O + qptr, h[:, None] < G, other=0)
        lse = tl.load(L + t * HQ + kh * G + h, h < G, other=-float("inf"))
        delta = tl.sum(do.to(tl.float32) * out, 1)
        if PACK is None:
            tl.store(DELTA + t * HQ + kh * G + h, delta, h < G)

        dq = tl.zeros((BH, D), tl.float32)
        safe_lse = tl.where(lse == -float("inf"), 0.0, lse)
        for start in range(tl.cdiv(S, BK)):
            offset = start * BK + b
            ids = tl.load(I + t * S + offset, offset < S, other=-1).to(OFFSET_DTYPE)
            valid = ids >= 0
            ptr = (tl.maximum(ids, 0)[:, None] * HK + kh) * D + d[None, :]
            k = tl.load(K + ptr, valid[:, None], other=0)
            v = tl.load(V + ptr, valid[:, None], other=0)
            scores = tl.dot(q, tl.trans(k)) * SCALE
            p = tl.exp(scores - safe_lse[:, None])
            p = tl.where(valid[None, :] & (h[:, None] < G) & (lse[:, None] != -float("inf")), p, 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None]) * SCALE
            if BF16_PRODUCTS:
                ds_bf16 = ds.to(k.dtype)
                dq += tl.dot(ds_bf16, k)
                if PACK is not None:
                    hi = ds_bf16.to(tl.uint16, bitcast=True).to(tl.uint32)
                    lo = p.to(k.dtype).to(tl.uint16, bitcast=True).to(tl.uint32)
                    pair = (hi << 16) | lo
                    dest = (t * S + offset[None, :]) * HQ + kh * G + h[:, None]
                    tl.store(PACK + dest, pair.to(tl.int32, bitcast=True), (offset[None, :] < S) & (h[:, None] < G))
            else:
                dq += tl.dot(ds, k.to(tl.float32), input_precision="tf32x3")
        tl.store(DQ + qptr, dq, h[:, None] < G)

    @triton.jit
    def _dkv_backward_kernel(
        Q,
        K,
        V,
        L,
        DO,
        DELTA,
        TILE_OFFSETS,
        ENTRY_QUERY,
        ENTRY_MASK,
        DK,
        DV,
        PACK,
        S: tl.constexpr,
        T_KV,
        SPLIT_THRESHOLD,
        NUM_SPLITS,
        HQ: tl.constexpr,
        HK: tl.constexpr,
        D: tl.constexpr,
        G: tl.constexpr,
        BQ: tl.constexpr,
        BM: tl.constexpr,
        EXACT_G: tl.constexpr,
        WINDOWED: tl.constexpr,
        SCALE: tl.constexpr,
        BF16_PRODUCTS: tl.constexpr,
    ):
        tile_id = tl.program_id(0).to(tl.int64)
        kh = tl.program_id(1).to(tl.int64)
        split_id = tl.program_id(2).to(tl.int64)

        t_start = tl.load(TILE_OFFSETS + tile_id)
        t_end = tl.load(TILE_OFFSETS + tile_id + 1)
        total_q = t_end - t_start
        if total_q <= 0:
            return

        use_split = total_q > SPLIT_THRESHOLD
        if use_split:
            chunk = tl.cdiv(total_q, NUM_SPLITS)
            q_start = t_start + split_id * chunk
            q_end = tl.minimum(q_start + chunk, t_end)
            if q_start >= q_end:
                return
        else:
            if split_id != 0:
                return
            q_start = t_start
            q_end = t_end

        kv_local = tl.arange(0, 32)
        kv_bits = kv_local.to(tl.uint32)
        # All query windows contribute to the same KV gradient tiles.
        if WINDOWED:
            tile_id = tile_id % tl.cdiv(T_KV, 32)
        kv_idx = tile_id * 32 + kv_local.to(tl.int64)
        kv_valid = kv_idx < T_KV
        d = tl.arange(0, D)

        kv_ptr = (kv_idx[:, None] * HK + kh) * D + d[None, :]
        if PACK is None:
            k_tile = tl.load(K + kv_ptr, mask=kv_valid[:, None], other=0)
            v_tile = tl.load(V + kv_ptr, mask=kv_valid[:, None], other=0)

        dk_acc = tl.zeros((32, D), dtype=tl.float32)
        dv_acc = tl.zeros((32, D), dtype=tl.float32)

        m = tl.arange(0, BM)
        if EXACT_G:
            e_local = (m // G).to(tl.int64)
            h_local = (m % G).to(tl.int64)
            h_valid = m < BM
        else:
            e_local = tl.zeros((BM,), dtype=tl.int64)
            h_local = m.to(tl.int64)
            h_valid = m < G

        q_head = kh * G + h_local
        n_steps = tl.cdiv((q_end - q_start).to(tl.int32), BQ)
        for step in range(n_steps):
            e_idx = q_start + step.to(tl.int64) * BQ + e_local
            row_valid = (e_idx < q_end) & h_valid
            entry = tl.load(ENTRY_QUERY + e_idx, mask=row_valid, other=0).to(tl.int64)
            q_id = entry // S if PACK is not None else entry
            mask_i32 = tl.load(ENTRY_MASK + e_idx, mask=row_valid, other=0)
            mask_u32 = mask_i32.to(tl.uint32, bitcast=True)

            active = row_valid[:, None] & kv_valid[None, :] & (((mask_u32[:, None] >> kv_bits[None, :]) & 1) != 0)
            q_ptr = (q_id[:, None] * HQ + q_head[:, None]) * D + d[None, :]
            q_blk = tl.load(Q + q_ptr, mask=row_valid[:, None], other=0)
            do_blk = tl.load(DO + q_ptr, mask=row_valid[:, None], other=0)
            if PACK is not None:
                # Count selected tokens after each bit to recover its slot from the run's last slot.
                suffix = mask_u32[:, None] & (tl.full((), 0xFFFFFFFE, tl.uint32) << kv_bits[None, :])
                slot = entry[:, None] - libdevice.popc(suffix.to(tl.int32))
                pair = tl.load(PACK + slot * HQ + q_head[:, None], active, other=0).to(tl.uint32, bitcast=True)
                ds = (pair >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
                p = pair.to(tl.uint16).to(tl.bfloat16, bitcast=True)
            else:
                lse_blk = tl.load(L + q_id * HQ + q_head, mask=row_valid, other=-float("inf"))
                delta_blk = tl.load(DELTA + q_id * HQ + q_head, mask=row_valid, other=0.0)

                scores = tl.dot(q_blk, tl.trans(k_tile)) * SCALE
                safe_lse = tl.where(lse_blk == -float("inf"), 0.0, lse_blk)
                p = tl.exp(scores - safe_lse[:, None])
                p = tl.where(active & (lse_blk[:, None] != -float("inf")), p, 0.0)
                dp = tl.dot(do_blk, tl.trans(v_tile))
                ds = tl.where(active & (lse_blk[:, None] != -float("inf")), p * (dp - delta_blk[:, None]) * SCALE, 0.0)
            if BF16_PRODUCTS:
                dk_acc += tl.dot(tl.trans(ds.to(q_blk.dtype)), q_blk)
                dv_acc += tl.dot(tl.trans(p.to(do_blk.dtype)), do_blk)
            else:
                dk_acc += tl.dot(tl.trans(ds), q_blk.to(tl.float32), input_precision="tf32x3")
                dv_acc += tl.dot(tl.trans(p), do_blk.to(tl.float32), input_precision="tf32x3")

        if use_split | WINDOWED:
            tl.atomic_add(DK + kv_ptr, dk_acc, mask=kv_valid[:, None], sem="relaxed")
            tl.atomic_add(DV + kv_ptr, dv_acc, mask=kv_valid[:, None], sem="relaxed")
        else:
            tl.store(DK + kv_ptr, dk_acc, mask=kv_valid[:, None])
            tl.store(DV + kv_ptr, dv_acc, mask=kv_valid[:, None])

    return _csr_build_pass_kernel, _dq_backward_kernel, _dkv_backward_kernel


def build_token_kv_tile_csr(indices: torch.Tensor, num_kv_tokens: int) -> TokenKVTileCSR:
    """Build 32-token KV-tile inverted CSR (host-sync-free on CUDA).

    Each row of ``indices`` must not contain duplicate valid token IDs:
    contiguous same-tile runs are coalesced with bitwise OR, whereas forward
    and ``_dq_backward_kernel`` accumulate per slot. To avoid a host sync,
    ``entry_query`` and ``entry_mask`` are allocated at worst-case capacity
    ``t_q * s`` (~513 MiB at ``32768 x 2051``; ~4 GiB at ``262144 x 2051``).
    """
    if not indices.is_cuda or not _triton_available():
        return build_token_kv_tile_csr_torch(indices, num_kv_tokens)

    return _build_csr_cuda(indices, num_kv_tokens, packed=False)


def _build_csr_cuda(
    indices: torch.Tensor, num_kv_tokens: int, *, packed: bool, query_window: int = 0
) -> TokenKVTileCSR:
    t_q, s = indices.shape
    device = indices.device
    n_tiles = max(1, (num_kv_tokens + TILE_KV - 1) // TILE_KV)
    if query_window:
        n_tiles *= (t_q + query_window - 1) // query_window
    if t_q == 0 or s == 0:
        return TokenKVTileCSR(
            tile_offsets=torch.zeros(n_tiles + 1, dtype=torch.int64, device=device),
            entry_query=torch.empty(0, dtype=torch.int32, device=device),
            entry_mask=torch.empty(0, dtype=torch.int32, device=device),
            n_tiles=n_tiles,
        )

    csr_pass_kernel, _, _ = _load_triton_kernels()
    idx_2d = indices.contiguous()
    tile_counts = torch.zeros(n_tiles, dtype=torch.int32, device=device)
    dummy_i64 = tile_counts  # Unused when IS_SCATTER=False
    dummy_i32 = tile_counts

    csr_pass_kernel[(t_q,)](
        idx_2d,
        tile_counts,
        dummy_i64,
        dummy_i32,
        dummy_i32,
        s,
        num_kv_tokens,
        BK=_CSR_SCAN_BK,
        IS_SCATTER=False,
        PACKED=packed,
        QUERY_WINDOW=query_window,
        num_warps=4,
    )

    tile_offsets = torch.empty(n_tiles + 1, dtype=torch.int64, device=device)
    tile_offsets[0] = 0
    torch.cumsum(tile_counts.to(torch.int64), dim=0, out=tile_offsets[1:])

    write_ptrs = tile_offsets[:-1].clone()
    e_cap = t_q * s
    entry_query = torch.empty(e_cap, dtype=torch.int32, device=device)
    entry_mask = torch.empty(e_cap, dtype=torch.int32, device=device)

    csr_pass_kernel[(t_q,)](
        idx_2d,
        tile_counts,
        write_ptrs,
        entry_query,
        entry_mask,
        s,
        num_kv_tokens,
        BK=_CSR_SCAN_BK,
        IS_SCATTER=True,
        PACKED=packed,
        QUERY_WINDOW=query_window,
        num_warps=4,
    )
    return TokenKVTileCSR(
        tile_offsets=tile_offsets,
        entry_query=entry_query,
        entry_mask=entry_mask,
        n_tiles=n_tiles,
    )


def csr_grouped_backward_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad: torch.Tensor,
    scale: float,
    *,
    split_threshold: int = 1024,
    num_splits: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference exercising the exact CSR + split dQ/dKV
    dataflow."""
    t_q, hq, d = q.shape
    t_kv, hk, _ = k.shape
    g = hq // hk
    device = q.device

    qf = q.float()
    kf = k.float()
    vf = v.float()
    of = out.float()
    dof = grad.float()
    lsef = lse.float()
    delta = (dof * of).sum(dim=-1)  # [T_q, HQ]

    # 1. Query-parallel dQ (zero atomics).
    dq = torch.zeros((t_q, hq, d), dtype=torch.float32, device=device)
    for t in range(t_q):
        ids = indices[t].long()
        valid = (ids >= 0) & (ids < t_kv)
        valid_ids = ids[valid]
        if valid_ids.numel() == 0:
            continue
        for kh in range(hk):
            q_g = qf[t, kh * g : (kh + 1) * g]  # [G, D]
            do_g = dof[t, kh * g : (kh + 1) * g]
            lse_g = lsef[t, kh * g : (kh + 1) * g]
            del_g = delta[t, kh * g : (kh + 1) * g]
            k_sel = kf[valid_ids, kh]  # [M, D]
            v_sel = vf[valid_ids, kh]
            scores = (q_g @ k_sel.T) * scale
            safe_lse = torch.where(lse_g == float("-inf"), torch.zeros_like(lse_g), lse_g)
            p = torch.where(
                lse_g[:, None] == float("-inf"), torch.zeros_like(scores), torch.exp(scores - safe_lse[:, None])
            )
            dp = do_g @ v_sel.T
            ds = p * (dp - del_g[:, None]) * scale
            dq[t, kh * g : (kh + 1) * g] = ds @ k_sel

    # 2. KV-tile CSR dK / dV (mirrors normal + split paths).
    csr = build_token_kv_tile_csr_torch(indices, t_kv)
    dk = torch.zeros((t_kv, hk, d), dtype=torch.float32, device=device)
    dv = torch.zeros((t_kv, hk, d), dtype=torch.float32, device=device)
    offsets = csr.tile_offsets.tolist()
    e_queries = csr.entry_query.tolist()
    e_masks = csr.entry_mask.tolist()

    effective_splits = max(1, int(num_splits))
    effective_threshold = max(1, int(split_threshold))
    for tile_id in range(csr.n_tiles):
        t_start, t_end = offsets[tile_id], offsets[tile_id + 1]
        total_q = t_end - t_start
        if total_q <= 0:
            continue
        kv_lo = tile_id * TILE_KV
        kv_hi = min(kv_lo + TILE_KV, t_kv)
        tile_len = kv_hi - kv_lo
        if total_q > effective_threshold:
            chunk = (total_q + effective_splits - 1) // effective_splits
            ranges = [
                (t_start + sp * chunk, min(t_start + (sp + 1) * chunk, t_end))
                for sp in range(effective_splits)
                if t_start + sp * chunk < t_end
            ]
        else:
            ranges = [(t_start, t_end)]

        for kh in range(hk):
            k_tile = kf[kv_lo:kv_hi, kh]  # [tile_len, D]
            v_tile = vf[kv_lo:kv_hi, kh]
            for r_start, r_end in ranges:
                dk_part = torch.zeros((tile_len, d), dtype=torch.float32, device=device)
                dv_part = torch.zeros((tile_len, d), dtype=torch.float32, device=device)
                for e_idx in range(r_start, r_end):
                    q_id = e_queries[e_idx]
                    mask_u32 = e_masks[e_idx] & 0xFFFFFFFF
                    bit_vec = torch.tensor(
                        [((mask_u32 >> r) & 1) != 0 for r in range(tile_len)],
                        dtype=torch.bool,
                        device=device,
                    )
                    q_g = qf[q_id, kh * g : (kh + 1) * g]
                    do_g = dof[q_id, kh * g : (kh + 1) * g]
                    lse_g = lsef[q_id, kh * g : (kh + 1) * g]
                    del_g = delta[q_id, kh * g : (kh + 1) * g]
                    scores = (q_g @ k_tile.T) * scale
                    safe_lse = torch.where(lse_g == float("-inf"), torch.zeros_like(lse_g), lse_g)
                    active_mask = bit_vec[None, :] & (lse_g[:, None] != float("-inf"))
                    p = torch.where(
                        active_mask,
                        torch.exp(scores - safe_lse[:, None]),
                        torch.zeros_like(scores),
                    )
                    dp = do_g @ v_tile.T
                    ds = torch.where(active_mask, p * (dp - del_g[:, None]) * scale, torch.zeros_like(dp))
                    dk_part += ds.T @ q_g
                    dv_part += p.T @ do_g
                dk[kv_lo:kv_hi, kh] += dk_part
                dv[kv_lo:kv_hi, kh] += dv_part

    return dq, dk, dv


def csr_grouped_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad: torch.Tensor,
    *,
    scale: float,
    bf16_products: bool,
    dq_block_k: int = 64,
    dq_num_warps: int = 4,
    dq_num_stages: int = 1,
    split_threshold: int = 1024,
    num_splits: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run atomic-free KV-tile CSR backward returning FP32 ``(dq, dk, dv)``."""
    global _CSR_BWD_LOGGED
    if not _CSR_BWD_LOGGED:
        _CSR_BWD_LOGGED = True
        logger.info(
            "Grouped QSA CSR atomic-free backward enabled (RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD=1, "
            "split_threshold=%d, num_splits=%d).",
            split_threshold,
            num_splits,
        )

    if not q.is_cuda or not _triton_available():
        return csr_grouped_backward_torch(
            q,
            k,
            v,
            indices,
            out,
            lse,
            grad,
            scale,
            split_threshold=split_threshold,
            num_splits=num_splits,
        )

    t_q, hq, d = q.shape
    t_kv, hk, _ = k.shape
    s = indices.shape[1]
    if t_q == 0 or t_kv == 0 or s == 0:
        return (
            torch.zeros_like(q, dtype=torch.float32),
            torch.zeros_like(k, dtype=torch.float32),
            torch.zeros_like(v, dtype=torch.float32),
        )

    import triton
    import triton.language as tl

    _, dq_kernel, dkv_kernel = _load_triton_kernels()
    g = hq // hk
    bh = max(16, triton.next_power_of_2(g))

    dq = torch.empty_like(q, dtype=torch.float32)
    # One int32 per (query, route slot, head). CSR stores the flat route slot in a signed int32.
    reuse = bf16_products and Envs.RELAX_QWEN38_QSA_GROUPED_REUSE_PDS and indices.numel() <= 2**31
    packed = torch.empty((t_q, s, hq), dtype=torch.int32, device=q.device) if reuse else None
    delta = None if reuse else torch.empty((t_q, hq), dtype=torch.float32, device=q.device)
    grad_c = grad.contiguous()

    # Element offsets, not byte offsets. Packed slots cover the route array and all heads.
    max_elements = max(q.numel(), k.numel(), packed.numel() if reuse else indices.numel())
    dq_kernel[(t_q, hk)](
        q,
        k,
        v,
        indices,
        out,
        lse,
        grad_c,
        dq,
        delta,
        packed,
        HQ=hq,
        HK=hk,
        D=d,
        S=s,
        G=g,
        BH=bh,
        BK=dq_block_k,
        SCALE=scale,
        BF16_PRODUCTS=bf16_products,
        OFFSET_DTYPE=tl.int32 if max_elements <= 2**31 else tl.int64,
        num_warps=dq_num_warps,
        num_stages=dq_num_stages,
    )

    window = Envs.RELAX_QWEN38_QSA_GROUPED_CSR_QUERY_WINDOW
    window = window if 0 < window < t_q else 0
    csr = _build_csr_cuda(indices, t_kv, packed=reuse, query_window=window)
    dk = torch.zeros_like(k, dtype=torch.float32)
    dv = torch.zeros_like(v, dtype=torch.float32)

    bq, bm, exact_g = _dkv_tile_geometry(g)
    effective_splits = max(1, int(num_splits))
    effective_threshold = max(1, int(split_threshold))
    dkv_warps = 8 if bm >= 64 else 4

    dkv_kernel[(csr.n_tiles, hk, effective_splits)](
        q,
        k,
        v,
        lse,
        grad_c,
        delta,
        csr.tile_offsets,
        csr.entry_query,
        csr.entry_mask,
        dk,
        dv,
        packed,
        s,
        t_kv,
        effective_threshold,
        effective_splits,
        HQ=hq,
        HK=hk,
        D=d,
        G=g,
        BQ=bq,
        BM=bm,
        EXACT_G=exact_g,
        WINDOWED=bool(window),
        SCALE=scale,
        BF16_PRODUCTS=bf16_products,
        num_warps=dkv_warps,
        num_stages=2 if bf16_products else 1,
    )
    return dq, dk, dv
