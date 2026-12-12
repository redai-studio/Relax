# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""QSA sparse GQA attention on Blackwell (SM100): host wrappers and autograd.

:func:`qsa_sparse_attention` is the attention entry point of :class:`QSASelfAttention`. It
builds the sparse-attention metadata of :mod:`triton_qsa` (query-tile supersets, KV-tile query
CSR) and runs the forward, dq and dk/dv CuTe DSL kernels of :mod:`cute_qsa_attn_kernels`. The
LSE is kept in the log2 domain; the dq kernel also emits ``delta = rowsum(o * do)`` for dk/dv;
dk/dv are fp32 split partials summed in a fixed order (deterministic, no atomics).

Compilation: one compiled kernel per (kernel, dtype, head dim, GQA group, tile) key; every
sequence-dependent size (``B``, ``TQ``, ``TK``, the entry count) is a runtime argument, so the
static-shape proxy never recompiles in steady state. Run one eager step before CUDA-graph
capture so that compilation happens outside the capture. ``cutlass`` is imported on first use.

Supported inputs (validated once when a QSA layer is built, see ``qsa.py``): an SM100-class GPU,
bf16 / fp16, head dim 128 / 256, and a GQA group of at most 128 query heads per KV head.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from relax.models.qwen3_8.ops.qsa_cute import triton_qsa as tq
from relax.models.qwen3_8.ops.qsa_cute.profiling import profile_range
from relax.utils.env import Envs


# Gathered KV rows per forward step (16 union entries of 4-token blocks).
FWD_N_BLOCK = 128
# KV-tile size of the dk/dv kernel (64 KV rows = 16 selection blocks).
DKV_TILE_BLOCKS = 16

_COMPILED = {}


def _cutlass_dtype(dtype):
    import cutlass

    return {
        torch.bfloat16: cutlass.BFloat16,
        torch.float16: cutlass.Float16,
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
    }[dtype]


def cute_tile_queries(num_q_heads: int, num_kv_heads: int) -> int:
    """Queries per forward/dq tile: ``BQ * G`` rows fit the 128-row MMA tile."""
    group = num_q_heads // num_kv_heads
    # Small groups use the fused metadata builder's byte membership masks.
    return 8 if group <= 4 else max(1, 128 // group)


def _fake(dtype, ndim: int, last: Optional[int] = None, div: int = 1, align: int = 4):
    import cutlass.cute as cute

    shape = tuple((last if (i == ndim - 1 and last is not None) else cute.sym_int()) for i in range(ndim))
    stride = tuple(cute.sym_int64(divisibility=div) if i != ndim - 1 else 1 for i in range(ndim))
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


def _compiled_fwd(dtype: torch.dtype, D: int, G: int, BQ: int):
    key = ("fwd", dtype, D, G, BQ)
    fn = _COMPILED.get(key)
    if fn is None:
        import cutlass
        import cutlass.cute as cute

        from relax.models.qwen3_8.ops.qsa_cute.cute_qsa_attn_kernels import (  # pylint: disable=line-too-long
            QSAFwdSm100,
        )

        cdt = _cutlass_dtype(dtype)
        kernel = QSAFwdSm100(D, G, BQ, n_block=FWD_N_BLOCK)
        args = [
            _fake(cdt, 4, D, 8, 16),  # q
            _fake(cdt, 4, D, 8, 16),  # k
            _fake(cdt, 4, D, 8, 16),  # v
            _fake(cdt, 4, D, 8, 16),  # o
            _fake(cutlass.Float32, 3),  # lse
            _fake(cutlass.Int64, 1, align=8),  # q_pos
            _fake(cutlass.Int64, 1, align=8),  # tile_offsets
            _fake(cutlass.Int32, 1),  # entry_base
            _fake(cutlass.Int32, 1),  # entry_end
            _fake(cutlass.Uint8, 2, BQ, align=1),  # membership [E, BQ]
            cutlass.Float32(1.0),
            cutlass.Int32(1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        ]
        fn = cute.compile(kernel, *args, options="--enable-tvm-ffi")
        _COMPILED[key] = fn
    return fn


def qsa_cute_fwd(q, k, v, q_pos, ss: tq.QSASupersets, scale: float, tile_queries: int):
    """Sparse GQA forward -> ``(o, lse)``; ``lse`` is in the log2 domain."""
    B, TQ, HQ, D = q.shape
    G = HQ // k.shape[2]
    o = torch.empty(B, TQ, HQ, D, dtype=q.dtype, device=q.device)
    lse = torch.empty(B, TQ, HQ, dtype=torch.float32, device=q.device)
    fn = _compiled_fwd(q.dtype, D, G, tile_queries)
    membership = ss.membership
    if membership.shape[0] == 0:
        membership = torch.zeros(1, tile_queries, dtype=torch.uint8, device=q.device)
    fn(
        q,
        k,
        v,
        o,
        lse,
        q_pos,
        ss.tile_offsets,
        ss.entry_base,
        ss.entry_end,
        membership,
        float(scale) * 1.4426950408889634,
        ss.n_tiles,
    )
    return o, lse


def _compiled_dq(dtype: torch.dtype, D: int, G: int, BQ: int):
    key = ("dq", dtype, D, G, BQ)
    fn = _COMPILED.get(key)
    if fn is None:
        import cutlass
        import cutlass.cute as cute

        from relax.models.qwen3_8.ops.qsa_cute.cute_qsa_attn_kernels import (  # pylint: disable=line-too-long
            QSADqSm100,
        )

        cdt = _cutlass_dtype(dtype)
        kernel = QSADqSm100(D, G, BQ)
        bf = lambda: _fake(cdt, 4, D, 8, 16)  # noqa: E731
        args = [
            bf(),  # q
            bf(),  # k
            bf(),  # v
            bf(),  # o
            bf(),  # do
            _fake(cutlass.Float32, 3),  # lse
            _fake(cutlass.Float32, 3),  # delta (out)
            bf(),  # dq (out)
            _fake(cutlass.Int64, 1, align=8),  # q_pos
            _fake(cutlass.Int64, 1, align=8),  # tile_offsets
            _fake(cutlass.Int32, 1),  # entry_base
            _fake(cutlass.Int32, 1),  # entry_end
            _fake(cutlass.Uint8, 2, BQ, align=1),  # membership
            cutlass.Float32(1.0),
            cutlass.Int32(1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        ]
        fn = cute.compile(kernel, *args, options="--enable-tvm-ffi")
        _COMPILED[key] = fn
    return fn


def qsa_cute_dq(q, k, v, o, do, lse, q_pos, ss: tq.QSASupersets, scale: float, tile_queries: int):
    """dq and the fused ``delta = rowsum(o * do)`` (fp32) -> ``(dq, delta)``."""
    B, TQ, HQ, D = q.shape
    G = HQ // k.shape[2]
    dq = torch.empty_like(q)
    delta = torch.empty(B, TQ, HQ, dtype=torch.float32, device=q.device)
    fn = _compiled_dq(q.dtype, D, G, tile_queries)
    membership = ss.membership
    if membership.shape[0] == 0:
        membership = torch.zeros(1, tile_queries, dtype=torch.uint8, device=q.device)
    fn(
        q,
        k,
        v,
        o,
        do,
        lse,
        delta,
        dq,
        q_pos,
        ss.tile_offsets,
        ss.entry_base,
        ss.entry_end,
        membership,
        float(scale),
        ss.n_tiles,
    )
    return dq, delta


def _compiled_dkv(dtype: torch.dtype, D: int, G: int):
    tile_group = Envs.RELAX_QSA_DKV_TILE_GROUP
    double_buffer = Envs.RELAX_QSA_DKV_DOUBLE_BUFFER
    fp8 = dtype == torch.float8_e4m3fn
    tile_blocks = Envs.RELAX_QSA_DKV_TILE_BLOCKS
    key = ("dkv", dtype, D, G, tile_group, double_buffer, tile_blocks)
    fn = _COMPILED.get(key)
    if fn is None:
        import cutlass
        import cutlass.cute as cute

        from relax.models.qwen3_8.ops.qsa_cute.cute_qsa_attn_kernels import (  # pylint: disable=line-too-long
            QSADkvSm100,
        )

        cdt = _cutlass_dtype(dtype)
        kernel = QSADkvSm100(D, G, tile_blocks, tile_group=tile_group, double_buffer=double_buffer, fp8=fp8)
        bf = lambda: _fake(cdt, 4, D, 8, 16)  # noqa: E731
        args = [
            bf(),  # q
            bf(),  # k
            bf(),  # v
            _fake(cutlass.Float32, 3),  # lse
            _fake(cutlass.Float32, 3),  # delta
            bf(),  # do
            _fake(cutlass.Float32, 5, D, 8, 16),  # dk partials
            _fake(cutlass.Float32, 5, D, 8, 16),  # dv partials
            _fake(cutlass.Int64, 1, align=8),  # q_pos
            _fake(cutlass.Int32, 1),  # entry_query
            _fake(cutlass.Int32, 1),  # entry_bits
            _fake(cutlass.Int64, 1, align=8),  # tile_offsets
            _fake(cutlass.Int32, 1),  # block_bases
            _fake(cutlass.Int32, 1),  # block_ends
            cutlass.Float32(1.0),
            cutlass.Int32(1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        ]
        if fp8:
            args.append(_fake(cutlass.Float32, 1))
        fn = cute.compile(kernel, *args, options="--enable-tvm-ffi")
        _COMPILED[key] = fn
    return fn


def _dkv_nsplit(n_programs: int, device) -> int:
    """Column splits per KV tile, from the shape only: split until the grid
    fills ~4 waves (the per-tile work is very uneven: early KV tiles are
    selected by almost every later query)."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    nsplit = 1
    while nsplit < 8 and n_programs * nsplit < 4 * sms:
        nsplit *= 2
    return nsplit


@triton.jit
def _split_sum_cast_kernel(part, out, N, NS: tl.constexpr, BLOCK: tl.constexpr):
    """out = cast(sum_s part[s]) over the flattened tensor, splits summed in ascending order."""
    o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = o < N
    acc = tl.load(part + o, mask=m, other=0.0)
    for s in tl.static_range(1, NS):
        acc += tl.load(part + s * N + o, mask=m, other=0.0)
    tl.store(out + o, acc.to(out.dtype.element_ty), mask=m)


def _split_sum_cast(part: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Fixed-order sum of the fp32 split partials fused with the cast (K6)."""
    out = torch.empty(part.shape[1:], dtype=dtype, device=part.device)
    N = out.numel()
    BLOCK = 2048
    _split_sum_cast_kernel[(triton.cdiv(N, BLOCK),)](part, out, N, NS=part.shape[0], BLOCK=BLOCK, num_warps=8)
    return out


@triton.jit
def _dkv_pack_fp8_kernel(source, target, scale, n, block: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    data = tl.load(source + off, off < n, 0).to(tl.float32)
    tl.store(target + off, data / tl.load(scale), off < n)


def _dkv_pack_fp8(q, k, v, do):
    packed, scales, maxima = [], [], []
    for x in (q, k, v, do):
        x = x.contiguous()
        lo, hi = torch.aminmax(x)
        maximum = torch.maximum(lo.float().abs(), hi.float().abs())
        scale = torch.where(maximum > 0, maximum / 256, 1.0)
        out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        _dkv_pack_fp8_kernel[(triton.cdiv(x.numel(), 4096),)](x, out, scale, x.numel(), 4096)
        packed.append(out)
        scales.append(scale)
        maxima.append(maximum)
    sq, sk, sv, sdo = scales
    ds_scale = (maxima[2] * maxima[3] / 64).clamp_min(1e-35)
    factors = torch.stack((sq * sk, sv * sdo, ds_scale.reciprocal(), ds_scale * sq, sdo / 256))
    return *packed, factors


def qsa_cute_dkv(q, k, v, lse, delta, do, q_pos, csr: tq.QSAKVTileCSR, block_bases, block_ends, scale):
    """Deterministic dk, dv (fp32 split partials summed in a fixed order, no
    atomics)."""
    assert csr.tile_blocks == Envs.RELAX_QSA_DKV_TILE_BLOCKS
    B, TQ, HQ, D = q.shape
    TK, H = k.shape[1], k.shape[2]
    G = HQ // H
    NT = csr.n_tiles
    nsplit = _dkv_nsplit(B * NT * H, q.device)
    dk_p = torch.zeros(nsplit, B, TK, H, D, dtype=torch.float32, device=q.device)
    dv_p = torch.zeros(nsplit, B, TK, H, D, dtype=torch.float32, device=q.device)
    fp8 = Envs.RELAX_QSA_DKV_FP8 and q.dtype == torch.bfloat16 and D == 256
    source_dtype = q.dtype
    quant = ()
    if fp8:
        q, k, v, do, scales = _dkv_pack_fp8(q, k, v, do)
        quant = (scales,)
    fn = _compiled_dkv(q.dtype, D, G)
    fn(
        q,
        k,
        v,
        lse,
        delta,
        do,
        dk_p,
        dv_p,
        q_pos,
        csr.entry_query,
        csr.entry_bits,
        csr.tile_offsets,
        block_bases,
        block_ends,
        float(scale),
        NT,
        *quant,
    )
    return _split_sum_cast(dk_p, source_dtype), _split_sum_cast(dv_p, source_dtype)


class QSASparseAttnFunction(torch.autograd.Function):
    """Autograd over the CuTe DSL sparse GQA kernels (forward, dq, dk/dv)."""

    @staticmethod
    def forward(ctx, q, k, v, q_pos, ss, kv_csr, block_bases, block_ends, scale, bq):
        """Sparse attention forward; saves the output and its log2-domain
        LSE."""
        with profile_range("cute/fwd"):
            o, lse = qsa_cute_fwd(q, k, v, q_pos, ss, scale, bq)
        ctx.save_for_backward(q, k, v, o, lse, q_pos, block_bases, block_ends)
        ctx.ss = ss
        ctx.kv_csr = kv_csr
        ctx.scale = scale
        ctx.bq = bq
        return o

    @staticmethod
    def backward(ctx, do):
        """dq (and delta) from the dq kernel, then dk / dv from the dk/dv
        kernel."""
        q, k, v, o, lse, q_pos, block_bases, block_ends = ctx.saved_tensors
        do = do.contiguous()
        with profile_range("cute/dq"):
            dq, delta = qsa_cute_dq(q, k, v, o, do, lse, q_pos, ctx.ss, ctx.scale, ctx.bq)
        with profile_range("cute/dkv"):
            dk, dv = qsa_cute_dkv(q, k, v, lse, delta, do, q_pos, ctx.kv_csr, block_bases, block_ends, ctx.scale)
        return dq, dk, dv, None, None, None, None, None, None, None


# The sort-free superset builder packs a tile's query bits into an int32 (tile_queries <= 30).
_FUSED_SUPERSET_MAX_BQ = 30


def _superset_builder(static_shapes: bool, tile_queries: int):
    """Superset builder for ``tile_queries`` queries per tile.

    Tiles exceeding the sort-free builder's query-bitmask capacity use the
    (bit-identical) sort-based builder.
    """
    if tile_queries > _FUSED_SUPERSET_MAX_BQ:
        if static_shapes:
            return tq.build_qsa_supersets_static_torch
        return tq.build_qsa_supersets_torch
    return tq.build_qsa_supersets_static if static_shapes else tq.build_qsa_supersets


def qsa_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    block_bases: torch.Tensor,
    block_ends: torch.Tensor,
    scale: Optional[float] = None,
    q_positions: Optional[torch.Tensor] = None,
    static_shapes: bool = False,
    precomputed_ss: Optional[tq.QSASupersets] = None,
) -> torch.Tensor:
    """Sparse GQA attention over per-query selected 4-token blocks.

    Args:
        q: ``[B, TQ, HQ, D]`` (no head padding required; any ``HQ/H >= 1``).
        k/v: ``[B, TK, H, D]``. ``TK`` may exceed ``TQ`` under allgather context
            parallelism (local queries against the globally gathered K/V).
        block_indices: ``[B, TQ, S]`` GLOBAL block ids in the ``block_bases`` space
            (document-local ids must be offset by the caller under packed THD).
            Slots beyond ``block_counts`` are ignored.
        block_counts: ``[B, TQ]`` valid slots per query.
        block_bases / block_ends: ``[num_blocks]`` first token and one-past-last
            valid token of every block (encodes ragged document tails and
            fully-future own blocks; the kernels never see cu_seqlens).
        scale: attention scale, default ``D ** -0.5``.
        q_positions: ``[TQ]`` global token position of each query row for causal
            masking. Defaults to ``arange(TQ)``; REQUIRED when ``TQ != TK``.
        static_shapes: build the superset / CSR structures at shape-only upper bounds
            without host synchronization (CUDA-graph capturable). Results are
            bit-identical to the default builders.
    """
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if q_positions is None:
        assert q.shape[1] == k.shape[1], "q_positions is required when the query rows are a CP shard (TQ != TK)."
        q_positions = torch.arange(q.shape[1], device=q.device, dtype=torch.int64)
    HQ, H = q.shape[2], k.shape[2]
    num_blocks = block_bases.shape[0]
    bq = cute_tile_queries(HQ, H)
    if precomputed_ss is not None:
        ss = precomputed_ss
    else:
        with profile_range("metadata/superset"):
            ss = _superset_builder(static_shapes, bq)(
                block_indices, block_counts, block_bases, block_ends, num_blocks, bq
            )
    needs_grad = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    kv_csr = None
    if needs_grad:
        with profile_range("metadata/inverse_csr"):
            kv_csr = tq.build_qsa_kv_tile_csr(block_indices, block_counts, num_blocks, Envs.RELAX_QSA_DKV_TILE_BLOCKS)
    return QSASparseAttnFunction.apply(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        q_positions.contiguous(),
        ss,
        kv_csr,
        block_bases.contiguous(),
        block_ends.contiguous(),
        scale,
        bq,
    )
