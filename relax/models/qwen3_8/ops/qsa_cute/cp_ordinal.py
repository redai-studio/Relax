# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Batched exact block selection for a document on one context-parallel
rank."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from relax.utils.env import Envs

from .ordinal_rank import TOPK, OrdinalOrder, encode_score, order_short_rows
from .selector import select_ids
from .triton_qsa_select import _qsa_select_score_kernel


MAX_BLOCKS = 1 << 18
SHORT_BLOCKS = 2048


class _Batch(NamedTuple):
    start: int
    end: int
    blocks: int

    @property
    def rows(self) -> int:
        return self.end - self.start

    @property
    def padded_blocks(self) -> int:
        return triton.cdiv(self.blocks, 128) * 128


def _batches(rows: int, blocks: int, cp_rank: int, cp_size: int) -> list[_Batch]:
    """Crop each batch to the last query's causal width in the producer's
    zigzag layout."""
    if rows % 2 or not 0 <= cp_rank < cp_size:
        raise ValueError("CP zigzag requires two equal segments and a valid CP rank")
    batch_rows = 8192
    padded_width = triton.cdiv(blocks, 128) * 128
    # One FP32 score and four int32 overflow entries share a 5 GiB transient
    # budget (batch_rows=1024 at 1M, strictly < 2^31 int32 overflow elements).
    max_entries = 1 << 28
    if batch_rows * padded_width > max_entries:
        limit = max_entries // padded_width
        batch_rows = 1 << (limit.bit_length() - 1)
    half = rows // 2
    back_start = (2 * cp_size - cp_rank - 1) * half
    batches = []
    for start in range(0, rows, batch_rows):
        end = min(rows, start + batch_rows)
        absolute_end = cp_rank * half + end if end <= half else back_start + end - half
        batches.append(_Batch(start, end, min(blocks, absolute_end // 4)))
    return batches


@triton.jit
def _head_scores(
    query, key, output, lengths, offset, total, rows, stride, BM: tl.constexpr, BN: tl.constexpr, ORDINAL: tl.constexpr
):
    block_row, block_col = tl.program_id(1), tl.program_id(0)
    row = block_row * BM + tl.arange(0, BM)
    col = block_col * BN + tl.arange(0, BN)
    visible = tl.load(lengths + row, row < rows, 0)
    if block_col * BN >= tl.max(visible, 0):
        return
    keys = key.load([block_col * BN, 0])
    score = tl.full((BM, BN), 0, tl.float32)
    for head in tl.static_range(4):
        queries = query.load([head * total + offset + block_row * BM, 0])
        if queries.dtype == tl.float32:
            dot = tl.dot(queries, tl.trans(keys), input_precision="tf32")
        else:
            dot = tl.dot(queries, tl.trans(keys), out_dtype=tl.float32)
        score += tl.maximum(dot, 0.0)
    valid = (row[:, None] < rows) & (col[None, :] < visible[:, None])
    value = score * (128.0**-0.5)
    if ORDINAL:
        value = encode_score(value)
    tl.store(output + row[:, None] * stride + col[None, :], value, valid)


class _HeadMajorScores:
    def __init__(self, query: Tensor, keys: Tensor) -> None:
        self.rows = len(query)
        self.bm = 64 if Envs.RELAX_QSA_INDEXER_BF16 and Envs.RELAX_QSA_INDEXER_BM64 else 128
        # BF16 inputs are exactly representable in TF32. Keep the dense kernel's
        # FP32 accumulation, ReLU per head, head order and final scale.
        dtype = torch.bfloat16 if Envs.RELAX_QSA_INDEXER_BF16 else torch.float32
        q = query.permute(1, 0, 2).to(dtype=dtype, memory_format=torch.contiguous_format, copy=query.dtype == dtype)
        self.q = TensorDescriptor.from_tensor(q.view(-1, 128), [self.bm, 128])
        self.k = TensorDescriptor.from_tensor(keys.to(dtype), [64, 128])

    def score(self, output: Tensor, lengths: Tensor, batch: _Batch, *, ordinal: bool) -> None:
        _head_scores[(triton.cdiv(batch.blocks, 64), triton.cdiv(batch.rows, self.bm))](
            self.q,
            self.k,
            output,
            lengths,
            batch.start,
            self.rows,
            batch.rows,
            output.shape[1],
            self.bm,
            64,
            ordinal,
            num_warps=4,
            enable_fp_fusion=False,
        )


def _fill_ids(query: Tensor, keys: Tensor, positions: Tensor, output: Tensor, batches: list[_Batch]) -> None:
    tiled = {b for b in batches if b.blocks >= SHORT_BLOCKS and b.rows >= 128}
    if sum(b.rows for b in tiled) < 2048:
        tiled.clear()
    wide = {b for b in tiled if b.rows >= 256}
    scorer = _HeadMajorScores(query, keys[: max(b.blocks for b in tiled)]) if tiled else None
    order = (
        OrdinalOrder(query.device, max(b.rows for b in wide), max(b.rows * b.padded_blocks for b in wide))
        if wide
        else None
    )
    # Short tails with wide rows use the ordered radix reference, which owns its scratch.
    strides = {
        b: b.padded_blocks if b in tiled else b.blocks for b in batches if b in wide or b.blocks <= SHORT_BLOCKS
    }
    workspace = torch.empty(
        max((b.rows * n for b, n in strides.items()), default=0), device=query.device, dtype=torch.float32
    )
    lengths = ((positions.int() + 1) // 4).clamp_max(len(keys))
    offsets = torch.zeros_like(lengths) if wide else None
    for batch in batches:
        span = slice(batch.start, batch.end)
        if not batch.blocks:
            output[span].fill_(-1)
            continue
        if batch not in strides:
            output[span].copy_(select_ids(query[span], keys[: batch.blocks], positions[span], TOPK, impl="triton"))
            continue
        stride = strides[batch]
        scores = workspace[: batch.rows * stride].view(batch.rows, stride)
        if batch in tiled:
            scorer.score(scores, lengths[span], batch, ordinal=batch in wide)
        else:
            # This route only scores widths <= SHORT_BLOCKS.
            _qsa_select_score_kernel.fn[(triton.cdiv(batch.rows, 128), triton.cdiv(batch.blocks, 64))](
                query[span],
                keys,
                scores,
                lengths[span],
                lengths[span],
                batch.rows,
                batch.blocks,
                stride,
                128.0**-0.5,
                NH=4,
                DI=128,
                BM=128,
                BN=64,
                BK=32,
                HAS_LO=False,
                num_warps=4,
                enable_fp_fusion=False,
            )
        if batch in wide:
            order.select(scores, lengths[span], offsets[span], output[span])
        else:
            order_short_rows(scores, lengths[span], output[span], batch.blocks)


def select_cp_ordinal(
    query: Tensor, keys: Tensor, positions: Tensor, output: Tensor, cp_rank: int, cp_size: int
) -> None:
    """Write exact Top-K for a document, with smaller block IDs first on
    ties."""
    if not len(query):
        return
    budget = output.shape[1]
    if not (
        cp_size in (4, 8, 16, 32)
        and query.is_cuda
        and torch.cuda.get_device_capability(query.device) == (10, 3)
        and query.dtype == torch.bfloat16
        and keys.dtype == query.dtype
        and query.shape[1:] == (4, 128)
        and keys.shape[1:] == (128,)
        and len(keys) <= MAX_BLOCKS
        and budget == TOPK
    ):
        output.copy_(select_ids(query, keys, positions, budget, impl="triton"))
        return
    batches = _batches(len(query), len(keys), cp_rank, cp_size)
    with torch.cuda.device(query.device):
        _fill_ids(query.contiguous(), keys.contiguous(), positions, output, batches)
