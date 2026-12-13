# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Pack unique int32 positions and restore their ascending order on CUDA."""

import triton
import triton.language as tl


@triton.jit
def mark(indices, words, count, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    p = tl.load(indices + i, i < count, other=0)
    tl.atomic_or(words + p // 32, (1 << (p % 32)).to(tl.uint32), mask=i < count, sem="relaxed")


@triton.jit
def popcount(x):
    x = x.to(tl.uint32)
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101).to(tl.uint32) >> 24).to(tl.int32)


@triton.jit
def counts_kernel(words, counts, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(words + i, i < size, other=0)
    tl.store(counts + i, popcount(v), i < size)


@triton.jit
def expand_kernel(words, prefix, output, size, volume, BLOCK: tl.constexpr):
    word = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(words + word, word < size, other=0).to(tl.uint32)
    base = tl.load(prefix + word - 1, (word > 0) & (word < size), other=0)
    bit = tl.arange(0, 32)
    mask = (1 << bit).to(tl.uint32)
    rank = base[:, None] + popcount(value[:, None] & (mask[None, :] - 1))
    index = word[:, None] * 32 + bit[None, :]
    present = (word[:, None] < size) & (index < volume) & ((value[:, None] & mask[None, :]) != 0)
    tl.store(output + rank, index, present)
