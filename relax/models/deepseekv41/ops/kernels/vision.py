# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Forward-only kernels for the frozen V4.1 vision tower."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _vision_norm(x, weight, out):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    a = tl.load(x + row * 1024 + col).to(tl.float32)
    # Use the vectorized CUDA mean reduction order.
    acc = tl.full((128,), 0.0, tl.float32)
    for i in tl.static_range(8):
        v = tl.load(x + row * 1024 + i * 128 + tl.arange(0, 128)).to(tl.float32)
        acc += v * v
    even, odd = tl.split(tl.reshape(acc, (32, 2, 2)))
    u, w = tl.split(even)
    v, z = tl.split(odd)
    inv = tl.rsqrt(tl.sum(u + v + w + z, 0) * (1 / 1024) + 1e-6)
    scale = tl.load(weight + col).to(tl.float32)
    tl.store(out + row * 1024 + col, (a * inv) * scale)


@triton.jit
def _vision_rotate(qkv, cos, sin, q, k, v, SCALE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.arange(0, 512)
    offsets = idx // 32 * 64 + idx % 32
    c = tl.load(cos + row * 32 + idx % 32)
    s = tl.load(sin + row * 32 + idx % 32)
    for j in tl.static_range(2):
        src = qkv + row * 3072 + j * 1024
        dest = q if j == 0 else k
        a = tl.load(src + offsets).to(tl.float32)
        b = tl.load(src + offsets + 32).to(tl.float32)
        # Preserve the BF16 boundary between RoPE and the FP32 split scale.
        p = (a * c - b * s).to(tl.bfloat16).to(tl.float32)
        r = (b * c + a * s).to(tl.bfloat16).to(tl.float32)
        tl.store(dest + row * 1024 + offsets, p * SCALE)
        tl.store(dest + row * 1024 + offsets + 32, r * SCALE)
    col = tl.arange(0, 1024)
    tl.store(v + row * 1024 + col, tl.load(qkv + row * 3072 + 2048 + col).to(tl.float32))


def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    _vision_norm[(len(x),)](x, weight, out, num_warps=1, enable_fp_fusion=False)
    return out


def scaled_qkv(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    q, k, v = torch.empty(3, len(qkv), 16, 64, dtype=torch.float32, device=qkv.device).unbind()
    _vision_rotate[(len(qkv),)](qkv, cos, sin, q, k, v, math.sqrt(1.0 / math.sqrt(64)), enable_fp_fusion=False)
    return q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
