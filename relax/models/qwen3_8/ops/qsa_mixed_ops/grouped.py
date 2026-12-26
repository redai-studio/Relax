# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright 2025-2026 RadixArk, Inc. (miles).
# Copyright 2025 Zhipu AI.
# SPDX-License-Identifier: Apache-2.0
# Adapted for Relax.

"""Grouped sparse GQA with BF16 products and FP32 KV atomics."""

import os

import torch
import triton
import triton.language as tl

from relax.utils.env import Envs


@triton.jit
def _forward(
    Q,
    K,
    V,
    I,
    O,
    L,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    G: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    SCALE: tl.constexpr,
    BF16_PRODUCTS: tl.constexpr,
    K_STRIDE_T: tl.constexpr = 0,
    V_STRIDE_T: tl.constexpr = 0,
    BF16_OUT: tl.constexpr = False,
):
    # Widen before multiplication: long-sequence element offsets can exceed int32.
    t, kh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    k_stride_t = HK * D if K_STRIDE_T == 0 else K_STRIDE_T
    v_stride_t = HK * D if V_STRIDE_T == 0 else V_STRIDE_T
    h = tl.arange(0, BH)
    d = tl.arange(0, D)
    b = tl.arange(0, BK)
    q = tl.load(Q + (t * HQ + kh * G + h[:, None]) * D + d[None, :], h[:, None] < G, other=0)
    maximum = tl.full((BH,), -float("inf"), tl.float32)
    normalizer = tl.zeros((BH,), tl.float32)
    acc = tl.zeros((BH, D), tl.float32)
    for start in range(tl.cdiv(S, BK)):
        offset = start * BK + b
        ids = tl.load(I + t * S + offset, offset < S, other=-1).to(tl.int64)
        valid = ids >= 0
        safe_ids = tl.maximum(ids, 0)[:, None]
        k = tl.load(K + safe_ids * k_stride_t + kh * D + d[None, :], valid[:, None], other=0)
        v = tl.load(V + safe_ids * v_stride_t + kh * D + d[None, :], valid[:, None], other=0)
        scores = tl.dot(q, tl.trans(k)) * SCALE
        scores = tl.where(valid[None, :] & (h[:, None] < G), scores, -float("inf"))
        next_maximum = tl.maximum(maximum, tl.max(scores, 1))
        safe_maximum = tl.where(next_maximum == -float("inf"), 0.0, next_maximum)
        p = tl.exp(scores - safe_maximum[:, None])
        alpha = tl.where(maximum == -float("inf"), 0.0, tl.exp(maximum - safe_maximum))
        normalizer = normalizer * alpha + tl.sum(p, 1)
        if BF16_PRODUCTS:
            product = tl.dot(p.to(v.dtype), v)
        else:
            product = tl.dot(p, v.to(tl.float32), input_precision="tf32x3")
        acc = acc * alpha[:, None] + product
        maximum = next_maximum
    denom = tl.where(normalizer == 0.0, 1.0, normalizer)
    out_val = acc / denom[:, None]
    if BF16_OUT:
        out_val = out_val.to(tl.bfloat16)
    tl.store(O + (t * HQ + kh * G + h[:, None]) * D + d[None, :], out_val, h[:, None] < G)
    tl.store(L + t * HQ + kh * G + h, tl.where(normalizer == 0.0, -float("inf"), maximum + tl.log(denom)), h < G)


@triton.jit
def _backward(
    Q,
    K,
    V,
    I,
    O,
    L,
    DO,
    DQ,
    DK,
    DV,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    G: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    SCALE: tl.constexpr,
    BF16_PRODUCTS: tl.constexpr,
    K_STRIDE_T: tl.constexpr = 0,
    V_STRIDE_T: tl.constexpr = 0,
):
    # Widen before multiplication: long-sequence element offsets can exceed int32.
    t, kh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    k_stride_t = HK * D if K_STRIDE_T == 0 else K_STRIDE_T
    v_stride_t = HK * D if V_STRIDE_T == 0 else V_STRIDE_T
    h, d, b = tl.arange(0, BH), tl.arange(0, D), tl.arange(0, BK)
    qptr = (t * HQ + kh * G + h[:, None]) * D + d[None, :]
    q = tl.load(Q + qptr, h[:, None] < G, other=0)
    do = tl.load(DO + qptr, h[:, None] < G, other=0)
    out = tl.load(O + qptr, h[:, None] < G, other=0)
    lse = tl.load(L + t * HQ + kh * G + h, h < G, other=-float("inf"))
    delta = tl.sum(do.to(tl.float32) * out.to(tl.float32), 1)
    dq = tl.zeros((BH, D), tl.float32)
    for start in range(tl.cdiv(S, BK)):
        offset = start * BK + b
        ids = tl.load(I + t * S + offset, offset < S, other=-1).to(tl.int64)
        valid = ids >= 0
        safe_ids = tl.maximum(ids, 0)[:, None]
        kptr = safe_ids * k_stride_t + kh * D + d[None, :]
        vptr = safe_ids * v_stride_t + kh * D + d[None, :]
        dkv_ptr = (safe_ids * HK + kh) * D + d[None, :]
        k = tl.load(K + kptr, valid[:, None], other=0)
        v = tl.load(V + vptr, valid[:, None], other=0)
        scores = tl.dot(q, tl.trans(k)) * SCALE
        p = tl.exp(scores - tl.where(lse == -float("inf"), 0.0, lse)[:, None])
        p = tl.where(valid[None, :] & (h[:, None] < G) & (lse[:, None] != -float("inf")), p, 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None]) * SCALE
        if BF16_PRODUCTS:
            dq += tl.dot(ds.to(k.dtype), k)
            dk = tl.dot(tl.trans(ds.to(q.dtype)), q)
            dv = tl.dot(tl.trans(p.to(do.dtype)), do)
        else:
            dq += tl.dot(ds, k.to(tl.float32), input_precision="tf32x3")
            dk = tl.dot(tl.trans(ds), q.to(tl.float32), input_precision="tf32x3")
            dv = tl.dot(tl.trans(p), do.to(tl.float32), input_precision="tf32x3")
        tl.atomic_add(DK + dkv_ptr, dk, valid[:, None], sem="relaxed")
        tl.atomic_add(DV + dkv_ptr, dv, valid[:, None], sem="relaxed")
    tl.store(DQ + qptr, dq, h[:, None] < G)


def _prepare_kv(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Keep split-view KV tensors strided when heads and width are dense."""
    if (
        Envs.RELAX_QWEN38_QSA_GROUPED_STRIDED_KV
        and tensor.ndim == 3
        and tensor.stride(2) == 1
        and tensor.stride(1) == tensor.shape[2]
    ):
        return tensor, int(tensor.stride(0))
    contiguous = tensor.contiguous()
    return contiguous, int(contiguous.stride(0))


class _Grouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, indices, scale, bf16_products=False, block_k=32, gradient_group=None):
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        q, indices = q.contiguous(), indices.contiguous()
        k, k_stride_t = _prepare_kv(k)
        v, v_stride_t = _prepare_kv(v)
        t, hq, d = q.shape
        assert k.shape == v.shape and k.shape[0] >= t and k.shape[2] == d
        hk = k.shape[1]
        assert hq % hk == 0 and d == 256
        fwd_block_k = Envs.RELAX_QWEN38_QSA_GROUPED_FORWARD_BLOCK_K or block_k
        if fwd_block_k not in (16, 32, 64, 128):
            raise ValueError("Unsupported Grouped QSA forward block size")
        fwd_warps = Envs.RELAX_QWEN38_QSA_GROUPED_FORWARD_WARPS or 4
        if fwd_warps not in (4, 8, 16):
            raise ValueError("Grouped QSA forward warps must be 4, 8 or 16")
        fwd_stages_env = Envs.RELAX_QWEN38_QSA_GROUPED_FORWARD_STAGES
        if fwd_stages_env not in (0, 1, 2, 3, 4):
            raise ValueError("Grouped QSA forward stages must be 0, 1, 2, 3 or 4")
        fwd_stages = fwd_stages_env if fwd_stages_env > 0 else (1 if bf16_products else 3)
        bf16_out = bool(Envs.RELAX_QWEN38_QSA_GROUPED_BF16_OUT)
        params = dict(
            HQ=hq,
            HK=hk,
            D=d,
            S=indices.shape[1],
            G=hq // hk,
            BH=max(16, triton.next_power_of_2(hq // hk)),
            BK=fwd_block_k,
            SCALE=scale,
            BF16_PRODUCTS=bf16_products,
            K_STRIDE_T=k_stride_t,
            V_STRIDE_T=v_stride_t,
        )
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype if bf16_out else torch.float32)
        lse = torch.empty((t, hq), device=q.device, dtype=torch.float32)
        launch = dict(num_warps=fwd_warps, num_stages=fwd_stages)
        _forward[(t, hk)](q, k, v, indices, out, lse, **params, BF16_OUT=bf16_out, **launch)
        ctx.save_for_backward(q, k, v, indices, out, lse)
        ctx.gradient_group = gradient_group
        backward_block_k = int(os.environ.get("RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K", str(block_k)))
        if backward_block_k not in (16, 32, 64, 128):
            raise ValueError("Unsupported Grouped QSA backward block size")
        ctx.params = dict(params, BK=backward_block_k) if bf16_products else dict(params, BK=block_k)
        ctx.launch = launch
        backward_warps = Envs.RELAX_QWEN38_QSA_GROUPED_BACKWARD_WARPS
        assert backward_warps in (4, 8, 16)
        backward_stages = int(os.environ.get("RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES", "1"))
        if backward_stages not in (1, 2, 3):
            raise ValueError("Grouped QSA backward stages must be 1, 2 or 3")
        ctx.backward_launch = dict(num_warps=backward_warps, num_stages=backward_stages if bf16_products else 3)
        return out if bf16_out else out.to(q.dtype)

    @staticmethod
    def backward(ctx, grad):
        q, k, v, indices, out, lse = ctx.saved_tensors
        if Envs.RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD:
            from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped_csr_bwd import csr_grouped_backward

            dq, dk, dv = csr_grouped_backward(
                q,
                k,
                v,
                indices,
                out,
                lse,
                grad,
                scale=ctx.params["SCALE"],
                bf16_products=ctx.params["BF16_PRODUCTS"],
                dq_block_k=ctx.params["BK"],
                dq_num_warps=ctx.backward_launch["num_warps"],
                dq_num_stages=ctx.backward_launch["num_stages"],
                split_threshold=Envs.RELAX_QWEN38_QSA_GROUPED_CSR_SPLIT_THRESHOLD,
                num_splits=Envs.RELAX_QWEN38_QSA_GROUPED_CSR_NUM_SPLITS,
                dkv_bm=Envs.RELAX_QWEN38_QSA_GROUPED_CSR_DKV_BM,
                dkv_warps=Envs.RELAX_QWEN38_QSA_GROUPED_CSR_DKV_WARPS,
            )
        else:
            dq = torch.empty(q.shape, device=q.device, dtype=torch.float32)
            dk = torch.zeros(k.shape, device=k.device, dtype=torch.float32)
            dv = torch.zeros(v.shape, device=v.device, dtype=torch.float32)
            _backward[(q.shape[0], k.shape[1])](
                q, k, v, indices, out, lse, grad.contiguous(), dq, dk, dv, **ctx.params, **ctx.backward_launch
            )
        if ctx.gradient_group is not None:
            import torch.distributed as dist

            combined = torch.cat((dk, dv), dim=0)
            dist.all_reduce(combined, group=ctx.gradient_group)
            combined.div_(ctx.gradient_group.size())
            dk, dv = combined.chunk(2, dim=0)
        return (dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, None, None, None)[
            : len(ctx.needs_input_grad)
        ]


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor, scale: float) -> torch.Tensor:
    return _Grouped.apply(q, k, v, indices, scale)


def attention_bf16(q, k, v, indices, scale, block_k=64, gradient_group=None):
    return _Grouped.apply(q, k, v, indices, scale, True, block_k, gradient_group)
