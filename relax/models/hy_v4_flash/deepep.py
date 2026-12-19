# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Optional expanded DeepEP v2 dispatch for the node-local HY4 expert group."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scale(X, Weight, Y, DY, DW, BACK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = row * 1536 + tl.arange(0, 512)
    weight = tl.load(Weight + row)
    total = tl.full((512,), 0.0, tl.float32)
    for j in tl.static_range(0, 1536, 512):
        x = tl.load(X + offs + j).to(tl.float32)
        if BACK:
            grad = tl.load(DY + offs + j).to(tl.float32)
            total += grad * x
            tl.store(Y + offs + j, grad * weight)
        else:
            tl.store(Y + offs + j, x * weight)
    if BACK:
        tl.store(DW + row, tl.sum(total, 0))


class Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scores, ids, buffer, replay):
        handle = replay.get("ep_handle")
        if handle is None:
            tokens, _, prob, handle, _ = buffer.dispatch(
                x, topk_idx=ids, topk_weights=scores, num_experts=512, do_expand=True, num_sms=replay.get("ep_sms", 0)
            )
            replay["ep_handle"] = handle
            # All peers must skip this collective together. Never make a
            # local decision based on the number of rows received.
            if replay.get("cache_dispatch"):
                replay["dispatched"] = tokens, prob
        elif "dispatched" in replay:
            tokens, prob = replay.pop("dispatched")
        else:
            tokens, _, prob, _, _ = buffer.dispatch(
                x, topk_weights=scores, handle=handle, do_expand=True, num_sms=handle.num_sms
            )
        ctx.handle, ctx.buffer = handle, buffer
        return tokens, prob

    @staticmethod
    def backward(ctx, dy, dw):
        dx, ds, _ = ctx.buffer.combine(dy.contiguous(), ctx.handle, topk_weights=dw.contiguous())
        return dx, ds, None, None, None


class Combine(torch.autograd.Function):
    """Weight expanded rows locally before the BF16 transport reduction."""

    @staticmethod
    def forward(ctx, x, weights, buffer, handle, replay):
        ctx.save_for_backward(x, weights)
        ctx.handle, ctx.buffer = handle, buffer
        # Only the reduced activations are retained. Score gradients still
        # use the recomputed local expert outputs, before BF16 transport.
        if "combined" in replay:
            return replay.pop("combined")
        scaled = torch.empty_like(x)
        if len(x):
            _scale[(len(x),)](x, weights, scaled, None, None, False)
        result = buffer.combine(scaled, handle)[0]
        replay["combined"] = result
        return result

    @staticmethod
    def backward(ctx, dy):
        x, weights = ctx.saved_tensors
        grad = ctx.buffer.dispatch(dy.contiguous(), handle=ctx.handle, do_expand=True, num_sms=ctx.handle.num_sms)[0]
        dx, dw = torch.empty_like(x), torch.empty_like(weights)
        if len(x):
            _scale[(len(x),)](x, weights, dx, grad, dw, True)
        return dx, dw, None, None, None
