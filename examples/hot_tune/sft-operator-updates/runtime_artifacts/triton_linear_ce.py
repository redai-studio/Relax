# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _tile_lse(logits, output, vocabulary: tl.constexpr, tiles: tl.constexpr, block: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * block + tl.arange(0, block)
    value = tl.load(logits + row * vocabulary + col, col < vocabulary, other=-float("inf")).to(tl.float32)
    maximum = tl.max(value, axis=0)
    lse = maximum + tl.log(tl.sum(tl.exp(value - maximum), axis=0))
    tl.store(output + row * tiles + tile, lse)


@triton.jit
def _logits_gradient(
    logits, output, lse, labels, upstream, vocabulary: tl.constexpr, start: tl.constexpr, block: tl.constexpr
):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * block + tl.arange(0, block)
    label = tl.load(labels + row)
    value = tl.load(logits + row * vocabulary + col, col < vocabulary, other=-float("inf")).to(tl.float32)
    probability = tl.exp(value - tl.load(lse + row))
    delta = probability - (col + start == label).to(tl.float32)
    grad = tl.where(label == -100, 0, delta * tl.load(upstream + row))
    tl.store(output + row * vocabulary + col, grad, col < vocabulary)


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, tp_group, accumulate):
        from megatron.core.utils import ensure_params_ready

        ensure_params_ready([weight])
        x = hidden.reshape(-1, weight.shape[-1]).to(weight.dtype).contiguous()
        labels = labels.reshape(-1).contiguous()
        vocabulary = weight.shape[0]
        rank = dist.get_rank(tp_group) if tp_group is not None else 0
        size = dist.get_world_size(tp_group) if tp_group is not None else 1
        start = rank * vocabulary
        logits = x @ weight.T
        tiles = triton.cdiv(vocabulary, 2048)
        tile_lse = torch.empty((x.shape[0], tiles), device=x.device, dtype=torch.float32)
        _tile_lse[(x.shape[0], tiles)](logits, tile_lse, vocabulary, tiles, 2048)
        lse = tile_lse.logsumexp(dim=1)
        local = labels - start
        local_target = logits.gather(1, local.clamp(0, vocabulary - 1).unsqueeze(1)).squeeze(1).float()
        local_target.masked_fill_((local < 0) | (local >= vocabulary), 0)
        if size > 1:
            maximum = lse.clone()
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=tp_group)
            sums = torch.stack(((lse - maximum).exp(), local_target))
            dist.all_reduce(sums, op=dist.ReduceOp.SUM, group=tp_group)
            lse = maximum + sums[0].log()
            local_target = sums[1]
        ctx.save_for_backward(x, labels, lse)
        ctx.weight = weight
        ctx.group, ctx.size, ctx.start = tp_group, size, start
        ctx.accumulate = accumulate
        ctx.hidden_dtype, ctx.hidden_shape = hidden.dtype, hidden.shape
        return (lse - local_target).masked_fill(labels == -100, 0).reshape(hidden.shape[:-1])

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        x, labels, lse = ctx.saved_tensors
        weight = ctx.weight
        logits = x @ weight.T
        vocabulary = weight.shape[0]
        upstream = upstream.reshape(-1).float().contiguous()
        # Each output depends only on its own logits entry, so overwrite it once.
        _logits_gradient[(x.shape[0], triton.cdiv(vocabulary, 2048))](
            logits, logits, lse, labels, upstream, vocabulary, ctx.start, 2048
        )
        dx = dw = reduce_dx = None
        if ctx.needs_input_grad[0]:
            dx = logits @ weight
            if ctx.size > 1:
                reduce_dx = dist.all_reduce(dx, group=ctx.group, async_op=True)
        if ctx.needs_input_grad[1]:
            if ctx.accumulate:
                from megatron.core.tensor_parallel.layers import fused_weight_gradient_mlp_cuda

                fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(x, logits, weight.main_grad)
                if hasattr(weight, "grad_added_to_main_grad"):
                    dw = (
                        torch.zeros_like(weight)
                        if getattr(weight, "zero_out_wgrad", False)
                        else torch.empty_like(weight)
                    )
                    weight.grad_added_to_main_grad = True
            else:
                dw = logits.T @ x
        if reduce_dx is not None:
            reduce_dx.wait()
        if dx is not None:
            dx = dx.reshape(ctx.hidden_shape).to(ctx.hidden_dtype)
        return dx, dw, None, None, None


def linear_cross_entropy(hidden, weight, labels, tp_group, *, temperature, accumulate):
    if temperature != 1.0:
        raise ValueError("This linear CE implementation requires temperature=1")
    return _LinearCE.apply(hidden, weight, labels, tp_group, accumulate)
