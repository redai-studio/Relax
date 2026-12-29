# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Explicit-group CP all-gather with summed remote-key gradients."""

from functools import partial
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

from relax.models.qwen3_8.ops.qsa_cute.profiling import profile_range
from relax.utils.env import Envs


class _GatherSequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, value: Tensor, group: dist.ProcessGroup) -> Tensor:
        if group is None:
            raise ValueError("QSA CP requires an explicit process group")
        size = dist.get_world_size(group)
        ctx.group = group
        ctx.size = size
        if size == 1:
            return value
        output = value.new_empty((size * value.shape[0], *value.shape[1:]))
        with profile_range("CP/all_gather"):
            dist.all_gather_into_tensor(output, value.contiguous(), group=group)
        return output

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
        if ctx.size == 1:
            return grad, None
        local = grad.new_empty((grad.shape[0] // ctx.size, *grad.shape[1:]))
        with profile_range("CP/reduce_scatter"):
            dist.reduce_scatter_tensor(local, grad.contiguous(), group=ctx.group)
        return local, None


def gather_sequence(value: Tensor, group: dist.ProcessGroup, reorder: Tensor | None = None) -> Tensor:
    gathered = _GatherSequence.apply(value, group)
    with profile_range("CP/reorder"):
        return gathered if reorder is None else gathered.index_select(0, reorder)


class _SplitZigzagKV(torch.autograd.Function):
    """The packed zigzag map is a permutation, so backward can scatter without atomics."""

    @staticmethod
    def forward(ctx: Any, pair: Tensor, order: Tensor) -> tuple[Tensor, Tensor]:
        from relax.models.qwen3_8.ops.qsa_cute.triton_qsa_select import _ordered_kv

        rows, heads, dim = pair.shape
        k = pair.new_empty((rows, heads // 2, dim))
        v = torch.empty_like(k)
        ctx.save_for_backward(order)
        _ordered_kv[(rows,)](pair, k, v, order, heads // 2 * dim, False, num_warps=1)
        return k, v

    @staticmethod
    def backward(ctx: Any, dk: Tensor, dv: Tensor) -> tuple[Tensor, None]:
        from relax.models.qwen3_8.ops.qsa_cute.triton_qsa_select import _ordered_kv

        (order,) = ctx.saved_tensors
        rows, heads, dim = dk.shape
        pair = dk.new_empty((rows, heads * 2, dim))
        _ordered_kv[(rows,)](pair, dk.contiguous(), dv.contiguous(), order, heads * dim, True, num_warps=1)
        return pair, None


def _prefetch_kv(pair: Tensor, group: dist.ProcessGroup) -> tuple[Tensor, dist.Work]:
    output = pair.new_empty((dist.get_world_size(group) * pair.shape[0], *pair.shape[1:]))
    return output, dist.all_gather_into_tensor(output, pair, group=group, async_op=True)


class _GatherKV(_GatherSequence):
    """Only prefetch the first KV pair of a checkpoint, even if it spans several layers."""

    @staticmethod
    def forward(ctx: Any, pair: Tensor, group: dist.ProcessGroup) -> Tensor:
        from relax.models.qwen3_8.qsa_cp import _active_tape

        tape = _active_tape.get()
        if tape is not None:
            if tape.pending_kv is not None:
                output, work = tape.pending_kv
                tape.pending_kv = None
                ctx.group, ctx.size = group, dist.get_world_size(group)
                work.wait()
                return output
            if not tape.replay and tape.prefetch_kv is None:
                tape.prefetch_kv = partial(_prefetch_kv, pair.detach(), group)
        return _GatherSequence.forward(ctx, pair, group)


def gather_kv(k: Tensor, v: Tensor, group: dist.ProcessGroup, order: Tensor) -> tuple[Tensor, Tensor]:
    gather = _GatherKV.apply if Envs.RELAX_QWEN38_QSA_PREFETCH_KV else gather_sequence
    pair = gather(torch.cat((k, v), dim=1), group)
    if pair.is_cuda and k.shape[1:] == (2, 256) and v.shape == k.shape:
        return _SplitZigzagKV.apply(pair, order.contiguous())
    return pair.index_select(0, order).split(k.shape[1], dim=1)
