# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""DeepEP v2 expanded dispatch and combine with their reverse collectives."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch


def event_args(buffer, asynchronous, allocate):
    return dict(
        previous_event=buffer.capture() if asynchronous and allocate else None,
        async_with_compute_stream=asynchronous,
        allocate_on_comm_stream=allocate,
    )


@contextmanager
def scoped_buffer_deterministic(buffer: Any, deterministic: bool | None) -> Iterator[None]:
    """Megatron shares one cached ElasticBuffer across managers in an EP group."""
    if deterministic is None or not hasattr(buffer, "deterministic"):
        yield
        return
    prev = buffer.deterministic
    try:
        buffer.deterministic = bool(deterministic)
        yield
    finally:
        buffer.deterministic = prev


class ExpandedDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, buffer, x, indices, probs, experts, sms, replay, options, deterministic: bool | None = None):
        ctx.buffer = buffer
        ctx.options = options
        ctx.deterministic = deterministic
        kwargs = {}
        if options is not None:
            x = x.contiguous()
            capacity, asynchronous, allocate = options
            kwargs = dict(
                num_max_tokens_per_rank=capacity,
                expert_alignment=1,
                do_cpu_sync=True,
                **event_args(buffer, asynchronous, allocate),
            )
        handle = replay.get("ep_handle") if replay is not None else None
        if handle is None:
            with scoped_buffer_deterministic(buffer, deterministic):
                out, _, out_probs, handle, event = buffer.dispatch(
                    x,
                    topk_idx=indices,
                    topk_weights=probs,
                    num_experts=experts,
                    num_sms=sms,
                    do_expand=True,
                    **kwargs,
                )
            if kwargs.get("async_with_compute_stream"):
                event.current_stream_wait()
            if replay is not None:
                replay["ep_handle"] = handle
                # All peers must skip this collective together, irrespective of local load.
                if replay.get("cache_dispatch"):
                    replay["dispatched"] = out, out_probs
        elif "dispatched" in replay:
            out, out_probs = replay.pop("dispatched")
        else:
            with scoped_buffer_deterministic(buffer, deterministic):
                out, _, out_probs, _, _ = buffer.dispatch(
                    x, topk_weights=probs, handle=handle, do_expand=True, num_sms=handle.num_sms
                )
        ctx.handle = handle
        if replay is None:
            ctx.set_materialize_grads(False)
        return out, out_probs, handle

    @staticmethod
    def backward(ctx, dx, dp, _handle):
        assert dx is not None and dp is not None and dp.ndim == 1
        # Capture the stream event only after all gradient copies have been enqueued.
        dx = dx.contiguous()
        dp = (dp.float() if ctx.options else dp).contiguous()
        kwargs = {}
        if ctx.options:
            _, asynchronous, allocate = ctx.options
            kwargs = event_args(ctx.buffer, asynchronous, allocate)
            kwargs["num_sms"] = ctx.handle.num_sms
        with scoped_buffer_deterministic(ctx.buffer, ctx.deterministic):
            gx, gp, event = ctx.buffer.combine(dx, ctx.handle, topk_weights=dp, **kwargs)
        if kwargs.get("async_with_compute_stream"):
            event.current_stream_wait()
        if ctx.options:
            assert gp.shape == ctx.handle.topk_idx.shape
        # Older callers omit the optional deterministic argument.
        grads = (None, gx, None, gp, None, None, None, None, None)
        return grads[: len(ctx.needs_input_grad)]


class ExpandedCombine(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        buffer: Any,
        x: torch.Tensor,
        handle: Any,
        asynchronous: bool,
        allocate: bool,
        deterministic: bool | None = None,
    ) -> torch.Tensor:
        assert handle.do_expand
        with scoped_buffer_deterministic(buffer, deterministic):
            out, _, event = buffer.combine(
                x.contiguous(), handle, num_sms=handle.num_sms, **event_args(buffer, asynchronous, allocate)
            )
        if asynchronous:
            event.current_stream_wait()
        ctx.buffer, ctx.handle = buffer, handle
        ctx.asynchronous, ctx.allocate = asynchronous, allocate
        ctx.deterministic = deterministic
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        with scoped_buffer_deterministic(ctx.buffer, ctx.deterministic):
            out, _, _, _, event = ctx.buffer.dispatch(
                grad.contiguous(),
                handle=ctx.handle,
                do_expand=True,
                num_sms=ctx.handle.num_sms,
                **event_args(ctx.buffer, ctx.asynchronous, ctx.allocate),
            )
        if ctx.asynchronous:
            event.current_stream_wait()
        grads = (None, out, None, None, None, None)
        return grads[: len(ctx.needs_input_grad)]
