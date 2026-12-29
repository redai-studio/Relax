# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""DeepEP v2 expanded dispatch and its reverse collective."""

import torch


def event_args(buffer, asynchronous, allocate):
    return dict(
        previous_event=buffer.capture() if asynchronous and allocate else None,
        async_with_compute_stream=asynchronous,
        allocate_on_comm_stream=allocate,
    )


class ExpandedDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, buffer, x, indices, probs, experts, sms, replay, options):
        ctx.buffer = buffer
        ctx.options = options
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
        gx, gp, event = ctx.buffer.combine(dx, ctx.handle, topk_weights=dp, **kwargs)
        if kwargs.get("async_with_compute_stream"):
            event.current_stream_wait()
        if ctx.options:
            assert gp.shape == ctx.handle.topk_idx.shape
        return None, gx, None, gp, None, None, None, None
