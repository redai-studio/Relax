# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Routed HYBRID computation on MoK's native schedule and symmetric buffers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import torch
import triton
import triton.language as tl

from relax.utils.logging_utils import get_logger

from . import mok_cast, mok_gemm, mok_peer


logger = get_logger(__name__)


def before_step(
    args: Any, rollout_id: int, step_id: int, model: Any, optimizer: Any, opt_param_scheduler: Any
) -> Callable[[], None] | None:
    """Share expert casts across microbatches until the full backward schedule
    ends."""
    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel
    from megatron.core.utils import get_attr_wrapped_model

    targets = []
    for chunk in model:
        expected = get_attr_wrapped_model(chunk, "_relax_fp8_mok_count")
        bound = [m for m in chunk.modules() if isinstance(m, MoKMegakernel) and m._relax_routed_forward is not None]
        if len(bound) != expected:
            raise RuntimeError(
                f"Expected {expected} bound HYBRID MoK layers after distributed wrapping, found {len(bound)}"
            )
        targets.extend(bound)
    if not targets:
        return None
    if hasattr(targets[0], "_hybrid_stats"):
        if any(m._hybrid_stats[0] != 1 or not m._hybrid_stats[2] for m in targets):
            raise RuntimeError("Expected one weight conversion and at least one HYBRID backward per layer and update")
        if not getattr(targets[0], "_hybrid_reported", False):
            logger.info(
                "MoK HYBRID previous update, %d layers, per layer builds/forwards/backwards %s. "
                "FC1/FC2 E4M3 x E4M3, dX/dH/dW1/dW2 E5M2 x E4M3",
                len(targets),
                sorted({tuple(m._hybrid_stats) for m in targets}),
            )
            targets[0]._hybrid_reported = True
    if targets[0]._hybrid_overlap_dx_dw and targets[0]._hybrid_dx_stream is None:
        side = torch.cuda.Stream()
        for module in targets:
            module._hybrid_dx_stream = side
    for module in targets:
        module._routed_weight_view_cache = None
        module._hybrid_stats = [0, 0, 0]

    def release_weights() -> None:
        # Preserve update statistics for the next step, but drop the casts before Adam and checkpointing.
        for module in targets:
            module._routed_weight_view_cache = None

    return release_weights


@triton.jit
def _cast_weight(Values, Amax, Out, Inverse, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(1).to(tl.int64)
    offset = e * WIDTH + tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    amax = tl.load(Amax + e).to(tl.float32)
    scale = tl.minimum(tl.div_rn(tl.full((), 448.0, tl.float32), amax), 3.4028234663852886e38)
    scale = tl.where(amax == 0.0, 1.0, scale)
    if tl.program_id(0) == 0:
        tl.store(Inverse + e, tl.div_rn(tl.full((), 1.0, tl.float32), scale))
    scaled = tl.load(Values + offset).to(tl.float32) * scale
    tl.store(Out + offset, scaled.to(tl.float8e4nv))


def _weight_group(params: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    # Each FC matrix shares one current scale. Its transpose reuses the same
    # bytes, so the cache never retains a second layout or a BF16 gather view.
    if any(p.ndim != 2 or p.dtype != torch.bfloat16 or not p.is_contiguous() for p in params):
        raise RuntimeError("MoK requires full BF16 expert matrices after MFSDP all-gather")
    values = torch.stack(params)
    peak = values.abs().amax(dim=(1, 2))
    data = torch.empty_like(values, dtype=torch.float8_e4m3fn)
    inverse = torch.empty(len(params), dtype=torch.float32, device=values.device)
    width = params[0].numel()
    if width % 1024:
        raise ValueError("Expected aligned MoK matrices")
    _cast_weight[(width // 1024, len(params))](values, peak, data, inverse, width, 1024)
    return data, inverse


def _weights(module: Any, params: tuple[torch.Tensor, ...]) -> tuple:
    cache = module.training and hasattr(module, "_hybrid_stats")
    if cache and module._routed_weight_view_cache is not None:
        return module._routed_weight_view_cache
    e = module.num_local_experts
    if len(params) != 2 * e:
        raise RuntimeError("Expected split FC1 and FC2 weights for each MoK expert")
    packed = _weight_group(params[:e]), _weight_group(params[e:])
    if cache:
        module._routed_weight_view_cache = packed
        module._hybrid_stats[0] += 1
    return packed


def _peer_addresses(module: Any, w: Any) -> torch.Tensor:
    addresses = tuple(
        tuple(group)
        for group in (
            w.x_buffer_ptrs,
            w.d_y_buffer_ptrs,
            w.router_weight_buffer_ptrs,
            w.combine_buffer_ptrs,
            w.d_x_routed_buffer_ptrs,
        )
    )
    cache = getattr(module, "_hybrid_peers", None)
    if cache is None or cache[0] != addresses or cache[1].device != w.device:
        pointers = torch.tensor(addresses, dtype=torch.int64, device="cpu", pin_memory=True)
        cache = (addresses, pointers.to(w.device, non_blocking=True))
        module._hybrid_peers = cache
    return cache[1]


def _fence(w: Any) -> None:
    from mok.ops import barrier_all

    barrier_all(w.barrier_buffer, w.barrier_buffer_ptrs, w.barrier_buffer_multicast_ptr, w.barrier_target)


@triton.jit
def _router_dot(Y, DY, Top, DP, H: tl.constexpr, TOPK: tl.constexpr, TILE: tl.constexpr):
    route = tl.program_id(0)
    col = tl.arange(0, TILE)
    active = tl.load(Top + route) >= 0
    y = tl.load(Y + route.to(tl.int64) * H + col, (col < H) & active, 0.0)
    dy = tl.load(DY + (route // TOPK).to(tl.int64) * H + col, col < H, 0.0)
    tl.store(DP + route, tl.sum(y.to(tl.float32) * dy.to(tl.float32), axis=0))


class RoutedHybrid(torch.autograd.Function):
    """Keep MoK dispatch, output epilogues and the native gradient bridge."""

    @staticmethod
    def forward(
        ctx: Any,
        module: Any,
        x: torch.Tensor,
        prob: torch.Tensor,
        top: torch.Tensor,
        save_backward: bool,
        *params: torch.Tensor,
    ) -> torch.Tensor:
        from megatron.core.transformer.moe.megakernel.mok.runtime import _live_ep_group
        from mok import functional, ops

        group = _live_ep_group(module.ep_group)
        hidden = x.shape[1]
        width = mok_peer.workspace_width(hidden, top.shape[1], group.size()) if module._hybrid_compact else hidden
        w = functional.get_workspace(
            module.mok_config,
            group,
            device=x.device,
            num_local_tokens=x.shape[0],
            hidden_size=width,
            topk=top.shape[1],
        )
        if width != hidden:
            # Only the HYBRID kernels see the logical width. Do not mutate
            # the physical workspace cached by the native MoK implementation.
            w = replace(w, hidden_size=hidden)
        mok_cast.publish(w, x, backward=False, packed=module._hybrid_dispatch, direct=module._hybrid_direct)
        w.router_weight_buffer.copy_(prob)
        # Recomputed router choices can change. Only consume the schedule
        # produced for this call, including during activation recomputation.
        s = functional.build_schedule(w, module.mok_config, top, num_local_experts=module.num_local_experts)
        ends = s.tokens_per_expert.cumsum(dim=0, dtype=torch.int32)
        peers = _peer_addresses(module, w)
        w1, w2 = _weights(module, params)
        qx = mok_cast.gather(
            w,
            s,
            peers,
            ends,
            w.schedule_capacity,
            backward=False,
            packed=module._hybrid_dispatch,
            direct=module._hybrid_direct,
        )
        if module._hybrid_fuse_fc1 and not save_backward:
            from . import mok_fc1

            qh = mok_fc1.project(*qx, *w1, ends)
            del qx
        else:
            gu = mok_gemm.project(*qx, *w1, ends)
            if not save_backward:
                del qx
            qh = mok_cast.swiglu(gu, ends)
            if not save_backward:
                del gu
        mok_gemm.project(
            *qh, *w2, ends, peer=(s.peer_rank, s.peer_token_idx, peers[3]), fp8_peer=module._hybrid_combine
        )
        _fence(w)
        if module._hybrid_combine:
            y = mok_peer.combine(w.combine_buffer, s.top_experts, w.router_weight_buffer, hidden=w.hidden_size)
        else:
            y = ops.fwd_epilogue(None, w.combine_buffer, w.router_weight_buffer, s.top_experts)
        if save_backward:
            # Retain unweighted FC2 values from recompute to its backward only.
            routed = (
                mok_peer.snapshot(w.combine_buffer, s.top_experts, hidden=w.hidden_size)
                if module._hybrid_combine
                else w.combine_buffer.clone()
            )
            ctx.save_for_backward(prob, *qx, *qh, gu, routed)
            ctx.state = module, w, s, ends, peers, w1, w2
        if module.training and hasattr(module, "_hybrid_stats"):
            module._hybrid_stats[1] += 1
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple:
        from mok import ops

        module, w, s, ends, peers, w1, w2 = ctx.state
        prob, x, xs, h, hs, gu, routed = ctx.saved_tensors
        original_dy = mok_cast.publish(
            w, dy, backward=True, packed=module._hybrid_dispatch, direct=module._hybrid_direct
        )
        w.router_weight_buffer.copy_(prob)
        _fence(w)
        # dP uses the original dY, including for zero-probability routes.
        if module._hybrid_combine:
            dp = mok_peer.router_dot(routed, original_dy, s.top_experts, prob)
        else:
            dp = torch.empty_like(prob)
            _router_dot[(prob.numel(),)](
                routed, original_dy, s.top_experts, dp, w.hidden_size, w.topk, triton.next_power_of_2(w.hidden_size)
            )
        del routed, original_dy
        qdy = mok_cast.gather(
            w,
            s,
            peers,
            ends,
            w.schedule_capacity,
            backward=True,
            packed=module._hybrid_dispatch,
            direct=module._hybrid_direct,
        )
        if module.fsdp_bf16:
            dw1, dw2 = module.fsdp_main_grad_views()
        else:
            from megatron.core.transformer.moe.megakernel.parameter_bridge import main_grad_buffer

            # DDP keeps these buffers across microbatches. Its post-accumulate
            # hooks consume the same completion markers as native MoK below.
            dw1 = tuple(main_grad_buffer(p) for p in module.routed_fc1_parameters)
            dw2 = tuple(main_grad_buffer(p) for p in module.routed_fc2_parameters)
        # Finish dW2 before allocating dH so the two full-capacity buffers
        # need not overlap. Both GEMMs consume the same E5M2 output gradient.
        mok_gemm.wgrad(*qdy, h, hs, ends, dw2)
        del h
        dh = mok_gemm.project(*qdy, *w2, ends, transposed=True)
        del qdy
        qgu = mok_cast.swiglu_backward(gu, dh, ends, fuse_dglu=module._hybrid_compact)
        del dh, gu

        side = module._hybrid_dx_stream

        def dx_projection() -> None:
            mok_gemm.project(
                *qgu,
                *w1,
                ends,
                transposed=True,
                peer=(s.peer_rank, s.peer_token_idx, peers[4]),
                fp8_peer=module._hybrid_combine,
                overlap=side is not None,
            )

        if side is None:
            dx_projection()
            mok_gemm.wgrad(*qgu, x, xs, ends, dw1)
        else:
            # fork after a single E5M2 conversion. Keep both sets of operands
            # live until the main stream has rejoined the peer write.
            main = torch.cuda.current_stream(x.device)
            side.wait_stream(main)
            try:
                with torch.cuda.stream(side):
                    dx_projection()
                mok_gemm.wgrad(*qgu, x, xs, ends, dw1)
            finally:
                main.wait_stream(side)
        _fence(w)
        if module._hybrid_combine:
            dx = mok_peer.combine(w.d_x_routed_buffer, s.top_experts, hidden=w.hidden_size)
        else:
            dx = ops.bwd_epilogue(None, w.d_x_routed_buffer, s.top_experts)
        if hasattr(module, "_hybrid_stats"):
            module._hybrid_stats[2] += 1
        return None, dx, dp, None, None, *module.finish_routed_weight_gradients()


class CompactRoutedHybrid(RoutedHybrid):
    """Release saved activation storage as its last backward consumer runs."""

    clear_saved_tensors_on_access = True
