# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Retain the first eight decoder MoKs across their enclosing full
checkpoints."""

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any
from unittest.mock import patch

import torch

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger

from .mok_offload import BF16_ACTIVATIONS, MoKPrefetchSlot, OffloadedMoKContext, transfer_streams


logger = get_logger(__name__)


class _SavedSoftmaxRoutes(torch.autograd.Function):
    """Rebuild dense probabilities with the VJP of the original selected-logit
    softmax."""

    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor):
        valid = ids >= 0
        indices = ids.clamp_min(0).long()
        probabilities = torch.zeros_like(logits).scatter_add_(1, indices, weights.masked_fill(~valid, 0))
        routes = torch.zeros_like(logits, dtype=torch.int32).scatter_add_(1, indices, valid.int()).bool()
        ctx.save_for_backward(indices, weights.masked_fill(~valid, 0))
        ctx.mark_non_differentiable(routes)
        return probabilities, routes

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor, _mask: Any):
        ids, p = ctx.saved_tensors
        dp = grad.gather(1, ids)
        dz = p * (dp - (p * dp).sum(-1, keepdim=True))
        return torch.zeros_like(grad).scatter_add_(1, ids, dz), None, None


def _route_replay(original: Callable, backend: Any, active: ContextVar) -> Callable:
    from megatron.core.transformer.moe import router as router_module

    @wraps(original)
    def routing(*args: Any, **kwargs: Any):
        scope = active.get()
        if scope is None or not scope[1] or backend not in scope[0]:
            return original(*args, **kwargs)
        entry = scope[0][backend]
        ids, weights = entry[2].top_experts, entry[5]

        def saved_scores(logits: torch.Tensor, topk: int, **options: Any):
            if (
                logits.dtype != torch.float32
                or options["score_function"] != "softmax"
                or options["use_pre_softmax"]
                or options["scaling_factor"] not in (None, 1)
                or options.get("expert_bias") is not None
                or ids.shape[1] != topk
            ):
                raise ValueError("MoK route retention requires unscaled FP32 post-top-k softmax")
            n = logits.shape[0]
            return _SavedSoftmaxRoutes.apply(logits, ids[:n], weights[:n])

        with patch.object(router_module, "topk_routing_with_score_function", saved_scores):
            return original(*args, **kwargs)

    return routing


def retained_forward_backward(run: Callable, chunks: Sequence[torch.nn.Module], args: Any) -> Callable:
    if not (
        args.loss_type == "sft"
        and args.recompute_granularity == "full"
        and args.recompute_method == "uniform"
        and args.pipeline_model_parallel_size == 1
        and args.moe_megakernel_backend == "mok"
    ):
        raise ValueError("MoK retention requires PP=1 SFT with full uniform recomputation and MoK")
    mode = Envs.RELAX_MOK_OFFLOAD
    limit = 40 if mode == "offload_all" else 8
    modules = [
        layer
        for chunk in chunks
        for layer in chunk.modules()
        if getattr(layer, "megakernel_experts", None) is not None
    ]
    by_layer = {layer.layer_number: layer for layer in modules if not layer.is_mtp_layer}
    if mode == "offload_all":
        mtp = [layer for layer in modules if layer.is_mtp_layer]
        if len(mtp) != 1:
            raise ValueError("Full MoK offload requires exactly one MTP MoK layer")
        by_layer[41] = mtp[0]
        limit = 41
    if mode == "offload" and 9 not in by_layer:
        raise ValueError("MoK offload requires a module for decoder layer 9")
    covered = set(range(1, limit + 1))
    selected = {i: layer.megakernel_experts for i, layer in by_layer.items() if i in covered}
    if selected.keys() != covered or any(m.use_mxfp8_weights for m in selected.values()):
        raise ValueError(f"MoK retention requires BF16 MoK for layers {sorted(covered)}")
    layers = {**selected, 9: by_layer[9].megakernel_experts} if mode == "offload" else selected
    routers = {layer.megakernel_experts: layer.router for i, layer in by_layer.items() if i in selected}
    # The retained route weights are captured after dropping. Replay needs the full softmax support.
    if any(router.config.moe_expert_capacity_factor is not None for router in routers.values()):
        raise ValueError("MoK retention does not support expert capacity dropping")

    from megatron.core import tensor_parallel
    from megatron.core.transformer.moe.megakernel.mok.runtime import _MoKAutograd

    @wraps(run)
    def wrapped(*a: Any, **kw: Any) -> Any:
        with _retain(tensor_parallel, _MoKAutograd, set(selected.values()), routers, mode=mode, layers=layers):
            return run(*a, **kw)

    return wrapped


@contextmanager
def _retain(
    tp: Any,
    autograd: Any,
    selected: set,
    routers: dict | None = None,
    *,
    mode: str = "",
    layers: dict[int, Any] | None = None,
) -> Iterator[None]:
    layers = layers or {}
    offload = mode in ("offload", "offload_all")
    measurements = (
        {i: [] for i, module in layers.items() if module in selected} if mode == "measure" or offload else {}
    )
    by_module = {module: i for i, module in layers.items()}
    pending: dict[Any, OffloadedMoKContext] = {}
    if offload:
        d2h, h2d = transfer_streams(torch.cuda.current_device())
        slots = (MoKPrefetchSlot(), MoKPrefetchSlot())
    backward = autograd.backward if offload else None
    # MCore calls each checkpoint closure once under no_grad and once under enable_grad.
    # Capture that mode outside Function.forward, which always runs with grad disabled.
    active = ContextVar("mok_checkpoint", default=None)
    checkpoint, forward = tp.checkpoint, autograd.forward

    def checkpoint_with_cache(function: Callable, *args: Any, **kwargs: Any) -> Any:
        entries = {}

        @wraps(function)
        def call(*inputs: Any, **kw: Any) -> Any:
            replay = torch.is_grad_enabled()
            if replay and mode == "offload_all" and layers[41] in entries:
                # The MTP checkpoint runs first in backward. Hide its transfer under checkpoint replay.
                pending[41].prefetch()
            token = active.set((entries, replay))
            try:
                return function(*inputs, **kw)
            finally:
                active.reset(token)

        return checkpoint(call, *args, **kwargs)

    def mok_forward(
        ctx: Any, module: Any, x: torch.Tensor, weights: torch.Tensor, experts: torch.Tensor, *params: Any
    ) -> torch.Tensor:
        scope = active.get()
        if module not in selected or scope is None:
            return forward(ctx, module, x, weights, experts, *params)
        entries, replay = scope
        if replay:
            output, ctx.workspace, ctx.schedule, ctx.forward_context, weight_views, first_weights, first_x = (
                entries.pop(module)
            )
            torch._assert_async((experts == ctx.schedule.top_experts).all(), "MoK route changed during recomputation")
            ctx.module = module
            if weight_views is None:
                ctx.save_for_backward(first_x, first_weights)
            else:
                ctx.routed_weight_views = weight_views
                ctx.save_for_backward(first_x, first_weights, *params)
            return output
        output = forward(ctx, module, x, weights, experts, *params)
        if module in entries:
            raise RuntimeError("A retained MoK was invoked twice in one checkpoint")
        context = ctx.forward_context
        if offload:
            layer = by_module[module]
            if layer in pending:
                raise RuntimeError("MoK offload expects one active microbatch per PP=1 worker")
            context = OffloadedMoKContext(context, d2h, h2d, slots[layer % 2])
            pending[layer] = context
            ctx.forward_context = None
            measurements[layer].append(context.nbytes)
        elif mode == "measure":
            buffers = {}
            for name in BF16_ACTIVATIONS:
                tensor = getattr(ctx.forward_context, name)
                if tensor is not None:
                    storage = tensor.untyped_storage()
                    buffers[storage.data_ptr()] = storage.nbytes()
            measurements[by_module[module]].append(sum(buffers.values()))
        entries[module] = (
            output.detach(),
            ctx.workspace,
            ctx.schedule,
            context,
            getattr(ctx, "routed_weight_views", None),
            weights.detach(),
            x.detach(),
        )
        return output

    def mok_backward(ctx: Any, grad_output: torch.Tensor):
        layer = by_module.get(ctx.module)
        if layer is not None and layer - 1 in pending:
            pending[layer - 1].prefetch()
        if isinstance(ctx.forward_context, OffloadedMoKContext):
            entry = pending.pop(layer)
            ctx.forward_context = entry.restore()
            result = backward(ctx, grad_output)
            entry.slot.release()
            return result
        return backward(ctx, grad_output)

    tp.checkpoint = checkpoint_with_cache
    autograd.forward = staticmethod(mok_forward)
    if offload:
        autograd.backward = staticmethod(mok_backward)
    try:
        with ExitStack() as stack:
            for backend, router in (routers or {}).items():
                stack.enter_context(patch.object(router, "routing", _route_replay(router.routing, backend, active)))
            yield
        if pending:
            raise RuntimeError("MoK backward did not consume all offloaded contexts")
        if measurements:
            logger.info(f"MoK offload bytes rank={torch.distributed.get_rank()} layers={json.dumps(measurements)}")
    finally:
        tp.checkpoint = checkpoint
        autograd.forward = staticmethod(forward)
        if offload:
            autograd.backward = staticmethod(backward)
