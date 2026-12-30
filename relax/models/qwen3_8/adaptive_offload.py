# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Replay Qwen4 TP4/DeepEP forward kernels inside their native autograd functions."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, wraps
from typing import TYPE_CHECKING, Any

import torch

from relax.backends.megatron.adaptive_offload_ops import current_replay


if TYPE_CHECKING:
    from relax.backends.megatron.adaptive_offload_ops import OperatorReplay
    from relax.backends.megatron.adaptive_offload_plan import Key


# Only enter a process-wide kernel hook from a bound instance of this adapter.
_CORE = ContextVar("qwen4_core", default=None)
_MOE = ContextVar("qwen4_moe", default=None)
_EXPERT = ContextVar("qwen4_expert", default=None)
_LINEAR = ContextVar("qwen4_linear", default=None)


def _active(ops: OperatorReplay) -> bool | None:
    scope = current_replay()
    if scope is not None and scope[0] is ops.runtime and scope[1] == ops.index:
        return scope[2]
    return None


def _scope(ops: OperatorReplay, module: torch.nn.Module, slot: ContextVar, key: Key | int) -> None:
    fn = module.forward

    @wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        replay = _active(ops)
        if replay is None:
            return fn(*args, **kwargs)
        token = slot.set((ops.runtime, key, replay))
        try:
            return fn(*args, **kwargs)
        finally:
            slot.reset(token)

    ops.bind(module, "forward", call)


def _bind_gdn(ops: OperatorReplay, att: torch.nn.Module) -> None:
    """Match packed FlashQLA's training dispatch upstream of a cached result."""
    rule = att.gated_delta_rule
    index = ops.index
    group = (index - 1) // ops.width
    dependent = False

    def layout(plan: dict[Key, int]) -> None:
        nonlocal dependent
        # Only gin precedes the recurrent core. All later layers in this
        # checkpoint also replay from the same saved input.
        dependent = any(g == group and (i > index or (i == index and op != "gin")) for (i, op), g in plan.items())

    @wraps(rule)
    def call(*args: Any, **kwargs: Any) -> Any:
        if (
            not dependent
            or _active(ops) is not False
            or torch.is_grad_enabled()
            or not att.training
            or torch.is_inference_mode_enabled()
            or args
            or kwargs.get("cu_seqlens") is None
            or kwargs.get("cp_context") is not None
            or kwargs["v"].shape[0] != 1
        ):
            return rule(*args, **kwargs)

        # AutoCP and bidirectional warmup need a differentiable input. The
        # temporary graph ends here. Replay builds the real backward graph.
        with torch.enable_grad():
            kwargs["q"] = kwargs["q"].detach().requires_grad_(True)
            out, state = rule(**kwargs)
        return out.detach(), None if state is None else state.detach()

    ops.on_layout(layout)
    ops.bind(att, "gated_delta_rule", call)


@dataclass
class _LinearReplay:
    output: torch.Tensor
    column: bool
    stage: str


def _project(ops: OperatorReplay, module: torch.nn.Module, name: str) -> None:
    fn = module.forward
    key = ops.declare(name, collective=True)
    column = module.parallel_mode == "column"

    @wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        replay = _active(ops)
        if replay is None:
            return fn(*args, **kwargs)
        runner = ops.runtime
        if replay and runner.hit(key):
            hit = _LinearReplay(runner.read(key)[0], column, "gather" if column else "gemm")
            token = _LINEAR.set(hit)
            try:
                result = fn(*args, **kwargs)
            finally:
                _LINEAR.reset(token)
            if hit.stage != "done":
                raise RuntimeError(f"Missing TE {hit.stage} during cached replay of {key}")
            return result
        timer = runner.timer(key, replay)
        result = fn(*args, **kwargs)
        runner.finish(key, replay, timer, (result[0] if isinstance(result, tuple) else result,))
        return result

    ops.bind(module, "forward", call)


def _install_linear(linear: Any) -> None:
    gather, gemm, scatter = linear.gather_along_first_dim, linear.general_gemm, linear.reduce_scatter_along_first_dim

    @wraps(gather)
    def gather_call(inp: torch.Tensor, group: Any, *args: Any, **kwargs: Any) -> Any:
        hit = _LINEAR.get()
        if hit is None:
            return gather(inp, group, *args, **kwargs)
        if hit.stage != "gather" or args or kwargs.get("quantizer") is not None or inp.dtype != torch.bfloat16:
            raise RuntimeError("Unexpected TE gather during cached column replay")
        # TE saves the original shard for backward and clears this temporary
        # immediately after the skipped column GEMM.
        hit.stage = "gemm"
        return inp.new_empty(0), None

    @wraps(gemm)
    def gemm_call(*args: Any, **kwargs: Any) -> Any:
        hit = _LINEAR.get()
        if hit is None:
            return gemm(*args, **kwargs)
        if (
            hit.stage != "gemm"
            or any(kwargs.get(k) is not None for k in ("ub", "bias", "out", "extra_output"))
            or (hit.column and args[1].numel() != 0)
        ):
            raise RuntimeError("Unexpected TE GEMM during cached projection replay")
        hit.stage = "done" if hit.column else "scatter"
        return hit.output, None, None, None

    @wraps(scatter)
    def scatter_call(x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        hit = _LINEAR.get()
        if hit is None:
            return scatter(x, *args, **kwargs)
        if hit.stage != "scatter" or x is not hit.output:
            raise RuntimeError("Unexpected TE reduce-scatter during cached row replay")
        hit.stage = "done"
        return x, None

    linear.gather_along_first_dim = gather_call
    linear.general_gemm = gemm_call
    linear.reduce_scatter_along_first_dim = scatter_call


def _expert_gemm(fn: Callable) -> Callable:
    """Keep DeepEP dispatch, sorting and TE backward. Only replace local BF16 TN."""

    @wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        scope = _EXPERT.get()
        splits = kwargs.get("m_splits")
        if (
            scope is None
            or not kwargs.get("single_output")
            or kwargs.get("layout", "TN") != "TN"
            or kwargs.get("grad")
            or kwargs.get("accumulate")
            or kwargs.get("use_bias")
            or kwargs.get("ub") is not None
            or kwargs.get("gelu")
            or not isinstance(splits, (tuple, list))
            or not all(isinstance(n, int) for n in splits)
            or len(args) < 5
            or args[4] != torch.bfloat16
            or len(args[2]) != 1
        ):
            return fn(*args, **kwargs)
        out = args[2][0]
        if (
            out.dtype != torch.bfloat16
            or not out.is_contiguous()
            or out.ndim != 2
            or not out.numel()
            or sum(splits) != out.shape[0]
        ):
            return fn(*args, **kwargs)
        runner, key, replay = scope
        signature = (tuple(splits), out.shape)
        if replay and key in runner.spec and runner.expert_shapes.get(key) != signature:
            runner.count["fallback", "routing"] += 1
            if runner.checking:
                runner.rejected.add(key)
            return fn(*args, **kwargs)
        if replay and runner.hit(key):
            out.copy_(runner.read(key)[0])
            return None
        timer = runner.timer(key, replay)
        result = fn(*args, **kwargs)
        runner.finish(key, replay, timer, (out,))
        if not replay and key in runner.spec:
            runner.expert_shapes[key] = signature
        return result

    return call


def _cached_topk(fn: Callable) -> Callable:
    """Replay indices only. Rebuild values from the differentiable scores."""

    @wraps(fn)
    def call(scores: torch.Tensor, topk: int, num_groups=None, group_topk=None) -> tuple:
        scope = _MOE.get()
        if scope is None or num_groups or group_topk or scores.ndim != 2:
            return fn(scores, topk, num_groups, group_topk)
        runner, index, replay = scope
        key = (index, "topk")
        if replay and runner.hit(key) and runner.hit((index, "router")):
            (indices,) = runner.read(key)
            return scores.gather(1, indices), indices
        timer = runner.timer(key, replay)
        values, indices = fn(scores, topk, num_groups, group_topk)
        runner.finish(key, replay, timer, (indices,))
        if timer is not None:
            end = runner.timer(("rebuild", key), True)
            scores.detach().gather(1, indices)
            end.record()
        if replay and key in runner.shadow_keys and key in runner.spec:
            # finish() checks index equality. Never gather with unvalidated indices.
            runner.checks.append((key, torch.all(scores.gather(1, indices) == values)))
        return values, indices

    return call


def _triton_fwd(qsa: Any) -> Callable:
    native = qsa._Attention.forward

    @wraps(native)
    def call(ctx, q, k, v, selection, plan, query_ids, scale, config, save_residual) -> torch.Tensor:
        scope = _CORE.get()
        args = selection, plan, query_ids, scale, config
        if scope is None:
            return native(ctx, q, k, v, *args, save_residual)
        runner, key, replay = scope
        if replay and runner.hit(key):
            out, residual, lse = runner.read(key)
        else:
            timer = runner.timer(key, replay)
            if key not in runner.plan and timer is None:
                out = native(ctx, q, k, v, *args, save_residual)
                if not replay:
                    runner.produced(key)
                return out
            # No-grad forward normally omits the residual required by backward.
            out, residual = torch.empty_like(q), torch.empty_like(q)
            lse = torch.empty((q.shape[1], q.shape[0]), device=q.device, dtype=torch.float32)
            qsa.launch("fwd", q, k, v, *args, out=out, lse=lse, out_residual=residual)
            runner.finish(key, replay, timer, (out, residual, lse))
        ctx.save_for_backward(q, k, v, out, residual, lse)
        ctx.args = args
        return out

    return call


def _install_moe(routing: Any, moe_utils: Any, fused_a2a: Any) -> None:
    factory = routing.get_routing_replay_compute_topk
    gate = moe_utils.RouterGatingLinearFunction.forward
    combine = fused_a2a.FusedCombine.forward

    @wraps(factory)
    def topk_factory(fn: Callable) -> Callable:
        # Keep the external routing replay manager in charge of its queues.
        return factory(_cached_topk(fn) if _MOE.get() is not None else fn)

    @wraps(gate)
    def router(ctx, inp, weight, bias, router_dtype) -> torch.Tensor:
        scope = _MOE.get()
        if scope is None:
            return gate(ctx, inp, weight, bias, router_dtype)
        runner, index, replay = scope
        key = (index, "router")
        if replay and runner.hit(key):
            ctx.save_for_backward(inp, weight, bias)
            ctx.router_dtype, ctx.input_dtype, ctx.weight_dtype = router_dtype, inp.dtype, weight.dtype
            return runner.read(key)[0].view(*inp.shape[:-1], weight.size(0))
        timer = runner.timer(key, replay)
        y = gate(ctx, inp, weight, bias, router_dtype)
        runner.finish(key, replay, timer, (y,))
        return y

    @wraps(combine)
    def combine_call(ctx, x, group, handle, async_finish=False, allocate_on_comm_stream=False) -> tuple:
        scope = _MOE.get()
        if scope is None:
            return combine(ctx, x, group, handle, async_finish, allocate_on_comm_stream)
        runner, index, replay = scope
        key = (index, "combine")
        if replay and runner.hit(key):
            # Backward dispatch needs this replay's fresh routing handle.
            ctx.handle, ctx.group = handle, group
            ctx.async_finish, ctx.allocate_on_comm_stream = async_finish, allocate_on_comm_stream
            return runner.read(key)[0], None
        timer = runner.timer(key, replay)
        out = combine(ctx, x, group, handle, async_finish, allocate_on_comm_stream)
        runner.finish(key, replay, timer, (out[0],))
        return out

    routing.get_routing_replay_compute_topk = topk_factory
    moe_utils.RouterGatingLinearFunction.forward = staticmethod(router)
    fused_a2a.FusedCombine.forward = staticmethod(combine_call)


@cache
def _install_hooks() -> None:
    from megatron.core.transformer.moe import fused_a2a, moe_utils
    from transformer_engine.pytorch.module import grouped_linear, linear

    from relax.distributed.replay_manager.backend import megatron as routing
    from relax.models.qwen3_8.ops import qsa_triton_v2

    _install_moe(routing, moe_utils, fused_a2a)
    _install_linear(linear)
    grouped_linear.general_grouped_gemm = _expert_gemm(grouped_linear.general_grouped_gemm)
    qsa_triton_v2._Attention.forward = staticmethod(_triton_fwd(qsa_triton_v2))


def _te(module: torch.nn.Module, name: str) -> bool:
    return any(
        cls.__module__.startswith("transformer_engine.pytorch") and cls.__name__ == name
        for cls in type(module).__mro__
    )


def bind_qwen4(layer: torch.nn.Module, ops: OperatorReplay) -> bool | None:
    """Bind only the synchronous, bias-free TE path of a Qwen4 DeepEP layer."""
    cfg = getattr(layer, "config", None)
    att = getattr(layer, "self_attention", None)
    mlp = getattr(layer, "mlp", None)
    shared = getattr(mlp, "shared_experts", None)
    experts = getattr(mlp, "experts", None)
    if (
        not getattr(cfg, "bf16", False)
        or getattr(cfg, "fp8", None)
        or getattr(cfg, "fp4", None)
        or getattr(cfg, "add_bias_linear", False)
        or getattr(cfg, "pipeline_model_parallel_size", 1) != 1
        or getattr(cfg, "context_parallel_size", 1) != 1
        or getattr(cfg, "tensor_model_parallel_size", None) != 4
        or not getattr(cfg, "sequence_parallel", False)
        or getattr(cfg, "mlp_chunks_for_training", 1) != 1
        or getattr(cfg, "tp_comm_overlap", False)
        or getattr(cfg, "moe_shared_expert_overlap", False)
        or getattr(cfg, "moe_token_dispatcher_type", None) != "flex"
        or getattr(cfg, "moe_flex_dispatcher_backend", None) != "deepep"
        or getattr(experts, "_with_fused_impl", False)
        or shared is None
        or experts is None
    ):
        return None

    rule = getattr(att, "gated_delta_rule", None)
    if (
        callable(rule)
        and getattr(att, "cp_size", 1) == 1
        and (
            getattr(att, "gdn_backend", None) == "fla"
            or getattr(rule, "__module__", "").startswith(("fla.", "flash_qla."))
        )
    ):
        projections = (("gin", att, "in_proj"), ("gout", att, "out_proj"))
    elif type(getattr(att, "core_attention", None)).__name__ == "QSACoreAttention":
        projections = (("qin", att, "linear_qkv"), ("qout", att, "linear_proj"))
    else:
        return None

    projections += (("shared_in", shared, "linear_fc1"), ("shared_out", shared, "linear_fc2"))
    for name, owner, attr in projections:
        module = getattr(owner, attr, None)
        if (
            not _te(module, "Linear")
            or getattr(module, "parallel_mode", None) != ("column" if name.endswith("in") else "row")
            or not getattr(module, "sequence_parallel", False)
            or getattr(module, "use_bias", False)
        ):
            return None
    if not all(_te(getattr(experts, f"linear_{name}", None), "GroupedLinear") for name in ("fc1", "fc2")):
        return None

    ops.on_install(_install_hooks)
    if callable(rule):
        _bind_gdn(ops, att)
    else:
        _scope(ops, att.core_attention, _CORE, ops.declare("core"))
    for name, owner, attr in projections:
        _project(ops, getattr(owner, attr), name)
    _scope(ops, mlp, _MOE, ops.index)
    ops.declare("router")
    ops.declare("topk", requires="router")
    for name in ("fc1", "fc2"):
        # TE writes into caller-owned output, so a hit requires one extra copy.
        key = ops.declare(name, dynamic=True, copies=2)
        _scope(ops, getattr(experts, f"linear_{name}"), _EXPERT, key)
    ops.declare("combine", collective=True)
    return True
