# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Discover decoder operators and intercept only local kernels below
autograd."""

from __future__ import annotations

from contextvars import ContextVar
from functools import cache, wraps
from typing import TYPE_CHECKING, Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode


if TYPE_CHECKING:
    from collections.abc import Callable

    from relax.backends.megatron.adaptive_offload_plan import Key
    from relax.backends.megatron.adaptive_offload_runtime import AdaptiveOffloadRuntime


LINEAR = "Linear"
GROUPED = "GroupedLinear"
CORE = "Attention Core"
_ACTIVE = ContextVar("adaptive_offload_kernel", default=None)


def operator(module: torch.nn.Module, path: str) -> tuple[str, str] | None:
    """Recognize the actual implementation, including MCore's TE subclasses."""
    for cls in type(module).__mro__:
        name = cls.__name__
        if cls.__module__.startswith("transformer_engine.pytorch"):
            if name == "GroupedLinear":
                return GROUPED, "te_grouped"
            if name in {"Linear", "LayerNormLinear"}:
                return LINEAR, "te_linear"
        if name == "QSACoreAttention":
            from relax.utils.env import Envs

            if Envs.RELAX_QWEN38_QSA_MIXED_LONG_BACKEND == "grouped_cp":
                return CORE, "grouped_cp"
            return CORE, "qsa"
        if cls is torch.nn.Linear or (
            cls.__module__.startswith("megatron.core.tensor_parallel")
            and name in {"ColumnParallelLinear", "RowParallelLinear"}
        ):
            return LINEAR, "aten"
        if (
            cls is torch.nn.MultiheadAttention
            or name in {"DotProductAttention", "TEDotProductAttention"}
            or name.endswith("CoreAttention")
        ):
            return CORE, "aten"
    if path.rsplit(".", 1)[-1] == "core_attention":
        return CORE, "aten"
    return None


def _signature(args: tuple) -> tuple:
    # Never keep an input, parameter, or graph alive across the checkpoint.
    return tuple((x.shape, x.dtype, x.device) if isinstance(x, torch.Tensor) else x for x in args)


class _LocalKernel(TorchDispatchMode):
    """Keep native backward, views and TP collectives, even on a cache hit."""

    def __init__(self, runtime: AdaptiveOffloadRuntime, key: Key, kind: str, replay: bool) -> None:
        super().__init__()
        self.runtime, self.key, self.kind, self.replay = runtime, key, kind, replay

    def __torch_dispatch__(self, func: Callable, types: tuple, args: tuple = (), kwargs: dict | None = None) -> Any:
        kwargs = kwargs or {}
        if self.kind == LINEAR:
            if func not in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
                return func(*args, **kwargs)
        else:
            # Only deterministic flash attention. Math, stochastic and unknown
            # kernels run normally, including any CP or routing work around them.
            if func not in (
                torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default,
                torch.ops.aten._scaled_dot_product_flash_attention.default,
            ) and func._schema.name not in {
                "flash_attn::_flash_attn_forward",
                "flash_attn::_flash_attn_varlen_forward",
            }:
                return func(*args, **kwargs)
            for index, arg in enumerate(func._schema.arguments):
                if arg.name == "dropout_p" and (args[index] if index < len(args) else kwargs.get(arg.name, 0)):
                    return func(*args, **kwargs)
        signature = (func, _signature(args), tuple(kwargs), _signature(tuple(kwargs.values())))
        return self.runtime.kernel(self.key, self.replay, signature, lambda: func(*args, **kwargs))


def _linear_gemm(fn: Callable) -> Callable:
    @wraps(fn)
    def gemm(*args: Any, **kwargs: Any) -> Any:
        scope = _ACTIVE.get()
        if (
            scope is None
            or scope[3] != LINEAR
            or kwargs.get("grad")
            or kwargs.get("accumulate")
            or kwargs.get("layout", "TN") != "TN"
            or kwargs.get("gelu")
            or any(kwargs.get(k) is not None for k in ("ub", "extra_output", "out", "bias", "quantization_params"))
        ):
            return fn(*args, **kwargs)
        runtime, key, replay, _ = scope
        return runtime.kernel(key, replay, ("gemm", _signature(args[:2])), lambda: fn(*args, **kwargs))

    return gemm


def _grouped_gemm(fn: Callable) -> Callable:
    """TE writes the grouped result into caller-owned storage."""

    @wraps(fn)
    def gemm(*args: Any, **kwargs: Any) -> Any:
        scope = _ACTIVE.get()
        splits = kwargs.get("m_splits")
        if (
            scope is None
            or scope[3] != GROUPED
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
        runtime, key, replay, _ = scope
        signature = ("grouped", tuple(splits), out.shape, out.dtype)
        result = None

        def compute():
            nonlocal result
            result = fn(*args, **kwargs)
            return out

        saved = runtime.kernel(key, replay, signature, compute)
        if saved is not out:
            out.copy_(saved)
        return result

    return gemm


def _qsa_fwd(fn: Callable, backend: str) -> Callable:
    """Reuse only local attention results. CP collectives and autograd setup run on both passes."""

    @wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        scope = _ACTIVE.get()
        if scope is None or scope[3] != CORE:
            return fn(*args, **kwargs)
        runtime, key, replay, _ = scope
        if backend == "grouped_cp":
            # Index shape and kernel parameters can differ even when Q/K/V shapes match.
            signature = (backend, _signature(args[:4]), tuple(args[4].items()), tuple(args[5].items()))
        else:
            signature = ("cute", _signature(args[:3]))
        return runtime.kernel(key, replay, signature, lambda: fn(*args, **kwargs))

    return call


def _triton_fwd(qsa: Any) -> Callable:
    native = qsa._Attention.forward

    @wraps(native)
    def call(ctx, q, k, v, selection, plan, query_ids, scale, config, save_residual):
        scope = _ACTIVE.get()
        args = selection, plan, query_ids, scale, config
        if scope is None or scope[3] != CORE:
            return native(ctx, q, k, v, *args, save_residual)
        runtime, key, replay, _ = scope
        if not replay and key not in runtime.plan:
            out = native(ctx, q, k, v, *args, save_residual)
            runtime.produced(key)
            return out

        def compute():
            out, residual = torch.empty_like(q), torch.empty_like(q)
            lse = torch.empty((q.shape[1], q.shape[0]), device=q.device, dtype=torch.float32)
            qsa.launch("fwd", q, k, v, *args, out=out, lse=lse, out_residual=residual)
            return out, residual, lse

        out, residual, lse = runtime.kernel(key, replay, ("triton", _signature((q, k, v))), compute)
        ctx.save_for_backward(q, k, v, out, residual, lse)
        ctx.args = args
        return out

    return call


@cache
def install_backend(backend: str) -> None:
    # Import optional kernels only for decoders which actually use them.
    if backend == "te_linear":
        from transformer_engine.pytorch.module import layernorm_linear, linear

        for module in (linear, layernorm_linear):
            module.general_gemm = _linear_gemm(module.general_gemm)
    elif backend == "te_grouped":
        from transformer_engine.pytorch.module import grouped_linear

        grouped_linear.general_grouped_gemm = _grouped_gemm(grouped_linear.general_grouped_gemm)
    elif backend == "grouped_cp":
        from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped

        grouped._grouped_forward = _qsa_fwd(grouped._grouped_forward, backend)
    elif backend == "qsa":
        from relax.models.qwen3_8.ops import qsa_triton_v2
        from relax.models.qwen3_8.ops.qsa_cute import cute_qsa_attn

        cute_qsa_attn.qsa_cute_fwd = _qsa_fwd(cute_qsa_attn.qsa_cute_fwd, backend)
        qsa_triton_v2._Attention.forward = staticmethod(_triton_fwd(qsa_triton_v2))


def wrap_operator(runtime: AdaptiveOffloadRuntime, key: Key, kind: str, backend: str, fn: Callable) -> Callable:
    """Capture grad mode outside autograd.Function.forward, where it is always
    disabled."""
    install_backend(backend)

    @wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        if runtime.active_layer != key[0] or (runtime.step >= 3 and key not in runtime.plan):
            return fn(*args, **kwargs)
        replay = torch.is_grad_enabled()
        if backend == "aten":
            with _LocalKernel(runtime, key, kind, replay):
                return fn(*args, **kwargs)
        token = _ACTIVE.set((runtime, key, replay, kind))
        try:
            return fn(*args, **kwargs)
        finally:
            _ACTIVE.reset(token)

    return call
