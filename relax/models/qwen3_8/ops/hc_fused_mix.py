# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Default-on compilation of Qwen3.8 gated-residual HC reads and write gates.

Only the tensor math is compiled. Parameter publication stays outside the
graph; optional inner recomputation bounds the saved HC activations.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from relax.utils.env import Envs


if TYPE_CHECKING:
    from collections.abc import Callable


def gated_residual_mix(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    inject_weight: torch.Tensor | None,
    n: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Match MCore's streamwise norm, BF16 projections and FP32 gates."""
    streams = x.float().unflatten(-1, (n, -1))
    normed = streams * torch.rsqrt(streams.pow(2).mean(-1, keepdim=True) + eps)
    xn = (normed.flatten(-2) * (1.0 + norm_weight.float())).to(x.dtype)
    down = F.silu(F.linear(xn, down_weight).float() / n)
    gate = torch.sigmoid(F.linear(down.to(xn.dtype), up_weight).float())
    block_input = (gate.unflatten(-1, (n, -1)) * xn.float().unflatten(-1, (n, -1))).mean(-2).to(x.dtype)
    # Match native MCore and the Triton path: project in parameter dtype,
    # then evaluate the gate in FP32.
    inject = None if inject_weight is None else 2.0 * torch.sigmoid(F.linear(xn, inject_weight).float() / n)
    return block_input, inject


def _qwen38_mix(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    inject_weight: torch.Tensor | None,
    n: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    # Keep token count dynamic while exposing the production GEMM dimensions
    # to Inductor. Fully symbolic weight dimensions generate slower kernels.
    assert x.ndim == 3 and x.shape[1:] == (1, 10240)
    assert norm_weight.shape == (10240,)
    assert down_weight.shape == (320, 10240) and up_weight.shape == (10240, 320)
    assert inject_weight is None or inject_weight.shape == (4, 10240)
    assert n == 4
    return gated_residual_mix(x, norm_weight, down_weight, up_weight, inject_weight, n, eps)


def _mf_leaf(module: torch.nn.Module) -> bool:
    # Bare functional reads may replace only BF16 non-unit leaves. Their
    # buckets remain published through backward. Unit-level release and
    # pre-backward hooks must always run on the original module.
    from relax.backends.megatron.fused_linear_ce import _mfsdp_nonunit_bucket

    return _mfsdp_nonunit_bucket(module.weight) is not None


def _supported(hc: Any, x: torch.Tensor, ensure_ready: Callable | None) -> bool:
    if x.device.type != "cuda" or x.dtype != torch.bfloat16 or x.ndim != 3 or hc.n != 4:
        return False
    # Functional norm/linear must not bypass adapters or FSDP gather hooks.
    # Native DDP publication is handled explicitly below.
    from torch.nn.modules import module as module_hooks

    if any(
        getattr(module_hooks, name)
        for name in (
            "_global_forward_pre_hooks",
            "_global_forward_hooks",
            "_global_backward_pre_hooks",
            "_global_backward_hooks",
        )
    ):
        return False
    for module in (hc.hc_norm, hc.input_mix_weight_down, hc.input_mix_weight_up, hc.block_inject_weight):
        if module is None:
            continue
        if module._backward_hooks or module._backward_pre_hooks:
            return False
        if module._forward_hooks or module._forward_pre_hooks:
            from relax.backends.megatron.fused_linear_ce import _is_mfsdp_hook

            persistent = _mf_leaf(module)
            if persistent and module is hc.hc_norm:
                from megatron.core.transformer.hyper_connection import GatedResidualStreamNorm

                if type(module) is not GatedResidualStreamNorm:
                    return False
            if any(
                not (persistent and _is_mfsdp_hook(h, "_release_module_fp8_transpose_cache"))
                for h in module._forward_hooks.values()
            ):
                return False
        for hook in module._forward_pre_hooks.values():
            if persistent and _is_mfsdp_hook(hook, "_pre_forward_param_unshard"):
                continue
            if (
                ensure_ready is None
                or getattr(hook, "__module__", "") != "megatron.core.distributed.distributed_data_parallel"
                or getattr(hook, "__qualname__", "") != "DistributedDataParallel._make_forward_pre_hook.<locals>.hook"
            ):
                return False
        if module is not hc.hc_norm and (type(module) is not torch.nn.Linear or module.bias is not None):
            return False
        if module.weight.dtype != x.dtype or module.weight.device != x.device:
            return False
    return True


def _qwen38_decoder_mix(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    inject_weight: torch.Tensor,
    n: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    # Dynamo caches by code object. Keep output-head variants off the long decoder's replay path.
    return _qwen38_mix(x, norm_weight, down_weight, up_weight, inject_weight, n, eps)


@lru_cache(maxsize=3)
def compiled_mix(fixed_width: bool, recompute_activations: bool = False) -> Callable:
    # Other models and CPU fallbacks need not initialize Inductor at all.
    options = {"emulate_precision_casts": True}
    if fixed_width:
        options.update(shape_padding=False, unroll_reductions_threshold=0)
    if recompute_activations:
        from torch._functorch import config as aot_config

        def backend(graph: torch.fx.GraphModule, inputs: list) -> Callable:
            with aot_config.patch(activation_memory_budget=0.0):
                return torch._inductor.compile(graph, inputs, options=options)

        return torch.compile(_qwen38_decoder_mix, dynamic=True, fullgraph=True, backend=backend)
    return torch.compile(
        _qwen38_mix if fixed_width else gated_residual_mix,
        dynamic=True,
        # The fused graph has several valid training, replay and output-mixer
        # signatures. Dynamo can run eager for unseen signatures at its cache limit.
        fullgraph=False,
        options=options,
    )


@lru_cache(maxsize=2)
def _log_mfsdp_mix(has_inject: bool) -> None:
    from relax.utils.logging_utils import get_logger

    get_logger(__name__).info("MFSDP fused HC mix active (injection projection=%s)", has_inject)


def _is_triton_shape(self: Any, hidden_states: torch.Tensor) -> bool:
    """Check whether `self` and `hidden_states` satisfy Triton HC mix geometry
    without running parameter publication hooks or cloning weights."""
    if self.n != 4 or hidden_states.ndim != 3 or hidden_states.shape[1] != 1:
        return False
    width = hidden_states.shape[-1]
    if width <= 0 or width % self.n != 0 or width // self.n > 4096:
        return False
    norm_w = getattr(getattr(self, "hc_norm", None), "weight", None)
    down_w = getattr(getattr(self, "input_mix_weight_down", None), "weight", None)
    up_w = getattr(getattr(self, "input_mix_weight_up", None), "weight", None)
    if norm_w is None or down_w is None or up_w is None or down_w.ndim != 2 or up_w.ndim != 2:
        return False
    rank = down_w.shape[0]
    if rank <= 0:
        return False
    inject_mod = getattr(self, "block_inject_weight", None)
    inject_w = getattr(inject_mod, "weight", None) if inject_mod is not None else None
    if inject_mod is not None and inject_w is None:
        return False
    return (
        norm_w.shape == (width,)
        and down_w.shape == (rank, width)
        and up_w.shape == (width, rank)
        and (inject_w is None or inject_w.shape == (self.n, width))
    )


def _prepare_mix_weights(self: Any) -> list[torch.Tensor]:
    """Publish and 16-byte-align HC mix weights for DDP or Megatron-FSDP."""
    from megatron.core import utils as mcore_utils

    ensure_ready = getattr(mcore_utils, "ensure_params_ready", None)
    from relax.backends.megatron.fused_linear_ce import _is_mfsdp_hook

    weights = []
    for module in (self.hc_norm, self.input_mix_weight_down, self.input_mix_weight_up, self.block_inject_weight):
        if module is None:
            continue
        for hook in module._forward_pre_hooks.values():
            if _is_mfsdp_hook(hook, "_pre_forward_param_unshard"):
                hook(module, (), {})
        weights.append(module.weight)
    if getattr(weights[0], "_megatron_fsdp_model", None) is not None:
        _log_mfsdp_mix(self.block_inject_weight is not None)
    if ensure_ready is not None:
        ensure_ready(weights)
    # Inductor assumes static parameter inputs are 16-byte aligned. A sharded
    # backend can republish the same Parameter at a different flat-buffer offset.
    # Clone the affected views after publication so gradients reach their owners.
    # Give Dynamo ordinary tensor inputs for every layout. During the initial
    # checkpoint forward, detach all of them so layout-dependent clones do not
    # introduce additional requires_grad signatures.
    if torch.is_grad_enabled():
        weights = [weight.view_as(weight) for weight in weights]
    else:
        weights = [weight.detach() for weight in weights]
    return [weight.clone() if weight.data_ptr() % 16 else weight for weight in weights]


def fused_mix(self: Any, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    from megatron.core import utils as mcore_utils

    weights = _prepare_mix_weights(self)
    inject = weights[3] if len(weights) == 4 else None
    fixed_width = (
        hidden_states.shape[1:] == (1, 10240)
        and weights[0].shape == (10240,)
        and weights[1].shape == (320, 10240)
        and weights[2].shape == (10240, 320)
        and (inject is None or inject.shape == (4, 10240))
    )
    # The Triton reductions are masked by per-stream width, independent of
    # model names and projection rank. Bound the reduction block to the range
    # covered by this path; larger widths retain the compiled fallback.
    triton_shape = _is_triton_shape(self, hidden_states)
    if triton_shape and Envs.RELAX_QWEN38_HC_TRITON_MIX:
        from relax.models.qwen3_8.ops.hc_triton_mix import triton_mix

        fn = triton_mix
    elif fixed_width and inject is not None and Envs.RELAX_QWEN38_HC_RECOMPUTE_ACTIVATIONS:
        # Reentrant checkpoint inputs can be views in forward and detached tensors in replay.
        # Normalize compiler guards without copying the wide stream or cutting its gradient edge.
        if torch.is_grad_enabled():
            hidden_states = mcore_utils.make_viewless_tensor(
                hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
            )
        else:
            hidden_states = hidden_states.detach()
        fn = compiled_mix(True, recompute_activations=True)
    else:
        fn = compiled_mix(fixed_width)
    if os.environ.get("RELAX_QWEN38_HC_RECOMPUTE", "0") == "1" and torch.is_grad_enabled():
        from megatron.core.tensor_parallel.random import is_checkpointing
        from torch.utils.checkpoint import checkpoint

        max_local_rows = int(os.environ.get("RELAX_QWEN38_HC_OUTER_BYPASS_MAX_LOCAL_ROWS", "0"))
        # Small decoder/MTP inputs covered by the outer uniform checkpoint
        # can retain intermediates during replay to avoid another recomputation.
        # Heads and longer inputs keep the inner non-reentrant checkpoint.
        outer_covers_mix = (
            fixed_width
            and inject is not None
            and self.config.recompute_granularity == "full"
            and self.config.recompute_method == "uniform"
            and is_checkpointing()
            and hidden_states.shape[0] <= max_local_rows
        )
        head_covers_mix = inject is None and Envs.RELAX_QWEN38_HC_HEAD_RECOMPUTE and is_checkpointing()
        if not outer_covers_mix and not head_covers_mix:
            return checkpoint(fn, hidden_states, *weights[:3], inject, self.n, self.norm_eps, use_reentrant=False)
    return fn(hidden_states, *weights[:3], inject, self.n, self.norm_eps)


def fused_mix_with_residual(
    self: Any, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor] | None:
    """Triton fused HC mix returning a zero-copy residual view for fused
    backward residual-add.

    Returns ``None`` when the input does not match the fast Triton path so the
    caller falls back to the standard forward path without running duplicate
    parameter hooks or clones.
    """
    if (
        os.environ.get("RELAX_QWEN38_HC_RECOMPUTE", "0") == "1"
        or not Envs.RELAX_QWEN38_HC_FUSED_MIX
        or not Envs.RELAX_QWEN38_HC_TRITON_MIX
        or not Envs.RELAX_QWEN38_HC_TRITON_FUSED_AUTOGRAD
        or not _is_triton_shape(self, hidden_states)
    ):
        return None
    weights = _prepare_mix_weights(self)
    inject = weights[3] if len(weights) == 4 else None
    from relax.models.qwen3_8.ops.hc_triton_mix import triton_mix_with_residual

    return triton_mix_with_residual(hidden_states, *weights[:3], inject, self.n, self.norm_eps)


def supported(hc: Any, x: torch.Tensor) -> bool:
    from megatron.core import utils as mcore_utils

    return _supported(hc, x, getattr(mcore_utils, "ensure_params_ready", None))
