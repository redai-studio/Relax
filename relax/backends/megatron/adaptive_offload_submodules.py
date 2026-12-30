# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""PP1 checkpoint boundaries for module-level adaptive activation offload.

Profile saved tensors during the native replay. Only split a checkpoint group
after all ranks agree on which of its submodules will keep a live graph.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.autograd.graph import saved_tensors_hooks
from torch.utils._pytree import tree_flatten, tree_unflatten

from relax.backends.megatron.checkpoint_saved_tensors import _Saved, _unpack


if TYPE_CHECKING:
    from relax.backends.megatron.adaptive_offload_ops import OperatorReplay
    from relax.backends.megatron.adaptive_offload_plan import Key
    from relax.backends.megatron.adaptive_offload_runtime import AdaptiveOffloadRuntime


@contextmanager
def _saved_hooks(pack: Callable, unpack: Callable) -> Iterator[None]:
    """Let TE preserve original weight objects for fused gradient accumulation.

    PyTorch unwraps Parameters into plain Tensors with saved hooks. TE needs
    its offload flag to retain the DDP attributes on the original Parameters.
    Only advertise the scope to TE. Relax owns the hooks and all DMA.
    """
    te = sys.modules.get("transformer_engine.pytorch.cpu_offload")
    with saved_tensors_hooks(pack, unpack):
        if te is None:
            yield
            return
        if getattr(te, "NVTE_CPU_OFFLOAD_V1", False):
            te = te.v1_code_path
        flag = "OFFLOAD_SYNCHRONIZER" if hasattr(te, "OFFLOAD_SYNCHRONIZER") else "CPUOffloadEnabled"
        previous = getattr(te, flag)
        if previous:
            raise RuntimeError("Submodule offload cannot nest inside Transformer Engine CPU offload")
        setattr(te, flag, pack if flag == "OFFLOAD_SYNCHRONIZER" else True)
        try:
            yield
        finally:
            setattr(te, flag, previous)


def _checkpoint(fn: Callable, layer: nn.Module, args: tuple, kwargs: dict) -> Any:
    from megatron.core import tensor_parallel

    # A captured kwargs dict would keep the original hidden states alive and
    # route gradients around the checkpoint. Preserve nested rotary inputs too.
    values, spec = tree_flatten((args, kwargs))
    if not any(isinstance(x, torch.Tensor) and x.requires_grad for x in values):
        return fn(*args, **kwargs)
    ple = getattr(layer, "per_layer_embedding", None)
    state = ple.capture_checkpoint_state() if ple is not None else None

    def call(*flat: Any) -> Any:
        a, kw = tree_unflatten(list(flat), spec)
        if ple is None or not torch.is_grad_enabled():
            return fn(*a, **kw)
        previous = ple.capture_checkpoint_state()
        try:
            ple.restore_checkpoint_state(state)
            return fn(*a, **kw)
        finally:
            ple.restore_checkpoint_state(previous)

    if getattr(getattr(layer, "config", None), "moe_enable_ultraep", False):
        from megatron.core.transformer.moe.ultra_ep import with_checkpoint_placements

        call = with_checkpoint_placements(call)
    return tensor_parallel.checkpoint(call, False, *values)


class _Payload:
    """One saved tensor group. Unpack can be called repeatedly and in any order."""

    def __init__(self, runtime: AdaptiveOffloadRuntime, key: Key) -> None:
        self.runtime = runtime
        self.key = key
        self.indices: dict[_Saved, int] = {}
        self.views: tuple[torch.Tensor, ...] | None = None

    def unpack(self, saved: Any) -> torch.Tensor:
        tensor = _unpack(saved)  # Also checks the original version counter.
        if not isinstance(saved, _Saved):
            return tensor
        if saved not in self.indices:
            # Resident activations stay in place. Require a successful original
            # tensor unpack during shadow backward, including its version check.
            if self.key in self.runtime.shadow_keys and self.key in self.runtime.resident:
                self.runtime.checked_resident.add(self.key)
            return tensor
        if self.runtime.compute_stream is not None and torch.cuda.current_stream() != self.runtime.compute_stream:
            raise RuntimeError("Cannot consume a decoder ring lease on an auxiliary stream")
        if self.views is None:
            group = self.runtime.plan[self.key]
            self.runtime.transfer(group)  # Defensive on-demand reload if no boundary fired.
            self.views = self.runtime.read(self.key)
        return self.views[self.indices[saved]].as_strided(saved.shape, saved.stride)


# A factory receives the concrete module, the original Megatron boundary
# (which may include norms and residuals), and a named candidate wrapper.
Adapter = Callable[[nn.Module, Callable, Callable[[str, Callable], Callable]], Callable | None]
_adapters: dict[type[nn.Module], Adapter] = {}
_replay_adapters: dict[type[nn.Module], Callable] = {}


def register_offload_adapter(
    module_type: type[nn.Module],
    adapter: Adapter | Callable[[nn.Module, OperatorReplay], bool | None],
    *,
    replay: bool = False,
) -> None:
    """Register on every rank before installing offload. Match exact types only.

    With replay=True register a decoder layer factory (layer, ops). Declare
    outputs below autograd, defer replacements with ops.bind and return True.
    Declining any layer keeps the entire group on the saved-tensor path.

    Otherwise return None to decline a module, or return an equivalent forward using
    wrap(name, fn) for disjoint, single-use checkpoint regions. Preserve the
    original boundary signature, residuals, RNG and collective order. Code
    outside those regions stays live when the group is split. A factory must
    not mutate the model or install its own saved-tensor hooks.
    """
    if not isinstance(module_type, type) or not issubclass(module_type, nn.Module) or not callable(adapter):
        raise TypeError("Expected an nn.Module type and a callable offload adapter")
    registry = _replay_adapters if replay else _adapters
    if module_type in registry:
        raise ValueError(f"Duplicate offload adapter for {module_type.__qualname__}")
    registry[module_type] = adapter


def boundaries(layer: nn.Module) -> Iterator[tuple[nn.Module, str, str, nn.Module | None]]:
    """Keep Megatron's sublayer boundaries but resolve adapters on the inner module."""
    if hasattr(layer, "_forward_attention") and hasattr(layer, "_forward_mlp"):
        yield layer, "_forward_attention", "self_attention", getattr(layer, "self_attention", None)
        yield layer, "_forward_mlp", "mlp", getattr(layer, "mlp", None)
    elif hasattr(layer, "inner_layer") or hasattr(layer, "mixer"):
        yield layer, "forward", "hybrid", getattr(layer, "inner_layer", getattr(layer, "mixer", None))
    else:
        for name in ("self_attention", "mlp"):
            module = getattr(layer, name, None)
            if isinstance(module, nn.Module):
                yield module, "forward", name, module


def bind_boundary(
    module: nn.Module | None,
    forward: Callable,
    index: int,
    kind: str,
    runtime: AdaptiveOffloadRuntime,
    layer: nn.Module,
) -> tuple[Callable, dict[Key, str]]:
    """Bind exactly one source of candidates before calibration."""
    adapter = _adapters.get(type(module))
    if adapter is not None:
        keys = {}

        def candidate(name: str, fn: Callable) -> Callable:
            if not isinstance(name, str) or not name.strip() or not callable(fn):
                raise ValueError("Expected a named offload candidate and a callable")
            key = (index, f"{kind}.{name}")
            if key in keys:
                raise ValueError(f"Duplicate offload candidate {key}")
            keys[key] = key[1]
            return runtime._wrap(layer, key, fn)

        specialized = adapter(module, forward, candidate)
        if specialized is not None:
            if not callable(specialized) or not keys:
                raise ValueError("Offload adapter must return a forward with named candidates or None")

            @wraps(forward)
            def dispatch(*args: Any, **kwargs: Any) -> Any:
                if runtime.micro < 0 or not layer.training or torch.is_inference_mode_enabled():
                    return forward(*args, **kwargs)
                if runtime.step < 3 or runtime.live or not runtime.shadow_keys.isdisjoint(keys):
                    return specialized(*args, **kwargs)
                return forward(*args, **kwargs)

            return dispatch, keys

    key = (index, kind)
    return runtime._wrap(layer, key, forward), {key: kind}
