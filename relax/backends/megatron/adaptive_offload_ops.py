# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Operator output replay inside a native Megatron checkpoint."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING, NamedTuple

import torch


if TYPE_CHECKING:
    from relax.backends.megatron.adaptive_offload_runtime import AdaptiveOffloadRuntime


Key = tuple[int, str]
_mode = ContextVar("offload_policy", default="recompute")


@contextmanager
def offload(mode: str) -> Iterator[None]:
    """Set the storage policy for operators or submodules registered in this scope."""
    if mode not in ("cpu", "resident", "recompute"):
        raise ValueError(f"Unknown offload policy: {mode}")
    token = _mode.set(mode)
    try:
        yield
    finally:
        _mode.reset(token)


class OutputSpec(NamedTuple):
    mode: str
    collective: bool


_scope = ContextVar("adaptive_operator_scope", default=None)


def current_replay() -> tuple[AdaptiveOffloadRuntime, int, bool] | None:
    """Return the active decoder call, even inside a no-grad autograd.Function.forward."""
    return _scope.get()


class OperatorReplay:
    """Stage bindings until every layer of a checkpoint has accepted replay."""

    def __init__(self, runtime: AdaptiveOffloadRuntime, index: int) -> None:
        self.runtime = runtime
        self.index = index
        self.width = runtime.width
        self.outputs: dict[Key, OutputSpec] = {}
        self.bindings = []
        self.installers = []
        self.layouts = []

    def bind(self, owner: object, name: str, replacement: Callable) -> None:
        if not callable(getattr(owner, name)) or not callable(replacement):
            raise TypeError(f"Expected callable operator binding for {name}")
        if any(o is owner and n == name for o, n, _ in self.bindings):
            raise ValueError(f"Duplicate operator binding for {name}")
        self.bindings.append((owner, name, replacement))

    def on_install(self, install: Callable) -> None:
        self.installers.append(install)

    def on_layout(self, update: Callable) -> None:
        self.layouts.append(update)

    def declare(self, name: str, *, collective: bool = False) -> Key:
        key = self.index, name
        if not name or not name.strip() or key in self.outputs:
            raise ValueError(f"Invalid or duplicate operator {key}")
        self.outputs[key] = OutputSpec(_mode.get(), collective)
        return key

    def wrap(self, name: str, kernel: Callable) -> Callable:
        """Cache a pure, single-use tensor kernel below its autograd boundary."""
        key = self.declare(name)

        @wraps(kernel)
        def call(*args, **kwargs):
            scope = current_replay()
            if scope is None or scope[0] is not self.runtime or scope[1] != self.index:
                return kernel(*args, **kwargs)
            if torch.is_grad_enabled():
                raise RuntimeError("Operator replay must run inside the original autograd.Function.forward")
            runtime, _, replay = scope
            if replay and runtime.hit(key):
                return runtime.read(key)[0]
            out = kernel(*args, **kwargs)
            runtime.finish(key, replay, (out,))
            return out

        return call

    def scope(self, layer: torch.nn.Module) -> Callable:
        original = layer.forward

        @wraps(original)
        def forward(*args, **kwargs):
            if self.runtime.micro < 0 or not layer.training or torch.is_inference_mode_enabled():
                return original(*args, **kwargs)
            token = _scope.set((self.runtime, self.index, torch.is_grad_enabled()))
            try:
                return self.runtime.run(original, *args, **kwargs)
            finally:
                _scope.reset(token)

        return forward


def replay_factories(layers: list[torch.nn.Module]) -> dict[type, Callable]:
    """Resolve explicit registrations first. Keep built-ins local to this decoder."""
    from relax.backends.megatron.adaptive_offload_submodules import _replay_adapters
    from relax.utils.env import Envs

    factories = dict(_replay_adapters)
    if Envs.RELAX_QWEN38_QSA_FUSED_ATTENTION == "triton_v2" and any(
        type(getattr(getattr(layer, "self_attention", None), "core_attention", None)).__name__ == "QSACoreAttention"
        for layer in layers
    ):
        from relax.models.qwen3_8.adaptive_offload import bind_qwen4

        for layer in layers:
            factories.setdefault(type(layer), bind_qwen4)
    return factories


def replay_group(runtime, group, start, factories, uses):
    staged = []
    for index, layer in enumerate(group, start + 1):
        factory = factories.get(type(layer))
        if factory is None or uses[id(layer)] > 1:
            return []
        ops = OperatorReplay(runtime, index)
        if not factory(layer, ops):
            return []
        if not ops.outputs or any(uses[id(owner)] > 1 for owner, _, _ in ops.bindings):
            return []
        ops.bind(layer, "forward", ops.scope(layer))
        staged.append(ops)
    return staged
