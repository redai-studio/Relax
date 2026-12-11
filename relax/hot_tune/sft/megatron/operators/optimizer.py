# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Transactional optimizer-step scopes without rebuilding resident state."""

import inspect
import os
from argparse import Namespace
from functools import partial, wraps
from pathlib import Path
from typing import Any

import torch

from relax.hot_tune.sft.protocol import PreparedUpdate

from .bindings import RuntimeArtifact, prepare_bindings


CALL_SITE = "sft.optimizer"
ABI = "megatron-chained-optimizer-v1"


def _storage(optimizer: Any) -> tuple:
    """Identify persistent parameter/state storage; gradients are
    disposable."""
    parameters = {}
    states = {}
    visited = set()
    offloaders = {}

    def collect(value, destination):
        if isinstance(value, torch.Tensor):
            destination[id(value)] = (id(value), value.data_ptr())
        elif isinstance(value, dict):
            for child in value.values():
                collect(child, destination)
        elif isinstance(value, (list, tuple)):
            for child in value:
                collect(child, destination)

    def collect_canonical(canonical, binding):
        # A CUDA binding can be a disposable transfer window. A CPU binding
        # must still alias the persistent canonical destination.
        if not isinstance(binding, torch.Tensor):
            collect(binding, states)
            return
        pointer = canonical.data_ptr()
        if binding.device.type == "cpu":
            pointer = binding.data_ptr()
        states[id(canonical)] = (id(canonical), pointer)

    def collect_state(current, manager):
        state = getattr(current, "state", {})
        if manager is None:
            collect(state, states)
            return
        for parameter, values in state.items():
            if not manager.is_param_offloaded(parameter) or not isinstance(values, dict):
                collect(values, states)
                continue
            canonical_state = manager._cpu_state.get(parameter, {})
            for key, value in values.items():
                master = key == "master_param" and manager._master_in_optimizer_state
                canonical = manager._cpu_master.get(parameter) if master else canonical_state.get(key)
                if isinstance(canonical, torch.Tensor):
                    collect_canonical(canonical, value)
                elif (
                    isinstance(value, torch.Tensor)
                    and value.is_cuda
                    and (master or manager._is_offloadable_state(parameter, key, value))
                ):
                    # Selected GPU state has no persistent storage contract:
                    # canonical CPU buffers materialize lazily on first offload.
                    continue
                else:
                    collect(value, states)

    def visit(current):
        if current is None or id(current) in visited:
            return
        visited.add(id(current))
        manager = getattr(current, "_optimizer_state_offloader", None)
        if manager is not None:
            offloaders[id(manager.optimizer)] = manager
        else:
            manager = offloaders.get(id(current))
        children = getattr(current, "chained_optimizers", None)
        if children is not None:
            # ChainedOptimizer.optimizer asserts for multi-child chains.
            for child in children:
                visit(child)
            return
        for group in getattr(current, "param_groups", ()):
            for parameter in group.get("params", ()):
                if (
                    manager is not None
                    and manager.is_param_offloaded(parameter)
                    and id(parameter) in manager._explicit_master_param_ids
                ):
                    # MCore-owned masters also use transient param.data bindings.
                    # Keep parameter identity strict and audit their CPU storage.
                    parameters[id(parameter)] = (id(parameter), 0)
                    canonical = manager._cpu_master.get(parameter)
                    if canonical is not None:
                        collect_canonical(canonical, parameter)
                else:
                    collect(parameter, parameters)
        collect_state(current, manager)
        visit(getattr(current, "optimizer", None))
        for child in getattr(current, "sub_optimizers", ()):
            visit(child)

    visit(optimizer)
    return tuple(sorted(parameters.values())), tuple(sorted(states.values()))


class RuntimeOptimizerPatch(RuntimeArtifact):
    """Bind the actual optimizer call, including early-return/error cleanup.

    A skipped optimizer call never enters the artifact. The binding itself is
    owned by the normal update transaction and is always restored on rollback.
    """

    call_site = CALL_SITE
    abi = ABI
    level = 1

    def __init__(self, args: Namespace, inbox: Path, directory: Path) -> None:
        super().__init__(args, inbox, directory)
        from megatron.core.optimizer.optimizer import ChainedOptimizer

        self.owner = ChainedOptimizer
        self.native = None

    def prepare(self, candidate: dict[str, Any]) -> PreparedUpdate:
        digest, artifact = self.load_artifact(candidate)
        implementation = self.entry(artifact, "step")
        inspect.signature(implementation).bind(None, None, (), {})
        if self.native is None:
            self.native = self.owner.step
        reused = True
        native = self.native

        @wraps(native)
        def invoke(optimizer, *args, **kwargs):
            nonlocal reused
            before = _storage(optimizer)
            try:
                return implementation(partial(native, optimizer), optimizer, args, kwargs)
            finally:
                after = _storage(optimizer)
                # Lazy first-step moments may be new; existing state must stay.
                reused = reused and before[0] == after[0] and set(before[1]) <= set(after[1])

        prepared = prepare_bindings(digest, [(self.owner, "step", invoke)], per_step=True)

        def witness():
            result = prepared.witness()
            return {
                **result,
                "executed": result["executed"] and reused,
                "optimizer_storage_reused": reused,
                "pid": os.getpid(),
            }

        return PreparedUpdate(digest, prepared.commit, prepared.rollback, witness)
