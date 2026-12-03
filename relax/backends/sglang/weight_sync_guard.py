# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Guard actual scheduler allocations during direct weight updates."""

import inspect
from collections.abc import Callable
from functools import wraps
from typing import Any


_NATIVE_WEIGHT_OPERATIONS = (
    "release_memory_occupation",
    "resume_memory_occupation",
    "begin_weight_update",
    "end_weight_update",
    "post_process_weights",
    "finalize_pending_bf16_weights",
    "update_weights_from_disk",
    "update_weights_from_distributed",
    "update_weights_from_tensor",
    "update_weights_from_ipc",
    "check_weights",
)
_OPTIONAL_WEIGHT_OPERATIONS = frozenset(
    {"begin_weight_update", "end_weight_update", "finalize_pending_bf16_weights", "check_weights"}
)


def _native_models(manager: Any) -> tuple:
    """Resolve every model through the actual manager's runner interface."""
    selector = getattr(manager, "_select_runners", None)
    if callable(selector):
        return tuple(runner.weight_updater.get_model() for _, runner in selector("all"))
    # SGLang v0.5.17 and other managers without _select_runners keep the
    # target runner on the TP worker. Resolve their draft through the native helper;
    # an unrecognized draft layout must never bypass the allocation guard.
    models = [manager.tp_worker.model_runner.model]
    if manager.draft_worker is not None:
        from sglang.srt.managers.scheduler_components.weight_updater import _get_draft_model_runner

        runner = _get_draft_model_runner(manager.draft_worker)
        if runner is None:
            raise NotImplementedError("Unsupported SGLang draft runner for the native weight guard")
        models.append(runner.model)
    return tuple(models)


class _WorkerWeightGuard:
    def __init__(self, manager: Any) -> None:
        self.manager = manager
        self.models: tuple = ()
        self.failed = False

    def refresh(self) -> None:
        import torch

        if self.failed:
            raise RuntimeError("Native weight allocations are quarantined")
        models = _native_models(self.manager)
        if not models or any(not isinstance(model, torch.nn.Module) for model in models):
            raise RuntimeError("Native weight guard cannot resolve every actual model")
        if any(getattr(model, "_relax_native_weight_guard", self) is not self for model in models):
            raise RuntimeError("Native weights belong to another scheduler guard")
        for model in models:
            model._relax_native_weight_guard = self
        self.models = models


def _guard_native_weights(manager: Any, operation: str) -> _WorkerWeightGuard:
    import torch.distributed as dist

    guard, error = None, None
    try:
        guard = getattr(manager.tp_worker, "_relax_native_weight_guard", None)
        if guard is None:
            guard = _WorkerWeightGuard(manager)
            manager.tp_worker._relax_native_weight_guard = guard
        if guard.manager is not manager:
            raise RuntimeError("Native weight manager incarnation changed")
        guard.refresh()
    except Exception as exc:
        error = str(exc)
    try:
        outcomes = [None] * dist.get_world_size(manager.tp_cpu_group)
        dist.all_gather_object(outcomes, (operation, error), group=manager.tp_cpu_group)
        if any(name != operation or problem is not None for name, problem in outcomes):
            raise RuntimeError(f"Native weight lifetime guard rejected {operation}: {outcomes}")
    except BaseException:
        if guard is not None:
            guard.failed = True
        raise
    return guard


def install_native_weight_guard(manager_type: type | None = None) -> None:
    """Guard every SGLang mutation of a model after an IPC update failure."""
    if manager_type is None:
        from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager

        manager_type = SchedulerWeightUpdaterManager
    originals = {}
    for name in _NATIVE_WEIGHT_OPERATIONS:
        method = getattr(manager_type, name, None)
        if method is None and name in _OPTIONAL_WEIGHT_OPERATIONS:
            continue
        expected = ("self",) if name == "finalize_pending_bf16_weights" else ("self", "recv_req")
        if not callable(method) or tuple(inspect.signature(method).parameters) != expected:
            raise NotImplementedError(f"Unsupported SGLang native weight entry: {name}")
        originals[name] = method
    updates = {name for name in dir(manager_type) if name.startswith("update_weights_from_")}
    if not updates <= set(originals):
        raise NotImplementedError("Unsupported SGLang native weight mutation interface")
    if all(getattr(method, "_relax_native_weight_guard", False) for method in originals.values()):
        return
    if any(getattr(method, "_relax_native_weight_guard", False) for method in originals.values()):
        raise RuntimeError("SGLang native weight guards were partially installed")

    def wrapped(name: str, method: Callable) -> Callable:
        @wraps(method)
        def guarded(self, *args, **kwargs):
            guard = _guard_native_weights(self, name)
            try:
                for model in guard.models:
                    model.__dict__.pop("_relax_weight_sync_reply", None)
                result = method(self, *args, **kwargs)
                if guard.failed:
                    raise RuntimeError("Native weight loader quarantined the model")
                replies = [model.__dict__.pop("_relax_weight_sync_reply", None) for model in guard.models]
                replies = [reply for reply in replies if reply is not None]
                if replies and result.success is True:
                    if name != "update_weights_from_tensor" or len(replies) != 1:
                        raise RuntimeError("Unexpected expert prepare response")
                    result.message = replies[0]
                return result
            except BaseException:
                guard.failed = True
                raise
            finally:
                for model in guard.models:
                    model.__dict__.pop("_relax_weight_sync_reply", None)

        guarded._relax_native_weight_guard = True
        return guarded

    for name, method in originals.items():
        setattr(manager_type, name, wrapped(name, method))
