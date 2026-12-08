# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Serializable compatibility surface for the Rollout manager's consumers."""

from dataclasses import dataclass
from typing import Any


WORKLOAD_METHODS = frozenset(
    {
        "generate",
        "drain_eval_judges",
        "run_predict",
        "eval",
        "drain_eval_judges",
        "reset_data_window",
        "save",
        "load",
        "get_num_rollout_per_epoch",
        "get_dynamic_global_batch_size",
        "reload_function_by_name",
        "reload_all_functions",
        "reload_module",
        "get_loaded_modules",
        "get_loaded_functions_info",
    }
)


@dataclass(frozen=True)
class ManagedRolloutHandle:
    """Keep Actor/Controller interfaces while separating workload and GPU
    ownership."""

    inference_manager: Any
    worker: Any

    def __getattr__(self, method: str) -> Any:
        if method.startswith("_"):
            raise AttributeError(method)
        if method in WORKLOAD_METHODS:
            return getattr(self.worker, method)
        return _PoolCall(self, method)


@dataclass(frozen=True)
class _PoolCall:
    handle: ManagedRolloutHandle
    method: str

    def remote(self, *args: Any, **kwargs: Any) -> Any:
        if self.method in {"offload", "get_status"}:
            return getattr(self.handle.inference_manager, self.method).remote()
        if self.method == "dispose":
            from relax.distributed.ray.inference_manager import dispose_managed_rollout

            return dispose_managed_rollout.remote(self.handle.inference_manager, self.handle.worker)
        return self.handle.inference_manager.pool_call.remote(self.method, *args, **kwargs)


def shared_task_enabled(args: Any) -> bool:
    """Prepare a task owner whenever the job deploys a GPU rollout role."""
    from relax.engine.sft.runtime import is_offline_mode

    if getattr(args, "inference_recovery", False) or getattr(args, "debug_train_only", False):
        return False
    if is_offline_mode(args) and getattr(args, "sft_predict_interval", None) is None:
        return False
    if not args.resource.get("rollout", (0, 0))[1]:
        return False
    if (
        (getattr(args, "_genrm_instances_resolved", None) or "teacher" in args.resource)
        and getattr(args, "colocate", False)
        and not getattr(args, "hybrid", False)
        and getattr(args, "offload_rollout", None) is False
        and not getattr(args, "debug_rollout_only", False)
    ):
        raise ValueError("Training with inference roles on training GPU bundles requires --offload-rollout.")
    return True
