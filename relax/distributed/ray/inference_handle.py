# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Serializable compatibility surface for the Rollout manager's consumers."""

import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import ray

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


WORKLOAD_METHODS = frozenset(
    {
        "generate",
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
        if self.method == "dispose":
            return dispose_managed_rollout.remote(self.handle.inference_manager, self.handle.worker)
        return self.handle.inference_manager.pool_call.remote(self.method, *args, **kwargs)


def use_managed_rollout(args: Any) -> bool:
    """Choose a complete task path once; unsupported consumers keep the old
    path.

    Custom and local hooks, Agentic sessions, and native engines still depend
    on the original actor identity and use the legacy task path.
    """
    from relax.engine.sft.runtime import is_offline_mode

    standard = "relax.engine.rollout.sglang_rollout.generate_rollout"
    return not (
        is_offline_mode(args)
        or (bool(getattr(args, "_genrm_instances_resolved", None)) and bool(getattr(args, "colocate", False)))
        or (bool(getattr(args, "use_opd", False)) and bool(getattr(args, "colocate", False)))
        or bool(getattr(args, "use_agentic_rollout", False))
        or bool(getattr(args, "rollout_engine_class_path", None))
        or bool(getattr(args, "use_distributed_post", False))
        or bool(getattr(args, "custom_reward_post_process_path", None))
        or bool(getattr(args, "custom_convert_samples_to_train_data_path", None))
        or bool(getattr(args, "debug_train_only", False))
        or bool(getattr(args, "rollout_external", False))
        or bool(getattr(args, "custom_generate_function_path", None))
        or bool(getattr(args, "custom_dataset_class_path", None))
        or getattr(args, "rollout_function_path", standard) != standard
        or getattr(args, "eval_function_path", standard) not in (None, standard)
        or any(
            getattr(dataset, "custom_generate_function_path", None) for dataset in getattr(args, "eval_datasets", [])
        )
    )


@ray.remote(num_cpus=0)
def dispose_managed_rollout(manager: Any, worker: Any) -> None:
    """Release the CPU owner after cleanup, including on global restarts."""
    ray.get(manager.close_managed.remote(worker))
    ray.kill(manager)


def create_managed_rollout(args: Any, pg: Any, data_source: Any, runtime_env: Any) -> tuple[Any, Any]:
    """Create a complete managed task, rolling back every partial startup."""
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    from relax.core.node_group_affinity import require_control_plane_resource_on_node, with_control_plane_affinity
    from relax.distributed.ray.placement_group import _get_head_node_id
    from relax.distributed.ray.rollout import RolloutManager
    from relax.distributed.ray.rollout_worker import RolloutWorker
    from relax.utils.agentic_obs.startup import record_run_startup

    node = _get_head_node_id()
    require_control_plane_resource_on_node(args, node)
    options = with_control_plane_affinity(
        args,
        {
            "num_cpus": 1,
            "num_gpus": 0,
            "runtime_env": runtime_env,
            "scheduling_strategy": NodeAffinitySchedulingStrategy(node_id=node, soft=False),
        },
    )
    manager = RolloutManager.options(**options, max_concurrency=4096).remote(args, pg, inference_only=True)
    worker = None
    try:
        address = ray.get(manager.start_managed.remote())
        worker_args = deepcopy(args)
        worker_args.sglang_router_ip = address["router_ip"]
        worker_args.sglang_router_port = address["router_port"]
        worker_args._inference_manager_handle = manager
        worker = RolloutWorker.options(**options).remote(worker_args, data_source, manager)
        handle = ManagedRolloutHandle(manager, worker)
        count = ray.get(handle.get_num_rollout_per_epoch.remote())
        args.num_rollout_per_epoch = count
        if args.num_epoch is not None:
            epoch_count = count * args.num_epoch
            args.num_rollout = min(args.num_rollout, epoch_count) if args.num_rollout is not None else epoch_count
        evaluation_only = (
            args.num_rollout == 0
            and args.debug_rollout_only
            and args.eval_interval is not None
            and not args.skip_eval_before_train
        )
        if args.num_rollout is None or (args.num_rollout <= 0 and not evaluation_only):
            raise ValueError(f"Invalid resolved num_rollout: {args.num_rollout}")
        ray.get(worker.configure.remote(args.num_rollout, count))
        record_run_startup(args)
        if args.check_weight_update_equal:
            ray.get(handle.check_weights.remote(action="snapshot"))
            ray.get(handle.check_weights.remote(action="reset_tensors"))
        if args.offload_rollout:
            ray.get(handle.offload.remote())
        return handle, count
    except BaseException:
        while True:
            try:
                ray.get(manager.close_managed.remote(worker))
                break
            except ray.exceptions.ActorDiedError:
                raise
            except Exception:
                logger.exception("Retrying unconfirmed rollout startup cleanup")
                time.sleep(2)
        ray.kill(manager)
        raise


def use_managed_auxiliary(args: Any) -> bool:
    """Use independent ownership for non-colocated auxiliary roles."""
    return not getattr(args, "colocate", False) and use_managed_rollout(args)
