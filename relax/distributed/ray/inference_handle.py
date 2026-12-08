# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Start and stop the managed rollout actors."""

import time
from copy import deepcopy
from typing import Any

import ray

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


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


def create_managed_rollout(args: Any, pg: Any, data_source: Any, runtime_env: Any) -> tuple[Any, Any, int]:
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
        ray.get(manager.attach_worker.remote(worker))
        count = ray.get(worker.get_num_rollout_per_epoch.remote())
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
            ray.get(manager.pool_call.remote("check_weights", action="snapshot"))
            ray.get(manager.pool_call.remote("check_weights", action="reset_tensors"))
        if args.offload_rollout:
            ray.get(manager.pool_call.remote("offload"))
        return manager, worker, count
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
