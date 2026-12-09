# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from typing import Any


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
