# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Coordinate a Rollout cutover with the existing all-rank weight transfer."""

from typing import Any

import ray
import torch.distributed as dist

from relax.utils.async_utils import run
from relax.utils.distributed_utils import get_gloo_group


def sync_rollout_update(manager: Any, client: Any, rollout_only: bool) -> list[str]:
    from relax.engine.lora_versions.training import run_on_training_rank_zero

    def publish(recipients: list[str]) -> bool:
        weight = str(client.backend.weight_version)
        return ray.get(manager.publish_rollout_update.remote(weight, recipients))

    try:
        prepared = run_on_training_rank_zero(
            lambda: ray.get(manager.prepare_rollout_update.remote()),
            phase="Rollout update preparation",
        )
        recipients = run(client.update_weights_for_rollout(rollout_only, False))
        if not prepared or run_on_training_rank_zero(lambda: publish(recipients), phase="Rollout update publication"):
            return recipients
        recipients = run(client.update_weights_for_rollout(True, False))
        if not run_on_training_rank_zero(lambda: publish(recipients), phase="Rollout update restoration"):
            raise RuntimeError("Rollout update restoration did not complete")
        return recipients
    except Exception as error:
        if dist.get_rank(group=get_gloo_group()) == 0:
            ray.get(manager.fail_rollout_update.remote(str(error)))
        raise


def prepare_colocate_update(args: Any, manager: Any, genrm: Any) -> None:
    from relax.hot_tune.rollout import update_directory, uses_colocate_pool

    if update_directory(args) is not None and uses_colocate_pool(args):
        group = get_gloo_group()
        update_error = [None]
        if dist.get_rank(group) == 0:
            try:
                ray.get(manager.prepare_colocate_update.remote(genrm))
            except Exception as exc:
                update_error[0] = str(exc)
        dist.broadcast_object_list(update_error, src=0, group=group)
        if update_error[0] is not None:
            raise RuntimeError(f"Colocate update failed: {update_error[0]}")
