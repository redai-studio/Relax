# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Operator-requested role replacement while the controller holds admission
closed."""

import os
import time
from argparse import Namespace
from collections.abc import Callable
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from typing import Any

import ray

from relax.hot_tune.reconfigure import deployment_config
from relax.utils.async_utils import run
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def maintenance_roles(config: Namespace, services: dict, colocated: bool) -> list[str]:
    roles = [str(role) for role in services]
    # Colocated training restores the CPU backup through the tensor updater.
    if "actor" in roles and (
        (config.offload_train and not colocated)
        or config.ckpt_format != "torch_dist"
        or (config.actor_num_nodes > 1 and not config.save)
    ):
        logger.warning("Actor restart requires colocated or resident training and a shared torch_dist checkpoint")
        roles.remove("actor")
    return roles


def maintain_role(
    config: Namespace, services: dict, role: str, state: Any, step: int, colocated: bool, check: Callable[[], None]
) -> None:
    with ExitStack() as resources:
        actor_resume = None
        if role == "actor":
            root = config.save or config._hot_tune.directory
            if root:
                os.makedirs(root, exist_ok=True)
            directory = resources.enter_context(TemporaryDirectory(prefix=".actor-restart-", dir=root))
            actor = services["actor"].handle
            if colocated:
                # The drained Rollout may still own the weight and KV pools. Free
                # them before waking the old Actor or constructing its replacement.
                manager = run(services["rollout"].get_rollout_manager())
                ray.get(manager.offload.remote(), timeout=config.rollout_http_timeout)
            version = actor.save_for_restart.remote(directory, step).result(timeout_s=660)
            check()
            if not colocated:
                peers = [actor.disconnect_actor.remote()]
                if "actor_fwd" in services:
                    peers.append(services["actor_fwd"].handle.disconnect_actor.remote())
                for peer in peers:
                    peer.result(timeout_s=120)
            actor_resume = (directory, step, version)
        _replace_role(services[role], role, state, actor_resume, check)


def _replace_role(
    service: Any, role: str, state: Any, actor_resume: tuple[str, int, int] | None, check: Callable[[], None]
) -> None:
    service.stop_for_recovery(check)
    ray.get(state.mark_stopped.remote(role))
    while True:
        check()
        status = ray.get(state.control.remote(role), timeout=5)
        if status["phase"] == "failed":
            raise RuntimeError(f"Concurrent failure during {role} maintenance: {status['error']}")
        if status["phase"] == "starting":
            check()
            config = deployment_config(service.config, status["overrides"])
            error = service.start_role(actor_resume, config=config)
            if error is None:
                return
            ray.get(state.mark_stopped.remote(role, error))
        time.sleep(0.5)
