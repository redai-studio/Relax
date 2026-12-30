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

from relax.distributed.settlement import wait_all
from relax.hot_tune.mode import actor_replay
from relax.hot_tune.reconfigure import deployment_config
from relax.utils.async_utils import run
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


class ActorReplay:
    """Keep the launch configuration and the outstanding first update on the Actor service."""

    @classmethod
    def for_role(cls, config: Namespace, role: str) -> "ActorReplay | None":
        if role == "actor" and actor_replay(config):
            config._actor_replay_directory = config._replay_root
            return cls(config)
        return None

    def __init__(self, config: Namespace) -> None:
        self.base = config
        self.first_step: int | None = None

    def rebuild(self, group: Any, step: int, overrides: dict) -> tuple[Namespace, list[dict]]:
        config = deployment_config(self.base, overrides)
        ranks = wait_all(group.async_inference_call("rebuild_rl_state", config))
        versions = {r["weight_version"] for r in ranks}
        if len(versions) != 1:
            raise RuntimeError(f"Inconsistent Actor publication versions: {versions}")
        self.first_step = step
        return config, ranks

    def after_train(self, group: Any, state: Any, step: int) -> None:
        if self.first_step == step:
            if not all(wait_all(group.async_inference_call("replay_optimizer_updated"))):
                raise RuntimeError("A replay rank skipped the first optimizer update")
            ray.get(state.replay_updated.remote(step))
            self.first_step = None


def maintenance_roles(config: Namespace, services: dict, colocated: bool) -> list[str]:
    roles = [str(role) for role in services]
    # Colocated training restores the CPU backup through the tensor updater.
    if (
        "actor" in roles
        and not actor_replay(config)
        and (
            (config.offload_train and not colocated)
            or config.ckpt_format != "torch_dist"
            or (config.actor_num_nodes > 1 and not config.save)
        )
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
            actor = services["actor"].handle
            if colocated:
                # The drained Rollout may still own the weight and KV pools. Free
                # them before waking the old Actor or constructing its replacement.
                manager = run(services["rollout"].get_rollout_manager())
                ray.get(manager.offload.remote(), timeout=config.rollout_http_timeout)
            replay = actor_replay(config) and ray.get(state.control.remote(role)).get("actor_replay")
            if not replay:
                root = config.save or config._hot_tune.directory
                if root:
                    os.makedirs(root, exist_ok=True)
                directory = resources.enter_context(TemporaryDirectory(prefix=".actor-restart-", dir=root))
                version = actor.save_for_restart.remote(directory, step).result(timeout_s=660)
                actor_resume = (directory, step, version)
            check()
            if not colocated:
                peers = [actor.disconnect_actor.remote()]
                if "actor_fwd" in services:
                    peers.append(services["actor_fwd"].handle.disconnect_actor.remote())
                for peer in peers:
                    peer.result(timeout_s=120)
            if replay:
                ray.get(state.mark_stopped.remote(role))
                status = ray.get(state.control.remote(role))
                if status["phase"] != "starting":
                    raise RuntimeError(f"Actor replay did not enter starting: {status['phase']}")
                ray.get(services["rollout"].data_source.rewind_for_actor_replay.remote(), timeout=120)
                ranks = actor.rebuild_for_replay.remote(step, status["overrides"]).result(timeout_s=660)
                ray.get(state.replay_ready.remote(step, ranks))
                return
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
