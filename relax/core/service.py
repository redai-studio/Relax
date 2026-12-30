# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import importlib
import os
import threading
import time
from argparse import Namespace
from collections.abc import Callable
from typing import Any

import ray
import requests
from ray import serve
from ray.util.placement_group import remove_placement_group

from relax.core.node_group_affinity import (
    require_control_plane_resource_on_node,
    with_control_plane_affinity,
)
from relax.distributed.ray.placement_group import (
    _require_node_group_markers,
    baseline_placement_timeout,
    create_placement_group,
)
from relax.utils.fault_events.models import RecoveryEvidence
from relax.utils.fault_events.recovery import observe_recovery
from relax.utils.logging_utils import get_logger
from relax.utils.utils import get_serve_url, recovery_load_path


__all__ = ["Service", "_require_node_group_markers", "create_placement_group"]


logger = get_logger(__name__)


class Service:
    def __init__(
        self,
        cls: Any,
        role: str,
        healthy: Any,
        config: Namespace,
        num_gpus: int = 0,
        data_source: Any | None = None,
        actor_rollout_pgs: Any | None = None,
        runtime_env=None,
        *,
        defer_deploy: bool = False,
    ) -> None:
        """Service wrapper that deploys a Ray Serve deployment.

        Args:
            cls: The serve-deployment class (callable) to bind and deploy.
            role: Name of the role (e.g. "actor", "rollout").
            healthy: Remote health manager actor handle.
            config: Runtime configuration (Namespace or DictConfig).
            num_gpus: Number of GPUs to allocate for this service.
            data_source: Optional data source actor or factory used by rollout.
            actor_rollout_pgs: Optional placement group for colocated actor-rollout.
            runtime_env: Optional Ray runtime environment dict for the service.
            defer_deploy: Allocate resources without deploying until ``deploy`` is called.
        """
        logger.info(
            f"[{role}] Initializing service with num_gpus={num_gpus}, actor_rollout_pgs={actor_rollout_pgs is not None}"
        )
        self.config = config
        self.role = role
        self.healthy = healthy
        self.num_gpus = num_gpus
        self.cls = cls
        self.data_source = data_source
        self.runtime_env = runtime_env
        self._is_shared_pgs = actor_rollout_pgs is not None
        self._deployed = False
        self._task_ref: Any | None = None
        self._heartbeat_thread: threading.Thread | None = None
        self._stop_heartbeat = threading.Event()
        if actor_rollout_pgs is not None:
            pgs = actor_rollout_pgs
        elif num_gpus == 0:
            pgs = None
        else:
            pgs = create_placement_group(
                num_gpus=num_gpus,
                node_group_affinity=self.config.enable_affinity,
                timeout=baseline_placement_timeout(self.config),
            )
        self.pgs = pgs
        logger.info(f"[{role}] Placement group initialized: {pgs}")

        if not defer_deploy:
            self.deploy()

    def deploy(self) -> None:
        """Deploy a prepared service exactly once."""
        if self._deployed:
            raise RuntimeError(f"[{self.role}] Service has already been deployed")
        try:
            self._deploy(self.pgs)
        except Exception:
            # A failed Serve deployment can leave the PG allocated even though
            # this wrapper never becomes visible to the Controller.
            try:
                serve.delete(self.role)
            except Exception as exc:
                logger.warning(f"[{self.role}] Failed to delete deployment after deploy error: {exc}")
            self._release_placement_group()
            raise
        self._deployed = True
        logger.info(f"[{self.role}] Service deployed successfully")

    def _release_placement_group(self) -> None:
        """Release this service's owned placement group, if any."""
        if self.pgs is None or self._is_shared_pgs:
            return
        pg = self.pgs[0] if isinstance(self.pgs, tuple) else self.pgs
        try:
            remove_placement_group(pg)
        except Exception as exc:
            logger.warning(f"[{self.role}] Failed to release placement group: {exc}")
        else:
            self.pgs = None

    def _deploy(
        self,
        pgs: Any | None = None,
        *,
        actor_resume: tuple[str, int, int] | None = None,
        config: Namespace | None = None,
    ) -> None:
        """Bind and deploy the Ray Serve deployment with the given placement
        group.

        Args:
            pgs: Placement group tuple or None.
            actor_resume: Private checkpoint directory, step and weight version for an Actor restart.
            config: Resolved configuration for this deployment only.
        """
        ray_actor_options = with_control_plane_affinity(
            self.config,
            {"runtime_env": self.runtime_env},
        )
        data_node_ip = os.environ.get("RELAX_SFT_DATA_NODE_IP", "").strip()
        if self.role == "sft" and data_node_ip:
            resource = f"node:{data_node_ip}"
            node = next(
                (node for node in ray.nodes() if node.get("Alive") and node.get("NodeManagerAddress") == data_node_ip),
                None,
            )
            if node is None or node.get("Resources", {}).get(resource, 0) < 0.001:
                raise ValueError(f"SFT data node is not available: {data_node_ip}")
            require_control_plane_resource_on_node(self.config, node["NodeID"])
            ray_actor_options["resources"] = {
                **ray_actor_options.get("resources", {}),
                resource: 0.001,
            }
        actor_options = {"resume": actor_resume} if actor_resume is not None else {}
        from relax.utils.config_serialization import dehydrate_config

        config = dehydrate_config(self.config if config is None else config)
        if self.data_source is not None:
            self.service = self.cls.options(ray_actor_options=ray_actor_options, max_constructor_retry_count=1).bind(
                self.healthy, pgs, config, data_source=self.data_source, runtime_env=self.runtime_env
            )
        else:
            self.service = self.cls.options(ray_actor_options=ray_actor_options, max_constructor_retry_count=1).bind(
                self.healthy, pgs, self.num_gpus, config, self.role, runtime_env=self.runtime_env, **actor_options
            )
        logger.info(f"[{self.role}] Deploying service...")
        actor_ready = getattr(self.config, "_actor_ready", None)
        if actor_ready is None or self._deployed:
            self.handle = serve.run(self.service, name=self.role, route_prefix=f"/{self.role}")
            return

        # A blocking serve.run() can outlive a deleted application and attach to its retry.
        target = serve.RunTarget(self.service, name=self.role, route_prefix=f"/{self.role}")
        (self.handle,) = serve.run_many(
            [target], wait_for_ingress_deployment_creation=False, wait_for_applications_running=False
        )
        del self.config._actor_ready
        ray.get(actor_ready)
        while True:
            app = serve.status().applications.get(self.role)
            if app is None:
                raise RuntimeError(f"Application {self.role} disappeared during startup")
            if app.status == "RUNNING":
                return
            if app.status != "DEPLOYING":
                raise RuntimeError(f"Deploying application {self.role} failed: {app.message or app.status}")
            time.sleep(0.1)

    def _start_heartbeat(self) -> None:
        """Start background heartbeat thread to report health status."""
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            return

        self._stop_heartbeat.clear()

        def _heartbeat_loop():
            while not self._stop_heartbeat.is_set():
                try:
                    self.healthy.update_heartbeat.remote(self.role, 0)
                except Exception as e:
                    logger.debug(f"Heartbeat error for {self.role}: {e}")
                self._stop_heartbeat.wait(10)

        self._heartbeat_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
        self._heartbeat_thread.start()
        logger.info(f"[{self.role}] Heartbeat thread started")

    def _stop_heartbeat_thread(self) -> None:
        """Stop the heartbeat thread."""
        if self._heartbeat_thread is not None:
            self._stop_heartbeat.set()
            self._heartbeat_thread.join()
            self._heartbeat_thread = None
            logger.info(f"[{self.role}] Heartbeat thread stopped")

    def _http_call(
        self, role: str, path: str, method: str = "GET", params: dict | None = None, timeout: float = 30
    ) -> Any:
        """Make an HTTP request to a Ray Serve deployment endpoint.

        This bypasses the Ray Serve handle and the shared AsyncLoopThread event
        loop, avoiding the single-loop deadlock that occurs when restart() is
        invoked from the HealthChecker callback.

        Args:
            role: Service role name (used as route prefix, e.g. "actor").
            path: HTTP path on the deployment (e.g. "/get_step").
            method: HTTP method ("GET" or "POST").
            params: Query parameters (GET) or JSON body (POST).
            timeout: Request timeout in seconds.

        Returns:
            Parsed JSON response.
        """
        base_url = get_serve_url(route_prefix=f"/{role}")
        url = f"{base_url}{path}"
        logger.debug(f"[{self.role}] HTTP {method} {url} params={params}")
        if method.upper() == "GET":
            resp = requests.get(url, params=params, timeout=timeout)
        else:
            resp = requests.post(url, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    def run(self) -> Any:
        """Run the service with fault supervision.

        Returns:
            A Ray Serve ``DeploymentResponse`` (``self.handle`` is a
            DeploymentHandle, so ``.remote()`` does NOT return an ObjectRef).
            Callers must not pass it to ``ray.cancel()``; use its own
            ``.cancel()`` -- see Controller._cancel_pending_tasks.
        """
        self.healthy.set_task_status.remote(self.role, True)
        self._start_heartbeat()
        self._task_ref = self.handle.run.remote()
        return self._task_ref

    async def set_rollout_manager(self, rollout_manager: Any) -> None:
        await self.handle.set_rollout_manager.remote(rollout_manager)

    async def get_rollout_manager(self) -> Any:
        return await self.handle.get_rollout_manager.remote()

    async def set_barriers(self, *, rollout: Any = None, peers: Any = None) -> None:
        await self.handle.set_barriers.remote(rollout=rollout, peers=peers)

    async def set_genrm_manager(self, genrm_manager: Any) -> None:
        await self.handle.set_genrm_manager.remote(genrm_manager)

    async def get_genrm_manager(self, route_key: str | None = None) -> Any:
        """Get the GenRM manager selected by ``route_key``."""
        return await self.handle.get_genrm_manager.remote(route_key)

    async def set_step(self, set_step: int) -> None:
        await self.handle.set_step.remote(set_step)

    async def get_step(self) -> int:
        return await self.handle.get_step.remote()

    async def train(self, step: int, clear_data: bool = True) -> None:
        """Execute a single training step for Actor service.

        Args:
            step: The training step number to execute
            clear_data: Whether to clear data partition after training
        """
        await self.handle.train.remote(step, clear_data=clear_data)

    async def update_weights_fully_async(
        self,
        rollout_only: bool = False,
        actor_fwd_only: bool = False,
        recovery_token: dict | None = None,
    ):
        """Trigger a fully asynchronous weight update for Actor service."""
        return await self.handle.update_weights_fully_async.remote(
            rollout_only=rollout_only, actor_fwd_only=actor_fwd_only, recovery_token=recovery_token
        )

    async def recv_weight_fully_async(self, recovery_token: dict | None = None):
        """Trigger a fully asynchronous weight receive for Actor FWD
        service."""
        return await self.handle.recv_weight_fully_async.remote(recovery_token=recovery_token)

    def rebuild_for_recovery(self, check_current: Callable[[], None]) -> None:
        """Replace only an idle inference role, preserving its placement
        group."""
        self.stop_for_recovery(check_current)
        self._deploy(self.pgs)

    def stop_for_recovery(self, check_current: Callable[[], None]) -> None:
        from ray.util.state import get_actor

        from relax.utils.async_utils import run

        check_current()
        self._stop_heartbeat_thread()
        ray.get(self.healthy.set_task_status.remote(self.role, False))
        # Actor terminates its training group and confirms rank exit before removal.
        children = []
        if self.role == "actor":
            self.handle.stop_for_recovery.remote().result(timeout_s=60)
        elif self.role in ("rollout", "actor_fwd"):
            children = run(asyncio.wait_for(self.handle.stop_for_recovery.remote(), timeout=90))
        identities = [child._actor_id.hex() for child in children]
        for child in children:
            ray.kill(child, no_restart=True)
        deadline = time.monotonic() + 30
        while identities:
            identities = [
                identity for identity in identities if (actor := get_actor(identity)) is None or actor.state != "DEAD"
            ]
            if identities and time.monotonic() >= deadline:
                raise RuntimeError(f"Old inference actors have not exited: {identities}")
            if identities:
                time.sleep(0.1)
        check_current()
        serve.delete(self.role)
        check_current()
        self._task_ref = None

    def start_rollout(self) -> str | None:
        return self.start_role()

    def start_role(
        self,
        actor_resume: tuple[str, int, int] | None = None,
        *,
        config: Namespace | None = None,
    ) -> str | None:
        """Rebuild the Serve deployment, including its frozen FastAPI
        routes."""
        try:
            module = importlib.import_module(f"relax.components.{self.role}")
            self.cls = getattr(importlib.reload(module), self.cls.name)
            if self.role == "actor" and actor_resume is None:
                raise RuntimeError("Missing Actor restart state")
            self._deploy(self.pgs, actor_resume=actor_resume, config=config)
        except Exception as exc:
            # Retry only after Serve confirms that no partial deployment remains.
            logger.exception("[%s] Deployment failed, waiting for a corrected start", self.role)
            serve.delete(self.role)
            if self.role == "actor" and actor_resume is not None and (self.config.fully_async or self.config.hybrid):
                self._clear_failed_actor_registrations()
            return str(exc)
        return None

    def _clear_failed_actor_registrations(self) -> None:
        """A rank may have registered before another rank failed
        initialization."""
        from ray.util.state import get_actor

        from relax.distributed.checkpoint_service.client.engine import unregister_failed_actors

        def exited(identity: str) -> bool:
            worker = get_actor(identity)
            return worker is not None and worker.state == "DEAD"

        unregister_failed_actors(self.config.coordinator_url, exited)

    def restart(self, fault_observer: Callable[..., None] | None = None) -> None:
        """Restart this service in-place: reuse placement groups and dynamic
        state.

        The restart flow:
        1. Save current dynamic state (step) from the running deployment.
        2. Stop heartbeat thread.
        3. Try to gracefully stop the old deployment.
        4. Delete the Ray Serve deployment to release replica resources.
        5. Validate and reuse existing placement group (rebuild only if broken).
        6. Redeploy with the same cls, config, and reused PG.
        7. Restore saved dynamic state (step).
        8. Sync weights from peer services if this role requires it (rollout/actor_fwd).
        9. Restart heartbeat and re-run the service task.
        """
        logger.info(f"[{self.role}] Starting in-place restart...")

        self._stop_heartbeat_thread()
        # Mark the task stopped during redeploy/wiring so stale heartbeats cannot trigger another restart.
        self.healthy.set_task_status.remote(self.role, False)

        try:
            self._http_call(self.role, "/stop_service", method="POST")
            logger.info(f"[{self.role}] Old deployment stopped gracefully")
        except Exception as e:
            logger.warning(f"[{self.role}] Failed to gracefully stop old deployment: {e}")
        try:
            serve.delete(self.role)
            logger.info(f"[{self.role}] Ray Serve deployment deleted")
        except Exception as e:
            logger.warning(f"[{self.role}] Failed to delete Ray Serve deployment: {e}")

        # Wait for old deployment resources to be fully released
        time.sleep(3)
        logger.info(f"[{self.role}] Waited 3s for old deployment resource release")

        pgs = self._ensure_placement_group()

        recovery_load_path(self.config)  # Ensure config has the correct checkpoint paths after restart
        self._deploy(pgs)
        observe_recovery(fault_observer, observed=RecoveryEvidence.DEPLOYED)
        logger.info(f"[{self.role}] Service redeployed successfully")

        current_step = 0
        try:
            resp = self._http_call("actor", "/get_step")
            current_step = resp.get("step", 0)
        except Exception as e:
            current_step = ray.get(self.healthy.get_current_step.remote(role=self.role))
            logger.warning(f"[{self.role}] Failed to get current step, defaulting to step: {current_step}: {e}")

        try:
            self._http_call(self.role, "/set_step", method="POST", params={"step": current_step})
            logger.info(f"[{self.role}] Restored step to {current_step}")
            observe_recovery(fault_observer, observed=RecoveryEvidence.STEP_RESTORED)
        except Exception as e:
            observe_recovery(fault_observer, failed=RecoveryEvidence.STEP_RESTORED)
            logger.warning(f"[{self.role}] Failed to restore step: {e}")

        self._task_ref = None
        task_ref = self.run()
        if task_ref is not None:
            observe_recovery(fault_observer, observed=RecoveryEvidence.TASK_SUBMITTED)
        logger.info(f"[{self.role}] Service task re-launched after restart, task_ref={task_ref}")

    def _ensure_placement_group(self) -> Any | None:
        """Validate existing placement group or rebuild it if broken.

        For shared PGs (colocate scenario), always reuse without rebuilding.
        For self-owned PGs, check health and rebuild if needed.

        Returns:
            The validated (or newly created) placement group tuple, or None.
        """
        if self.pgs is None:
            # No PG needed (e.g. num_gpus=0)
            return None

        if self._is_shared_pgs:
            # Shared PG (colocate): always reuse, never destroy
            logger.info(f"[{self.role}] Reusing shared (colocate) placement group")
            return self.pgs

        # Self-owned PG: validate by checking if it's still alive
        try:
            pg = self.pgs[0] if isinstance(self.pgs, tuple) else self.pgs
            ready, _ = ray.wait([pg.ready()], timeout=5)
            if ready:
                logger.info(f"[{self.role}] Existing placement group is healthy, reusing")
                return self.pgs
            else:
                logger.warning(f"[{self.role}] Placement group health check timed out, rebuilding")
        except Exception as e:
            logger.warning(f"[{self.role}] Placement group validation failed: {e}, rebuilding")

        # Cleanup broken PG
        try:
            pg = self.pgs[0] if isinstance(self.pgs, tuple) else self.pgs
            remove_placement_group(pg)
            logger.info(f"[{self.role}] Old placement group removed")
        except Exception as e:
            logger.warning(f"[{self.role}] Failed to remove old placement group: {e}")

        # Keep recovered baseline roles on the stable worker group.
        new_pgs = create_placement_group(
            num_gpus=self.num_gpus,
            node_group_affinity=self.config.enable_affinity,
            timeout=baseline_placement_timeout(self.config),
        )
        self.pgs = new_pgs
        logger.info(f"[{self.role}] New placement group created")
        return new_pgs
