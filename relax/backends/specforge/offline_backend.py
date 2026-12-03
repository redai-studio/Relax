# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SpecForge offline adapter for Relax's standalone ``draft`` role."""

import copy
import os
import socket
import threading
import time
from argparse import Namespace
from typing import Any, Dict, Optional

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from relax.backends.specforge.draft_config import validate_draft_compatibility
from relax.backends.specforge.schema import SpecforgeWorkflowConfig
from relax.backends.specforge.workflow import SpecForgeWorkflow
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


@ray.remote(max_concurrency=2)
class SpecForgeOfflineLauncher:
    """Supervise one node's subprocesses, with a separate thread for stop."""

    def __init__(self, gpu_ids: list[str]) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
        self._workflow: Optional[SpecForgeWorkflow] = None
        self._socket: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self._stopped = False

    def reserve_rendezvous(self, port: int) -> tuple[str, int]:
        with self._lock:
            if self._stopped:
                raise RuntimeError("draft launcher has been stopped")
            reservation = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                reservation.bind(("", port))
            except Exception:
                reservation.close()
                raise
            self._socket = reservation
            return ray.util.get_node_ip_address(), reservation.getsockname()[1]

    def configure(self, config: dict) -> None:
        with self._lock:
            if self._stopped:
                raise RuntimeError("draft launcher has been stopped")
            self._workflow = SpecForgeWorkflow(SpecforgeWorkflowConfig(**config))

    def preflight(self) -> None:
        workflow = self._get_workflow()
        validate_draft_compatibility(workflow.config)
        features = workflow.config.data.hidden_states_path
        if "train" in workflow.config.run.stages and not os.path.exists(features):
            raise ValueError(f"offline hidden states path is not accessible on this node: {features}")
        os.makedirs(workflow.control_dir, exist_ok=True)

    def prepare(self) -> None:
        self._get_workflow().prepare()

    def train(self) -> None:
        workflow = self._get_workflow()
        with self._lock:
            # torchrun must bind this port itself. Keep it reserved throughout
            # init/plan, then release immediately before starting torchrun.
            if self._socket is not None:
                self._socket.close()
                self._socket = None
        workflow.train()

    def export(self) -> None:
        self._get_workflow().export()

    def _get_workflow(self) -> SpecForgeWorkflow:
        with self._lock:
            if self._stopped:
                raise RuntimeError("draft launcher has been stopped")
            if self._workflow is None:
                raise RuntimeError("draft launcher is not configured")
            return self._workflow

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            workflow = self._workflow
            if self._socket is not None:
                self._socket.close()
                self._socket = None
        if workflow is not None:
            workflow.stop()


class SpecForgeOfflineBackend:
    def __init__(self, config: Namespace, runtime_env: Optional[dict] = None) -> None:
        raw_config = getattr(config, "specforge_workflow", None)
        if raw_config is None:
            raise ValueError("custom config must contain a top-level specforge_workflow block")
        # Only defer the address check: Ray selects node 0 after placement.
        self.config = SpecforgeWorkflowConfig.model_validate(raw_config, context={"ray_managed": True})
        self._master_port = raw_config.get("topology", {}).get("master_port", 0)
        if type(self._master_port) is not int or not 0 <= self._master_port <= 65535:
            raise ValueError("topology.master_port must be an integer in [0, 65535]")
        self.runtime_env = runtime_env or {}
        self._launchers: Dict[int, Any] = {}
        self._state = "created"
        self._phase = "created"
        self._error: Optional[str] = None
        self._failed_node: Optional[int] = None
        self._lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._stopped = threading.Event()

    def _check_running(self) -> None:
        if self._stopped.is_set():
            raise RuntimeError("offline draft backend has been stopped")

    def _wait(self, pending: dict, phase: str, timeout: Optional[float] = None) -> None:
        with self._lock:
            self._phase = phase
        while pending:
            self._check_running()
            ready, _ = ray.wait(list(pending), num_returns=1, timeout=timeout)
            if not ready:
                raise TimeoutError(f"draft {phase} timed out; pending nodes: {list(pending.values())}")
            ref = ready[0]
            node_rank = pending.pop(ref)
            try:
                ray.get(ref)
            except Exception as e:
                with self._lock:
                    self._failed_node = node_rank
                raise RuntimeError(f"draft node_rank={node_rank} failed during {phase}: {e}") from e

    def _submit(self, ranks: list[int], method: str) -> dict:
        # stop cannot take its launcher snapshot between this gate and submit.
        with self._lock:
            self._check_running()
            return {getattr(self._launchers[rank], method).remote(): rank for rank in ranks}

    def prepare(self, *, pgs: Any, num_gpus: int) -> None:
        try:
            self._prepare(pgs=pgs, num_gpus=num_gpus)
        except Exception as e:
            self._fail(e)
            raise

    def _prepare(self, *, pgs: Any, num_gpus: int) -> None:
        self._check_running()
        topology = self.config.topology
        if self.config.mode != "offline":
            raise ValueError(f"offline backend requires mode='offline', got {self.config.mode!r}")
        if topology.nnodes * topology.nproc_per_node != num_gpus:
            raise ValueError(
                f"topology.nnodes * topology.nproc_per_node ({topology.nnodes} * {topology.nproc_per_node}) "
                f"must equal the draft role total GPU count ({num_gpus})"
            )
        if pgs is None or not isinstance(pgs, tuple) or len(pgs) != 3:
            raise ValueError("offline draft requires a Relax GPU placement group")
        pg, bundle_indices, gpu_ids = pgs
        if len(bundle_indices) != num_gpus or len(gpu_ids) != num_gpus or len(set(bundle_indices)) != num_gpus:
            raise ValueError(f"draft placement group must expose {num_gpus} distinct bundles and GPU IDs")

        bundle_nodes = ray.util.placement_group_table(pg)["bundles_to_node_id"]
        groups: Dict[str, list] = {}
        for bundle, gpu_id in zip(bundle_indices, gpu_ids):
            node_id = bundle_nodes.get(bundle)
            if not node_id:
                raise ValueError(f"draft bundle {bundle} is not assigned to a live node")
            groups.setdefault(node_id, []).append((bundle, str(gpu_id)))
        counts = {node: len(bundles) for node, bundles in groups.items()}
        if len(groups) != topology.nnodes or any(count != topology.nproc_per_node for count in counts.values()):
            raise ValueError(
                f"draft placement must be {topology.nnodes} nodes x {topology.nproc_per_node} GPUs; "
                f"actual node GPU counts: {counts}. PACK placement may be fragmented."
            )
        if any(len({gpu for _, gpu in bundles}) != len(bundles) for bundles in groups.values()):
            raise ValueError("draft placement contains duplicate GPU IDs on the same node")

        launcher_env = copy.deepcopy(self.runtime_env)
        launcher_env.setdefault("env_vars", {})["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] = "1"
        # Preserve Relax's IP-sorted bundle order when assigning node ranks.
        for rank, (node_id, bundles) in enumerate(groups.items()):
            with self._lock:
                self._check_running()
                self._launchers[rank] = SpecForgeOfflineLauncher.options(
                    num_cpus=0.1,
                    num_gpus=0,
                    max_restarts=0,
                    runtime_env=launcher_env,
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=pg,
                        placement_group_bundle_index=bundles[0][0],
                        placement_group_capture_child_tasks=False,
                    ),
                ).remote([gpu for _, gpu in bundles])
            logger.info(f"draft node_rank={rank}: node_id={node_id}, bundles/GPUs={bundles}")

        ranks = list(self._launchers)
        if topology.nnodes > 1:
            with self._lock:
                self._check_running()
                self._phase = "rendezvous"
                ref = self._launchers[0].reserve_rendezvous.remote(self._master_port)
            try:
                address, port = ray.get(ref, timeout=60)
            except Exception as e:
                with self._lock:
                    self._failed_node = 0
                raise RuntimeError(f"draft node_rank=0 failed during rendezvous: {e}") from e
            resolved = self.config.model_dump()
            resolved["topology"].update(master_addr=address, master_port=port, node_rank=0)
            self.config = SpecforgeWorkflowConfig(**resolved)
        pending = {}
        with self._lock:
            self._check_running()
            for rank in ranks:
                resolved = self.config.model_dump()
                resolved["topology"]["node_rank"] = rank
                pending[self._launchers[rank].configure.remote(resolved)] = rank
        self._wait(pending, "configure", timeout=60)
        self._wait(self._submit(ranks, "preflight"), "preflight", timeout=60)
        with self._lock:
            self._check_running()
            self._state = "prepared"

    def train_forever(self) -> None:
        with self._lock:
            self._check_running()
            if self._state != "prepared":
                raise RuntimeError("train_forever() called before prepare()")
            ranks = list(self._launchers)
            self._state = "running"
        try:
            # Completing primary init before preparing peers ensures every peer sees
            # the fully written shared warm start.
            self._wait(self._submit([0], "prepare"), "init")
            self._wait(self._submit(ranks[1:], "prepare"), "prepare")
            self._wait(self._submit(ranks, "train"), "train")
            self._wait(self._submit([0], "export"), "export")
        except Exception as e:
            self._fail(e)
            raise
        self.stop()

    def _fail(self, error: Exception) -> None:
        with self._lock:
            self._state = "error"
            self._error = f"{type(error).__name__}: {error}"
        self.stop()

    def stop(self) -> None:
        # Serialize callers without holding the state lock across remote waits.
        with self._stop_lock:
            with self._lock:
                self._stopped.set()
                launchers = self._launchers
                self._launchers = {}
            pending = []
            for rank, launcher in launchers.items():
                try:
                    pending.append(launcher.stop.remote())
                except Exception as e:
                    logger.warning(f"draft node_rank={rank} stop submission failed: {e}")
            try:
                deadline = time.monotonic() + 50
                while pending:
                    ready, pending = ray.wait(pending, num_returns=1, timeout=max(0, deadline - time.monotonic()))
                    if not ready:
                        logger.warning("draft graceful stop timed out")
                        break
                    try:
                        ray.get(ready[0])
                    except Exception as e:
                        # An already-dead peer must not cut short the remaining
                        # live peers' opportunity to terminate their children.
                        logger.warning(f"draft launcher stop failed: {e}")
            except Exception as e:
                logger.warning(f"draft stop wait failed: {e}")
            finally:
                for rank, launcher in launchers.items():
                    try:
                        ray.kill(launcher, no_restart=True)
                    except Exception as e:
                        logger.warning(f"draft node_rank={rank} launcher cleanup failed: {e}")
                with self._lock:
                    if self._state != "error":
                        self._state = "stopped"

    def get_metrics(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "specforge_state": self._state,
                "specforge_phase": self._phase,
                "specforge_error": self._error,
                "specforge_failed_node": self._failed_node,
            }


def create_backend(config: Namespace, runtime_env: Optional[dict] = None) -> SpecForgeOfflineBackend:
    return SpecForgeOfflineBackend(config, runtime_env)
