# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Own the Ray resources used by the offline workflow."""

import os
import socket
import time

import ray
from ray.util.placement_group import placement_group, placement_group_table, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from examples.specforge.config import SpecforgeWorkflowConfig
from examples.specforge.training.stages import NodeTraining
from relax.distributed.ray.utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def release_placement(pg) -> None:
    remove_placement_group(pg)
    deadline = time.monotonic() + 10
    while placement_group_table(pg).get("state") != "REMOVED":
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out releasing the SpecForge placement group")
        time.sleep(0.1)


@ray.remote(max_concurrency=2, max_restarts=0)
class NodeTrainer:
    """One node's torchrun supervisor.

    A second actor thread can stop it.
    """

    def __init__(self) -> None:
        self.training: NodeTraining | None = None
        self.port: socket.socket | None = None

    def rendezvous(self, port: int) -> tuple[str, int]:
        self.port = socket.socket()
        self.port.bind(("", port))
        return ray.util.get_node_ip_address(), self.port.getsockname()[1]

    def configure(self, workflow: dict) -> None:
        config = SpecforgeWorkflowConfig.model_validate(workflow)
        if "train" in config.run.stages and not os.path.exists(config.data.hidden_states_path):
            raise FileNotFoundError(f"offline features are not visible on this node: {config.data.hidden_states_path}")
        self.training = NodeTraining(config)

    def prepare(self) -> None:
        self.training.prepare()

    def train(self) -> None:
        if self.port:
            self.port.close()
        self.training.train()

    def export(self) -> None:
        self.training.export()

    def stop(self) -> None:
        if self.port:
            self.port.close()
        if self.training:
            self.training.stop()


def _wait(refs: dict, stage: str, *, timeout: float | None = None) -> None:
    deadline = None if timeout is None else time.monotonic() + timeout
    while refs:
        ready, _ = ray.wait(list(refs), num_returns=1, timeout=1)
        if not ready:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"{stage} timed out on nodes {list(refs.values())}")
            continue
        ref = ready[0]
        rank = refs.pop(ref)
        try:
            ray.get(ref)
        except Exception as error:
            raise RuntimeError(f"SpecForge {stage} failed on node {rank}") from error


def _stop(nodes: list) -> None:
    pending = []
    for node in nodes:
        try:
            pending.append(node.stop.remote())
        except Exception:
            logger.exception("Could not submit trainer stop")
    try:
        if pending:
            _, unfinished = ray.wait(pending, num_returns=len(pending), timeout=50)
            if unfinished:
                logger.warning("Graceful stop timed out for %d trainer(s)", len(unfinished))
    finally:
        for node in nodes:
            try:
                ray.kill(node, no_restart=True)
            except Exception:
                logger.exception("Could not terminate a trainer")


def train_on_nodes(config: SpecforgeWorkflowConfig, *, node_group: str | None) -> None:
    topology = config.topology
    count = topology.nproc_per_node
    bundle = {"CPU": 1, "GPU": count}
    if node_group:
        bundle.update({f"{node_group}_cpu": 1, f"{node_group}_gpu": count})
    nodes = []
    logger.info("Reserving %d training nodes x %d GPUs", topology.nnodes, count)
    pg = placement_group([bundle] * topology.nnodes, strategy="STRICT_SPREAD")
    try:
        ray.get(pg.ready(), timeout=1800)
        for rank in range(topology.nnodes):
            nodes.append(
                NodeTrainer.options(
                    num_cpus=1,
                    num_gpus=count,
                    runtime_env={"env_vars": dict.fromkeys(NOSET_VISIBLE_DEVICES_ENV_VARS_LIST, "0")},
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=pg,
                        placement_group_bundle_index=rank,
                        placement_group_capture_child_tasks=False,
                    ),
                ).remote()
            )
        workflow = config.model_dump()
        if topology.nnodes > 1:
            port = topology.master_port if "master_port" in topology.model_fields_set else 0
            address, port = ray.get(nodes[0].rendezvous.remote(port), timeout=60)
            workflow["topology"].update(master_addr=address, master_port=port)
        pending = {}
        for rank, node in enumerate(nodes):
            node_config = {**workflow, "topology": {**workflow["topology"], "node_rank": rank}}
            pending[node.configure.remote(node_config)] = rank
        _wait(pending, "configure", timeout=60)
        logger.info("SpecForge stages=%s, output=%s", config.run.stages, config.run.output_dir)
        # Peers may read a shared draft_init written by the primary.
        _wait({nodes[0].prepare.remote(): 0}, "init")
        _wait({n.prepare.remote(): rank for rank, n in enumerate(nodes[1:], 1)}, "prepare")
        if "train" in config.run.stages:
            _wait({n.train.remote(): rank for rank, n in enumerate(nodes)}, "train")
        if "export" in config.run.stages:
            _wait({nodes[0].export.remote(): 0}, "export")
    finally:
        try:
            _stop(nodes)
        finally:
            release_placement(pg)
