# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Run the requested offline stages in a single attached Ray Job."""

import fcntl
import signal
from collections.abc import Callable
from pathlib import Path

from .config import SpecforgeWorkflowConfig
from .data.feature_store import file_lock
from .training.stages import NodeTraining


def run_workflow(
    workflow: dict, *, node_group: str | None, prepare_features: Callable, train_on_nodes: Callable
) -> None:
    # Ray installs SIGTERM during ray.init. Unwind the active stage before disconnecting.
    stopping = False

    def interrupt(signum, _frame):
        nonlocal stopping
        if not stopping:
            stopping = True
            raise KeyboardInterrupt(f"received {signal.Signals(signum).name}")

    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        run_dir = Path(workflow["run"]["output_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(run_dir / ".specforge.lock", fcntl.LOCK_EX):
            stages = workflow["run"].get("stages", ["init", "train", "export"])
            if stages != ["export"] and workflow.get("data_preparation") is not None:
                prepare_features(workflow, node_group=node_group)
            config = SpecforgeWorkflowConfig.model_validate(workflow, context={"ray_managed": True})
            if stages == ["export"]:
                # The upstream exporter reads the selected checkpoint on CPU.
                NodeTraining(config).export()
            else:
                train_on_nodes(config, node_group=node_group)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
