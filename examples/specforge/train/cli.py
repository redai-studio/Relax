# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Standalone entry point for offline DSpark Draft training.

This direct CLI drives `SpecForgeWorkflow` without starting Ray services.
The standard `scripts/training/dspark/run-deepseek-v4-dspark-offline.sh`
instead uses Relax's entrypoint and `SpecForgeOfflineBackend` to place one
launcher per node. Both paths share the workflow and installed SpecForge
CLI; the trainer itself uses torch + FSDP.

Because there is no Ray here, multi-node offline (`topology.nnodes > 1`) is a
**manual fan-out**, matching SpecForge's own contract ("multi-node training
requires --node-rank on each trainer node", `specforge/launch_plan.py:599`):
start this same command once per node with a distinct `--node-rank`, with
`topology.master_addr` set to node 0's address. Node 0 alone runs the `init`
and `export` stages; the other nodes wait for the warm start to appear and
then join the training rendezvous.

    CUDA_HOME=/usr/local/cuda-12.9 \
    python -m examples.specforge.train \
      --config examples/specforge/configs/deepseek-v4-dspark-offline.yaml

Requires the `specforge` package to be installed (it provides the `specforge`
console script and the modules the vendored scripts import), but no SpecForge
git checkout. The V4 initialization and bundling scripts live in `vendor/`.
"""

import argparse
import atexit
import os
import signal
import sys
from typing import List, Optional

import yaml

from examples.specforge.train.schema import SpecforgeWorkflowConfig
from examples.specforge.train.workflow import SpecForgeWorkflow
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

# Global so the signal/atexit handlers can reach the running workflow.
_workflow: Optional[SpecForgeWorkflow] = None
_shutdown_done = False


def _hard_exit(code: int) -> None:
    """Exit without running Python/native extension destructors."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    os._exit(code)


def _stop_workflow(sig=None, frame=None) -> None:
    """Idempotent shutdown, reached from SIGTERM / SIGINT / atexit / normal
    completion.

    Exits hard on a signal rather than returning: the handler interrupts a
    blocking `subprocess.Popen.wait()` inside `SpecForgeRunner`, and returning
    would resume that wait on a process group `stop()` has already killed.
    """
    global _shutdown_done

    if _shutdown_done:
        if sig is not None:
            _hard_exit(128 + sig)
        return

    _shutdown_done = True

    sig_name = signal.Signals(sig).name if sig else "atexit"
    logger.info(f"Offline draft workflow shutdown triggered ({sig_name})")

    if _workflow is not None:
        try:
            _workflow.stop()
        except Exception as e:
            logger.warning(f"Workflow stop error during {sig_name}: {e}")

    if sig is not None:
        _hard_exit(128 + sig)


def load_workflow_config(config_path: str, node_rank: Optional[int] = None) -> SpecforgeWorkflowConfig:
    """Read the `specforge_workflow:` block out of a YAML config.

    `node_rank` is injected *before* validation, not patched onto the built
    model, so `TopologyConfig._validate_topology` still range-checks it against
    `nnodes`.
    """
    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    block = raw.get("specforge_workflow")
    if block is None:
        raise ValueError(
            f"{config_path} has no top-level `specforge_workflow` block — see examples/specforge/configs/*.yaml."
        )
    if node_rank is not None:
        block.setdefault("topology", {})["node_rank"] = node_rank
    return SpecforgeWorkflowConfig(**block)


def build_workflow(
    config_path: str,
    node_rank: Optional[int] = None,
) -> SpecForgeWorkflow:
    config = load_workflow_config(config_path, node_rank=node_rank)
    return SpecForgeWorkflow(config)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m examples.specforge.train",
        description="Offline DSpark Draft training: init -> train -> export -> bundle.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="YAML file with a top-level `specforge_workflow:` block (examples/specforge/configs/*.yaml).",
    )
    parser.add_argument(
        "--node-rank",
        type=int,
        default=None,
        help=(
            "This node's rank for a multi-node run (overrides topology.node_rank). Multi-node offline "
            "is a manual fan-out: start this same command once per node with a distinct --node-rank, "
            "and point topology.master_addr at node 0. Only node 0 runs the init and export stages."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    global _workflow

    args = parse_args(argv)
    _workflow = build_workflow(args.config, node_rank=args.node_rank)

    signal.signal(signal.SIGTERM, _stop_workflow)
    signal.signal(signal.SIGINT, _stop_workflow)
    atexit.register(_stop_workflow)

    _workflow.prepare()
    _workflow.run()

    logger.info("Offline draft training completed successfully")
    _stop_workflow()


if __name__ == "__main__":
    main()
