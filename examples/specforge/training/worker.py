# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""One offline SpecForge training rank launched by torchrun."""

import os
import sys


def train_rank(config_path: str) -> None:
    from specforge.cli import main
    from specforge.config import load_config

    config = load_config(config_path)
    topology = config.deployment.trainer
    world_size = int(os.environ["WORLD_SIZE"])
    if config.mode != "offline" or config.training.role != "all":
        raise ValueError("the offline worker requires offline training with role=all")
    if world_size != topology.nnodes * topology.nproc_per_node:
        raise ValueError(f"WORLD_SIZE={world_size} differs from the configured trainer topology")
    # The public worker entry owns distributed and signal cleanup, including
    # ignoring repeated termination signals while cleanup is in progress.
    exit_code = main(["train", "--config", config_path])
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    from .runner import guard_parent

    guard_parent(int(os.environ["SPECFORGE_TORCHRUN_PID"]))
    train_rank(sys.argv[1])
