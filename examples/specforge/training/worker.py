# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""One offline SpecForge training rank launched by torchrun."""

import os
import signal
import sys


def train_rank(config_path: str) -> None:
    from accelerate.utils import set_seed
    from specforge.application import build_application_run, resolve_run
    from specforge.config import load_config
    from specforge.distributed import destroy_distributed, init_distributed

    config = load_config(config_path)
    resolved = resolve_run(config)
    topology = config.deployment.trainer
    world_size = int(os.environ["WORLD_SIZE"])
    if config.mode != "offline" or config.training.role != "all":
        raise ValueError("the offline worker requires offline training with role=all")
    if world_size != topology.nnodes * topology.nproc_per_node:
        raise ValueError(f"WORLD_SIZE={world_size} differs from the configured trainer topology")
    config.validate_world_size(world_size)
    training = config.training
    os.environ["FSDP_SHARDING"] = training.fsdp_sharding
    os.environ["FSDP_NO_SYNC_ACCUM"] = "1" if training.fsdp_no_sync_grad_accum else "0"
    set_seed(training.seed)
    try:
        init_distributed(
            timeout=training.dist_timeout,
            tp_size=training.tp_size,
            sp_ulysses_size=training.sp_ulysses_size,
            sp_ring_size=training.sp_ring_size,
        )
        build_application_run(resolved).run()
    finally:
        destroy_distributed()


def _terminate(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, _terminate)
    from .runner import guard_parent

    guard_parent(int(os.environ["SPECFORGE_TORCHRUN_PID"]))
    train_rank(sys.argv[1])
