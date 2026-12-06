# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Supervise the torchrun process that owns this node's training ranks."""

import os
import signal
import subprocess
import sys
import threading
from contextlib import suppress
from pathlib import Path

from examples.specforge.config import TopologyConfig
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_RANK_ENV = {"RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "MASTER_ADDR", "MASTER_PORT"}


class SpecForgeRunner:
    def __init__(self, log_dir: str, log_suffix: str = "") -> None:
        self.log_path = Path(log_dir) / f"train-default{log_suffix}.log"
        self._lock = threading.Lock()
        self._stopped = False
        self._process: subprocess.Popen | None = None

    def train(self, config_path: str, *, topology: TopologyConfig) -> None:
        command = [
            sys.executable,
            "-m",
            "examples.specforge.training.runner",
            str(os.getpid()),
            "--nproc-per-node",
            str(topology.nproc_per_node),
        ]
        if topology.nnodes == 1:
            command.append("--standalone")
        else:
            command.extend(
                [
                    "--nnodes",
                    str(topology.nnodes),
                    "--node-rank",
                    str(topology.node_rank),
                    "--master-addr",
                    topology.master_addr,
                    "--master-port",
                    str(topology.master_port),
                ]
            )
        command.extend(["--module", "examples.specforge.training.worker", config_path])
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if k not in _RANK_ENV and not k.startswith("TORCHELASTIC_")}
        with self.log_path.open("a") as stream:
            with self._lock:
                if self._stopped:
                    raise RuntimeError("draft training was stopped before torchrun started")
                logger.info(f"Starting draft training on node {topology.node_rank}, log {self.log_path}")
                process = subprocess.Popen(
                    command,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                self._process = process
            try:
                code = process.wait()
            finally:
                with self._lock:
                    self._process = None
        if code:
            raise RuntimeError(f"torchrun exited with code {code} on node {topology.node_rank}, see {self.log_path}")

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            process = self._process
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
            # Give the elastic agent time to stop and reap its own worker processes.
            process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            import psutil

            # Each torchrun rank has its own session. A stuck agent cannot
            # forward SIGKILL to its ranks or their data loader workers.
            with suppress(psutil.NoSuchProcess):
                children = psutil.Process(process.pid).children(recursive=True)
                for child in reversed(children):
                    with suppress(psutil.NoSuchProcess):
                        child.kill()
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        except ProcessLookupError:
            pass


def guard_parent(parent_pid: int) -> None:
    """Stop when the Ray actor or elastic agent owning this process
    disappears."""
    from torch.multiprocessing import _prctl_pr_set_pdeathsig

    _prctl_pr_set_pdeathsig(signal.SIGTERM)
    if os.getppid() != parent_pid:
        raise SystemExit("training supervisor exited")


if __name__ == "__main__":
    guard_parent(int(sys.argv[1]))
    os.environ["SPECFORGE_TORCHRUN_PID"] = str(os.getpid())
    from torch.distributed.run import main

    main(sys.argv[2:])
