# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Identify live schedulers and their physical GPUs for multi-node TP
delivery."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def scheduler_identity(runner) -> dict:
    import psutil
    import torch

    device = torch.cuda.current_device() if torch.cuda.is_available() else None
    return dict(
        pid=os.getpid(),
        created=psutil.Process().create_time(),
        tp_rank=runner.tp_rank,
        pp_rank=runner.pp_rank,
        gpu_id=device,
        uuid=str(torch.cuda.get_device_properties(device).uuid) if device is not None else None,
    )


def record_scheduler_layout(runner) -> None:
    directory = Path(os.environ["RELAX_NATIVE_DELTA_PROBE_DIR"])
    rank = runner.tp_rank
    # A restarted scheduler may have inherited the completed startup probe.
    if not directory.is_dir():
        return
    record = scheduler_identity(runner)
    # The server startup barrier publishes initialized workers after these records are closed.
    try:
        with (directory / f".tp-{rank}-{os.getpid()}.tmp").open("x") as output:
            json.dump(record, output)
        os.link(output.name, directory / f"tp-{rank}.json")
    except FileExistsError:
        (directory / f"duplicate-{rank}-{os.getpid()}").touch()
    except FileNotFoundError:
        return


def read_scheduler_layout(directory, server_pid, topology, *, local_ranks, timeout):
    import psutil

    records = []
    try:
        # A non-head engine returns from launch before its schedulers are ready.
        if timeout:
            deadline = time.monotonic() + timeout
            while not all((Path(directory) / f"tp-{rank}.json").is_file() for rank in local_ranks):
                if time.monotonic() >= deadline or not psutil.pid_exists(server_pid):
                    raise ValueError("Timed out waiting for local target schedulers")
                time.sleep(0.1)
        processes = {p.pid: p.create_time() for p in psutil.Process(server_pid).children(recursive=True)}
        if any(Path(directory).glob("duplicate-*")):
            raise ValueError("Multiple scheduler processes claimed a target TP rank")
        identities = set()
        for local, rank in enumerate(local_ranks):
            row = json.loads((Path(directory) / f"tp-{rank}.json").read_bytes())
            records.append(row)
            if (
                row["tp_rank"] != rank
                or row["pp_rank"] != 0
                or processes.get(row["pid"]) != row["created"]
                or row["gpu_id"] != topology["base_gpu_id"] + local * topology["gpu_id_step"]
                or not row["uuid"]
                or row["uuid"] in identities
            ):
                raise ValueError(f"TP {rank} has a stale or conflicting scheduler/GPU identity")
            identities.add(row["uuid"])
        return dict(native_delta_workers=records, native_delta_reason=None)
    except (OSError, KeyError, TypeError, ValueError, psutil.Error) as exc:
        return dict(native_delta_workers=records, native_delta_reason=str(exc))
