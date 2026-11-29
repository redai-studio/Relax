# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Certify the materialized target runners before admitting a native-quantized
publication."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


def record_scheduler_layout(runner) -> None:
    import psutil
    import torch

    directory = Path(os.environ["RELAX_NATIVE_DELTA_PROBE_DIR"])
    rank = runner.tp_rank
    # A restarted scheduler may have inherited the completed startup probe.
    if not directory.is_dir():
        return
    device = torch.cuda.current_device() if torch.cuda.is_available() else None
    hook = getattr(runner.model, "relax_native_delta_layout", None)
    layout = None
    reason = "model does not expose a supported resident layout"
    if hook is not None:
        try:
            layout = hook()
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
    record = dict(
        pid=os.getpid(),
        created=psutil.Process().create_time(),
        tp_rank=rank,
        pp_rank=runner.pp_rank,
        gpu_id=device,
        uuid=str(torch.cuda.get_device_properties(device).uuid) if device is not None else None,
        layout=layout,
        reason=None if layout else reason,
    )
    # The server startup barrier publishes initialized workers after these records are closed.
    try:
        with (directory / f".tp-{rank}-{os.getpid()}.tmp").open("x") as output:
            json.dump(record, output)
        os.link(output.name, directory / f"tp-{rank}.json")
    except FileExistsError:
        (directory / f"duplicate-{rank}-{os.getpid()}").touch()
    except FileNotFoundError:
        return


def read_scheduler_layout(directory, server_pid, topology, expected, *, local_ranks=None, timeout=0):
    import psutil

    records = []
    try:
        ranks = range(topology["tp_size"]) if local_ranks is None else local_ranks
        # A non-head engine returns from launch before its schedulers are ready.
        if timeout:
            deadline = time.monotonic() + timeout
            while not all((Path(directory) / f"tp-{rank}.json").is_file() for rank in ranks):
                if time.monotonic() >= deadline or not psutil.pid_exists(server_pid):
                    raise ValueError("Timed out waiting for local target schedulers")
                time.sleep(0.1)
        processes = {p.pid: p.create_time() for p in psutil.Process(server_pid).children(recursive=True)}
        if any(Path(directory).glob("duplicate-*")):
            raise ValueError("Multiple scheduler processes claimed a target TP rank")
        identities = set()
        for local, rank in enumerate(ranks):
            row = json.loads((Path(directory) / f"tp-{rank}.json").read_bytes())
            records.append(row)
            if expected and row["layout"] != expected:
                raise ValueError(f"TP {rank} reported {row['layout']!r}: {row['reason']}")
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
        return dict(native_delta_layout=expected, native_delta_workers=records, native_delta_reason=None)
    except (OSError, KeyError, TypeError, ValueError, psutil.Error) as exc:
        return dict(native_delta_layout=None, native_delta_workers=records, native_delta_reason=str(exc))
