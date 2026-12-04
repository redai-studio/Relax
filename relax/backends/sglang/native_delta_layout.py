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


class FrozenLookupResidency:
    """Scheduler-local frozen lookup proof.

    Only a successful resume commits an installation.
    """

    def __init__(self) -> None:
        self.epoch = 0
        self.seed = self.resumed = None
        self.attempt = self.updated = None
        self.installed: set[str] = set()

    def invalidate(self) -> None:
        self.epoch += 1
        self.seed = self.resumed = self.attempt = self.updated = None
        self.installed.clear()

    def flush(self, attempt: str, identity: dict) -> dict:
        # A second publication without a completed resume may have modified weights.
        if self.attempt is not None:
            self.invalidate()
        self.attempt, self.updated = attempt, None
        self.installed.clear()
        return {**identity, "epoch": self.epoch, "seed": self.seed, "resumed": self.resumed}

    def accepts(self, attempt: str | None) -> bool:
        return self.attempt is not None and attempt in (self.attempt, self.attempt + ".seed")

    def installed_weights(self, attempt: str | None, names) -> None:
        if self.accepts(attempt):
            self.updated = attempt
            self.installed.update(names)
        else:
            self.invalidate()

    def can_resume(self, publication: dict) -> bool:
        if not self.accepts(publication.get("attempt")) or self.updated != publication["attempt"]:
            return False
        if publication.get("base") is None:
            names = publication.get("lookups")
            return (
                publication.get("seed") == publication["attempt"]
                and isinstance(names, list)
                and bool(names)
                and all(isinstance(name, str) and name in self.installed for name in names)
            )
        return self.seed == publication.get("seed") and self.resumed == publication["base"]

    def resumed_publication(self, publication: dict) -> None:
        self.seed, self.resumed = publication["seed"], publication["attempt"]
        self.attempt = None
        self.installed.clear()


def scheduler_lookup_flush(scheduler, attempt: str, success: bool) -> tuple[bool, list[dict] | None]:
    """Return a complete TP group's proof on the existing flush control
    path."""
    import torch.distributed as dist

    if scheduler.pp_group.world_size != 1 or scheduler.server_args.dp_size != 1 or scheduler.draft_worker is not None:
        return success, None
    runner = scheduler.tp_worker.model_runner
    state = getattr(runner.model, "_relax_lookup_residency", None)
    if state is None:
        state = runner.model._relax_lookup_residency = FrozenLookupResidency()
    scheduler.weight_updater._relax_lookup_residency = state
    record = None
    if success:
        try:
            record = state.flush(attempt, scheduler_identity(runner))
        except Exception:
            logger.exception("Could not identify scheduler for frozen lookup publication")
    results = [(success, record)] * scheduler.tp_group.world_size
    if scheduler.tp_group.world_size > 1:
        dist.all_gather_object(results, (success, record), group=scheduler.tp_cpu_group)
    success = all(flushed for flushed, _ in results)
    if success:
        scheduler._engine_paused = True
    if not success or any(row is None for _, row in results):
        state.invalidate()
        return success, None
    return True, [row for _, row in results]


def scheduler_lookup_resume(scheduler, publication: dict, prepare) -> bool:
    """Keep all TP members paused if a peer cannot prove the installed
    publication."""
    import torch
    import torch.distributed as dist

    state = getattr(scheduler.tp_worker.model_runner.model, "_relax_lookup_residency", None)
    # The same endpoint can now be backed by a freshly started scheduler.
    scheduler._engine_paused = True
    ok = state is not None and state.can_resume(publication)
    if ok:
        try:
            prepare()
        except Exception:
            logger.exception("Failed to prepare generation resume for lookup publication")
            ok = False
    if scheduler.tp_group.world_size > 1:
        common = torch.tensor(int(ok), dtype=torch.int32)
        dist.all_reduce(common, op=dist.ReduceOp.MIN, group=scheduler.tp_cpu_group)
        ok = bool(common.item())
    if not ok and state is not None:
        state.invalidate()
    return ok
