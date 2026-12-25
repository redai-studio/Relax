# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Dedicated broadcast communicator (NCCL Socket/IB or Gloo for CPU tests)."""

from __future__ import annotations

from datetime import timedelta
from time import monotonic
from typing import Any

import torch
import torch.distributed as dist

from relax.utils.distributed_utils import init_process_group


def remaining_seconds(deadline: float) -> float:
    left = deadline - monotonic()
    if left <= 0:
        raise TimeoutError("Delta weight synchronization deadline exceeded")
    return left


class GpuSyncGroup:
    """Dedicated broadcast process group connecting Actor rank 0 to all SGLang
    TP workers."""

    def __init__(
        self, connection: dict[str, Any], *, rank: int, device: Any, timeout_s: float, store: dist.Store | None = None
    ) -> None:
        self.device = torch.device(device)
        self.rank = rank
        self.transport = str(connection["transport"])
        self._group_name = str(connection["group_name"])
        if not self._group_name.startswith("relax-delta-"):
            raise ValueError(f"Unexpected delta group name: {self._group_name!r}")

        backend = "gloo" if self.transport == "gloo" or self.device.type == "cpu" else "nccl"
        options = None
        if backend == "nccl" and self.transport == "nccl_socket":
            options = dist.ProcessGroupNCCL.Options()
            options.config.net_name = "Socket"

        timeout = timedelta(seconds=timeout_s)
        # Match the prefix applied by init_process_group to receivers using the rendezvous URL.
        if store is not None:
            store.set_timeout(timeout)
            store = dist.PrefixStore(self._group_name, store)
        self.group = init_process_group(
            backend=backend,
            init_method=str(connection["init_method"]) if store is None else None,
            store=store,
            world_size=int(connection["world_size"]),
            rank=rank,
            group_name=self._group_name,
            timeout=timeout,
            pg_options=options,
        )
        # Warmup broadcast validates every member joined cleanly before payload delivery.
        # Use broadcast (matching all subsequent collectives) so per-process NCCL_ALGO
        # overrides such as SGLang deterministic inference's allreduce:tree cannot deadlock.
        try:
            warmup = torch.zeros(1, dtype=torch.int32, device=self.device)
            dist.broadcast(warmup, src=0, group=self.group)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        except BaseException:
            group, self.group = self.group, None
            if group is not None:
                try:
                    dist.destroy_process_group(group)
                except Exception:
                    pass
            raise

    def broadcast_async(self, raw: torch.Tensor) -> Any:
        if self.rank != 0 or raw.device != self.device or raw.ndim != 1 or not raw.is_contiguous():
            raise ValueError("Broadcast requires rank 0 with a contiguous 1D payload on group device")
        if not raw.numel():
            return None
        return dist.broadcast(raw, src=0, group=self.group, async_op=True)

    def receive_async(self, slab: torch.Tensor) -> Any:
        if slab.device != self.device or slab.dtype != torch.uint8 or slab.ndim != 1 or not slab.is_contiguous():
            raise ValueError("Receive storage must be a contiguous 1D uint8 tensor on group device")
        if not slab.numel():
            return None
        return dist.broadcast(slab, src=0, group=self.group, async_op=True)

    def wait(self, work: Any, *, deadline: float) -> None:
        if work is not None:
            work.wait(timeout=timedelta(seconds=remaining_seconds(deadline)))
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def close(self) -> None:
        if self.group is not None:
            group = self.group
            dist.destroy_process_group(group)
            self.group = None

    def abort(self) -> None:
        """Abort ONLY this owned delta communicator on partial failure."""
        import torch.distributed.distributed_c10d as c10d

        group, self.group = self.group, None
        if (
            group is None
            or group == c10d.GroupMember.WORLD
            or group == c10d.GroupMember.NON_GROUP_MEMBER
            or not self._group_name.startswith("relax-delta-")
            or group.group_name != self._group_name
        ):
            raise RuntimeError("Refusing to abort a group other than the owned delta communicator")
        if self.device.type == "cpu" or self.transport == "gloo":
            dist.destroy_process_group(group)
            return
        c10d._abort_process_group(group)
