# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import multiprocessing
import os
import sys
from argparse import Namespace
from datetime import timedelta
from multiprocessing.connection import Connection
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist


def _run_rank(rank: int, channel: Connection) -> None:
    os.environ["RELAX_DEVICE_TYPE"] = "cpu"
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    from relax.distributed.ray.train_actor import TrainRayActor

    addr, port = (None, None) if rank == 0 else channel.recv()
    # Only node discovery and the assigned GPU ID need a Ray worker.
    with (
        patch("ray._private.services.get_node_ip_address", return_value="127.0.0.1"),
        patch("relax.distributed.ray.train_actor.get_local_gpu_id", return_value=0),
    ):
        actor = TrainRayActor(2, rank, addr, port, None)

    if rank == 0:
        endpoint = actor.get_master_addr_and_port()
        # Another training group must not be able to claim this endpoint before init.
        with pytest.raises(dist.DistNetworkError, match="EADDRINUSE"):
            dist.TCPStore(*endpoint, is_master=True, timeout=timedelta(seconds=5))
        channel.send(endpoint)

    args = Namespace(
        distributed_backend="gloo", distributed_timeout_minutes=0.25, train_backend="megatron", num_gpus_per_node=2
    )
    try:
        actor.init(args, "actor")
        assert (args.rank, args.world_size) == (rank, 2)
        value = torch.tensor([rank + 1])
        dist.all_reduce(value, group=dist.group.WORLD)
        assert value.item() == 3
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_train_actor_owns_published_port_before_peer_startup() -> None:
    ctx = multiprocessing.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    workers = [ctx.Process(target=_run_rank, args=(rank, channel)) for rank, channel in enumerate((sender, receiver))]
    try:
        with sender, receiver:
            for worker in workers:
                worker.start()
        for worker in workers:
            worker.join(45)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join(5)
