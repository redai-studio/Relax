# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Subprocess proof that failed train-actor init cannot mutate after
cleanup."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path


def probe_pipeline(directory: Path) -> None:
    import ray

    from relax.distributed.ray.actor_group import RayTrainGroup
    from relax.distributed.settlement import UnsafeInferenceError

    @ray.remote(num_cpus=1, max_restarts=0)
    class PipelineStage:
        def __init__(self, rank):
            from datetime import timedelta

            import torch.distributed as dist

            self.rank = rank
            dist.init_process_group(
                "gloo", init_method=(directory / "pp").as_uri(), rank=rank, world_size=2, timeout=timedelta(minutes=3)
            )

        def train_async(self, step):
            import torch
            import torch.distributed as dist

            value = torch.ones(1)
            if not step:
                dist.all_reduce(value)
                assert value.item() == 2
                return
            if self.rank == 0:
                dist.send(value, dst=1)
                dist.recv(value, src=1)  # The failed stage cannot send this gradient.
            else:
                dist.recv(value, src=0)
                raise RuntimeError("padded input exceeds the 2048-token workspace")

        def termination_probe(self):
            threading.Event().wait()

    group = object.__new__(RayTrainGroup)
    group._actor_handlers = [PipelineStage.remote(rank) for rank in range(2)]
    workers = list(group._actor_handlers)
    group.train_streaming_pipeline_and_wait(0)
    try:
        group.train_streaming_pipeline_and_wait(1)
    except UnsafeInferenceError as error:
        assert isinstance(error.__cause__, ray.exceptions.RayTaskError)
        assert "2048-token workspace" in str(error.__cause__)
    else:
        raise AssertionError("The pipeline accepted a partially executed step")
    assert not group._actor_handlers
    for worker in workers:
        try:
            ray.get(worker.train_async.remote(2), timeout=5)
        except ray.exceptions.ActorDiedError:
            continue
        raise AssertionError("A terminated stage accepted another training step")
    try:
        group.async_inference_call("update_weights_fully_async", 2)
    except UnsafeInferenceError as error:
        assert "retired" in str(error)
    else:
        raise AssertionError("A retired group acknowledged a weight update")


def main(directory: Path, *, pipeline: bool = False) -> None:
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
    os.environ.pop("RAY_ADDRESS", None)
    import ray

    from relax.distributed.ray.actor_group import RayTrainGroup

    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "late-mutation"

    @ray.remote(max_restarts=0)
    class InitActor:
        def __init__(self, fail: bool) -> None:
            self.fail = fail

        def init(self, _args, _role, **_kwargs) -> str:
            if not self.fail:
                return "ready"
            threading.Thread(target=lambda: (time.sleep(2), marker.write_text("dirty")), daemon=True).start()
            raise RuntimeError("expected initialization failure")

        def termination_probe(self) -> None:
            threading.Event().wait()

    ray.init(
        address="local",
        num_cpus=2,
        num_gpus=0,
        include_dashboard=False,
        logging_level="ERROR",
        _temp_dir=str(directory / "ray"),
    )
    try:
        if pipeline:
            probe_pipeline(directory)
            return
        group = object.__new__(RayTrainGroup)
        group._actor_handlers = [InitActor.remote(True), InitActor.remote(False)]
        with_error = False
        try:
            group.init_and_wait(object(), "actor")
        except ray.exceptions.RayTaskError:
            with_error = True
        assert with_error and group._actor_handlers == []
        time.sleep(2.2)
        assert not marker.exists()
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main(Path(sys.argv[1]), pipeline="--pipeline" in sys.argv[2:])
