# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import pytest
import ray
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.engine.inference.lifecycle import managed_weight_update, run_on_training_rank_zero


def _rank(rank: int, rendezvous: str, directory: str, fail: bool | str) -> None:
    from relax.utils.distributed_utils import init_gloo_group

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    group = init_gloo_group(distributed_timeout_minutes=1)
    original_get = ray.get
    ray.get = lambda value: value
    entered = False

    def begin(source):
        if fail is True:
            raise RuntimeError("manager rejected admission")
        return "weight-token"

    class Backend:
        args = SimpleNamespace(rank=rank)
        weight_updater = SimpleNamespace(weight_version="transport-1")
        inference_manager = SimpleNamespace(
            begin_weight_update=SimpleNamespace(remote=begin),
            end_weight_update=SimpleNamespace(
                remote=lambda token, version: Path(directory, f"end-{rank}.txt").write_text(str(version))
            ),
        )

        @managed_weight_update
        def update(self, *, weight_token):
            nonlocal entered
            entered = True
            dist.all_reduce(value, group=group)

            def onload():
                if fail == "body":
                    raise RuntimeError("KV onload failed")

            run_on_training_rank_zero(onload, phase="Rollout KV onload")
            dist.all_reduce(value, group=group)

    import torch

    value = torch.ones(1)
    try:
        Backend().update()
        result = f"entered={entered},sum={int(value[0])}"
    except RuntimeError as exc:
        result = f"entered={entered},error={exc}"
    finally:
        ray.get = original_get
        dist.destroy_process_group(group)
        dist.destroy_process_group(dist.group.WORLD)
    Path(directory, f"rank-{rank}.txt").write_text(result)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo collectives")
@pytest.mark.parametrize("fail", [False, True, "body"])
def test_weight_fence_outcome_reaches_all_ranks_before_collectives(tmp_path, fail):
    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    context = mp.spawn(_rank, args=(rendezvous, str(tmp_path), fail), nprocs=2, join=False)
    deadline = monotonic() + 45
    try:
        while not context.join(timeout=1):
            if monotonic() >= deadline:
                raise TimeoutError("CPU weight-fence ranks did not finish within 45 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    results = [(tmp_path / f"rank-{rank}.txt").read_text() for rank in range(2)]
    if fail == "body":
        assert all("KV onload failed" in result for result in results)
        assert not list(tmp_path.glob("end-*.txt"))
    elif fail:
        assert results == ["entered=False,error=Inference weight-update fence failed: RuntimeError"] * 2
    else:
        assert results == ["entered=True,sum=4"] * 2


@pytest.mark.parametrize("transport", ["megatron", "dcs", "fsdp"])
def test_managed_fence_publishes_transport_version_after_sync(monkeypatch, transport):
    events = []
    owner = SimpleNamespace(
        begin_weight_update=SimpleNamespace(remote=lambda source: "transaction"),
        end_weight_update=SimpleNamespace(remote=lambda token, version: events.append((token, version))),
    )
    monkeypatch.setattr(ray, "get", lambda value: value)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    class Backend:
        args = SimpleNamespace(rank=0, rollout_id=9999)
        inference_manager = owner

        @managed_weight_update
        def sync(self, *, weight_token):
            assert weight_token == "transaction"
            if transport == "megatron":
                self.weight_updater.weight_version = "tensor-13"
            elif transport == "dcs":
                self.checkpoint_engine_client.backend.weight_version = "dcs-17"
            else:
                self.policy_version = 23
            return "completed"

    backend = Backend()
    if transport == "megatron":
        backend.weight_updater = SimpleNamespace(weight_version="tensor-12")
        expected = "tensor-13"
    elif transport == "dcs":
        backend._use_dcs_hybrid_weight_sync = True
        backend.weight_updater = SimpleNamespace(weight_version="unrelated")
        backend.checkpoint_engine_client = SimpleNamespace(backend=SimpleNamespace(weight_version="dcs-16"))
        expected = "dcs-17"
    else:
        backend.policy_version = 22
        expected = "23"
    assert backend.sync() == "completed"
    assert events == [("transaction", expected)]


def test_fsdp_turbo_confirms_recovered_rollout_after_weight_transfer(monkeypatch):
    from unittest.mock import Mock, call

    from relax.backends.fsdp_turbo import actor

    monkeypatch.setattr(ray, "get", lambda value: value)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(dist, "broadcast_object_list", lambda *args, **kwargs: None)
    monkeypatch.setattr(actor, "get_gloo_group", lambda: None)
    calls = Mock()
    calls.begin.return_value = "weight-token"
    calls.pool.side_effect = [None, (["replacement"], "lock", 1, [1], [0]), None]
    backend = SimpleNamespace(
        args=SimpleNamespace(
            rank=0, debug_train_only=False, debug_rollout_only=False, offload_rollout=False, use_fault_tolerance=True
        ),
        inference_manager=SimpleNamespace(
            begin_weight_update=SimpleNamespace(remote=calls.begin),
            end_weight_update=SimpleNamespace(remote=calls.end),
        ),
        rollout_manager=SimpleNamespace(pool_call=SimpleNamespace(remote=calls.pool)),
        weight_updater=SimpleNamespace(
            connect_rollout_engines=calls.connect, update_weights=calls.transfer, weight_version=7
        ),
    )
    actor.FSDPTurboTrainRayActor.update_weights(backend)
    assert calls.mock_calls == [
        call.begin("backend"),
        call.pool("recover_rollout_engines"),
        call.pool("get_rollout_engines_and_lock", weight_token="weight-token"),
        call.connect(["replacement"], "lock", engine_gpu_counts=[1], engine_gpu_offsets=[0]),
        call.pool("clear_num_new_engines"),
        call.transfer(),
        call.end("weight-token", "7"),
    ]
