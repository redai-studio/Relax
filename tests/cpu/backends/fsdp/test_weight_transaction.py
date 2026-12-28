# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""FSDP weight-sync transaction validation and failure agreement."""

from __future__ import annotations

import faulthandler
import multiprocessing as mp
import time
from datetime import timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist

from relax.backends.fsdp.actor import (
    FSDPTrainRayActor,
    WeightSyncError,
    _collect_weight_sync_errors,
    _raise_weight_sync_errors,
)
from relax.models.generative import FullWeightManifest


if TYPE_CHECKING:
    from collections.abc import Callable
    from multiprocessing.queues import Queue
    from multiprocessing.synchronize import Event


class _Ref:
    def __init__(self, value=None, error=None):
        self.value = value
        self.error = error


class _Remote:
    def __init__(self, fn):
        self.fn = fn

    def remote(self, *args, **kwargs):
        try:
            return _Ref(value=self.fn(*args, **kwargs))
        except Exception as exc:
            return _Ref(error=exc)


class _Engine:
    def __init__(self, events, index, *, commit_error=None):
        self.events = events
        self.index = index
        self.commit_error = commit_error
        self.get_weights_checksum = _Remote(self._checksum)
        self.commit_weight_version = _Remote(self._commit)

    def _checksum(self, *_args, **_kwargs):
        raise AssertionError("Normal weight sync must not request a full-model checksum")

    def _commit(self, version, digest):
        self.events.append(("commit", self.index, version, digest))
        if self.commit_error is not None:
            raise self.commit_error
        return {"active_version": version, "weight_manifest_sha256": digest}


def _fake_ray_get(value):
    def _resolve(ref):
        if ref.error is not None:
            raise ref.error
        return ref.value

    return [_resolve(ref) for ref in value] if isinstance(value, list) else _resolve(value)


def _manifest():
    return FullWeightManifest(1, "qwen_image", "t2i", 3, "base", 2, 8, "bf16", 16, "shape-hash")


def _shell():
    shell = object.__new__(FSDPTrainRayActor)
    shell.args = SimpleNamespace(
        fsdp_trainable_attr="transformer",
        debug_train_only=False,
        offload_train=False,
        offload_rollout=False,
        use_fault_tolerance=False,
    )
    return shell


def test_all_engines_commit_the_manifest_without_full_weight_checksums(monkeypatch):
    import ray

    monkeypatch.setattr(ray, "get", _fake_ray_get)
    events = []
    engines = [_Engine(events, index) for index in range(2)]

    FSDPTrainRayActor._commit_engines(_shell(), engines, _manifest())

    assert [event[:2] for event in events] == [("commit", 0), ("commit", 1)]
    assert all(event[2:] == (_manifest().policy_version, _manifest().sha256()) for event in events)


@pytest.mark.parametrize(
    "second_ack",
    [
        None,
        {},
        {"active_version": 2, "weight_manifest_sha256": _manifest().sha256()},
        {"active_version": 3, "weight_manifest_sha256": "wrong-manifest"},
    ],
)
def test_secondary_engine_commit_ack_must_match_version_and_manifest(monkeypatch, second_ack):
    import ray

    monkeypatch.setattr(ray, "get", _fake_ray_get)
    events = []
    engines = [_Engine(events, index) for index in range(2)]
    engines[1].commit_weight_version = _Remote(lambda *_: second_ack)

    with pytest.raises(WeightSyncError, match="engine 1 failed to commit"):
        FSDPTrainRayActor._commit_engines(_shell(), engines, _manifest())


def test_secondary_engine_commit_rpc_failure_rejects_publication(monkeypatch):
    import ray

    monkeypatch.setattr(ray, "get", _fake_ray_get)
    events = []
    engines = [_Engine(events, 0), _Engine(events, 1, commit_error=RuntimeError("RPC failed"))]
    shell = _shell()
    shell.device = torch.device("cpu")
    shell._rank = 1
    shell.policy_version = 2
    shell._weight_sync_failures = 0
    shell._build_manifest = _manifest
    shell._build_weight_iterator = lambda: iter(())
    shell._invalidate_ipc_topology = lambda: None
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_: 0)
    shell._run_weight_transaction = lambda manifest, _: shell._commit_engines(engines, manifest)

    with pytest.raises(WeightSyncError, match="commit RPC failed.*RPC failed"):
        shell.update_weights(offload_after_sync=False)
    assert shell.policy_version == 2
    assert shell._weight_sync_failures == 1


class _AdapterEngine:
    def __init__(self, adapted_layers, events, index):
        self.adapted_layers = adapted_layers
        self.events = events
        self.index = index
        self.set_lora_from_tensors = _Remote(self._set)
        self.commit_weight_version = _Remote(self._commit)

    def _set(self, _payload, **_kwargs):
        self.events.append(("set", self.index))
        return {"success": True, "adapted_layers": self.adapted_layers}

    def _commit(self, version, digest):
        self.events.append(("commit", self.index))
        return {"active_version": version, "weight_manifest_sha256": digest}


def _adapter_shell():
    shell = object.__new__(FSDPTrainRayActor)
    shell.args = SimpleNamespace(
        weight_sync_wire_dtype="fp32",
        lora_alpha=4,
        fsdp_trainable_attr="transformer",
    )
    shell.device = torch.device("cpu")
    shell._named_sync_params = lambda: []
    shell._rank0_then_agree = lambda work, **_kwargs: work()
    return shell


@pytest.mark.parametrize("adapted_layers", [1, 2])
def test_adapter_transaction_requires_every_engine_layer_before_commit(monkeypatch, adapted_layers):
    import ray

    from relax.backends.fsdp import weight_update

    monkeypatch.setattr(ray, "get", _fake_ray_get)
    gathered = [
        ("block.lora_A.default.weight", torch.randn(2, 4)),
        ("block.lora_B.default.weight", torch.randn(4, 2)),
    ]
    monkeypatch.setattr(weight_update, "iter_full_named_tensors", lambda *_args, **_kwargs: iter(gathered))
    events = []
    engines = [_AdapterEngine(1, events, 0), _AdapterEngine(adapted_layers, events, 1)]

    if adapted_layers == 1:
        FSDPTrainRayActor._run_adapter_transaction(_adapter_shell(), _manifest(), engines)
        assert [event[0] for event in events] == ["set", "set", "commit", "commit"]
    else:
        with pytest.raises(WeightSyncError, match="incomplete LoRA payload"):
            FSDPTrainRayActor._run_adapter_transaction(_adapter_shell(), _manifest(), engines)
        assert not any(event[0] == "commit" for event in events)


def _failure_worker_entry(
    rank: int,
    rendezvous: str,
    queue: Queue,
    ready: Event,
    start: Event,
    worker: Callable[..., None],
    worker_args: tuple[str, ...],
    startup_timeout: float,
    run_timeout: float,
) -> None:
    # Spawn reimports this module and its optional Megatron/modelopt dependencies
    # before entering here. Do not charge those imports to the hang watchdog.
    ready.set()
    if not start.wait(timeout=startup_timeout):
        raise TimeoutError(f"rank {rank} did not receive the test start signal")
    faulthandler.dump_traceback_later(max(run_timeout - 5, run_timeout / 2))
    try:
        worker(rank, rendezvous, *worker_args, queue)
    finally:
        faulthandler.cancel_dump_traceback_later()


def _run_failure_workers(
    worker: Callable[..., None],
    rendezvous: str,
    *worker_args: str,
    startup_timeout: float = 120,
    run_timeout: float = 20,
) -> list[tuple[int, str]]:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    start = ctx.Event()
    ready = [ctx.Event() for _ in range(2)]
    processes = [
        ctx.Process(
            target=_failure_worker_entry,
            args=(rank, rendezvous, queue, ready[rank], start, worker, worker_args, startup_timeout, run_timeout),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + startup_timeout
        for rank, (event, process) in enumerate(zip(ready, processes)):
            while not event.wait(timeout=min(0.1, max(0, deadline - time.monotonic()))):
                if process.exitcode is not None:
                    pytest.fail(f"rank {rank} exited during spawn/import with exit code {process.exitcode}")
                if time.monotonic() >= deadline:
                    pytest.fail(f"rank {rank} did not finish spawn/import within {startup_timeout}s")

        # Keep the strict execution deadline, but start it only once both ranks
        # have imported their dependencies and can enter the collective test.
        deadline = time.monotonic() + run_timeout
        start.set()
        for process in processes:
            process.join(timeout=max(0, deadline - time.monotonic()))
        hung_ranks = [rank for rank, process in enumerate(processes) if process.is_alive()]
        if hung_ranks:
            pytest.fail(
                f"{worker.__name__}{worker_args}: ranks {hung_ranks} hung during execution/exit ({run_timeout}s)"
            )
        assert all(process.exitcode == 0 for process in processes), [process.exitcode for process in processes]
        results = sorted(queue.get(timeout=2) for _ in processes)
        assert [rank for rank, _ in results] == [0, 1]
        return results
    finally:
        # Clean up every sibling even if startup, an assertion, or a join fails.
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
                if not process.is_alive():
                    process.close()
        queue.close()
        queue.join_thread()


def _serialization_failure_worker(rank: int, rendezvous: str, queue) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=10))
    from relax.utils import distributed_utils

    distributed_utils.GLOO_GROUP = dist.new_group(backend="gloo", timeout=timedelta(seconds=10))
    try:
        local_error = "RuntimeError: injected serializer failure" if rank == 1 else None
        errors = _collect_weight_sync_errors(local_error)
        _raise_weight_sync_errors(4, "IPC tensor preparation/serialization", errors)
        dist.gather_object(rank, [None, None] if rank == 0 else None, dst=0, group=distributed_utils.GLOO_GROUP)
        queue.put((rank, "unexpected-success"))
    except WeightSyncError as exc:
        queue.put((rank, str(exc)))
    finally:
        dist.destroy_process_group()


def test_non_src_serialization_failure_exits_all_ranks_without_hang(tmp_path):
    # A fresh file store avoids reserving and then releasing a TCP port before
    # spawned workers finish importing their dependencies.
    results = _run_failure_workers(_serialization_failure_worker, (tmp_path / "rendezvous").as_uri())
    assert all("injected serializer failure" in message for _, message in results)


def _local_phase_failure_worker(rank: int, rendezvous: str, phase: str, queue) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=10))
    from relax.utils import distributed_utils

    distributed_utils.GLOO_GROUP = dist.new_group(backend="gloo", timeout=timedelta(seconds=10))
    shell = object.__new__(FSDPTrainRayActor)
    shell._rank = rank
    try:
        if phase == "model_load":

            class _Adapter:
                def load_train_model(self, _args):
                    if rank == 1:
                        raise OSError("injected model load failure")
                    return object()

            shell.adapter = _Adapter()
            FSDPTrainRayActor._load_train_model_waved(shell, SimpleNamespace(fsdp_load_wave_size=1))
        else:
            shell.args = SimpleNamespace()
            shell.adapter = object()

            def _read(_rollout_id):
                raise OSError("injected TQ read failure")

            shell._read_train_partition = _read
            FSDPTrainRayActor._load_train_batches(shell, 3, None)
        queue.put((rank, "unexpected-success"))
    except Exception as exc:
        queue.put((rank, f"{type(exc).__name__}: {exc}"))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("phase, message", [("model_load", "model load failure"), ("tq_read", "TQ read failure")])
def test_rank_local_precollective_failure_exits_all_ranks_without_hang(phase, message, tmp_path):
    results = _run_failure_workers(_local_phase_failure_worker, (tmp_path / "rendezvous").as_uri(), phase)
    assert all(message in result for _, result in results)


@pytest.mark.parametrize("offload_train", [False, True])
def test_sync_preparation_releases_training_memory_before_engine_onload(offload_train):
    shell, events = _shell(), []
    shell.args.offload_train = offload_train
    shell.wake_up = lambda **kwargs: events.append(("wake", kwargs))
    shell.optimizer = SimpleNamespace(zero_grad=lambda **kwargs: events.append(("zero_grad", kwargs)))
    shell._move_optimizer_state = lambda device: events.append(("optimizer", device.type))
    shell.clear_memory = lambda: events.append(("clear",))
    shell._prepare_weight_sync_memory_state()
    assert events == (
        [
            ("wake", {"include_optimizer": False}),
            ("zero_grad", {"set_to_none": True}),
            ("optimizer", "cpu"),
            ("clear",),
        ]
        if offload_train
        else []
    )


@pytest.mark.parametrize("failure", [None, "local", "peer"])
def test_sync_preparation_agrees_errors_before_engine_restore(monkeypatch, failure):
    from relax.backends.fsdp import actor

    shell, events = _shell(), []

    def prepare():
        events.append("prepare")
        if failure == "local":
            raise OSError("prepare failure")

    def agree(error):
        events.append(("agree", error))
        return [(7, error or "peer prepare failure")] if failure else []

    shell._prepare_weight_sync_memory_state = prepare
    monkeypatch.setattr(actor, "_collect_weight_sync_errors", agree)
    if failure:
        with pytest.raises(WeightSyncError, match="training-memory preparation failed.*rank 7"):
            shell._prepare_weight_sync_memory_state_and_agree(3)
    else:
        shell._prepare_weight_sync_memory_state_and_agree(3)
    assert events == ["prepare", ("agree", "OSError: prepare failure" if failure == "local" else None)]
