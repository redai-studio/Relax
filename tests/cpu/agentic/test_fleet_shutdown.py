# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Real fleet shutdown control, with the external Ray transport replaced by
Futures."""

import concurrent.futures
import sys
import threading
from argparse import ArgumentParser, Namespace
from types import ModuleType, SimpleNamespace

import pytest

from relax.agentic.session import service
from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture


arguments_module = _arguments_module_fixture


def _fleet_transport(monkeypatch, nodes, *, actual_nodes=None):
    """Replace external Ray transport; placement and cleanup decisions stay
    real."""
    handles, placements, killed = [], [], []

    def options(**kwargs):
        placements.append(kwargs)

        def remote(*_args):
            strategy = kwargs["scheduling_strategy"]
            target = strategy.node_id if strategy != "SPREAD" else None
            actual = actual_nodes[len(handles)] if actual_nodes is not None else target
            handle = SimpleNamespace(
                runtime_node_id=SimpleNamespace(remote=lambda: actual),
                shutdown=SimpleNamespace(remote=lambda: None),
            )
            handles.append(handle)
            return handle

        return SimpleNamespace(remote=remote)

    monkeypatch.setattr(service, "AgenticSessionShard", SimpleNamespace(options=options))
    monkeypatch.setattr(service.ray, "nodes", lambda: nodes)
    monkeypatch.setattr(service.ray, "get", lambda value, **_kwargs: value)
    monkeypatch.setattr(
        service.ray, "wait", lambda refs, *, num_returns, timeout: (refs[:num_returns], refs[num_returns:])
    )
    monkeypatch.setattr(service.ray, "kill", lambda handle, **_kwargs: killed.append(handle))
    return handles, placements, killed


def test_session_fleet_pins_each_gpu_worker_including_gpu_head(monkeypatch, arguments_module):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    parser = ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)
    config = parser.parse_args(["--agentic-session-shard-count", "2"])
    nodes = [
        {"Alive": True, "NodeID": "b" * 56, "Resources": {"GPU": 8, "CPU": 32}},
        {"Alive": False, "NodeID": "c" * 56, "Resources": {"GPU": 8, "CPU": 32}},
        {"Alive": True, "NodeID": "d" * 56, "Resources": {"CPU": 32}},
        {"Alive": True, "NodeID": "a" * 56, "Resources": {"GPU": 8, "CPU": 32, "node:__internal_head__": 1}},
    ]
    handles, placements, killed = _fleet_transport(monkeypatch, nodes)
    entries = service.create_agentic_session_shards(config, None)

    assert [handle for _name, handle in entries] == handles and len(handles) == 2
    strategies = [options["scheduling_strategy"] for options in placements]
    assert [strategy.node_id for strategy in strategies] == ["a" * 56, "b" * 56]
    assert all(not strategy.soft for strategy in strategies)
    assert not killed


def test_session_fleet_rejects_actual_duplicate_nodes_and_cleans_every_created_owner(monkeypatch):
    nodes = [{"Alive": True, "NodeID": name, "Resources": {"GPU": 8, "CPU": 32}} for name in ("a" * 56, "b" * 56)]
    handles, _placements, killed = _fleet_transport(monkeypatch, nodes, actual_nodes=["a" * 56, "a" * 56])

    with pytest.raises(RuntimeError, match="worker coverage mismatch"):
        service.create_agentic_session_shards(Namespace(agentic_session_shard_count=2), None)

    assert len(handles) == 2 and killed == handles


@pytest.mark.parametrize("worker_cpus", [[32], [32, 0]])
def test_session_fleet_rejects_incomplete_or_unschedulable_workers_before_creation(monkeypatch, worker_cpus):
    nodes = [
        {"Alive": True, "NodeID": f"{index + 1:056x}", "Resources": {"GPU": 8, "CPU": cpus}}
        for index, cpus in enumerate(worker_cpus)
    ]
    handles, _placements, killed = _fleet_transport(monkeypatch, nodes)

    with pytest.raises(RuntimeError, match="one Shard per worker|cannot host a SessionShard"):
        service.create_agentic_session_shards(Namespace(agentic_session_shard_count=2), None)

    assert not handles and not killed


def test_session_fleet_unconfigured_callers_keep_legacy_placement(monkeypatch):
    handles, placements, _killed = _fleet_transport(monkeypatch, [])
    monkeypatch.setattr(service.ray, "nodes", lambda: pytest.fail("legacy placement must not require GPU inventory"))

    service.create_agentic_session_shards(Namespace(), None)

    assert len(handles) == 16
    assert all(options["scheduling_strategy"] == "SPREAD" for options in placements)


def test_session_fleet_deployment_shutdown_collects_owners_beyond_legacy_count(monkeypatch):
    nodes = [{"Alive": True, "NodeID": f"{index + 1:056x}", "Resources": {"GPU": 8, "CPU": 32}} for index in range(24)]
    handles, _placements, killed = _fleet_transport(monkeypatch, nodes)
    rollout = ModuleType("relax.distributed.ray.rollout")
    rollout._resolve_sglang_config = lambda _args: SimpleNamespace(
        models=[SimpleNamespace(has_pd_disaggregation=True)]
    )
    rollout._start_router = lambda *_args, **_kwargs: (None, None)
    monkeypatch.setitem(sys.modules, rollout.__name__, rollout)
    coordinator = SimpleNamespace(
        start=SimpleNamespace(remote=lambda: None), shutdown=SimpleNamespace(remote=lambda: None)
    )
    monkeypatch.setattr(
        service,
        "AdmissionCoordinator",
        SimpleNamespace(options=lambda **_kwargs: SimpleNamespace(remote=lambda _args: coordinator)),
    )
    replicas = []

    def options(**kwargs):
        replicas.append(kwargs["num_replicas"])
        return SimpleNamespace(bind=lambda *_args: None)

    monkeypatch.setattr(service, "AgenticChatAPIService", SimpleNamespace(options=options))
    monkeypatch.setattr(service.serve, "run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(service.serve, "delete", lambda _name: None)
    monkeypatch.setattr(
        service.ray, "get_actor", lambda _name: pytest.fail("shutdown must use this deployment's owners")
    )
    monkeypatch.setattr(service, "_DEPLOYED_SESSION_SHARDS", None)
    monkeypatch.setattr(service, "_DEPLOYED_ADMISSION_COORDINATOR", None)

    service.deploy_agentic_chat_api_services(config=Namespace(agentic_session_shard_count=24), runtime_env={})
    service.shutdown_agentic_chat_api_services()

    assert replicas == [24] and len(handles) == 24
    assert killed == [*handles, coordinator]
    assert service._DEPLOYED_SESSION_SHARDS is None and service._DEPLOYED_ADMISSION_COORDINATOR is None


def test_failed_shard_does_not_interrupt_another_shards_final_cleanup(monkeypatch):
    first, second = concurrent.futures.Future(), concurrent.futures.Future()
    first.set_exception(RuntimeError("backend cleanup unconfirmed"))
    waiting = threading.Event()
    killed = []
    shards = tuple(SimpleNamespace(shutdown=SimpleNamespace(remote=lambda ref=ref: ref)) for ref in (first, second))

    def wait(refs, *, num_returns, timeout):
        if refs == [second]:
            waiting.set()
        done, _ = concurrent.futures.wait(refs, timeout=timeout, return_when=concurrent.futures.FIRST_COMPLETED)
        ready = list(done)[:num_returns]
        return ready, [ref for ref in refs if ref not in ready]

    def get(ref):
        if isinstance(ref, list):
            return [item.result(timeout=2) for item in ref]
        return ref.result(timeout=2)

    monkeypatch.setattr(service.ray, "wait", wait)
    monkeypatch.setattr(service.ray, "get", get)
    monkeypatch.setattr(service.ray, "kill", lambda shard, **_kwargs: killed.append(shard))
    errors = []

    def shutdown():
        try:
            service._shutdown_agentic_session_shards(shards)
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=shutdown)
    thread.start()
    try:
        assert waiting.wait(2), "the failed Shard skipped the other Shard's cleanup"
        assert not killed
        second.set_result(None)
        thread.join(timeout=2)
        assert not thread.is_alive() and not errors
        assert killed == list(shards)
    finally:
        if not second.done():
            second.set_result(None)
        thread.join(timeout=3)


def test_unresponsive_shard_uses_one_bounded_fleet_deadline(monkeypatch):
    future = concurrent.futures.Future()
    shard = SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: future))
    killed, timeouts = [], []

    def wait(refs, *, num_returns, timeout):
        timeouts.append(timeout)
        return [], refs

    monkeypatch.setattr(service.ray, "wait", wait)
    monkeypatch.setattr(service.ray, "get", lambda _ref: (_ for _ in ()).throw(AssertionError("unready get")))
    monkeypatch.setattr(service.ray, "kill", lambda owner, **_kwargs: killed.append(owner))
    service._shutdown_agentic_session_shards((shard,))
    assert len(timeouts) == 1 and timeouts[0] > 0
    assert killed == [shard] and not future.done()
