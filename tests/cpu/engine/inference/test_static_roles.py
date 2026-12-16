# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Auxiliary entry points use the inference manager and executor with HTTP
isolated."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from relax.distributed.ray.model_router import ModelRouter
from relax.distributed.ray.rollout import EngineGroup, GenRMEnginePool, RolloutServer, TeacherEnginePool
from relax.engine.inference.types import LifecycleState, Role


def _owner(role, model_id=None):
    owner = pool = {Role.GENRM: GenRMEnginePool, Role.TEACHER: TeacherEnginePool}[role]()
    pool.model_id = model_id or ("judge" if role is Role.GENRM else "default")
    router = ModelRouter()
    router.ready = True
    router.endpoint = ("router", 8000)
    group = EngineGroup(SimpleNamespace(num_gpus_per_node=1), None, [object(), object()], 2, 0)
    group.engine_init_records[0] = SimpleNamespace(router_url="http://engine:16000")
    pool.static_server = RolloutServer([group], model_router=router)
    owner.role = role
    owner.state = LifecycleState.READY
    owner._last_health = float("inf")
    from relax.distributed.ray.inference_manager import InferenceManager

    task = InferenceManager.__ray_metadata__.modified_class(None, 1)
    task.models[role, pool.model_id] = pool
    remote = SimpleNamespace(dispatch=SimpleNamespace(remote=task.dispatch))
    return owner, remote


@pytest.mark.asyncio
async def test_partial_genrm_discovers_registered_judge():
    from relax.engine.rollout.partial_genrm import PartialGenRM

    _, manager = _owner(Role.GENRM)
    judge = PartialGenRM(SimpleNamespace(_genrm_managers={"judge": manager}), None)
    assert await judge._get_engine_urls("judge") == ["http://engine:16000"]


@pytest.mark.asyncio
async def test_genrm_managed_request_scores_again_after_replica_replacement(monkeypatch):
    from unittest.mock import Mock

    import ray

    from relax.components.genrm import GenRM
    from relax.engine.rollout.partial_genrm import PartialGenRM

    owner, remote = _owner(Role.GENRM)
    group = owner.static_server.engine_groups[0]
    group.num_gpus_per_engine = 1
    group.all_engines[:] = [Mock()]
    group.all_engines[0].health_generate.remote.return_value = False
    router = owner.static_server.model_router
    registered = []

    def launch(group_args):
        router.endpoint = ("new-router", 8001)

    def start_replacement():
        engine = Mock()
        engine.configure_model_router.remote.side_effect = lambda *endpoint: registered.append(endpoint) or True
        group.all_engines[0] = engine
        group.engine_init_records[0] = SimpleNamespace(router_url="http://replacement:16001")
        return [], {}

    monkeypatch.setattr(ray, "get", lambda ref, **kwargs: ref)
    monkeypatch.setattr(ray, "kill", lambda actor: None)
    monkeypatch.setattr(router, "start", launch)
    monkeypatch.setattr(group, "start_engines", start_replacement)
    monkeypatch.setattr("relax.distributed.ray.model_router.requests.get", Mock())
    replica = object.__new__(GenRM.func_or_class)
    replica._managed = True
    replica.genrm_managers = {"judge": remote}
    judge = PartialGenRM(SimpleNamespace(_genrm_managers=replica.genrm_managers), None)
    replica.instance_specs = {"judge": {"sampling_config": {"temperature": 0.4}}}
    replica.tokenizers = {"judge": SimpleNamespace(apply_chat_template=lambda *a, **k: [1, 2])}
    sent = []

    def respond(request):
        sent.append(request)
        return httpx.Response(200, json={"text": "score"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        replica._http_client = client
        assert await replica._call_engine("judge", [], {"temperature": 0.7}) == {"text": "score"}
        assert await judge._get_engine_urls("judge") == ["http://engine:16000"]
        await owner.recover_static()
        assert await judge._get_engine_urls("judge") == ["http://replacement:16001"]
        assert await replica._call_engine("judge", []) == {"text": "score"}
    assert [request.url.port for request in sent] == [8000, 8001]
    assert registered == [("new-router", 8001)]
    assert owner.static_server.get_engine_hosts_ports() == [("replacement", 16001)]
    assert json.loads(sent[0].content)["sampling_params"]["temperature"] == 0.7
    assert json.loads(sent[1].content)["sampling_params"]["temperature"] == 0.4
    assert not owner.ledger.permits


@pytest.mark.asyncio
async def test_managed_teacher_total_timeout_aborts_and_retains_unfinished_permit(monkeypatch):
    import ray

    from relax.distributed.ray import inference_manager
    from relax.engine.rollout.on_policy_distillation import OpdManager
    from relax.utils import http_utils
    from relax.utils.opd.opd_utils import create_managed_opd_teacher_manager
    from relax.utils.types import Sample

    owner, remote = _owner(Role.TEACHER)
    worker = OpdManager.__new__(OpdManager)
    worker.args = SimpleNamespace(colocate=False, opd_teacher_timeout_s=0.02)
    dispatch = remote.dispatch.remote

    def serve(role, model, method, *args, **kwargs):
        if method == "get_urls":
            return ["http://stale/generate"]
        return dispatch(role, model, method, *args, **kwargs)

    remote.dispatch.remote = serve
    monkeypatch.setattr(inference_manager, "create_static_inference_manager", lambda *args, **kwargs: remote)
    monkeypatch.setattr(ray, "get", lambda ref: ref)
    _, urls = create_managed_opd_teacher_manager(worker.args, num_replicas=1, gpus_per_replica=2)
    requests = []

    async def respond(request):
        requests.append(request)
        if request.url.path == "/generate":
            owner.static_server.model_router.endpoint = ("replacement", 8001)
            await asyncio.Event().wait()
        if request.url.path == "/workers":
            return httpx.Response(200, json={"workers": [{"url": "http://engine:16000"}]})
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        result = await asyncio.wait_for(
            worker._post_logprob(None, urls[0], {"input_ids": [1]}, Sample(index=1), "teacher prefill"),
            2,
        )
    assert result is None
    assert [request.url.path for request in requests] == ["/generate", "/workers", "/abort_request"]
    assert [request.url.host for request in requests] == ["router", "router", "engine"]
    assert owner.ledger.permits == set(owner.ledger.unfinished_requests)
    assert len(owner.ledger.permits) == 1


def test_genrm_factory_assigns_disjoint_unequal_slices_and_rolls_back(monkeypatch):
    import ray

    import relax.distributed.ray.inference_manager as manager_module
    from relax.distributed.ray.placement_group import create_genrm_managers

    specs = {
        key: dict(model_path=key, num_gpus=gpus, num_gpus_per_engine=1, engine_config={}, sampling_config={})
        for key, gpus in (("a", 1), ("b", 2))
    }
    args = SimpleNamespace(colocate=False, _genrm_instances_resolved=specs)
    launched = []
    closed = []
    killed = []
    first = SimpleNamespace(dispose=SimpleNamespace(remote=lambda: closed.append("a")))

    def allocate(instance_args, role, binding, **options):
        launched.append((instance_args.genrm_model_path, options["bundle_offset"]))
        assert role == "genrm"
        if instance_args.genrm_model_path == "b":
            raise RuntimeError("second model cannot start")
        return first

    monkeypatch.setattr(manager_module, "create_static_inference_manager", allocate)
    monkeypatch.setattr(ray, "get", lambda ref, **kwargs: ref)
    monkeypatch.setattr(ray, "kill", killed.append)
    with pytest.raises(RuntimeError, match="second model"):
        create_genrm_managers(args, "service-pg")
    assert launched == [("a", 0), ("b", 1)]
    assert closed == ["a"]
    assert killed == [first]


@pytest.mark.asyncio
async def test_managed_teacher_group_affinity_uses_current_replica(monkeypatch):
    from relax.engine.rollout.on_policy_distillation import OpdManager
    from relax.utils import http_utils
    from relax.utils.types import Sample

    replicas = {}
    for source in ("a", "b"):
        owner, remote = _owner(Role.TEACHER, source)
        group = owner.static_server.engine_groups[0]
        group.num_gpus_per_engine = 1
        group.engine_init_records[1] = SimpleNamespace(router_url=f"http://{source}-1:16001")
        group.engine_init_records[0] = SimpleNamespace(router_url=f"http://{source}-0:16000")
        replicas[source] = owner, remote
    worker = OpdManager.__new__(OpdManager)
    worker.args = SimpleNamespace(opd_teacher_timeout_s=2)
    from relax.engine.rollout import on_policy_distillation as opd

    monkeypatch.setattr(opd, "_TEACHER_GROUP_REPLICA", {})
    monkeypatch.setattr(opd, "_TEACHER_URL_RR", {})
    sent = []

    def respond(request):
        sent.append(request.url.host)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        for source, group_index in (("a", 0), ("b", 1), ("a", 0), ("a", 2), ("b", 3)):
            _, remote = replicas[source]
            await worker._post_managed_teacher(remote, {}, Sample(group_index=group_index), source)
    assert sent == ["a-0", "b-0", "a-0", "a-1", "b-1"]
    assert all(not owner.ledger.permits for owner, _ in replicas.values())


@pytest.mark.asyncio
async def test_static_admission_skips_unready_followers_and_partial_replicas():
    from relax.engine.inference.routing import RoutingError

    owner, _ = _owner(Role.TEACHER)
    backend = owner.static_server.engine_groups[0]
    backend.all_engines.extend([object(), object(), object()])
    backend.all_engines[1] = None
    backend.engine_init_records.update(
        {2: SimpleNamespace(router_url="http://live:80"), 4: SimpleNamespace(router_url="http://partial:80")}
    )
    url, model, via_router, permit = await owner.admit_request(replica_cursor=0)
    assert (url, model, via_router) == ("http://live:80", "default", False)
    assert owner.ledger.permits == {permit}
    backend.all_engines[3] = None
    with pytest.raises(RoutingError):
        await owner.admit_request(replica_cursor=0)
    assert owner.ledger.permits == {permit}
    await owner.complete_request(permit)


@pytest.mark.asyncio
@pytest.mark.parametrize(("role", "deferred"), [(Role.GENRM, False), (Role.TEACHER, True)])
async def test_shared_static_pool_borrows_binding_and_records_selected_phase(monkeypatch, role, deferred):
    from unittest.mock import Mock

    import ray

    from relax.distributed.ray.utils import Lock
    from relax.engine.inference.placement import ProbedPlacementGroup

    args = SimpleNamespace(
        num_gpus_per_node=8,
        rollout_num_gpus=8 if deferred else 4,
        genrm_model_path="judge",
        genrm_num_gpus_per_engine=2,
        genrm_num_gpus=2,
        genrm_engine_config={},
        teacher_hf_checkpoint="teacher",
        opd_teacher_delta_dir=None,
    )
    binding = ProbedPlacementGroup(
        Mock(bundle_count=8), list(range(8)), list(range(8)), ("node",) * 8, tuple(range(8))
    )
    releases = []
    monkeypatch.setattr(EngineGroup, "start_engines", lambda group: ([], {}))
    monkeypatch.setattr(EngineGroup, "offload", lambda group: releases.append(group) or [])
    monkeypatch.setattr(ray, "get", lambda refs: refs)
    monkeypatch.setattr(Lock, "options", Mock())
    monkeypatch.setattr(ModelRouter, "start", lambda self, args: None)
    monkeypatch.setattr(ModelRouter, "activate", lambda self, engines: None)
    offset = 1 if deferred else 5
    from relax.distributed.ray.inference_manager import InferenceManager

    manager = InferenceManager.__ray_metadata__.modified_class(binding, args.num_gpus_per_node)
    options = {
        "num_replicas": 1,
        "gpus_per_replica": 2,
        "bundle_offset": offset,
        "phase": role.value if deferred else "inference",
        "start_sleeping": deferred,
    }
    await manager.register_static(role, args, binding, options)
    pool = manager.models[role, "default"]
    with pytest.raises(ValueError, match="GPU assignments overlap"):
        await manager.register_static(role, args, binding, dict(options, model_id="other"))
    if deferred:
        from relax.engine.inference.routing import RoutingError

        await pool.recover_static()
        assert (await pool.snapshot()).models[0].state is LifecycleState.SLEEPING
        with pytest.raises(RoutingError):
            await pool.admit_request()
    (group,) = pool.static_server.engine_groups
    assert group.pg is binding and pool.static_server.owned_binding is None
    if role is Role.TEACHER and deferred:
        assert group.sglang_overrides["enable_memory_saver"] and group.args._requires_weights_cpu_backup
    actual_offset = group.gpu_offset
    assert actual_offset == (1 if deferred else 5)
    assert bool(releases) is deferred
    assert args.rollout_num_gpus == (8 if deferred else 4)
