# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Auxiliary entry points use the inference manager and executor with HTTP
isolated."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from relax.distributed.ray.multi_engine_manager import MultiEngineManager
from relax.distributed.ray.rollout import GenRMEnginePool, TeacherEnginePool
from relax.engine.inference.types import LifecycleState, Role


def _owner(owner):
    owner.model_id = "judge" if owner.role is Role.GENRM else "default"
    owner.static_backend = MultiEngineManager(
        None, num_slots=2, nodes_per_engine=2, engine_actor_cls=object, skip_init=True
    )
    owner.static_backend.all_engines = [object(), object()]
    owner.static_backend._engine_addr_and_ports[0] = {"host": "engine", "port": 16000}
    owner.state = LifecycleState.READY
    owner._last_health = float("inf")
    remote = SimpleNamespace(
        **{
            name: SimpleNamespace(remote=getattr(owner, name))
            for name in ("admit_request", "complete_request", "retain_unfinished_request", "wait_ready")
        }
    )
    return owner, remote


@pytest.mark.asyncio
async def test_genrm_managed_request_resolves_current_head_and_preserves_sampling():
    from relax.components.genrm import GenRM

    owner, remote = _owner(GenRMEnginePool())
    owner.static_backend.nodes_per_engine = 1
    owner.static_backend._engine_addr_and_ports[1] = {"host": "other", "port": 17000}
    replica = object.__new__(GenRM.func_or_class)
    replica._managed = True
    replica.genrm_managers = {"judge": remote}
    replica.instance_specs = {"judge": {"sampling_config": {"temperature": 0.4}}}
    replica.tokenizers = {"judge": SimpleNamespace(apply_chat_template=lambda *a, **k: [1, 2])}
    sent = []

    def respond(request):
        sent.append(request)
        return httpx.Response(200, json={"text": "score"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        replica._http_client = client
        assert await replica._call_engine("judge", [], {"temperature": 0.7}) == {"text": "score"}
        owner.static_backend._engine_addr_and_ports[0]["port"] = 16001
        await replica._call_engine("judge", [])
        await replica._call_engine("judge", [])
    assert [request.url.port for request in sent] == [16000, 17000, 16001]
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

    owner, remote = _owner(TeacherEnginePool())
    worker = OpdManager.__new__(OpdManager)
    worker.args = SimpleNamespace(colocate=False, opd_teacher_timeout_s=0.02)
    remote.get_urls = SimpleNamespace(remote=lambda: ["http://stale/generate"])
    monkeypatch.setattr(inference_manager, "create_static_inference_manager", lambda *args, **kwargs: remote)
    monkeypatch.setattr(ray, "get", lambda ref: ref)
    _, urls = create_managed_opd_teacher_manager(worker.args, num_replicas=1, gpus_per_replica=2)
    requests = []

    async def respond(request):
        requests.append(request)
        if request.url.path == "/generate":
            owner.static_backend._engine_addr_and_ports[0]["host"] = "replacement"
            await asyncio.Event().wait()
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        result = await asyncio.wait_for(
            worker._post_logprob(None, urls[0], {"input_ids": [1]}, Sample(index=1), "teacher prefill"),
            2,
        )
    assert result is None
    assert [request.url.path for request in requests] == ["/generate", "/abort_request"]
    assert all(request.url.host == "engine" for request in requests)
    assert owner.ledger.permits == set(owner.ledger.unfinished_requests)
    assert len(owner.ledger.permits) == 1


@pytest.mark.parametrize("total,tp,per_node", [(0, 1, 4), (3, 2, 4), (6, 6, 4)])
def test_static_genrm_rejects_incomplete_layout(total, tp, per_node):
    args = SimpleNamespace(
        genrm_model_path="judge", genrm_num_gpus=total, genrm_num_gpus_per_engine=tp, num_gpus_per_node=per_node
    )
    with pytest.raises(ValueError, match="complete"):
        GenRMEnginePool().start(args, None, {})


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

    def allocate(instance_args, pool, binding, **options):
        launched.append((instance_args.genrm_model_path, options["bundle_offset"]))
        assert pool is GenRMEnginePool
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


def test_dedicated_genrm_engine_placement_matches_model_slices():
    from relax.distributed.ray.genrm import GenRMManager
    from relax.engine.inference.placement import ProbedPlacementGroup

    implementation = GenRMManager.__ray_metadata__.modified_class
    sizes = (1, 2)
    total = sum(sizes)
    binding = ProbedPlacementGroup("dedicated-genrm", list(range(total)), list(range(total)), ("node",) * total)
    offset = 0
    selected = []
    for index, size in enumerate(sizes):
        args = SimpleNamespace(
            fully_async=False,
            rollout_num_gpus=4,
            num_gpus_per_node=4,
            genrm_model_path=f"judge-{index}",
            genrm_num_gpus=size,
            genrm_num_gpus_per_engine=1,
            genrm_engine_config={},
            genrm_sampling_config={},
        )
        backend = implementation.__new__(implementation)
        backend.args = args
        backend.pg = binding
        backend.bundle_offset = offset
        backend.num_gpu_per_engine = 1
        backend.dedicated_pg = True
        pool = GenRMEnginePool()
        pool.static_backend = backend
        pool.model_id = f"judge-{index}"
        pool.validate_placement()
        engine_slots = []
        for rank in range(size):
            actual_binding, owned, slot = backend._resolve_placement(rank)
            assert actual_binding is binding
            assert not owned
            engine_slots.append(slot)
        assert engine_slots == list(range(offset, offset + size))
        selected.extend(engine_slots)
        offset += size
    assert selected == list(range(total))


@pytest.mark.asyncio
async def test_managed_teacher_group_affinity_uses_current_replica(monkeypatch):
    from relax.engine.rollout.on_policy_distillation import OpdManager
    from relax.utils import http_utils
    from relax.utils.types import Sample

    owner, remote = _owner(TeacherEnginePool())
    owner.static_backend.nodes_per_engine = 1
    owner.static_backend._engine_addr_and_ports[1] = {"host": "other", "port": 16001}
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
        await worker._post_managed_teacher(remote, {}, Sample(index=1, group_index=1))
        await worker._post_managed_teacher(remote, {}, Sample(index=2, group_index=1))
        await worker._post_managed_teacher(remote, {}, Sample(index=3, group_index=0))
    assert sent == ["engine", "engine", "other"]
    assert not owner.ledger.permits


@pytest.mark.asyncio
async def test_static_admission_skips_unready_followers_and_partial_replicas():
    from relax.engine.inference.routing import RoutingError

    owner, _ = _owner(TeacherEnginePool())
    backend = owner.static_backend
    backend.all_engines.extend([object(), object(), object()])
    backend._unready_ranks.add(1)
    backend._engine_addr_and_ports.update({2: {"host": "live", "port": 80}, 4: {"host": "partial", "port": 80}})
    url, model, via_router, permit = await owner.admit_request()
    assert (url, model, via_router) == ("http://live:80", "default", False)
    assert owner.ledger.permits == {permit}
    backend.all_engines[3] = None
    with pytest.raises(RoutingError):
        await owner.admit_request()
    assert owner.ledger.permits == {permit}
    await owner.complete_request(permit)


@pytest.mark.asyncio
async def test_genrm_recovery_keeps_offloaded_pool_sleeping(monkeypatch):
    from unittest.mock import Mock

    owner, _ = _owner(GenRMEnginePool())
    monkeypatch.setattr(owner.static_backend, "offload", Mock())
    monkeypatch.setattr(owner.static_backend, "unhealthy_ranks", lambda: [0])
    monkeypatch.setattr(owner.static_backend, "replace_unhealthy_replicas", Mock())
    monkeypatch.setattr(owner, "validate_placement", Mock())

    await owner.offload()
    await owner.recover_static()
    snapshot = await owner.snapshot()
    assert snapshot.models[0].state is LifecycleState.SLEEPING
    assert not snapshot.models[0].admission
