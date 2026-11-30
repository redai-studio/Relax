# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Auxiliary entry points use real snapshots/executor with HTTP isolated."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from relax.distributed.ray.inference_manager import InferenceManager
from relax.distributed.ray.static_inference_pool import StaticInferencePool
from relax.engine.inference.config_adapters import static_role_spec
from relax.engine.inference.types import LifecycleState, Role, RouteMode, WeightSource


def _owner(role):
    owner = InferenceManager.__ray_metadata__.modified_class()
    pool = StaticInferencePool.__new__(StaticInferencePool)
    pool.model_id = "judge" if role is Role.GENRM else "default"
    pool.backend = SimpleNamespace(
        all_engines=[object(), object()],
        nodes_per_engine=2,
        router=SimpleNamespace(ready=True, url="http://router:3000"),
        _engine_addr_and_ports={0: {"host": "engine", "port": 16000}},
    )
    owner.pool = pool
    owner.role = role
    owner.memory_ready = True
    owner.state = LifecycleState.READY
    owner._last_health = float("inf")
    remote = SimpleNamespace(
        **{
            name: SimpleNamespace(remote=getattr(owner, name))
            for name in ("snapshot", "route_and_admit_batch", "complete_request", "wait_ready")
        }
    )
    return owner, remote


@pytest.mark.asyncio
async def test_dapo_genrm_scores_managed_batch_without_gateway(monkeypatch):
    import json

    from relax.engine.rewards import RewardExecutor
    from relax.utils import genrm_client, http_utils
    from relax.utils.types import Sample

    owner, remote = _owner(Role.GENRM)
    batch_sizes = []
    forwarded = []

    async def admit(role, requests):
        batch_sizes.append(len(requests))
        return await owner.route_and_admit_batch(role, requests)

    def apply_template(messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return [42, 43]

    def respond(request):
        assert request.url == "http://router:3000/generate"
        assert owner.requests.permits
        forwarded.append(json.loads(request.content))
        return httpx.Response(200, json={"text": "  Judgement: 1  "})

    def reject_gateway():
        pytest.fail("Managed rewards must not construct a Gateway client")

    remote.route_and_admit_batch.remote = admit
    monkeypatch.setattr(
        genrm_client, "_managed_tokenizer", lambda path: SimpleNamespace(apply_chat_template=apply_template)
    )
    monkeypatch.setattr(genrm_client, "get_genrm_client", reject_gateway)
    args = SimpleNamespace(
        custom_rm_path=None,
        rm_type="dapo-genrm",
        _genrm_managers={"judge": remote},
        _genrm_instances_resolved={
            "judge": {
                "model_path": "judge",
                "sampling_config": {
                    "max_response_len": 16,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            },
        },
    )
    valid = Sample(prompt="What is 6 times 7?", response="Answer: 42")
    missing = Sample(prompt="What is 6 times 7?", response="No final answer")
    scorer = RewardExecutor(max_concurrency=4, num_workers=1)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        scores = await scorer.execute_batch(args, [valid, missing, valid])
        assert [item["score"] for item in scores] == [1.0, 0.0, 1.0]
        assert scores[1]["format_error"] == "answer_missing"
        assert (await scorer.execute(args, valid))["score"] == 1.0

    assert batch_sizes == [2, 1]
    assert all(item["input_ids"] == [42, 43] for item in forwarded)
    assert all(item["sampling_params"]["max_new_tokens"] == 16 for item in forwarded)
    assert len({item["rid"] for item in forwarded}) == 3
    assert not owner.requests.permits


@pytest.mark.asyncio
async def test_managed_teacher_total_timeout_aborts_and_returns_permit(monkeypatch):
    from relax.engine.rollout.on_policy_distillation import OpdManager
    from relax.utils import http_utils
    from relax.utils.types import Sample

    owner, remote = _owner(Role.TEACHER)
    worker = OpdManager.__new__(OpdManager)
    worker.args = SimpleNamespace(_teacher_inference_manager_handle=remote, opd_teacher_timeout_s=0.02)
    requests = []

    async def respond(request):
        requests.append(request)
        if request.url.path == "/generate":
            await asyncio.Event().wait()
        if request.url.path == "/workers":
            return httpx.Response(200, json={"workers": [{"url": "http://engine:16000"}]})
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        result = await asyncio.wait_for(
            worker._post_logprob(
                None, "http://stale/generate", {"input_ids": [1]}, Sample(index=1), "teacher prefill"
            ),
            2,
        )
    assert result is None
    assert [request.url.path for request in requests] == ["/generate", "/workers", "/abort_request"]
    assert [request.url.host for request in requests] == ["router", "router", "engine"]
    assert not owner.ledger.permits


def test_static_genrm_configuration_has_no_policy_weight_receiver():
    args = SimpleNamespace(
        genrm_model_path="judge-checkpoint",
        genrm_num_gpus_per_engine=2,
        genrm_num_gpus=4,
        genrm_engine_config={},
        genrm_sampling_config={"temperature": 0.2},
        num_gpus_per_node=4,
    )
    spec = static_role_spec(Role.GENRM, args, {"model_id": "judge"})
    model = spec.models[0]
    assert model.weight_source is WeightSource.STATIC
    assert not model.needs_dcs
    assert model.route_mode is RouteMode.SGLANG_ROUTER
    assert len(model.engine_groups[0].topology.replicas) == 2
    args.genrm_num_gpus = 3
    with pytest.raises(ValueError, match="complete replicas"):
        static_role_spec(Role.GENRM, args, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [Role.GENRM, Role.TEACHER])
async def test_static_requests_use_model_router_for_two_replicas(role):
    from relax.engine.inference.executor import InferenceRequestExecutor

    owner, remote = _owner(role)
    owner.pool.backend.nodes_per_engine = 1
    owner.pool.backend._engine_addr_and_ports[1] = {"host": "engine", "port": 16001}
    ports = []

    def respond(request):
        ports.append(request.url.port)
        return httpx.Response(200, json={"text": "ok"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        executor = InferenceRequestExecutor(role, remote, client)
        for _ in range(4):
            await executor.generate_json({"input_ids": [1]})
    assert ports == [3000, 3000, 3000, 3000]
    assert not owner.ledger.permits


def test_genrm_factory_consumes_task_routes_and_never_allocates_new_owners():
    from relax.distributed.ray.placement_group import create_genrm_managers

    handles = {"a": object(), "b": object()}
    args = SimpleNamespace(_genrm_managers=handles)
    assert create_genrm_managers(args, "service-pg") is handles
    with pytest.raises(RuntimeError, match="task InferenceManager"):
        create_genrm_managers(SimpleNamespace(), "service-pg")


def test_teacher_factory_injects_public_owner_for_independent_requests(monkeypatch):
    import ray

    import relax.distributed.ray.inference_manager as manager_module
    from relax.utils.opd.opd_utils import create_managed_opd_teacher_manager

    teacher = SimpleNamespace(
        snapshot=SimpleNamespace(
            remote=lambda role: SimpleNamespace(
                models=[SimpleNamespace(replicas=[SimpleNamespace(base_url="http://engine")])]
            )
        )
    )
    captured = []

    def allocate(args, role, binding, **options):
        captured.append((role, options["num_replicas"], options["gpus_per_replica"]))
        return teacher

    monkeypatch.setattr(manager_module, "create_static_inference_manager", allocate)
    monkeypatch.setattr(ray, "get", lambda ref: ref)
    args = SimpleNamespace(colocate=False)
    handle, urls = create_managed_opd_teacher_manager(args, num_replicas=2, gpus_per_replica=4)
    assert captured == [("teacher", 2, 4)]
    assert args._teacher_inference_manager_handle is handle is teacher
    assert urls == ["http://engine/generate"]


@pytest.mark.parametrize("fully_async,sizes", [(False, (2,)), (True, (2,)), (False, (1, 2))])
def test_dedicated_genrm_engine_placement_matches_recorded_slices(fully_async, sizes):
    from relax.distributed.ray.engine_pool import EnginePool
    from relax.engine.inference.placement import PlacementGroupView, PlacementOwner, PlacementPlanner

    implementation = EnginePool
    total = sum(sizes)
    binding = ("dedicated-genrm", list(range(total)), list(range(total)))
    planner = PlacementPlanner()
    offset = 0
    selected = []
    for index, size in enumerate(sizes):
        args = SimpleNamespace(
            fully_async=fully_async,
            rollout_num_gpus=4,
            num_gpus_per_node=4,
            genrm_model_path=f"judge-{index}",
            genrm_num_gpus=size,
            genrm_num_gpus_per_engine=1,
            genrm_engine_config={},
            genrm_sampling_config={},
        )
        backend = implementation.__new__(implementation)
        backend.role = "genrm"
        backend.args = args
        backend.pg = binding
        backend.bundle_offset = offset
        backend.num_gpu_per_engine = 1
        backend.dedicated_pg = True
        pool = StaticInferencePool.__new__(StaticInferencePool)
        pool.backend = backend
        pool.role = Role.GENRM
        pool.model_id = f"judge-{index}"
        pool.spec = static_role_spec(Role.GENRM, args, {"model_id": pool.model_id})
        pool.record_placement(planner)
        engine_slots = []
        for rank in range(size):
            actual_binding, owned, slot = backend._resolve_placement(rank)
            assert actual_binding is binding
            assert not owned
            engine_slots.append(slot)
        view = PlacementGroupView(
            tuple(range(total)), tuple(range(total)), PlacementOwner.CONTROLLER, identity=binding[0]
        )
        allocation = next(item for item in planner.allocations(view) if item.group_id == f"genrm/{pool.model_id}/0")
        assert tuple(engine_slots) == allocation.bundle_indices
        assert engine_slots == list(range(offset, offset + size))
        selected.extend(engine_slots)
        offset += size
    assert selected == list(range(total))


@pytest.mark.asyncio
@pytest.mark.parametrize("limit, expected_batches", [(8, [3]), (2, [2, 1])])
async def test_managed_teacher_groups_use_current_model_router(monkeypatch, limit, expected_batches):
    from relax.engine.rollout.on_policy_distillation import OpdManager
    from relax.utils import http_utils
    from relax.utils.types import Sample

    owner, remote = _owner(Role.TEACHER)
    owner.pool.backend.nodes_per_engine = 1
    owner.pool.backend._engine_addr_and_ports[1] = {"host": "other", "port": 16001}
    worker = OpdManager(
        SimpleNamespace(
            _teacher_inference_manager_handle=remote,
            opd_teacher_timeout_s=2,
            opd_teacher_connector_limit=limit,
            opd_teacher_routes_map=None,
            opd_token_selection="student_sampled",
            opd_kl_coef=1.0,
            opd_loss_coef=0.0,
            sglang_router_ip="student",
            sglang_router_port=80,
        )
    )
    samples = [Sample(index=i, group_index=i % 2, tokens=[10, 11], response_length=1) for i in range(3)]
    sent = []
    batch_sizes = []

    async def admit_batch(role, requests):
        batch_sizes.append(len(requests))
        return await owner.route_and_admit_batch(role, requests)

    remote.route_and_admit_batch = SimpleNamespace(remote=admit_batch)

    def respond(request):
        sent.append(request.url.host)
        return httpx.Response(200, json={"meta_info": {"input_token_logprobs": [[None, 10], [-0.2, 11]]}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        await worker.prepare_teacher_inputs(samples)
        assert await worker.score_teacher(samples) == [True, True, True]
    assert batch_sizes == expected_batches
    assert all(sample.teacher_log_probs == pytest.approx([-0.2]) for sample in samples)
    assert sent == ["router", "router", "router"]
    assert not owner.ledger.permits


@pytest.mark.asyncio
async def test_policy_abort_cancels_managed_admission_wait(monkeypatch):
    from relax.engine.rollout.sglang_rollout import GenerationAborted, _post_generation
    from relax.utils import http_utils

    owner, remote = _owner(Role.ROLLOUT)
    owner.memory_ready = False
    waiting = asyncio.Event()

    async def wait_ready(*args):
        waiting.set()
        await asyncio.Event().wait()

    remote.wait_ready = SimpleNamespace(remote=wait_ready)
    args = SimpleNamespace(fully_async=True, use_slime_router=False, _inference_manager_handle=remote)
    state = SimpleNamespace(abort_event=asyncio.Event())
    sent = []

    def respond(request):
        sent.append(request)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        task = asyncio.create_task(_post_generation(args, state, "http://stale", {}, None, False))
        await asyncio.wait_for(waiting.wait(), 2)
        state.abort_event.set()
        with pytest.raises(GenerationAborted):
            await asyncio.wait_for(task, 2)
    assert not sent
    assert not owner.ledger.permits


@pytest.mark.asyncio
async def test_teacher_reuses_freed_slot_while_another_teacher_is_running(monkeypatch):
    import json

    from relax.engine.rollout.on_policy_distillation import OpdManager
    from relax.utils import http_utils
    from relax.utils.types import Sample

    teacher_a, remote_a = _owner(Role.TEACHER)
    teacher_b, remote_b = _owner(Role.TEACHER)
    teacher_a.pool.backend.router.url = "http://teacher-a"
    teacher_b.pool.backend.router.url = "http://teacher-b"
    slow_started = asyncio.Event()
    allow_slow = asyncio.Event()
    batch_sizes = {"a": [], "b": []}

    def record_batch(key, owner, remote):
        async def admit(role, requests):
            batch_sizes[key].append(len(requests))
            return await owner.route_and_admit_batch(role, requests)

        remote.route_and_admit_batch.remote = admit

    record_batch("a", teacher_a, remote_a)
    record_batch("b", teacher_b, remote_b)
    worker = OpdManager(
        SimpleNamespace(
            _teacher_inference_managers={"a": remote_a, "b": remote_b},
            opd_teacher_timeout_s=2,
            opd_teacher_connector_limit=2,
            opd_teacher_routes_map=None,
            opd_token_selection="student_sampled",
            opd_kl_coef=1.0,
            opd_loss_coef=0.0,
        )
    )
    samples = [
        Sample(tokens=[10, token], response_length=1, metadata={"teacher_id": teacher})
        for teacher, token in [("a", 11), ("a", 12), ("b", 13), ("b", 14)]
    ]

    async def respond(request):
        token = json.loads(request.content)["input_ids"][-1]
        if token == 12:
            slow_started.set()
            await allow_slow.wait()
        elif token == 11:
            await slow_started.wait()
        elif token == 14:
            allow_slow.set()
        return httpx.Response(200, json={"meta_info": {"input_token_logprobs": [[None, 10], [-0.2, token]]}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        assert await asyncio.wait_for(worker.score_teacher(samples), timeout=3) == [True] * 4

    assert batch_sizes == {"a": [2], "b": [1, 1]}
    assert all(sample.teacher_log_probs == pytest.approx([-0.2]) for sample in samples)
    assert not teacher_a.requests.permits and not teacher_b.requests.permits
