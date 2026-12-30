# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import hashlib
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import ray
from fastapi import HTTPException

from relax.distributed.ray.genrm import GenRMManager
from relax.hot_tune.control import UpdateControl
from relax.hot_tune.mode import configure_hot_tune
from relax.hot_tune.rollout.colocate import POOL_TARGET, ColocatePool, Layout
from relax.hot_tune.rollout.session import RolloutUpdateSession
from relax.hot_tune.state import publish_json


BASE = Layout("round_robin", 2, 6, 1, 1)


def test_colocated_method_updates_wait_for_generation_before_probing(tmp_path):
    args = SimpleNamespace(colocate=True, over_sampling_batch_size=8)
    args.hot_tune = {"mode": "benchmark", "directory": str(tmp_path), "operator_roles": ["rollout"]}
    configure_hot_tune(args)
    scheduler = SimpleNamespace(
        manager=SimpleNamespace(args=args, training_weight_updating=True),
        layout=lambda: [],
        operator_digest="native",
        update_operator=AsyncMock(return_value=([], None)),
    )
    session = RolloutUpdateSession(tmp_path, scheduler)
    control = UpdateControl(tmp_path, mode="benchmark", inbox=tmp_path)
    site = "method.torch.nn.Identity.forward"
    publish_json(tmp_path / "call-sites.json", {site: {"abi": "module-method-v1"}})
    assert set(session.targets()) == {site}
    source = b"def invoke(original, layer, args, kwargs): return original(*args, **kwargs)"
    digest = hashlib.sha256(source).hexdigest()
    (tmp_path / f"{digest}.py").write_bytes(source)
    artifact = control.register_artifact(dict(call_site=site, abi="module-method-v1", sha256=digest))
    plan = control.plan(dict(target=site, candidate={"artifact_id": artifact["id"]}, expected_revision=0), None)
    session.plan(plan["id"])
    update = control.apply(dict(plan_id=plan["id"], expected_revision=0), None)
    asyncio.run(session.prepare())
    scheduler.update_operator.assert_not_awaited()
    scheduler.manager.training_weight_updating = False
    asyncio.run(session.before_generation(1))
    scheduler.update_operator.assert_awaited_once_with(artifact["id"])
    assert control.status(update["id"])["phase"] == "applied"
    undo = control.rollback(update["id"], dict(expected_revision=1), None)
    asyncio.run(session.before_generation(2))
    scheduler.update_operator.assert_awaited_with("native")
    assert control.status(undo["id"])["phase"] == "rolled_back"


def test_hybrid_updates_keep_separate_rollout_targets(tmp_path, monkeypatch):
    from relax.distributed.ray.rollout import RolloutManager
    from relax.hot_tune.rollout import parallelism, prepare_rollout_updates
    from relax.hot_tune.rollout.targets import CONCURRENCY_TARGET, REFILL_TARGET, SYNC_TARGET, TP_TARGET
    from relax.utils.data import processing_utils

    # Hybrid shares training GPUs across roles, but Rollout has its own four GPUs.
    manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(
        colocate=True,
        fully_async=True,
        hybrid=True,
        train_backend="megatron",
        autoscaler_config=None,
        rollout_global_dataset=True,
        rollout_function_path="relax.engine.rollout.sglang_rollout.generate_rollout",
        eval_interval=None,
        lora_rank=0,
        num_gpus_per_node=4,
        rollout_num_gpus=4,
        rollout_num_gpus_per_engine=1,
        sglang_server_concurrency=8,
        sglang_router_policy="round_robin",
        sglang_dp_size=1,
        genrm_num_gpus=0,
        genrm_engine_config={},
        over_sampling_batch_size=8,
        hf_checkpoint=str(tmp_path),
    )
    manager.args.hot_tune = {"mode": "benchmark", "directory": str(tmp_path), "rollout": {}}
    configure_hot_tune(manager.args)
    group = SimpleNamespace(sglang_overrides={})
    server = SimpleNamespace(
        router_ip="127.0.0.1", router_port=8000, engines=[Mock() for _ in range(4)], engine_groups=[group]
    )
    manager.servers = {"default": server}
    tokenizer = Mock()
    tokenizer.encode.return_value = [1]
    monkeypatch.setattr(processing_utils, "load_tokenizer", Mock(return_value=tokenizer))
    monkeypatch.setattr(parallelism, "placement_group_table", lambda _: {"bundles_to_node_id": ["node"] * 4})
    directory = prepare_rollout_updates(manager.args, (object(), range(4), range(4)))
    manager._initialize_rollout_updates(directory)
    targets = manager.rollout_updates.targets()
    assert {CONCURRENCY_TARGET, REFILL_TARGET, SYNC_TARGET, TP_TARGET} <= targets.keys()
    assert 2 in targets[TP_TARGET]["tp"]
    assert POOL_TARGET not in targets


@pytest.mark.parametrize(
    "fields",
    [
        {"rollout_replicas": 3},
        {"rollout_replicas": 8, "genrm_replicas": 0},
        {"rollout_dp": True},
        {"genrm_dp": 3},
        {"router_policy": "unknown"},
        {"tp": 4},
        {},
        None,
    ],
)
def test_pool_rejects_invalid_layout(fields):
    with pytest.raises(ValueError):
        BASE.updated(fields, 8, 8)


def test_pool_unequal_engines_preserve_gpu_ownership():
    args = SimpleNamespace(
        sglang_router_policy=None,
        router_policy="cache_aware",
        rollout_num_gpus=24,
        rollout_num_gpus_per_engine=4,
        genrm_num_gpus=8,
        genrm_num_gpus_per_engine=8,
        sglang_attn_dp_size=1,
        genrm_engine_config={},
    )
    base = Layout.from_args(args)
    changed = base.updated({"rollout_replicas": 4, "genrm_replicas": 2}, 4, 8)
    assert changed.router_policy == "cache_aware"
    assert changed.updated({"rollout_replicas": 6, "genrm_replicas": 1}, 4, 8) == base
    with pytest.raises(ValueError, match="total number of GPUs"):
        base.updated({"rollout_replicas": 5, "genrm_replicas": 2}, 4, 8)


@pytest.fixture
def pool(tmp_path, monkeypatch):
    monkeypatch.setattr(ray, "get", lambda refs, **kw: refs)
    args = SimpleNamespace(
        num_rollout=20,
        rollout_num_gpus=16,
        rollout_num_gpus_per_engine=8,
        genrm_num_gpus_per_engine=8,
        genrm_num_gpus=48,
        sglang_server_concurrency=2,
        sglang_router_policy="round_robin",
        sglang_dp_size=1,
        sglang_attn_dp_size=1,
        genrm_engine_config={"inherit_rollout_config": False, "ep_size": 8},
        over_sampling_batch_size=64,
        rollout_engine_init_timeout=60,
        colocate=True,
        fully_async=False,
    )
    args.hot_tune = {"mode": "benchmark", "directory": str(tmp_path), "rollout": {}}
    configure_hot_tune(args)
    events = []
    occupied = set(range(8))

    def release(slot):
        occupied.remove(slot)
        events.append(("release", slot))

    def allocate(slot):
        assert slot not in occupied
        occupied.add(slot)
        events.append(("start", slot))
        return Mock(slot=slot)

    from relax.hot_tune.rollout import parallelism

    nodes = {index: index // 8 for index in range(64)}
    monkeypatch.setattr(parallelism, "placement_group_table", lambda _: {"bundles_to_node_id": nodes})
    pg = (SimpleNamespace(id="pg"), list(nodes), list(range(8)) * 8)

    class Group(SimpleNamespace):
        def start_engines(self, slots):
            for i in slots:
                self.all_engines[i] = allocate(i)
                self.engine_init_records[i] = i
            return [], {}

    group = Group(all_engines=[Mock(slot=i) for i in range(2)], engine_init_records={})

    monkeypatch.setattr(ray, "kill", lambda engine, no_restart: release(engine.slot))

    manager = SimpleNamespace(
        args=args, pg=pg, servers={"policy": SimpleNamespace(engine_groups=[group])}, rollout_id=3, status="offload"
    )
    handle = GenRMManager.__ray_metadata__.modified_class
    judge = handle.__new__(handle)
    judge.pg = pg
    judge._onloaded = False
    judge.bundle_offset = 0
    judge.nodes_per_engine = 1
    judge.num_gpu_per_engine = 8
    judge.args = SimpleNamespace(**vars(args))
    judge.all_engines = [Mock(slot=i) for i in range(2, 8)]
    judge._engine_addr_and_ports = {i: dict(host=f"host{i + 2}", port=16000) for i in range(6)}
    judge._engine_placements = {}

    def start_judges(self, slots, *, cleanup_on_failure):
        assert not cleanup_on_failure
        for i in slots:
            slot = self._resolve_placement(i)[2] // 8
            self.all_engines[i] = allocate(slot)
            self._engine_addr_and_ports[i] = dict(host=f"host{slot}", port=16000)
        return len(slots)

    monkeypatch.setattr(handle, "_init_engines", start_judges)
    remote = SimpleNamespace(
        resize_offloaded_pool=SimpleNamespace(remote=judge.resize_offloaded_pool),
        prewarm_judges=SimpleNamespace(remote=judge.prewarm_judges),
    )
    from ray import serve

    service = Mock()
    monkeypatch.setattr(serve, "get_app_handle", lambda role: service)
    executor = ColocatePool(manager)

    def replace_router(policy):
        args.sglang_router_policy = policy

    monkeypatch.setattr(executor, "_replace_router", replace_router)
    session = RolloutUpdateSession(tmp_path, executor)
    return session, UpdateControl(tmp_path, mode="benchmark"), remote, judge, events, service


def submit(session, control, changes):
    revision = session.snapshot()["active_revision"]
    plan = control.plan(dict(target=POOL_TARGET, candidate=changes, expected_revision=revision), None)["id"]
    session.plan(plan)
    assert control.status(plan)["phase"] == "planned"
    return control.apply(dict(plan_id=plan, expected_revision=revision), None)["id"]


def test_pool_does_not_advertise_unreserved_scheduler_slots(pool):
    session = pool[0]
    session.args.hot_tune["rollout"]["running_capacity"] = 8
    configure_hot_tune(session.args)
    snapshot = session.snapshot()
    assert "running_capacity" not in snapshot and "scheduler" not in snapshot


def test_pool_apply_and_rollback_after_weight_sync(pool):
    session, control, remote, judge, events, service = pool
    uid = submit(session, control, dict(rollout_replicas=3, genrm_replicas=5))
    assert not events
    session.prepare_colocate([remote])
    assert events == [("release", 2)]
    assert control.status(uid)["phase"] == "prewarming"
    assert judge.get_engine_hosts_ports()[0] == ("host3", 16000)
    service.invalidate_engine_cache.remote.assert_called_once()
    session.publish_colocate(4)
    assert control.status(uid)["phase"] == "prewarming"
    transition(session, judge, remote, 4)
    session.publish_colocate(5)
    assert control.status(uid)["first_rollout_id"] == 5
    with pytest.raises(HTTPException):
        control.rollback(uid, {"expected_revision": 0}, None)
    undo = control.rollback(uid, {"expected_revision": 1}, None)["id"]
    session.prepare_colocate([remote])
    transition(session, judge, remote, 6)
    session.publish_colocate(7)
    assert control.status(undo)["phase"] == "rolled_back"
    assert session.parallelism.current == BASE
    assert judge.get_engine_hosts_ports()[0] == ("host2", 16000)
    assert events == [("release", 2), ("start", 2)] * 2


@pytest.mark.asyncio
async def test_pool_dispatch_tracks_live_replicas_during_handoff_and_rollback(pool, monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from relax.engine.rollout.sglang_rollout import _post_generation
    from relax.hot_tune.rollout import prepare_rollout_updates
    from relax.utils import http_utils
    from relax.utils.async_utils import run

    session, control, remote, judge, _, _ = pool
    args = session.args
    vars(args).update(
        _genrm_instances_resolved={"judge": {}},
        offload_train=True,
        offload_rollout=True,
        train_backend="megatron",
        weight_sync_mode="full",
        colocate_expert_weight_routing=False,
        rollout_external=False,
        sglang_config=None,
        prefill_num_servers=None,
        sglang_router_ip=None,
        sglang_pp_size=1,
        use_agentic_rollout=False,
        defer_reward_to_post_process=False,
        use_distributed_post=False,
    )
    prepare_rollout_updates(args, session.parallelism.manager.pg)
    monkeypatch.setattr(http_utils, "_http_client", None)
    monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
    monkeypatch.setattr(http_utils, "_client_concurrency", 0)
    http_utils.init_http_client(args)

    async def batch(expected):
        arrived = sent = 0
        full = asyncio.Event()

        async def sending(request):
            nonlocal sent
            if not full.is_set():
                sent += 1

        async def respond(request):
            nonlocal arrived
            arrived += 1
            if arrived == expected:
                full.set()
            await full.wait()
            return web.json_response({})

        # Count admissions before the first response, and require that many real HTTP connections.
        http_utils._http_client.event_hooks["request"] = [sending]
        app = web.Application()
        app.router.add_post("/generate", respond)
        async with TestServer(app) as server:
            url = str(server.make_url("/generate"))
            state = SimpleNamespace(abort_event=asyncio.Event())
            calls = [_post_generation(args, state, url, {}, None, False) for _ in range(8)]
            try:
                await asyncio.wait_for(asyncio.gather(*calls), 5)
            finally:
                full.set()
        return sent

    async def sample(step, expected):
        session.prepare_colocate([remote])
        judge._onloaded = True
        assert await session.generate(lambda _: run(batch(expected)), step) == expected
        judge._onloaded = False

    try:
        uid = submit(session, control, dict(rollout_replicas=3, genrm_replicas=5))
        await sample(4, 4)
        await sample(5, 6)
        control.rollback(uid, {"expected_revision": 1}, None)
        await sample(6, 4)
        await sample(7, 4)
        remote.prewarm_judges.remote = Mock(side_effect=RuntimeError("judge unavailable"))
        failed = submit(session, control, dict(rollout_replicas=1, genrm_replicas=7))
        await sample(8, 2)
        await sample(9, 4)
        assert control.status(failed)["restored"]
    finally:
        await asyncio.to_thread(run, http_utils._http_client.aclose())


def test_pool_router_and_independent_dp(pool):
    session, control, remote, judge, events, _ = pool
    for i, change in enumerate((dict(router_policy="manual"), dict(rollout_dp=2), dict(genrm_dp=2))):
        uid = submit(session, control, change)
        session.prepare_colocate([remote])
        session.publish_colocate(i + 4)
        assert control.status(uid)["phase"] == "applied"
        assert len(events) == (0, 4, 16)[i]
    assert session.args.router_dp_aware and session.args.sglang_enable_dp_attention
    assert session.args.sglang_dp_size == 1
    assert session.args.sglang_attn_dp_size == 2
    assert judge.args.genrm_engine_config.get("dp_size", 1) == 1
    assert judge.args.genrm_engine_config["attn_dp_size"] == 2
    assert session.parallelism.current == Layout("manual", 2, 6, 2, 2)


def test_pool_failed_expansion_restores_judge_and_revision(pool):
    session, control, remote, judge, events, _ = pool
    uid = submit(session, control, dict(rollout_replicas=3, genrm_replicas=5))
    session.parallelism.group.start_engines = Mock(side_effect=RuntimeError("cold load failed"))
    session.prepare_colocate([remote])
    transition(session, judge, remote, 4)
    receipt = control.status(uid)
    assert receipt["phase"] == "failed" and receipt["restored"]
    assert session.snapshot()["active_update"] is None
    assert session.parallelism.current == BASE
    assert len(judge.get_engine_hosts_ports()) == 6
    assert len(session.parallelism.group.all_engines) == 2
    assert events == [("release", 2), ("start", 2)]


@pytest.mark.parametrize("replicas", [1, 3])
def test_pool_discards_prewarmed_engines_before_restoring_donor(pool, replicas):
    session, control, remote, judge, events, _ = pool
    uid = submit(session, control, dict(rollout_replicas=replicas, genrm_replicas=8 - replicas))
    session.prepare_colocate([remote])
    executor = session.parallelism
    judge._onloaded = True
    asyncio.run(executor.generate_during_handoff(lambda i: i, 4))
    judge._onloaded = False
    # Fail after parking the receiver but before adopting its slots.
    executor.handoff.error = RuntimeError("handoff cancelled")
    session.prepare_colocate([remote])
    slot = min(replicas, BASE.rollout_replicas)
    assert events == [("release", slot), ("start", slot)] * 2
    assert control.status(uid)["restored"]
    assert executor.current == BASE


def test_pool_does_not_reassign_unconfirmed_slot(pool):
    from relax.hot_tune.rollout.colocate import UnconfirmedShutdown

    session, control, remote, judge, events, _ = pool
    uid = submit(session, control, dict(rollout_replicas=3, genrm_replicas=5))
    judge.all_engines[0].shutdown_for_rollout_update.remote.side_effect = TimeoutError()
    with pytest.raises(UnconfirmedShutdown):
        session.prepare_colocate([remote])
    assert not events
    assert control.status(uid)["phase"] == "failed"
    assert session.snapshot()["closed"]


def test_pool_deferred_judges_share_nodes_only_while_parked(pool, monkeypatch):
    session, control, remote, judge, events, _ = pool
    group = session.parallelism.group
    args = session.args
    vars(args).update(
        group_rm=True,
        eval_interval=None,
        dynamic_sampling_filter_path=None,
        partial_rollout=False,
        rollout_batch_size=64,
        custom_rm_path="example.reward",
        custom_reward_post_process_path=None,
    )

    def start_rollout(slots):
        for i in slots:
            group.all_engines[i] = Mock(slot=i)
        return [], {}

    def start_judges(slots, *, cleanup_on_failure):
        assert not cleanup_on_failure
        for i in slots:
            judge.all_engines[i] = Mock(slot=judge._resolve_placement(i)[2] // 8)
        return len(slots)

    group.start_engines = start_rollout
    judge._init_engines = start_judges
    monkeypatch.setattr(ray, "kill", lambda engine, no_restart: events.append(engine.slot))
    uid = submit(session, control, dict(rollout_replicas=8, genrm_replicas=8, genrm_defer=True))
    session.prepare_colocate([remote])
    session.publish_colocate(4)
    assert control.status(uid)["phase"] == "applied"
    assert args._pool_defer_genrm
    assert [engine.slot for engine in judge.all_engines] == list(range(8))
    assert [engine.slot for engine in group.all_engines] == list(range(8))
    assert not events
    judge.onload()
    assert not judge.is_onloaded()
    undo = control.rollback(uid, {"expected_revision": 1}, None)["id"]
    session.prepare_colocate([remote])
    session.publish_colocate(5)
    assert control.status(undo)["phase"] == "rolled_back"
    assert not args._pool_defer_genrm
    assert sorted(events) == list(range(8))
    assert [engine.slot for engine in judge.all_engines] == list(range(2, 8))
    assert [engine.slot for engine in group.all_engines] == [0, 1]


def test_deferred_scoring_orders_offload_wake_and_group_rewards(monkeypatch):
    import asyncio

    from relax.distributed.ray import rollout
    from relax.engine.rollout import sglang_rollout as sg

    events = []

    async def wake():
        events.append("wake")

    manager = SimpleNamespace(
        _offload_local=lambda: events.append("park"),
        _pool_genrm=SimpleNamespace(begin_deferred_scoring=SimpleNamespace(remote=wake)),
    )
    monkeypatch.setattr(rollout, "get_local_rollout_manager", lambda: manager)

    async def reward(args, group, evaluation):
        events.append("score")
        return [dict(total_score=sample.index) for sample in group]

    monkeypatch.setattr(sg, "batched_async_rm", reward)
    monkeypatch.setattr(sg.opd, "is_opd_enabled", lambda *args, **kwargs: False)
    groups = [[SimpleNamespace(index=i * 4 + j, status=None) for j in range(4)] for i in range(64)]
    asyncio.run(sg._score_deferred_pool(SimpleNamespace(group_rm=True), SimpleNamespace(aborted=False), groups))
    assert events == ["park", "wake"] + ["score"] * 64
    assert [sample.reward["total_score"] for group in groups for sample in group] == list(range(256))


def transition(session, judge, remote, rollout_id):
    pool = session.parallelism
    entered = threading.Event()
    sampling = threading.Event()
    warm = pool._warm_idle_nodes

    def build():
        entered.set()
        assert sampling.wait(5)
        warm()

    def generate(i):
        assert entered.wait(5)
        assert len(pool.group.all_engines) == 2
        assert len(judge.get_engine_hosts_ports()) == 5
        sampling.set()
        return i

    judge._onloaded = True
    pool._warm_idle_nodes = build
    try:
        assert asyncio.run(pool.generate_during_handoff(generate, rollout_id)) == rollout_id
    finally:
        pool._warm_idle_nodes = warm
        judge._onloaded = False
    assert sampling.is_set()
    assert len(pool.group.all_engines) == 2
    assert len(judge.get_engine_hosts_ports()) == 5
    session.prepare_colocate([remote])


def test_handoff_refuses_final_step_without_releasing_any_slot(pool):
    session, control, remote, _, events, _ = pool
    session.args.num_rollout = 5
    uid = submit(session, control, dict(rollout_replicas=3, genrm_replicas=5))
    session.prepare_colocate([remote])
    assert control.status(uid)["phase"] == "failed"
    assert not events


def test_prewarm_waits_for_offload_before_actor_can_resume(pool, monkeypatch):
    session, control, remote, _, _, _ = pool
    submit(session, control, dict(rollout_replicas=3, genrm_replicas=5))
    session.prepare_colocate([remote])
    executor = session.parallelism
    allow_release = threading.Event()
    generated = threading.Event()

    def park():
        assert allow_release.wait(5)

    def generate(step):
        generated.set()
        return step

    async def run():
        task = asyncio.create_task(executor.generate_during_handoff(generate, 4))
        assert await asyncio.to_thread(generated.wait, 5)
        await asyncio.sleep(0)
        assert not task.done()
        assert not executor.handoff.ready
        allow_release.set()
        assert await task == 4
        assert executor.handoff.ready

    monkeypatch.setattr(executor, "_warm_idle_nodes", park)
    asyncio.run(run())


def test_scheduler_retries_same_decision_and_reports_lost_acknowledgements(tmp_path):
    import httpx

    from relax.distributed.settlement import UnsafeInferenceError
    from relax.hot_tune.control import load_or_create_token
    from relax.hot_tune.rollout.sglang_methods import set_operator

    load_or_create_token(tmp_path, "benchmark")
    requests = []

    def send(request):
        assert request.headers["Authorization"] == "Bearer test-only"
        requests.append(request.content)
        if len(requests) == 2:
            return httpx.Response(200, json=[True])
        raise httpx.ReadTimeout("Lost scheduler acknowledgement")

    async def run():
        headers = {"Authorization": "Bearer test-only"}
        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
            await set_operator(client, "http://engine", "a" * 32, directory=tmp_path, headers=headers)
            assert len(requests) == 2 and requests[0] == requests[1]
            with pytest.raises(UnsafeInferenceError):
                await set_operator(client, "http://engine", "native", directory=tmp_path, headers=headers)
            assert len(requests) == 4 and requests[2] == requests[3] != requests[1]

    asyncio.run(run())


def test_rollout_tp_candidates_follow_node_boundaries_and_physical_gaps(monkeypatch):
    from relax.hot_tune.rollout import parallelism

    nodes = {index: index // 8 for index in range(16)}
    monkeypatch.setattr(parallelism, "placement_group_table", lambda _: {"bundles_to_node_id": nodes})
    pg = (None, list(nodes), list(range(8)) * 2)
    assert parallelism.placement_widths(pg, 16, 8) == [1, 2, 4, 8]
    fragmented = (None, [0, 1, 4, 5, 8, 9, 10, 11], [0, 1, 4, 5, 0, 1, 2, 3])
    assert parallelism.placement_widths(fragmented, 8, 8) == [1, 2]
