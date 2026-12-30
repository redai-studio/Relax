# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import HTTPException

from relax.distributed.ray.rollout import RolloutManager
from relax.engine.rollout.sglang_rollout import _post_generation
from relax.hot_tune.control import UpdateControl
from relax.hot_tune.mode import configure_hot_tune
from relax.hot_tune.rollout import prepare_rollout_updates, scheduler_options
from relax.hot_tune.rollout.targets import CONCURRENCY_TARGET, ENGINE_TARGET, REFILL_TARGET, SYNC_TARGET, TP_TARGET
from relax.utils import http_utils
from relax.utils.async_utils import run


def start(tmp_path, mode="benchmark", rollout=None, operator_roles=None, **options):
    args = SimpleNamespace(
        hybrid=True,
        fully_async=True,
        colocate=True,
        train_backend="megatron",
        autoscaler_config=None,
        rollout_num_gpus=2,
        rollout_num_gpus_per_engine=2,
        rollout_global_dataset=True,
        rollout_function_path="relax.engine.rollout.sglang_rollout.generate_rollout",
        sglang_server_concurrency=3,
        sglang_speculative_algorithm="EAGLE",
        sglang_disable_decode_cuda_graph=False,
        enable_mtp_training=True,
        lora_rank=0,
        eval_interval=None,
        rollout_batch_size=4,
        over_sampling_batch_size=4,
        max_staleness=2,
        num_rollout=10,
        hot_tune=dict(mode=mode, directory=str(tmp_path), rollout=rollout or {}, operator_roles=operator_roles or []),
    )
    vars(args).update(options)
    configure_hot_tune(args)
    directory = prepare_rollout_updates(args, None)
    manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    manager.args = args
    manager._engine_lifecycle_lock = threading.RLock()
    group = SimpleNamespace(gpu_offset=0, num_gpus_per_engine=2, engines=[object()], sglang_overrides={})
    manager.servers = {
        "default": SimpleNamespace(engine_groups=[group], engines=group.engines, router_ip="localhost", router_port=1)
    }
    manager._initialize_rollout_updates(directory)
    return manager.rollout_updates, UpdateControl(
        directory,
        mode=mode,
        rollout=args._hot_tune,
        concurrency_limit=args.sglang_server_concurrency,
        running_capacity=args._hot_tune.running_capacity,
    )


def plan(session, control, target, *, dp_ranks=None, **candidate):
    body = dict(target=target, candidate=candidate, expected_revision=session.snapshot()["active_revision"])
    if dp_ranks is not None:
        body["dp_ranks"] = dp_ranks
    identifier = control.plan(body, None)["id"]
    session.plan(identifier)
    return control.status(identifier)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "options", "boundary"),
    [
        ("runtime", {}, "weight_sync"),
        ("benchmark", {"hybrid": False, "colocate": False}, "weight_sync"),
        (
            "benchmark",
            # A positive GPU budget does not mean a GenRM was configured.
            {"hybrid": False, "fully_async": False, "genrm_num_gpus": 1, "_genrm_instances_resolved": {}},
            "before_generation",
        ),
        (
            "runtime",
            {"debug_rollout_only": True, "hybrid": False, "fully_async": False, "colocate": False},
            "before_generation",
        ),
        ("benchmark", {"train_backend": "fsdp"}, "before_generation"),
    ],
)
async def test_request_limit_reaches_native_http_and_rolls_back(tmp_path, monkeypatch, mode, options, boundary):
    session, control = start(tmp_path, mode, **options)
    expected = {CONCURRENCY_TARGET}
    if session.args.hybrid and boundary == "weight_sync":
        expected.update((REFILL_TARGET, SYNC_TARGET))
    assert set(session.targets()) == expected
    manager = session.parallelism.manager
    manager._training_weight_updating = True
    active = peak = 0

    async def respond(request):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return httpx.Response(200, json={"text": "ok", "meta_info": {}})

    async def batch():
        nonlocal peak
        peak = 0
        state = SimpleNamespace(abort_event=asyncio.Event())
        await asyncio.gather(
            *(_post_generation(manager.args, state, "http://router/generate", {}, None, False) for _ in range(6))
        )
        return peak

    async def generate(step):
        await session.prepare()
        return await session.generate(lambda _: run(batch()), step)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
        assert await generate(0) == 3
        proposal = plan(session, control, CONCURRENCY_TARGET, request_concurrency=1)
        assert proposal["boundary"] == boundary
        body = dict(plan_id=proposal["id"], expected_revision=0)
        update = control.apply(body, "resize")["id"]
        assert control.apply(body, "resize")["id"] == update
        assert await generate(1) == 1
        assert control.status(update)["phase"] == "applied"
        assert ("first_rollout_id" in control.status(update)) == (boundary == "before_generation")
        with pytest.raises(HTTPException, match="revision"):
            control.apply(body, None)
        rollback = control.rollback(update, dict(expected_revision=1), None)["id"]
        assert await generate(2) == 3
        assert control.status(rollback)["phase"] == "rolled_back"
        assert session.snapshot()["active_revision"] == 2


@pytest.mark.asyncio
async def test_unanswered_rollout_plan_does_not_block_updates_or_maintenance(tmp_path, monkeypatch):
    from ray import serve

    from relax.hot_tune.api import HotTuneControl
    from relax.hot_tune.control import load_or_create_token
    from relax.hot_tune.lifecycle import RoleLifecycle
    from relax.hot_tune.rollout.service import rollout_control

    session, _ = start(tmp_path, "runtime")
    api = HotTuneControl.func_or_class.__mro__[1](session.args._hot_tune, [], None)
    auth = f"Bearer {load_or_create_token(tmp_path, 'runtime')}"
    session.parallelism.manager._training_weight_updating = True
    handle = Mock()
    handle.get_rollout_manager.remote = AsyncMock(side_effect=TimeoutError)
    monkeypatch.setattr(serve, "get_app_handle", lambda _: handle)
    body = dict(target=CONCURRENCY_TARGET, candidate={"request_concurrency": 1}, expected_revision=0)
    with pytest.raises(TimeoutError):
        await api.plan("rollout", body, auth, "timeout")
    control = rollout_control(session.args)
    for target, candidate in [
        (REFILL_TARGET, {"over_sampling_batch_size": 3}),
        (SYNC_TARGET, {"update_weights_interval": 3}),
    ]:
        invalid = dict(body, target=target, candidate=candidate)
        with pytest.raises(HTTPException) as error:
            await api.plan("rollout", invalid, auth, "invalid")
        assert error.value.status_code == 409
        with pytest.raises(HTTPException) as error:
            control.plan(invalid, "invalid")
        assert error.value.status_code == 409
    interrupted = control.plan(body, "legacy")["id"]
    RoleLifecycle(session.directory).reserve("rollout", "stop", 0, plan=True)
    assert control.plan(body, "legacy")["id"] == interrupted
    proposal = plan(session, control, CONCURRENCY_TARGET, request_concurrency=1)
    update = control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)
    await session.prepare()
    assert control.status(update["id"])["phase"] == "applied"


@pytest.mark.asyncio
async def test_retry_redelivers_interrupted_apply(tmp_path, monkeypatch):
    from relax.hot_tune import control as inbox

    session, control = start(tmp_path, "runtime")
    session.parallelism.manager._training_weight_updating = True
    proposal = plan(session, control, CONCURRENCY_TARGET, request_concurrency=1)
    body = dict(plan_id=proposal["id"], expected_revision=0)
    publish = inbox.publish_json

    def interrupt(path, value):
        if path.name == "pending.json":
            raise OSError("delivery failed")
        publish(path, value)

    with monkeypatch.context() as fault:
        fault.setattr(inbox, "publish_json", interrupt)
        with pytest.raises(OSError, match="delivery failed"):
            control.apply(body, "resize")
    update = control.apply(body, "resize")["id"]
    await session.prepare()
    assert control.status(update)["phase"] == "applied"
    assert session.parallelism.concurrency == 1
    assert control.apply(body, "resize")["id"] == update
    await session.prepare()
    assert session.snapshot()["active_revision"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_write", ["state", "receipt"])
async def test_interrupted_commit_never_reports_an_uncommitted_revision(tmp_path, monkeypatch, failed_write):
    from relax.hot_tune import state

    session, control = start(tmp_path, "runtime")
    session.parallelism.manager._training_weight_updating = True
    proposal = plan(session, control, CONCURRENCY_TARGET, request_concurrency=1)
    update = control.apply(dict(plan_id=proposal["id"], expected_revision=0), "resize")["id"]
    target = (
        session.state.path if failed_write == "state" else state.request_file(control.directory, update, "receipt")
    )
    replace = state.os.replace

    def interrupt(source, destination):
        if destination == target and state.read_json(source).get("active_revision") == 1:
            raise OSError("commit interrupted")
        replace(source, destination)

    with monkeypatch.context() as fault:
        fault.setattr(state.os, "replace", interrupt)
        with pytest.raises(OSError, match="commit interrupted"):
            await session.prepare()
    if failed_write == "state":
        assert control.status(update)["phase"] != "applied"
    session.close()
    receipt = control.status(update)
    if failed_write == "state":
        assert receipt["phase"] == "failed"
        assert session.snapshot()["active_revision"] == 0
    else:
        assert receipt["phase"] == "applied"
        assert receipt["active_revision"] == session.snapshot()["active_revision"] == 1


@pytest.mark.asyncio
async def test_rollout_close_preserves_commit_that_wins_the_lock(tmp_path, monkeypatch):
    session, control = start(tmp_path, "runtime")
    session.parallelism.manager._training_weight_updating = True
    proposal = plan(session, control, CONCURRENCY_TARGET, request_concurrency=1)
    update = control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)
    session._admit()
    await session.parallelism.resize_dispatch(1)
    locked = session.state.locked

    def commit_first():
        monkeypatch.setattr(session.state, "locked", locked)
        session._finish("applied")
        return locked()

    monkeypatch.setattr(session.state, "locked", commit_first)
    session.close()
    receipt = control.status(update["id"])
    assert receipt["phase"] == "applied" and receipt["candidate"] == {"request_concurrency": 1}
    assert session.snapshot()["closed"] and session.snapshot()["active_revision"] == 1


@pytest.mark.asyncio
async def test_eval_shares_dispatch_budget_but_ignores_training_abort(tmp_path, monkeypatch):
    session, control = start(tmp_path, "runtime")
    manager = session.parallelism.manager
    manager._training_weight_updating = True
    manager.args.eval_function_path = manager.args.rollout_function_path
    manager.args.disable_eval_async_judge = True
    manager.data_source = manager.data_system_client = None
    manager._begin_generation = AsyncMock()
    manager.health_monitoring_resume = Mock()
    manager.submit_eval_result = AsyncMock()
    proposal = plan(session, control, CONCURRENCY_TARGET, request_concurrency=1)
    control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)
    await session.prepare()
    gate = session.parallelism.dispatch
    assert gate.capacity == 1
    sent = []

    async def respond(request):
        sent.append(request.url.path)
        return httpx.Response(200, json={"text": "ok", "meta_info": {}})

    async def evaluate():
        abort = asyncio.Event()
        assert await gate.acquire(abort)
        abort.set()
        state = SimpleNamespace(abort_event=abort)
        started = asyncio.Event()

        async def request():
            started.set()
            await _post_generation(manager.args, state, "http://router/generate", {}, None, True)

        task = asyncio.create_task(request())
        try:
            await started.wait()
            assert not sent and not task.done()
        finally:
            gate.release()
            await asyncio.wait_for(task, timeout=2)
        return {}

    manager.eval_generate_rollout = lambda *args, **kwargs: run(evaluate())
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
        await manager.eval(0)
    assert sent == ["/generate"]


@pytest.mark.asyncio
async def test_runtime_scheduler_changes_only_reserved_limit_without_replacing_engines(tmp_path, monkeypatch):
    session, control = start(
        tmp_path,
        "runtime",
        rollout={"running_capacity": 8},
        sglang_speculative_algorithm=None,
        sglang_max_running_requests=4,
    )
    pool = session.parallelism
    pool.manager._training_weight_updating = True
    server = pool.server
    engine = SimpleNamespace(get_url=SimpleNamespace(remote=AsyncMock(return_value="http://worker")))
    server.engines[0] = engine
    assert control.snapshot(session.snapshot())["targets"][ENGINE_TARGET] == ["max_running_requests"]
    for candidate in ({"max_running_requests": 9}, {"max_running_requests": 5, "chunked_prefill_size": 64}):
        with pytest.raises(HTTPException) as exc:
            plan(session, control, ENGINE_TARGET, **candidate)
        assert exc.value.status_code == 409
    assert session.snapshot()["active_revision"] == 0

    # Only the external SGLang admin endpoint is simulated. Exercise drain, readback and undo.
    limits = [4]

    async def admin(request):
        if request.method == "POST":
            limits.append(json.loads(request.content)["server_args"]["relax_autotune_running_limit"])
            if limits[-1] == 6:
                raise httpx.ReadTimeout("Lost acknowledgement after applying the new limit")
            return httpx.Response(200, json=[True])
        state = {
            "relax_autotune_running_capacity": 8,
            "relax_autotune_capture_bs": [1, 4, 8],
            "effective_max_running_requests_per_dp": limits[-1],
        }
        return httpx.Response(200, json={"internal_states": [state]})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(admin), **kw))
    proposal = plan(session, control, ENGINE_TARGET, max_running_requests=7)
    update = control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)
    await session.prepare()
    assert control.status(update["id"])["phase"] == "applied"
    undo = control.rollback(update["id"], dict(expected_revision=1), None)
    await session.prepare()
    assert control.status(undo["id"])["phase"] == "rolled_back"
    assert limits == [4, 7, 4]
    proposal = plan(session, control, ENGINE_TARGET, max_running_requests=6)
    failed = control.apply(dict(plan_id=proposal["id"], expected_revision=2), None)
    await session.prepare()
    assert control.status(failed["id"])["phase"] == "recovered"
    assert limits[-2:] == [6, 4]
    assert server.engines == [engine] and session.snapshot()["layout"] == [{"gpu_offset": 0, "tp": 2, "replicas": 1}]

    async def dispatch():
        assert await pool.dispatch.acquire(None)
        pool.dispatch.release()

    await asyncio.wait_for(asyncio.wrap_future(asyncio.run_coroutine_threadsafe(dispatch(), pool.generation_loop)), 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "algorithm", "colocated"),
    [
        ("runtime", None, False),
        ("benchmark", "EAGLE", False),
        ("benchmark", "EAGLE", True),
    ],
)
async def test_rollout_dp_promotion_recovers_only_the_failed_batch(tmp_path, monkeypatch, mode, algorithm, colocated):
    from relax.hot_tune.rollout import replay_settings

    session, control = start(
        tmp_path,
        mode,
        hybrid=not colocated,
        fully_async=False,
        rollout={"running_capacity": 8},
        sglang_speculative_algorithm=algorithm,
        sglang_max_running_requests=4,
        rollout_num_gpus=6,
    )
    pool = session.parallelism
    pool.manager._training_weight_updating = True

    async def advance():
        if colocated:
            await session.before_generation(session.snapshot()["active_revision"])
        else:
            await session.prepare()

    limits = {"first": 4, "second": 4, "third": 4}
    pool.server.engines[:] = [
        SimpleNamespace(get_url=SimpleNamespace(remote=AsyncMock(return_value=f"http://{host}"))) for host in limits
    ]
    writes = []

    async def admin(request):
        host = request.url.host
        if request.method == "POST":
            limits[host] = json.loads(request.content)["server_args"]["relax_autotune_running_limit"]
            writes.append(host)
            if host == "third" and writes.count(host) == 1:
                raise httpx.ReadTimeout("Lost acknowledgement after applying the new limit")
            return httpx.Response(200, json=[True])
        state = {
            "relax_autotune_running_capacity": 8,
            "relax_autotune_capture_bs": [1, 4, 8],
            "effective_max_running_requests_per_dp": limits[host],
        }
        return httpx.Response(200, json={"internal_states": [state]})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(admin), **kw))
    for ranks in ([], [True], [1, 1], [-1], [3], [0, 1, 2]):
        assert plan(session, control, ENGINE_TARGET, dp_ranks=ranks, max_running_requests=7)["phase"] == "refused"
    assert plan(session, control, CONCURRENCY_TARGET, dp_ranks=[1], request_concurrency=1)["phase"] == "refused"

    assert session.snapshot()["running_capacity"] == 8
    if mode == "benchmark":
        assert plan(session, control, ENGINE_TARGET, max_running_requests=9)["phase"] == "refused"
        assert plan(session, control, ENGINE_TARGET, chunked_prefill_size=4096)["phase"] == "refused"
    assert TP_TARGET not in session.targets()
    proposal = plan(session, control, ENGINE_TARGET, dp_ranks=[1], max_running_requests=7)
    canary = control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)["id"]
    await advance()
    assert list(limits.values()) == [4, 7, 4]
    if colocated:
        assert control.status(canary)["first_rollout_id"] == 0
    assert session.snapshot()["canary"]["dp_ranks"] == [1]
    assert plan(session, control, ENGINE_TARGET, max_running_requests=6)["phase"] == "refused"
    with pytest.raises(RuntimeError, match="canary"):
        replay_settings(session.directory)
    with pytest.raises(HTTPException) as exc:
        control.apply(dict(promote_id=proposal["id"], expected_revision=1), None)
    assert exc.value.status_code == 409

    failed = control.apply(dict(promote_id=canary, expected_revision=1), None)["id"]
    await advance()
    assert control.status(failed)["phase"] == "recovered"
    assert list(limits.values()) == [4, 7, 4]
    assert session.snapshot()["active_update"] == canary

    body = dict(promote_id=canary, expected_revision=2)
    promoted = control.apply(body, "promote")["id"]
    await advance()
    assert control.apply(body, "promote")["id"] == promoted
    assert writes.count("second") == 1
    assert list(limits.values()) == [7, 7, 7]
    assert [row["dp_rank"] for row in control.status(promoted)["receipts"]] == [0, 2]
    assert replay_settings(session.directory)["_rollout_engine_overrides"]["max_running_requests"] == 7
    undo = control.rollback(promoted, dict(expected_revision=3), None)["id"]
    await advance()
    assert control.status(undo)["phase"] == "rolled_back"
    assert list(limits.values()) == [4, 4, 4]
    assert session.snapshot()["active_update"] is None
    assert replay_settings(session.directory) == {}


@pytest.mark.asyncio
async def test_colocated_scheduler_promotion_closes_on_unreadable_canary(tmp_path, monkeypatch):
    from relax.distributed.settlement import UnsafeInferenceError

    session, control = start(
        tmp_path,
        hybrid=False,
        fully_async=False,
        rollout={"running_capacity": 8},
        sglang_max_running_requests=4,
        sglang_chunked_prefill_size=512,
        rollout_num_gpus=4,
    )
    pool = session.parallelism
    pool.server.engines[:] = [
        SimpleNamespace(get_url=SimpleNamespace(remote=AsyncMock(return_value="http://first"))),
        object(),
    ]
    values = dict(max_running_requests=4, chunked_prefill_size=512)
    unavailable = False

    async def admin(request):
        if unavailable:
            raise httpx.ReadTimeout("lost scheduler")
        if request.method == "POST":
            fields = json.loads(request.content)["server_args"]
            values.update(
                max_running_requests=fields["relax_autotune_running_limit"],
                chunked_prefill_size=fields["relax_autotune_chunked_prefill_size"],
            )
            return httpx.Response(200, json=[True])
        state = dict(
            relax_autotune_running_capacity=8,
            relax_autotune_capture_bs=[1, 4, 8],
            relax_autotune_settings=values,
            effective_max_running_requests_per_dp=values["max_running_requests"],
        )
        return httpx.Response(200, json={"internal_states": [state]})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(admin), **kw))
    patch = dict(max_running_requests=6, chunked_prefill_size=256)
    proposal = plan(session, control, ENGINE_TARGET, dp_ranks=[0], **patch)
    canary = control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)["id"]
    await session.before_generation(0)
    assert values == patch
    unavailable = True
    promote = control.apply(dict(promote_id=canary, expected_revision=1), None)["id"]
    with pytest.raises(UnsafeInferenceError, match="DP 0"):
        await session.before_generation(1)
    status = control.status(promote)
    assert status["phase"] == "failed" and "DP 0" in status["error"]
    assert session.snapshot()["closed"] and pool.dispatch.worker_abort_lock.locked()


def test_scheduler_replay_respects_launch_shapes_and_restores_defaults(monkeypatch):
    from sglang.srt.managers import scheduler

    from relax.hot_tune.rollout.sglang_limits import SchedulerSettings, _encode

    graph = SimpleNamespace(capture_bs=[1, 2, 4], can_run_graph=lambda batch: batch.batch_size <= 4)
    runner = SimpleNamespace(req_to_token_pool=SimpleNamespace(size=8), decode_cuda_graph_runner=graph)
    state = SimpleNamespace(pp_max_micro_batch_size=8, prefill_max_requests=None)
    monkeypatch.setattr(scheduler, "get_parallel", lambda: state)
    monkeypatch.setattr(scheduler, "get_schedule", lambda: state)
    monkeypatch.setattr(
        scheduler, "get_context", lambda: SimpleNamespace(override=lambda owner, **kw: vars(state).update(kw))
    )
    engine = SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=runner),
        max_running_requests=8,
        policy=SimpleNamespace(policy=SimpleNamespace(value="fcfs")),
        page_size=16,
        chunked_prefill_size=512,
        truncation_align_size=256,
        dynamic_chunk_sizer=None,
        enable_priority_scheduling=True,
        tree_cache=SimpleNamespace(disable=False),
        enable_hierarchical_cache=False,
        schedule_low_priority_values_first=False,
    )
    knobs = SchedulerSettings(engine, 4, True)
    initial = dict(
        max_running_requests=4,
        chunked_prefill_size=512,
        schedule_policy="fcfs",
        prefill_max_requests=None,
        cuda_graph_max_bs_decode=None,
    )
    assert knobs.read() == initial
    assert knobs.initial == initial
    for invalid in (
        dict(cuda_graph_max_bs_decode=3),
        dict(chunked_prefill_size=1024),
        dict(chunked_prefill_size=127, max_running_requests=7),
        dict(max_running_requests=9),
    ):
        with pytest.raises(ValueError):
            knobs.prepare(_encode(invalid))
        assert knobs.read() == initial
    with pytest.raises(ValueError, match="256"):
        knobs.prepare(_encode(dict(chunked_prefill_size=128, max_running_requests=7)))
    with pytest.raises(ValueError, match="priority"):
        knobs.prepare(_encode(dict(schedule_policy="lpm")))
    assert knobs.read() == initial
    for patch in (
        dict(prefill_max_requests=1),
        dict(cuda_graph_max_bs_decode=2),
        dict(chunked_prefill_size=256, max_running_requests=6),
    ):
        knobs.apply(*knobs.prepare(_encode(patch)))
        assert knobs.read() == initial | patch
        if "cuda_graph_max_bs_decode" in patch:
            assert graph.can_run_graph(SimpleNamespace(batch_size=2))
            assert not graph.can_run_graph(SimpleNamespace(batch_size=4))
        knobs.apply(*knobs.prepare(_encode({key: None for key in patch})))
        assert knobs.read() == initial
        assert graph.can_run_graph(SimpleNamespace(batch_size=4))
        assert not graph.can_run_graph(SimpleNamespace(batch_size=5))


@pytest.mark.asyncio
async def test_rollout_operator_canary_undo_uses_selected_replica_across_groups(tmp_path, monkeypatch):
    from relax.hot_tune.rollout.sglang_gdn import BASELINE_DIGEST, FUSED_DIGEST
    from relax.hot_tune.rollout.targets import GDN_TARGET
    from relax.utils.data import processing_utils

    tokenizer = Mock()
    tokenizer.encode.return_value = [1, 2]
    monkeypatch.setattr(processing_utils, "load_tokenizer", Mock(return_value=tokenizer))
    session, control = start(
        tmp_path,
        rollout={"target": GDN_TARGET},
        rollout_num_gpus=4,
        hf_checkpoint=str(tmp_path),
        sglang_speculative_algorithm=None,
        sglang_cuda_graph_backend_prefill="disabled",
    )
    pool = session.parallelism
    pool.manager._training_weight_updating = True
    engine = SimpleNamespace(
        get_url=SimpleNamespace(remote=AsyncMock(return_value="http://canary")),
        get_weight_version=SimpleNamespace(remote=AsyncMock(return_value=3)),
    )
    # The untouched first group deliberately has no callable engine endpoint.
    server = pool.server
    server.engines = [*server.engines, engine]
    server.engine_groups.append(
        SimpleNamespace(gpu_offset=2, num_gpus_per_engine=2, engines=[engine], sglang_overrides={})
    )
    switches = []

    async def admin(request):
        if request.url.path == "/generate":
            meta = dict(
                weight_version=3,
                input_token_logprobs=[[None, 1], [-1, 2]],
                output_token_logprobs=[[-1, 3], [-1, 4]],
                output_top_logprobs=[[], []],
            )
            return httpx.Response(200, json={"meta_info": meta})
        if request.url.path == "/set_internal_state":
            switches.append(json.loads(request.content)["rid"].split(":")[0])
            return httpx.Response(200, json=[True])
        digest = switches[-1] if switches else BASELINE_DIGEST
        op = dict(pid=10, epoch=len(switches), digest=digest, decode_graph_batches=[1])
        return httpx.Response(200, json={"tp_size": 2, "internal_states": [{"relax_gdn_operator": op}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(admin), **kw))
    proposal = plan(session, control, GDN_TARGET, dp_ranks=[1], operator_digest=FUSED_DIGEST)
    canary = control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)["id"]
    await session.prepare()
    assert control.status(canary)["receipts"][0]["dp_rank"] == 1
    assert switches == [FUSED_DIGEST]
    undo = control.rollback(canary, dict(expected_revision=1), None)["id"]
    await session.prepare()
    assert control.status(undo)["phase"] == "rolled_back"
    assert switches == [FUSED_DIGEST, BASELINE_DIGEST]
    assert session.snapshot()["active_update"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("incomplete", [False, True])
async def test_rollout_promotion_keeps_dispatch_paused_after_failed_recheck(tmp_path, monkeypatch, incomplete):
    from relax.distributed.settlement import UnsafeInferenceError
    from relax.hot_tune.rollout.parallelism import CanaryBatch
    from relax.utils.data import processing_utils

    monkeypatch.setattr(processing_utils, "load_tokenizer", Mock(return_value=Mock(encode=lambda *a, **kw: [1, 2])))
    session, _ = start(
        tmp_path,
        operator_roles=["rollout"],
        rollout_num_gpus=4,
        hf_checkpoint=str(tmp_path),
        sglang_speculative_algorithm=None,
        sglang_cuda_graph_backend_prefill="disabled",
    )
    pool = session.parallelism
    other = SimpleNamespace(get_weight_version=SimpleNamespace(remote=AsyncMock()))
    canary = SimpleNamespace(get_url=SimpleNamespace(remote=AsyncMock(return_value="http://canary")))
    pool.server.engines[:] = [other, canary]
    state = dict(
        digest="candidate",
        tp_ranks=[{}] if incomplete else [{}, {}],
        executed=True,
        output_check_failed=not incomplete,
    )
    info = dict(tp_size=2, internal_states=[{"relax_method": state}])
    client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=info))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=transport, **kw))

    with pytest.raises(UnsafeInferenceError, match="DP 1"):
        await pool.update_operator("candidate", CanaryBatch([1], "native", promote=True))
    other.get_weight_version.remote.assert_not_awaited()

    async def try_dispatch():
        abort = asyncio.Event()
        asyncio.get_running_loop().call_soon(abort.set)
        return await pool.dispatch.acquire(abort)

    admitted = asyncio.run_coroutine_threadsafe(try_dispatch(), pool.generation_loop)
    assert not await asyncio.wait_for(asyncio.wrap_future(admitted), 2)


@pytest.fixture
def reserved_pool(tmp_path, monkeypatch):
    from relax.utils.data import processing_utils

    monkeypatch.setattr(processing_utils, "load_tokenizer", Mock(return_value=Mock(encode=lambda *a, **kw: [1, 2])))
    return start(
        tmp_path,
        rollout={"running_capacity": 8},
        hf_checkpoint=str(tmp_path),
        sglang_speculative_algorithm=None,
        sglang_max_running_requests=4,
        sglang_chunked_prefill_size=512,
        sglang_enable_priority_scheduling=True,
    )


def test_priority_scheduling_does_not_offer_lpm(reserved_pool):
    session, control = reserved_pool
    assert "schedule_policy" not in session.snapshot()["scheduler"]["fields"]
    assert plan(session, control, ENGINE_TARGET, schedule_policy="lpm")["phase"] == "refused"


def restart_pool(session, field, changes):
    from relax.hot_tune.rollout import replay_settings

    for revision, (old, new, scheduler) in enumerate(changes):
        session.state.commit(
            revision,
            dict(
                id=str(revision) * 32,
                target=ENGINE_TARGET,
                candidate={field: new},
                previous={field: old},
                scheduler_update=scheduler,
            ),
            replayable=True,
        )
    manager = session.parallelism.manager
    vars(manager.args).update(replay_settings(session.directory))
    manager.args._resume_rollout_updates = True
    manager.server.engine_groups[0].sglang_overrides.update(manager.args._rollout_engine_overrides)
    manager._initialize_rollout_updates(session.directory)
    return manager.rollout_updates


def test_rollout_replay_keeps_only_scheduler_changes_since_last_rebuild(reserved_pool):
    session, control = reserved_pool
    resumed = restart_pool(session, "chunked_prefill_size", [(512, 256, True), (256, 1024, False)])
    assert resumed.snapshot()["scheduler"]["chunk_capacity"] == 1024
    proposal = plan(resumed, control, ENGINE_TARGET, chunked_prefill_size=768)
    assert proposal["previous"] == {"chunked_prefill_size": 1024}
    control.rollback(resumed.snapshot()["active_update"], dict(expected_revision=2), None)
    resumed._admit()
    pool = resumed.parallelism
    assert pool.next_overrides.get("chunked_prefill_size", resumed.args.sglang_chunked_prefill_size) == 512
    assert pool.next_scheduler_overrides == {"chunked_prefill_size": 256}


def mock_rebuild(session, monkeypatch, launch_chunk, actual):
    pool = session.parallelism
    engine = SimpleNamespace(
        _actor_id=Mock(hex=lambda: "worker"), get_url=SimpleNamespace(remote=AsyncMock(return_value="http://worker"))
    )
    group = pool.server.engine_groups[0]
    group.engines[:] = [engine]
    launches = []

    async def launch(layout):
        group.sglang_overrides = layout[0][3]
        options = scheduler_options(session.args, {"max_running_requests": 4})
        launches.append(dict(options["hot_tune"].scheduler_overrides))

    monkeypatch.setattr(pool, "_retire", AsyncMock())
    monkeypatch.setattr(pool, "_start", launch)
    monkeypatch.setattr(pool, "_generate_probe", AsyncMock(return_value=[dict(input=[-1.0], output=[])]))

    def admin(request):
        if request.url.path == "/workers":
            return httpx.Response(200, json={"workers": []})
        state = {"relax_autotune_settings": actual}
        info = dict(tp_size=2, chunked_prefill_size=launch_chunk, internal_states=[state])
        return httpx.Response(200, json=info)

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(admin), **kw))
    return launches


@pytest.mark.asyncio
async def test_rollout_rebuild_verifies_live_chunk_and_restores_overrides(reserved_pool, monkeypatch):
    from relax.hot_tune.rollout.sync import SyncAction

    session, control = reserved_pool
    pool = session.parallelism
    pool.manager._training_weight_updating = True
    pool.scheduler_overrides.update(chunked_prefill_size=256, prefill_max_requests=2)
    session.args._rollout_scheduler_overrides = pool.scheduler_overrides
    proposal = plan(session, control, ENGINE_TARGET, chunked_prefill_size=1024)
    assert proposal["previous"] == {"chunked_prefill_size": 256}
    control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)
    launches = mock_rebuild(session, monkeypatch, 1024, dict(chunked_prefill_size=256, prefill_max_requests=2))
    assert await session.prepare() == SyncAction.PUBLISH
    assert launches == [{"prefill_max_requests": 2}]
    assert await session.publish("1", ["worker"]) == SyncAction.RESYNC_RESTORED
    assert launches[-1] == {"chunked_prefill_size": 256, "prefill_max_requests": 2}
    assert "256" in pool.error and "1024" in pool.error


@pytest.mark.asyncio
async def test_rollout_rollback_accepts_disabled_prefill_chunk(reserved_pool, monkeypatch):
    from relax.hot_tune.rollout.sync import SyncAction

    session, control = reserved_pool
    session.args.sglang_chunked_prefill_size = -1
    resumed = restart_pool(session, "chunked_prefill_size", [(-1, 512, False)])
    pool = resumed.parallelism
    pool.manager._training_weight_updating = True
    mock_rebuild(resumed, monkeypatch, -1, dict(chunked_prefill_size=None))
    undo = control.rollback(resumed.snapshot()["active_update"], dict(expected_revision=1), None)
    assert await resumed.prepare() == SyncAction.PUBLISH
    assert await resumed.publish("1", ["worker"]) == SyncAction.COMPLETE
    receipt = control.status(undo["id"])
    assert receipt["phase"] == "rolled_back"
    assert receipt["receipts"][0]["replicas"][0]["engine_settings"]["chunked_prefill_size"] is None
    assert "chunked_prefill_size" not in resumed.snapshot()["scheduler"]["fields"]


def test_rollout_rollback_rebuilds_after_restart_loses_extra_capacity(reserved_pool):
    session, control = reserved_pool
    resumed = restart_pool(session, "max_running_requests", [(4, 12, False), (12, 6, True)])
    server_args = resumed.args._rollout_engine_overrides.copy()
    assert scheduler_options(resumed.args, server_args)["running_limit"] == 6
    assert server_args["max_running_requests"] == 8
    control.rollback(resumed.snapshot()["active_update"], dict(expected_revision=2), None)
    resumed._admit()
    assert resumed.parallelism.status == "pending"
    assert resumed.parallelism.next_overrides["max_running_requests"] == 12


def test_replaying_rebuilt_engine_can_exceed_original_reservation(tmp_path):
    session, _ = start(tmp_path)
    args = session.args
    args.sglang_speculative_algorithm = None
    args.hot_tune["rollout"]["running_capacity"] = 16
    args.sglang_max_running_requests = 24
    configure_hot_tune(args)
    with pytest.raises(ValueError, match="initial limit"):
        prepare_rollout_updates(args, None)
    args._resume_rollout_updates = True
    prepare_rollout_updates(args, None)
    server_args = {"max_running_requests": args.sglang_max_running_requests}
    assert scheduler_options(args, server_args)["running_limit"] == server_args["max_running_requests"] == 24


def test_replayed_engine_override_can_return_to_unset_default(tmp_path):
    from relax.hot_tune.rollout import replay_settings
    from relax.hot_tune.rollout.parallelism import RolloutParallelism

    session, _ = start(tmp_path, sglang_prefill_max_requests=None)
    settings = {"prefill_max_requests": 8}
    session.state.commit(0, dict(id="a" * 32, target=ENGINE_TARGET, candidate=settings))
    manager = session.parallelism.manager
    vars(manager.args).update(replay_settings(session.directory))
    manager.args._rollout_engine_blocker = None
    manager.server.engine_groups[0].sglang_overrides.update(manager.args._rollout_engine_overrides)
    pool = RolloutParallelism(manager, [])
    assert pool.engine_settings(settings) == settings
    previous = {"prefill_max_requests": None}
    pool.schedule(pool.source, revision=2, engine_settings=previous)
    pool.overrides = pool.next_overrides
    assert pool.engine_settings(settings) == previous


def test_eagle_does_not_offer_engine_replacement(tmp_path):
    session, control = start(tmp_path)
    assert set(session.targets()) == {CONCURRENCY_TARGET, REFILL_TARGET, SYNC_TARGET}
    refusal = plan(session, control, TP_TARGET, tp=1)
    assert refusal["phase"] == "refused" and "EAGLE" in refusal["error"]
    with pytest.raises(ValueError, match="EAGLE"):
        start(tmp_path, operator_roles=["rollout"])


def test_rollout_only_closes_pending_update_after_last_batch(tmp_path):
    session, control = start(tmp_path, debug_rollout_only=True)
    proposal = plan(session, control, CONCURRENCY_TARGET, request_concurrency=1)
    update = control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)
    session.close()
    assert control.status(update["id"])["phase"] == "refused"
    assert session.snapshot()["active_revision"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["runtime", "benchmark"])
async def test_hybrid_refill_and_weight_sync_boundaries(tmp_path, mode):
    session, control = start(tmp_path, mode)
    assert set(control.snapshot(session.snapshot())["targets"]) == {CONCURRENCY_TARGET, REFILL_TARGET, SYNC_TARGET}
    manager = session.parallelism.manager
    manager._training_weight_updating = True
    manager.data_source = manager.data_system_client = None
    manager.generate_rollout = lambda args, *a, **kw: list(range(args.over_sampling_batch_size))

    async def batch_size(step):
        output = await session.generate(manager._generate_batch, step)
        return len(output.samples)

    assert await batch_size(0) == 4
    session.report_weight_sync(0)
    proposal = plan(session, control, REFILL_TARGET, over_sampling_batch_size=6)
    refill = control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)
    assert await batch_size(1) == 4
    await session.prepare()
    assert await batch_size(2) == 6
    control.rollback(refill["id"], dict(expected_revision=1), None)
    await session.prepare()
    assert await batch_size(3) == 4

    if mode == "runtime":
        with pytest.raises(HTTPException) as error:
            plan(session, control, SYNC_TARGET, update_weights_interval=3)
        assert error.value.status_code == 409
    else:
        assert plan(session, control, SYNC_TARGET, update_weights_interval=3)["phase"] == "refused"
    proposal = plan(session, control, SYNC_TARGET, update_weights_interval=2)
    update = control.apply(dict(plan_id=proposal["id"], expected_revision=2), None)
    assert session.weight_sync_due(4)
    assert session.sync_interval == 1
    session.report_weight_sync(4)
    assert not session.weight_sync_due(5)
    # W5 can fill train_7 (including any debt from train_6), but cannot start train_8.
    assert await asyncio.wait_for(batch_size(7), timeout=2) == 4
    entered = asyncio.Event()

    async def prefetch():
        entered.set()
        return await batch_size(8)

    waiting = asyncio.create_task(prefetch())
    await entered.wait()
    assert not waiting.done()
    assert session.weight_sync_due(6)
    session.report_weight_sync(6)
    assert await asyncio.wait_for(waiting, timeout=2) == 4
    session.report_weight_sync(8)
    assert session.weight_sync_due(9)
    control.rollback(update["id"], dict(expected_revision=3), None)
    assert session.weight_sync_due(9)
    session.report_weight_sync(9)
    assert session.sync_interval == 1


def test_hybrid_failed_cadence_commit_does_not_release_prefetch(tmp_path, monkeypatch):
    session, control = start(tmp_path, "runtime")
    session.report_weight_sync(0)
    proposal = plan(session, control, SYNC_TARGET, update_weights_interval=2)
    control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)
    assert session.weight_sync_due(1)
    monkeypatch.setattr(session.state, "commit", Mock(side_effect=OSError("write failed")))
    with pytest.raises(OSError, match="write failed"):
        session.report_weight_sync(1)
    assert session.sync_interval == 1
    assert not session.generation_ready(4)


def test_hybrid_weight_sync_keeps_scheduled_evaluations(tmp_path):
    from relax.engine.rollout.eval_overlap import wait_for_scheduled_eval

    session, control = start(
        tmp_path,
        eval_interval=2,
        eval_prompt_data=["math", "data"],
        eval_rollout_start_ratio=1.0,
        num_rollout_per_epoch=5,
    )
    proposal = plan(session, control, SYNC_TARGET, update_weights_interval=2)
    control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)
    assert session.weight_sync_due(0)
    session.report_weight_sync(0)
    assert wait_for_scheduled_eval(session.args, 1) and session.weight_sync_due(1)
    session.report_weight_sync(1)
    assert not session.weight_sync_due(2)
    session.report_weight_sync(3)
    assert wait_for_scheduled_eval(session.args, 4) and session.weight_sync_due(4)


@pytest.mark.asyncio
async def test_hybrid_rollout_offload_keeps_per_step_weight_reload(tmp_path):
    session, control = start(tmp_path, offload_rollout=True, sglang_speculative_algorithm=None)
    assert SYNC_TARGET not in session.targets()
    assert plan(session, control, SYNC_TARGET, update_weights_interval=2)["phase"] == "refused"
    assert plan(session, control, CONCURRENCY_TARGET, request_concurrency=1)["phase"] == "planned"

    async def prefetch(rollout_id, entered):
        entered.set()
        await session.before_generation(rollout_id)

    await session.before_generation(0)
    for step in range(2):
        entered = asyncio.Event()
        pending = asyncio.create_task(prefetch(step + 1, entered))
        await entered.wait()
        assert not pending.done()
        session.report_weight_sync(step)
        await asyncio.wait_for(pending, timeout=2)


@pytest.mark.parametrize(
    "options",
    [
        {"use_opd": True},
        {"use_critic": True},
        {"lora_rank": 8},
        {"sglang_api_key": "test"},
        {"eval_interval": 1},
        {"offload_train": True},
        {"sglang_enable_dp_attention": True},
    ],
)
def test_engine_constraints_leave_dispatch_available(tmp_path, options):
    session, control = start(tmp_path, sglang_speculative_algorithm=None, **options)
    assert TP_TARGET not in session.targets()
    assert plan(session, control, CONCURRENCY_TARGET, request_concurrency=1)["phase"] == "planned"


@pytest.mark.parametrize("option", ["custom_generate_function_path", "use_agentic_rollout", "use_distributed_post"])
def test_dispatch_requires_native_request_path(tmp_path, option):
    with pytest.raises(ValueError, match=option):
        start(tmp_path, **{option: True})
