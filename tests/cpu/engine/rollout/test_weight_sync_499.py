# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Map SGLang pre-dispatch HTTP 499 responses to ordinary rollout aborts."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pybase64
import pytest

from relax.engine.rollout import sglang_rollout
from relax.engine.rollout.sglang_rollout import _post_generation
from relax.utils.types import Sample


@pytest.mark.parametrize("finish_reason", ["abort", "stop"])
async def test_routing_replay_abort_does_not_cache_logprob_placeholder(monkeypatch, finish_reason):
    args = SimpleNamespace(
        use_opd=False,
        ci_test=False,
        sglang_router_ip="localhost",
        sglang_router_port=80,
        use_rollout_routing_replay=True,
        use_rollout_indexer_replay=False,
        prefill_num_servers=None,
        lora_rank=0,
        lora_adapter_mode=False,
        sglang_router_policy="round_robin",
        sglang_speculative_algorithm="NEXTN",
        advantage_estimator="grpo",
        train_backend="megatron",
        custom_generate_function_path=None,
        num_layers=46,
        moe_router_topk=8,
    )
    state = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda *_args, **_kwargs: [1] * 1532),
        processor=None,
        opd_manager=None,
        aborted=False,
        semaphore=asyncio.Semaphore(1),
        dp_rank_context=nullcontext,
    )
    output = {
        "text": "",
        "output_ids": [],
        "meta_info": {
            "finish_reason": {"type": finish_reason},
            "output_token_logprobs": [[None, 42, None]],
            "routed_experts": pybase64.b64encode(np.arange(563408, dtype=np.int32).tobytes()).decode(),
        },
    }
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
    monkeypatch.setattr(sglang_rollout, "_post_generation", AsyncMock(return_value=output))
    sample = Sample(prompt="prompt", tokens=[1] * 1532, rollout_tokens=[1] * 1532)
    if finish_reason != "abort":
        with pytest.raises(ValueError):
            await sglang_rollout._dispatch_generate(state, args, sample, {"max_new_tokens": 8})
        return

    result = await sglang_rollout._dispatch_generate(state, args, sample, {"max_new_tokens": 8})
    assert result.status == Sample.Status.ABORTED
    assert result.tokens == result.rollout_tokens == [1] * 1532
    assert result.response == "" and result.response_length == 0
    assert result.rollout_log_probs is None and result.rollout_routed_experts is None
    assert not state.semaphore.locked()

    routes = np.arange(1532 * 46 * 8, dtype=np.int32).reshape(1532, 46, 8)
    output.update(text="answer", output_ids=[42])
    output["meta_info"].update(
        finish_reason={"type": "stop"},
        output_token_logprobs=[[-0.3, 42, None]],
        routed_experts=pybase64.b64encode(routes.tobytes()).decode(),
    )
    result = await sglang_rollout._dispatch_generate(state, args, sample, {"max_new_tokens": 8})
    assert result.status == Sample.Status.COMPLETED
    assert result.response_length == 1 and result.rollout_log_probs == [-0.3]
    np.testing.assert_array_equal(result.rollout_routed_experts, routes)


@pytest.mark.parametrize("replay_field", ["missing", "null", "published"])
async def test_reference_abort_preserves_prefix_and_releases_response(monkeypatch, replay_field):
    from relax.distributed.replay_manager.config import ReplayConfig
    from relax.distributed.replay_manager.core import ReplayInventory, ReplayManager
    from relax.distributed.replay_manager.storage import TQReplayStorage
    from tests.cpu.distributed.replay_manager.test_reference import MemoryBody

    args = SimpleNamespace(
        use_opd=False,
        ci_test=False,
        sglang_router_ip="localhost",
        sglang_router_port=80,
        use_rollout_routing_replay=True,
        use_rollout_indexer_replay=False,
        prefill_num_servers=None,
        lora_rank=0,
        lora_adapter_mode=False,
        sglang_router_policy="round_robin",
        custom_generate_function_path=None,
        num_layers=1,
        advantage_estimator="grpo",
        moe_router_topk=1,
    )
    state = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda *_args, **_kwargs: [1, 2]),
        processor=None,
        aborted=False,
        semaphore=asyncio.Semaphore(1),
        dp_rank_context=nullcontext,
    )
    config = ReplayConfig(delivery="reference", run_id="a")
    body = MemoryBody()
    inventory = ReplayInventory(config, body.delete)
    store = TQReplayStorage(config, inventory=inventory)
    store._backend = body
    manager = ReplayManager(config=config, store_factory=lambda: store)
    metadata = {"finish_reason": {"type": "abort"}}
    if replay_field == "null":
        metadata["routed_experts"] = None
    if replay_field == "published":
        publication = store.begin_publication(kind="moe", layers=1, topk=1)
        publication.append(2, lambda _: np.array([[3], [4]], dtype=np.int32))
        metadata["routed_experts"] = publication.finish([1, 2, 42]).to_dict()
        assert body.blocks

    monkeypatch.setattr(sglang_rollout, "replay_data_manager", manager)
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
    monkeypatch.setattr(
        sglang_rollout,
        "_post_generation",
        AsyncMock(return_value={"meta_info": metadata, "output_ids": [42], "text": "aborted token"}),
    )
    sample = Sample(prompt="prompt", tokens=[1, 2], rollout_tokens=[1, 2])
    try:
        result = await sglang_rollout._dispatch_generate(state, args, sample, {"max_new_tokens": 8})
        assert result.status == Sample.Status.ABORTED
        assert result.tokens == result.rollout_tokens == [1, 2]
        assert result.response_length == 0
        assert result.rollout_replay_refs is None
        assert not body.blocks and not inventory.snapshot()["objects"]
    finally:
        if replay_field == "published":
            store._writer.close()


def _status_error(status_code: int, *, body) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://test/generate")
    if isinstance(body, dict):
        response = httpx.Response(status_code, request=request, json=body)
    else:
        response = httpx.Response(status_code, request=request, text=body)
    return httpx.HTTPStatusError("boom", request=request, response=response)


def _abort_499() -> httpx.HTTPStatusError:
    return _status_error(499, body={"error": {"message": "Request abc was aborted"}})


@pytest.mark.parametrize("fully_async", [True, False])
@pytest.mark.asyncio
async def test_standard_post_maps_strict_499_to_generation_abort(monkeypatch, fully_async):
    async def fake_post(*_args, **_kwargs):
        raise _abort_499()

    monkeypatch.setattr(sglang_rollout, "post", fake_post)
    with pytest.raises(sglang_rollout.GenerationAborted):
        await _post_generation(
            _router_args(fully_async=fully_async),
            SimpleNamespace(aborted=False, abort_event=asyncio.Event()),
            "http://test/generate",
            {"rid": "stable"},
            None,
            evaluation=False,
        )


@pytest.mark.asyncio
async def test_standard_generation_assigns_unique_rids_and_keeps_explicit_ids(monkeypatch):
    post = AsyncMock(return_value={"meta_info": {}})
    monkeypatch.setattr(sglang_rollout, "post", post)
    state = SimpleNamespace(abort_event=asyncio.Event())
    for payload in ({}, {}, {"rid": "caller-supplied"}):
        await _post_generation(_router_args(), state, "http://test/generate", payload, None, evaluation=False)

    first, second, explicit = (call.args[1]["rid"] for call in post.await_args_list)
    assert isinstance(first, str) and first
    assert isinstance(second, str) and second != first
    assert explicit == "caller-supplied"


@pytest.mark.asyncio
async def test_eval_delegate_skips_reference_capture_and_keeps_sglang_499_visible(monkeypatch):
    from relax.distributed.replay_manager.config import ReplayConfig
    from relax.distributed.replay_manager.core import ReplayManager

    args = _router_args(
        ci_test=False,
        sglang_router_ip="localhost",
        sglang_router_port=80,
        use_rollout_routing_replay=True,
        use_rollout_indexer_replay=False,
        prefill_num_servers=None,
        lora_rank=0,
        sglang_router_policy="round_robin",
        custom_generate_function_path="custom",
    )
    state = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda *_args, **_kwargs: [1, 2]),
        processor=None,
        aborted=False,
        semaphore=asyncio.Semaphore(1),
        dp_rank_context=nullcontext,
    )
    error = _abort_499()

    async def delegate(args, sample, params):
        return await sglang_rollout.generate(args, sample, params)

    post = AsyncMock(side_effect=error)
    monkeypatch.setattr(sglang_rollout, "post", post)
    monkeypatch.setattr(sglang_rollout, "load_function", lambda _: delegate)
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _: state)
    manager = ReplayManager(config=ReplayConfig(delivery="reference", run_id="eval"))
    monkeypatch.setattr(sglang_rollout, "replay_data_manager", manager)
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await sglang_rollout._dispatch_generate(
            state, args, Sample(prompt="x"), {"max_new_tokens": 1}, evaluation=True
        )
    payload = post.await_args.args[1]
    assert payload["rid"] and "return_routed_experts" not in payload
    assert exc_info.value is error


@pytest.mark.asyncio
async def test_standard_post_keeps_unrelated_499_visible(monkeypatch):
    error = _status_error(499, body={"error": {"message": "upstream closed"}})

    async def fake_post(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(sglang_rollout, "post", fake_post)
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await _post_generation(
            _router_args(),
            SimpleNamespace(aborted=False, abort_event=asyncio.Event()),
            "http://test/generate",
            {},
            None,
            evaluation=False,
        )
    assert exc_info.value is error


def _router_args(**overrides):
    values = {
        "fully_async": True,
        "router_cb_timeout_duration_secs": -1.99,
        "prefill_num_servers": None,
        "use_opd": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _no_workers_503() -> httpx.HTTPStatusError:
    return _status_error(503, body={"error": {"code": "no_available_workers"}})


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_replay_close", [False, True])
async def test_router_no_workers_waits_once_then_retries(monkeypatch, lost_replay_close):
    calls = []
    payload = {}
    if lost_replay_close:
        from relax.distributed.replay_manager.config import ReplayConfig
        from relax.distributed.replay_manager.core import ReplayInventory, ReplayManager
        from relax.distributed.replay_manager.storage import TQReplayStorage

        config = ReplayConfig(delivery="reference", run_id="a")
        store = TQReplayStorage(config, inventory=ReplayInventory(config, lambda _: None))
        manager = ReplayManager(config=config, store_factory=lambda: store)
        monkeypatch.setattr(sglang_rollout, "replay_data_manager", manager)
        payload = manager.register_producer({"moe"}).request_options()
        invoke = store.invoke_async

        async def lose_close(method, *args):
            if method == "finish_response_attempt" and args == (payload["rid"],):
                raise ConnectionError("registry unreachable")
            return await invoke(method, *args)

        monkeypatch.setattr(store, "invoke_async", lose_close)

    async def fake_post(_url, request_payload, **_kwargs):
        calls.append(request_payload)
        if len(calls) == 1:
            raise _no_workers_503()
        return {"meta_info": {}}

    monkeypatch.setattr(sglang_rollout, "post", fake_post)
    result = await _post_generation(
        _router_args(),
        SimpleNamespace(aborted=False, abort_event=asyncio.Event()),
        "http://test/generate",
        payload,
        None,
        evaluation=False,
    )

    assert result == {"meta_info": {}}
    assert len(calls) == 2
    if lost_replay_close:
        assert calls[0]["rid"] == payload["rid"] != calls[1]["rid"]
    else:
        assert calls[0]["rid"] == calls[1]["rid"]


@pytest.mark.asyncio
async def test_router_recovery_stops_if_rollout_was_aborted(monkeypatch):
    state = SimpleNamespace(aborted=False, abort_event=asyncio.Event())
    calls = 0

    async def fake_post(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        state.aborted = True
        state.abort_event.set()
        raise _no_workers_503()

    monkeypatch.setattr(sglang_rollout, "post", fake_post)
    with pytest.raises(sglang_rollout.GenerationAborted):
        await _post_generation(_router_args(), state, "http://test/generate", {}, None, evaluation=False)
    assert calls == 1


@pytest.mark.asyncio
async def test_router_recovery_does_not_retry_after_abort_during_wait(monkeypatch):
    state = SimpleNamespace(aborted=False, abort_event=asyncio.Event())
    calls = 0

    async def fake_post(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise _no_workers_503()

    async def fake_wait_for(awaitable, timeout):
        del timeout
        awaitable.close()
        state.aborted = True
        state.abort_event.set()
        raise asyncio.TimeoutError

    monkeypatch.setattr(sglang_rollout, "post", fake_post)
    monkeypatch.setattr(sglang_rollout.asyncio, "wait_for", fake_wait_for)
    with pytest.raises(sglang_rollout.GenerationAborted):
        await _post_generation(_router_args(), state, "http://test/generate", {}, None, evaluation=False)
    assert calls == 1


@pytest.mark.asyncio
async def test_router_recovery_reports_persistent_503(monkeypatch):
    async def fake_post(*_args, **_kwargs):
        raise _no_workers_503()

    monkeypatch.setattr(sglang_rollout, "post", fake_post)
    with pytest.raises(RuntimeError, match="still has no available workers"):
        await _post_generation(
            _router_args(),
            SimpleNamespace(aborted=False, abort_event=asyncio.Event()),
            "http://test/generate",
            {},
            None,
            evaluation=False,
        )


# --- group-reward ordering: an aborted group must skip group reward -----------


class _GroupState:
    """Minimal GenerateState stand-in for generate_and_rm_group (no
    tokenizer)."""

    def __init__(self) -> None:
        self.aborted = False
        self.opd_manager = None


def _group_args(*, group_rm: bool) -> SimpleNamespace:
    return SimpleNamespace(
        use_opd=False,
        group_rm=group_rm,
        partial_rollout=False,
        mask_offpolicy_in_partial_rollout=False,
        sglang_enable_deterministic_inference=False,
        custom_generate_function_path=None,
    )


@pytest.mark.parametrize(("status", "expected_rm_calls"), [(Sample.Status.ABORTED, 0), (Sample.Status.COMPLETED, 1)])
@pytest.mark.parametrize("evaluation", [False, True])
@pytest.mark.asyncio
async def test_group_reward_only_runs_for_completed_group(monkeypatch, status, expected_rm_calls, evaluation):
    async def fake_dispatch(state, args, sample, sampling_params, evaluation=False):
        sample.status = status
        return sample

    rm_calls: list = []

    async def fake_batched_rm(args, group, *, evaluation):
        rm_calls.append((group, evaluation))
        return [1.0] * len(group)

    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: _GroupState())
    monkeypatch.setattr(sglang_rollout, "_dispatch_generate", fake_dispatch)
    monkeypatch.setattr(sglang_rollout, "batched_async_rm", fake_batched_rm)

    group = [Sample(prompt="hi"), Sample(prompt="hi")]
    result = await sglang_rollout.generate_and_rm_group(
        _group_args(group_rm=True), group, {"max_new_tokens": 8}, evaluation=evaluation
    )

    assert all(sample.status == status for sample in result)
    assert len(rm_calls) == expected_rm_calls
    if expected_rm_calls:
        assert rm_calls == [(group, evaluation)]


class _RolloutState:
    def __init__(self, last_step_current_deficit=1):
        self.last_step_current_deficit = last_step_current_deficit
        self.remaining_batch_size = 0
        self.prefetched_samples_ref = None
        self.tokenizer = None
        self.pendings = set()
        self.protected_pendings = set()

    def submit_generate_tasks(self, args, samples):
        self.remaining_batch_size += len(samples)
        self.pendings.update(asyncio.create_task(asyncio.sleep(0, result=group)) for group in samples)

    def reset(self):
        self.remaining_batch_size = 0


def _rollout_args(**overrides):
    values = {
        "rollout_global_dataset": True,
        "fully_async": True,
        "max_staleness": 0,
        "num_rollout": 1,
        "rollout_batch_size": 1,
        "over_sampling_batch_size": 1,
        "n_samples_per_prompt": 1,
        "dynamic_sampling_filter_path": None,
        "global_batch_size": 1,
        "num_iters_per_train_update": 1,
        "partial_rollout": False,
        "use_dynamic_global_batch_size": False,
        "reward_max_concurrency": 64,
        "reward_num_workers": 16,
        "rm_type": None,
        "rm_type_infer": False,
        "rm_type_fallback": None,
        "disable_eval_async_judge": False,
        "defer_reward_to_post_process": False,
        "use_opd": False,
        "custom_generate_function_path": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _patch_rollout(monkeypatch, state, transfer):
    async def noop(*_args, **_kwargs):
        pass

    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
    monkeypatch.setattr(sglang_rollout.ray, "get", lambda ref: ref)
    monkeypatch.setattr(sglang_rollout, "start_sglang_profile", noop)
    monkeypatch.setattr(sglang_rollout, "stop_sglang_profile", noop)
    monkeypatch.setattr(sglang_rollout, "transfer_batch_to_data_system", transfer)
    monkeypatch.setattr(sglang_rollout, "abort", lambda *_args: asyncio.sleep(0, result=([], [])))
    monkeypatch.setattr(sglang_rollout, "CURRENT_ROLLOUT_BATCH", [])


@pytest.mark.asyncio
async def test_final_backfill_replenishes_aborted_groups(monkeypatch):
    state = _RolloutState()
    aborted = [[Sample(index=i, status=Sample.Status.ABORTED)] for i in range(2)]
    completed = [[Sample(index=i, status=Sample.Status.COMPLETED)] for i in range(2, 4)]
    batches = [aborted, completed]
    transfers = []

    async def transfer(_args, batch, _count, rollout_id, _client, *, is_last=False):
        transfers.append((rollout_id, is_last, [group[0].index for group in batch]))

    _patch_rollout(monkeypatch, state, transfer)

    result, carry = await asyncio.wait_for(
        sglang_rollout.generate_rollout_async(
            _rollout_args(),
            rollout_id=1,
            data_source=SimpleNamespace(get_samples=SimpleNamespace(remote=lambda _count: batches.pop(0))),
            data_system_client=None,
        ),
        timeout=2,
    )

    assert result.partition_complete is True
    assert len(result.samples) == 1 and transfers[0][:2] == (0, True)
    assert [sample.abort_count for group in carry for sample in group if sample.status == Sample.Status.ABORTED] == [
        1,
        1,
    ]


@pytest.mark.parametrize(
    ("max_staleness", "offload", "hot_tune", "expected_requests", "expected_deficit"),
    [(2, False, False, 1, 8), (0, False, False, 2, 0), (2, True, False, 1, 8), (2, True, True, 2, 0)],
)
@pytest.mark.asyncio
async def test_old_partition_is_paid_before_current(
    monkeypatch, tmp_path, max_staleness, offload, hot_tune, expected_requests, expected_deficit
):
    state = _RolloutState()
    first = [[Sample(index=i, status=Sample.Status.COMPLETED if i == 0 else Sample.Status.ABORTED)] for i in range(9)]
    second = [[Sample(index=i, status=Sample.Status.COMPLETED)] for i in range(9, 18)]
    batches = [first, second]
    requests, transfers = [], []

    def get_samples(_count):
        requests.append(None)
        return batches.pop(0)

    async def transfer(_args, batch, _count, rollout_id, _client, *, is_last=False):
        transfers.append((rollout_id, is_last, len(batch)))

    _patch_rollout(monkeypatch, state, transfer)
    args = _rollout_args(
        max_staleness=max_staleness,
        hybrid=True,
        offload_rollout=offload,
        train_backend="megatron",
        _hot_tune=SimpleNamespace(rollout=tmp_path) if hot_tune else None,
        num_rollout=3,
        rollout_batch_size=8,
        over_sampling_batch_size=8,
        global_batch_size=8,
    )

    output, _ = await asyncio.wait_for(
        sglang_rollout.generate_rollout_async(
            args,
            rollout_id=1,
            data_source=SimpleNamespace(get_samples=SimpleNamespace(remote=get_samples)),
            data_system_client=None,
        ),
        timeout=2,
    )

    assert len(requests) == expected_requests
    assert transfers == ([(0, True, 1)] if expected_deficit else [(0, True, 1), (1, True, 8)])
    assert state.last_step_current_deficit == expected_deficit
    assert output.partition_complete is (expected_deficit == 0)


@pytest.mark.asyncio
async def test_hybrid_publication_boundary_closes_debt_and_expires_buffered_outputs(monkeypatch, tmp_path):
    from relax.components.rollout import Rollout
    from relax.distributed.ray.rollout import RolloutManager
    from relax.hot_tune.rollout.session import RolloutUpdateSession

    state = _RolloutState(last_step_current_deficit=0)
    partitions = {}

    async def transfer(_args, batch, _count, rollout_id, _client, *, is_last=False):
        assert is_last
        partitions[f"train_{rollout_id}"] = [sample.index for group in batch for sample in group]

    _patch_rollout(monkeypatch, state, transfer)
    manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    args = manager.args = _rollout_args(
        hybrid=True,
        use_dynamic_batch_size=True,
        max_staleness=2,
        num_rollout=10,
        train_backend="megatron",
        over_sampling_batch_size=2,
        lora_rank=0,
        save=None,
    )
    session = manager.rollout_updates = RolloutUpdateSession(tmp_path, SimpleNamespace(manager=manager, dispatch=None))
    session.sync_interval = 2
    session.report_weight_sync(4)
    batches = [
        [[Sample(index=0, status=Sample.Status.ABORTED)]],
        [[Sample(index=i, status=Sample.Status.COMPLETED)] for i in (1, 2)],
    ]
    manager.data_source = SimpleNamespace(
        get_samples=SimpleNamespace(remote=lambda count: batches.pop(0)),
        add_samples=SimpleNamespace(remote=batches.append),
    )
    manager.data_system_client = None
    manager.generate_rollout = sglang_rollout.generate_rollout
    await asyncio.wait_for(session.generate(manager._generate_batch, 7), timeout=3)
    service = object.__new__(Rollout.func_or_class.__mro__[1])
    service.config = args
    service.data_system_client = SimpleNamespace(
        async_check_production_completed=AsyncMock(side_effect=partitions.__contains__)
    )
    assert await service._async_check_production_for_update_weight(8)
    assert state.last_step_current_deficit == 0
    assert len(batches[0]) == 2
    session.report_weight_sync(6)
    batches.append([[Sample(index=3, status=Sample.Status.COMPLETED)]])
    await asyncio.wait_for(session.generate(manager._generate_batch, 8), timeout=3)
    assert partitions["train_8"] == [3]


@pytest.mark.parametrize("group_rm", [False, True])
@pytest.mark.asyncio
async def test_eval_excludes_aborted_scored_and_unscored_samples(monkeypatch, group_rm):
    args = SimpleNamespace(
        use_opd=False,
        group_rm=group_rm,
        hf_checkpoint="audit",
        apply_chat_template=False,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=True,
        eval_reward_key="eval_score",
        reward_key="score",
        sglang_enable_deterministic_inference=False,
    )
    cfg = SimpleNamespace(
        cache_key=("audit",),
        name="audit",
        temperature=1,
        top_p=1,
        top_k=-1,
        max_response_len=8,
        n_samples_per_eval_prompt=1,
        inject_metadata=lambda metadata: metadata,
    )
    states = [
        Sample.Status.ABORTED,
        Sample.Status.ABORTED,
        Sample.Status.COMPLETED,
        Sample.Status.TRUNCATED,
        Sample.Status.COMPLETED,
    ]
    rewards = [{"eval_score": 99}, None, {"eval_score": 1}, {"eval_score": 2}, None]
    dataset = SimpleNamespace(samples=[Sample(prompt="x") for _ in states])
    monkeypatch.setattr(sglang_rollout, "prepare_model_maybe_update_args", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(sglang_rollout.EVAL_PROMPT_DATASET, (*cfg.cache_key, args.hf_checkpoint, False), dataset)

    async def generate(args, sample, sampling_params, evaluation=False):
        sample.status = states[sample.index]
        sample.reward = rewards[sample.index]
        sample.response = "answer"
        return sample

    async def generate_group(args, group, sampling_params, evaluation=False):
        return [await generate(args, sample, sampling_params, evaluation) for sample in group]

    monkeypatch.setattr(sglang_rollout, "generate_and_rm", generate)
    monkeypatch.setattr(sglang_rollout, "generate_and_rm_group", generate_group)
    out = (await sglang_rollout.eval_rollout_single_dataset(args, 0, cfg))[cfg.name]
    assert out["rewards"] == [1, 2]
    assert out["truncated"] == [False, True]
    assert [sample.index for sample in out["samples"]] == [2, 3]


@pytest.fixture
def native_eval(monkeypatch):
    from relax.utils.training.eval_config import EvalDatasetConfig

    args = _rollout_args(
        group_rm=False,
        hf_checkpoint="test",
        apply_chat_template=False,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=True,
        eval_reward_key="eval_score",
        reward_key="train_score",
        disable_eval_async_judge=True,
        inference_recovery=True,
        sglang_enable_deterministic_inference=False,
    )
    args.eval_datasets = []

    def add_dataset(*prompts):
        cfg = EvalDatasetConfig(name=str(len(args.eval_datasets)), path="test", n_samples_per_eval_prompt=1)
        args.eval_datasets.append(cfg)
        monkeypatch.setitem(
            sglang_rollout.EVAL_PROMPT_DATASET,
            (*cfg.cache_key, args.hf_checkpoint, False),
            SimpleNamespace(samples=[Sample(prompt=prompt) for prompt in prompts]),
        )
        return cfg

    monkeypatch.setattr(sglang_rollout, "prepare_model_maybe_update_args", lambda *_, **__: None)
    state = SimpleNamespace(evaluating=0)
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _: state)
    return args, add_dataset


@pytest.mark.asyncio
async def test_eval_distinguishes_invalid_inline_rewards_from_generation_errors(monkeypatch, native_eval):
    from relax.engine.rollout.base_types import EvalJudgeError

    args, add_dataset = native_eval
    cfg = add_dataset("x")
    generated = Sample(index=0, response="answer", status=Sample.Status.COMPLETED)
    generate = AsyncMock(return_value=generated)
    monkeypatch.setattr(sglang_rollout, "_dispatch_generate", generate)
    monkeypatch.setattr(sglang_rollout, "async_rm", AsyncMock(return_value={"train_score": 1}))
    with pytest.raises(EvalJudgeError, match="eval_score") as error:
        await sglang_rollout.eval_rollout_single_dataset(args, 0, cfg)
    assert isinstance(error.value.__cause__, KeyError)

    args.inference_recovery = False
    with pytest.raises(KeyError, match="eval_score"):
        await sglang_rollout.eval_rollout_single_dataset(args, 0, cfg)

    args.inference_recovery = True
    generate.side_effect = ConnectionError("engine unavailable")
    with pytest.raises(ConnectionError, match="engine unavailable"):
        await sglang_rollout.eval_rollout_single_dataset(args, 1, cfg)


@pytest.mark.parametrize("group_rm", [False, True])
@pytest.mark.asyncio
async def test_eval_preserves_request_groups_and_seeds(monkeypatch, native_eval, group_rm):
    args, add_dataset = native_eval
    args.group_rm = group_rm
    args.sglang_enable_deterministic_inference = True
    args.rollout_seed = 7
    cfg = add_dataset("first", "second")
    cfg.n_samples_per_eval_prompt = 2
    requests = []

    async def generate(_args, item, *, sampling_params, evaluation):
        assert evaluation
        rows = item if group_rm else [item]
        requests.append(([row.index for row in rows], sampling_params["sampling_seed"]))
        for row in rows:
            row.response = "answer"
            row.status = Sample.Status.COMPLETED
            row.reward = {"eval_score": row.index}
        return item

    name = "generate_and_rm_group" if group_rm else "generate_and_rm"
    monkeypatch.setattr(sglang_rollout, name, generate)
    result = await sglang_rollout.eval_rollout_single_dataset(args, 0, cfg)
    assert result[cfg.name]["rewards"] == [0, 1, 2, 3]
    if group_rm:
        assert sorted(requests) == [([0, 1], 7), ([2, 3], 7)]
    else:
        assert sorted(requests) == [([0], 7), ([1], 8), ([2], 7), ([3], 8)]


@pytest.mark.parametrize("group_rm", [False, True])
@pytest.mark.parametrize("mode", ["same_dataset", "other_dataset", "cancel"])
@pytest.mark.asyncio
async def test_eval_drains_generations_before_releasing_abort_guard(monkeypatch, native_eval, mode, group_rm):
    args, add_dataset = native_eval
    args.group_rm = group_rm
    if mode == "same_dataset":
        add_dataset("blocked", "failed")
    else:
        add_dataset("blocked")
        if mode == "other_dataset":
            add_dataset("failed")
    state = sglang_rollout.GenerateState(args)
    started = asyncio.Event()
    unblock = asyncio.Event()
    cleanup_counts = []
    workers = []

    async def generate(_args, item, **kwargs):
        workers.append(asyncio.current_task())
        sample = item[0] if group_rm else item
        if sample.prompt == "failed":
            await started.wait()
            raise ConnectionError("generation failed")
        started.set()
        try:
            await unblock.wait()
        finally:
            await asyncio.sleep(0)
            cleanup_counts.append(state.evaluating)

    name = "generate_and_rm_group" if group_rm else "generate_and_rm"
    monkeypatch.setattr(sglang_rollout, name, generate)
    evaluation = asyncio.create_task(sglang_rollout.eval_rollout(args, 0))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        if mode == "cancel":
            evaluation.cancel()
            with pytest.raises(asyncio.CancelledError):
                await evaluation
        else:
            with pytest.raises(ConnectionError, match="generation failed"):
                await asyncio.wait_for(evaluation, timeout=2)
        assert cleanup_counts == [1]
        assert all(task.done() for task in workers)
        assert state.evaluating == 0
    finally:
        unblock.set()
        evaluation.cancel()
        await asyncio.gather(evaluation, *workers, return_exceptions=True)


@pytest.mark.parametrize("same_dataset", [True, False])
@pytest.mark.asyncio
async def test_eval_preserves_observed_scoring_error_across_sibling_generations(
    monkeypatch, native_eval, same_dataset
):
    from relax.engine import rewards
    from relax.engine.rollout.base_types import EvalJudgeError

    args, add_dataset = native_eval
    if same_dataset:
        add_dataset("offline", "score")
    else:
        add_dataset("offline")
        add_dataset("score")
    observed = []

    async def generate(state, args, sample, *unused, **kwargs):
        if sample.prompt == "offline":
            observed.append("generation")
            raise ConnectionError("engine unavailable")
        sample.response = "answer"
        sample.status = Sample.Status.COMPLETED
        return sample

    async def score(*args, **kwargs):
        observed.append("judge")
        raise ValueError("invalid score")

    monkeypatch.setattr(sglang_rollout, "_dispatch_generate", generate)
    monkeypatch.setattr(rewards, "_get_reward_executor", lambda _: SimpleNamespace(execute=score))
    with pytest.raises(EvalJudgeError, match="invalid score"):
        await sglang_rollout.eval_rollout(args, 0)
    assert observed == ["generation", "judge"]


async def _reward_with_fallback(args, sample, *, evaluation):
    from relax.engine.rewards import async_rm

    try:
        return await async_rm(args, sample, ignore_custom=True, evaluation=evaluation)
    except ValueError:
        if not args.allow_reward_fallback:
            raise
        return {args.eval_reward_key: 4.5}


def _sync_reward_with_fallback(args, sample, *, evaluation):
    return asyncio.run(_reward_with_fallback(args, sample, evaluation=evaluation))


@pytest.fixture
def nested_eval_reward(monkeypatch, native_eval):
    from relax.engine.rewards import registry

    args, add_dataset = native_eval
    args.custom_rm_path = f"{__name__}._reward_with_fallback"
    args.rm_type = "test_invalid_score"
    score_attempted = asyncio.Event()

    async def invalid_score(args, sample):
        score_attempted.set()
        raise ValueError("invalid scorer response")

    monkeypatch.setattr(registry, "_REWARDS", registry._REWARDS.copy())
    registry.register_reward(args.rm_type, invalid_score, mode="async")
    return args, add_dataset, score_attempted


@pytest.mark.parametrize("allow_fallback", [True, False], ids=["handled", "unhandled"])
@pytest.mark.asyncio
async def test_eval_only_prioritizes_unhandled_custom_reward_errors(monkeypatch, nested_eval_reward, allow_fallback):
    from relax.engine.rollout.base_types import EvalJudgeError

    args, add_dataset, score_attempted = nested_eval_reward
    args.allow_reward_fallback = allow_fallback
    add_dataset("scored", "offline")

    async def generate(state, args, sample, *unused, **kwargs):
        if sample.prompt == "offline":
            await asyncio.wait_for(score_attempted.wait(), timeout=2)
            raise ConnectionError("engine unavailable")
        sample.response = "answer"
        sample.status = Sample.Status.COMPLETED
        return sample

    monkeypatch.setattr(sglang_rollout, "_dispatch_generate", generate)
    if allow_fallback:
        with pytest.raises(ConnectionError, match="engine unavailable"):
            await sglang_rollout.eval_rollout(args, 0)
    else:
        with pytest.raises(EvalJudgeError, match="invalid scorer response"):
            await sglang_rollout.eval_rollout(args, 0)
    assert score_attempted.is_set()


@pytest.mark.parametrize("fallback", [False, True], ids=["unhandled-score", "failed-fallback"])
@pytest.mark.asyncio
async def test_eval_recognizes_unhandled_scores_in_task_groups(monkeypatch, nested_eval_reward, fallback):
    from anyio import create_task_group

    from relax.engine.rewards import async_rm
    from relax.engine.rollout.base_types import EvalJudgeError

    args, add_dataset, score_attempted = nested_eval_reward
    add_dataset("scored")

    async def generate(state, args, sample, *unused, evaluation):
        async def score():
            try:
                await async_rm(args, sample, evaluation=evaluation, ignore_custom=True)
            except ValueError:
                if not fallback:
                    raise
                raise ConnectionError("fallback engine unavailable")

        async with create_task_group() as group:
            group.start_soon(score)

    monkeypatch.setattr(sglang_rollout, "_dispatch_generate", generate)
    if fallback:
        with pytest.raises(Exception) as error:
            await sglang_rollout.eval_rollout(args, 0)
        (failure,) = error.value.exceptions
        assert isinstance(failure, ConnectionError) and str(failure) == "fallback engine unavailable"
    else:
        with pytest.raises(EvalJudgeError, match="invalid scorer response"):
            await sglang_rollout.eval_rollout(args, 0)
    assert score_attempted.is_set()


async def _generate_with_wrapped_score(args, sample, sampling_params, *, evaluation):
    from relax.engine.rewards import async_rm

    try:
        await async_rm(args, sample, evaluation=evaluation, ignore_custom=True)
    except ValueError as exc:
        raise RuntimeError("cannot score this request") from exc


@pytest.mark.asyncio
async def test_eval_preserves_scoring_causes_from_dataset_generator(monkeypatch, nested_eval_reward):
    from relax.engine.rollout.base_types import EvalJudgeError

    args, add_dataset, score_attempted = nested_eval_reward
    cfg = add_dataset("scored")
    cfg.custom_generate_function_path = f"{__name__}._generate_with_wrapped_score"
    state = SimpleNamespace(evaluating=0, aborted=False, dp_rank_context=nullcontext, semaphore=asyncio.Semaphore(1))
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _: state)

    with pytest.raises(EvalJudgeError, match="cannot score this request.*invalid scorer response") as error:
        await sglang_rollout.eval_rollout(args, 0)
    assert score_attempted.is_set()
    assert type(error.value.__cause__) is RuntimeError


@pytest.mark.asyncio
async def test_deferred_judge_records_custom_reward_fallback(monkeypatch, nested_eval_reward):
    from relax.engine.rewards import async_rm
    from relax.engine.rewards.async_eval import EvalJudgeWorker, collect_eval_rewards

    args, _, score_attempted = nested_eval_reward
    args.allow_reward_fallback = True
    args.disable_eval_async_judge = False
    monkeypatch.setattr(_reward_with_fallback, "supports_async_eval", True, raising=False)
    sample = Sample(prompt="scored", response="answer")
    result = SimpleNamespace(data={"eval": {"samples": [sample]}})
    worker = EvalJudgeWorker.__ray_metadata__.modified_class(args)

    with collect_eval_rewards(args) as pending:
        assert await async_rm(args, sample, evaluation=True) is None
    scored = await worker.score(args, (result, pending.calls))

    assert score_attempted.is_set()
    assert scored.data["eval"]["rewards"] == [4.5]


def test_sync_reward_worker_preserves_custom_reward_fallback(nested_eval_reward):
    from relax.engine.rewards import RewardWorker

    args, _, score_attempted = nested_eval_reward
    args.allow_reward_fallback = True
    args.custom_rm_path = f"{__name__}._sync_reward_with_fallback"
    worker = RewardWorker.__ray_metadata__.modified_class()

    result = worker.compute_custom(args.custom_rm_path, args, Sample(), {"evaluation": True})

    assert score_attempted.is_set()
    assert result == {args.eval_reward_key: 4.5}


@pytest.mark.asyncio
async def test_eval_discards_whole_aborted_reward_group(monkeypatch):
    args = SimpleNamespace(
        use_opd=False,
        group_rm=True,
        hf_checkpoint="audit",
        apply_chat_template=False,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=True,
        eval_reward_key=None,
        reward_key=None,
        sglang_enable_deterministic_inference=False,
    )
    cfg = SimpleNamespace(
        cache_key=("group-audit",),
        name="audit",
        temperature=1,
        top_p=1,
        top_k=-1,
        max_response_len=8,
        n_samples_per_eval_prompt=2,
        inject_metadata=lambda metadata: metadata,
    )
    monkeypatch.setattr(sglang_rollout, "prepare_model_maybe_update_args", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(
        sglang_rollout.EVAL_PROMPT_DATASET,
        (*cfg.cache_key, args.hf_checkpoint, False),
        SimpleNamespace(samples=[Sample(prompt="x")]),
    )

    async def generate_group(args, group, sampling_params, evaluation=False):
        for sample in group:
            sample.status = Sample.Status.ABORTED if sample.index == 0 else Sample.Status.COMPLETED
            sample.reward = 1.0
            sample.response = "answer"
        return group

    monkeypatch.setattr(sglang_rollout, "generate_and_rm_group", generate_group)
    out = (await sglang_rollout.eval_rollout_single_dataset(args, 0, cfg))[cfg.name]
    assert out == {
        "rewards": [],
        "truncated": [],
        "samples": [],
        "group_size": 2,
        "num_prompts": 1,
        "num_valid_prompts": 0,
    }


@pytest.mark.parametrize("group_rm", [False, True])
@pytest.mark.parametrize("invalid", ["aborted", "unscored", "missing"])
@pytest.mark.asyncio
async def test_eval_keeps_original_complete_prompt_groups(monkeypatch, group_rm, invalid):
    from relax.utils.metrics.metric_utils import compute_pass_rate

    args = SimpleNamespace(
        use_opd=False,
        group_rm=group_rm,
        hf_checkpoint="audit",
        apply_chat_template=False,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=True,
        eval_reward_key=None,
        reward_key=None,
        sglang_enable_deterministic_inference=False,
    )
    cfg = SimpleNamespace(
        cache_key=("partial-eval",),
        name="audit",
        temperature=1,
        top_p=1,
        top_k=-1,
        max_response_len=8,
        n_samples_per_eval_prompt=2,
        inject_metadata=lambda metadata: metadata,
    )
    monkeypatch.setattr(sglang_rollout, "prepare_model_maybe_update_args", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(
        sglang_rollout.EVAL_PROMPT_DATASET,
        (*cfg.cache_key, args.hf_checkpoint, False),
        SimpleNamespace(samples=[Sample(prompt="A"), Sample(prompt="B")]),
    )

    async def generate(args, sample, **kwargs):
        sample.status = Sample.Status.TRUNCATED if sample.index == 3 else Sample.Status.COMPLETED
        sample.reward = 1 if sample.index == 3 else 0
        sample.response = "answer"
        if sample.index == 0:
            if invalid == "aborted":
                sample.status = Sample.Status.ABORTED
            elif invalid == "unscored":
                sample.reward = None
            else:
                await asyncio.sleep(0)
                return []
        return sample

    async def generate_group(args, group, **kwargs):
        output = []
        for sample in group:
            result = await generate(args, sample, **kwargs)
            if isinstance(result, Sample):
                output.append(result)
        return output

    monkeypatch.setattr(sglang_rollout, "generate_and_rm", generate)
    monkeypatch.setattr(sglang_rollout, "generate_and_rm_group", generate_group)
    out = (await sglang_rollout.eval_rollout_single_dataset(args, 0, cfg))[cfg.name]
    assert [sample.index for sample in out["samples"]] == [2, 3]
    assert out["rewards"] == [0, 1]
    assert out["truncated"] == [False, True]
    assert out["group_size"] == 2
    assert out["num_prompts"] == 2 and out["num_valid_prompts"] == 1
    assert compute_pass_rate(out["rewards"], out["group_size"]) == {"pass@1": 0.5, "pass@2": 1.0}


@pytest.mark.asyncio
async def test_standard_generation_retry_preserves_parent_and_routing(monkeypatch, tmp_path):
    from rl_lens import tracing as sdk_tracing

    from relax.utils import tracing as tracing

    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    monkeypatch.setenv("RL_LENS_RUN_ID", "retry-parent")
    monkeypatch.setenv("OTEL_EXPORTER_FILE_DIR", str(tmp_path))
    monkeypatch.setattr(sdk_tracing, "_TRACER_PID", None)
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    args = _router_args(fully_async=True)
    parent = tracing.stage("rl.rollout.sample")
    calls = []

    async def post(url, payload, headers=None, **kwargs):
        calls.append(dict(headers))
        if len(calls) == 1:
            raise _status_error(503, body={"error": {"code": "no_available_workers"}})
        return {"ok": True}

    async def timeout(*args, **kwargs):
        args[0].close()
        raise asyncio.TimeoutError

    monkeypatch.setattr(sglang_rollout, "post", post)
    monkeypatch.setattr(sglang_rollout.asyncio, "wait_for", timeout)
    try:
        with parent as span:
            assert await _post_generation(
                args,
                SimpleNamespace(abort_event=asyncio.Event()),
                "http://test/generate",
                {},
                {"X-SMG-Routing-Key": "group"},
                False,
            ) == {"ok": True}
        assert tracing.inject_context() is None
        assert len(calls) == 2 and calls[0] == calls[1]
        context = span.context()
        assert calls[0]["traceparent"] == f"00-{context['trace_id']}-{context['span_id']}-{context['trace_flags']:02x}"
        assert calls[0]["X-SMG-Routing-Key"] == "group"
    finally:
        if sdk_tracing._TRACER_PROVIDER is not None:
            sdk_tracing._TRACER_PROVIDER.shutdown()
