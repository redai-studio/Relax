# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""PD completion and rank-consistent transfer deadlines across SGLang
releases."""

import ast
import os
import runpy
from importlib import metadata
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from packaging.version import Version

from tests.backends.sglang.source_utils import sglang_source_path


try:
    _sglang_version = metadata.version("sglang")
except metadata.PackageNotFoundError:
    pytest.skip("SGLang is not installed", allow_module_level=True)
requires_sglang_0521 = pytest.mark.skipif(
    Version(_sglang_version) < Version("0.5.21"), reason="SGLang 0.5.21 PD queues"
)


def _load(relative_path: str, class_name: str, member_name: str | None = None, **namespace):
    path = sglang_source_path(relative_path)
    tree = ast.parse(path.read_text())
    node = next(
        item for item in tree.body if isinstance(item, (ast.ClassDef, ast.FunctionDef)) and item.name == class_name
    )
    if member_name == "process_disagg_prefill_transfer_queue":
        if not any(getattr(item, "name", None) == member_name for item in node.body):
            member_name = "process_disagg_prefill_inflight_queue"
        namespace["rank_consensus_checker"] = SimpleNamespace(assert_same=lambda *_: None)
    if member_name is not None:
        node = next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == member_name)
        node.decorator_list = []
    # The source methods use runtime-only types; defer their annotations.
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[node.name]


def _abort_type():
    if Version(_sglang_version) < Version("1.0.0"):
        return type("Abort", (), {})
    from sglang.srt.managers.req_types import FINISH_ABORT

    return FINISH_ABORT


def _attach_transfer_queue(scheduler, req, process, release, abort_type):
    if process.__name__ == "process_disagg_prefill_inflight_queue":
        scheduler.disagg_prefill_inflight_queue = [req]
        return

    # v1 delegates removal to RequestRetirer. Exercise its real ownership
    # transition, including the failure path, with KV storage on the boundary.
    components = "srt/managers/scheduler_components"
    lists = runpy.run_path(str(sglang_source_path(f"{components}/request_list.py")))
    queue = lists["IndexedReqList"](lists["ListKind"].PD_SENDING)
    req.owner_list = None
    lists["move"]([req], queue)
    scheduler.disagg_prefill_transfer_queue = queue
    scheduler._release_mm_inputs = lambda req: None
    req.finish_outside_step = lambda reason: setattr(req, "finished_reason", reason)
    req.kv = SimpleNamespace(req_pool_idx=0, holds_kv=True, holds_mamba=False)

    def release_kv(item, cache, *, checkpoint):
        assert checkpoint == (not isinstance(item.finished_reason, abort_type))
        release(item)

    path = f"{components}/request_retirer.py"
    scheduler.request_retirer = _load(
        path,
        "RequestRetirer",
        _leave_owner_list=_load(path, "_leave_owner_list"),
        FINISH_ABORT=abort_type,
        record_exit=lambda *_: None,
        discard_kv_cache_backup=lambda *_: None,
        CacheRequestOutcome=SimpleNamespace(ABORT="abort"),
        release_kv_cache=release_kv,
    )(
        tree_cache=SimpleNamespace(finish=lambda *_: None),
        beam_coordinator=SimpleNamespace(retire_group=lambda req: None),
        hisparse_coordinator=None,
        uocr_runtime=None,
        send_abort_output=None,
        stream_output=None,
    )
    if isinstance(req.finished_reason, abort_type):
        req.bootstrap_room = 1
        req.cache_request_handle = object()
        req.session = None
        req.get_mm_token_counts = req.release_mm_inputs_on_abort = lambda: None
        req.time_stats.trace_ctx = SimpleNamespace(abort=lambda **_: None)
        req.disagg_kv_sender.failure_exception = lambda: None
        scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
        from sglang.srt.disaggregation import prefill

        def failure(self, item, local_poll=None):
            with patch.object(prefill, "get_parallel", return_value=SimpleNamespace(tp_rank=0, pp_size=1)):
                return prefill.SchedulerDisaggregationPrefillMixin.handle_inflight_transfer_failure(
                    self, item, local_poll
                )

        scheduler.handle_inflight_transfer_failure = MethodType(failure, scheduler)


def _transfer_queue(scheduler):
    if hasattr(scheduler, "disagg_prefill_transfer_queue"):
        return scheduler.disagg_prefill_transfer_queue
    return scheduler.disagg_prefill_inflight_queue


def _transport(status, states):
    transport = SimpleNamespace(status=status, abort_count=0)
    transport.poll = lambda: transport.status

    def abort():
        transport.abort_count += 1
        transport.status = states.Failed

    transport.abort = abort
    return transport


@requires_sglang_0521
def test_prefill_one_rank_deadline_retires_request_on_all_ranks(monkeypatch):
    states = _load("srt/disaggregation/base/conn.py", "KVPoll")
    monkeypatch.setenv("SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT", "100")
    logger = SimpleNamespace(error=lambda *_: None, warning_once=lambda *_: None)
    poller = _load("srt/disaggregation/prefill.py", "_PrefillTransferDeadlinePoller", KVPoll=states, logger=logger)
    abort_type = _abort_type()
    requests = [
        SimpleNamespace(
            rid="request",
            disagg_kv_sender=_transport(states.Transferring, states),
            pending_bootstrap=False,
            time_stats=SimpleNamespace(prefill_transfer_queue_entry_time=entry, set_completion_time=lambda: None),
            finished_reason=abort_type(),
            return_logprob=False,
        )
        for entry in (1.0, 150.0)
    ]
    local = [poller(req, 200.0, 100.0).poll() for req in requests]
    assert local == [states.Failed, states.Transferring]
    failed, released, streamed = [], [], []

    def collective(pollers, *_):
        assert pollers[0].poll() in local
        # SGLang's MIN reduction propagates Failed from either CP/TP rank.
        return [min(local)]

    process = _load(
        "srt/disaggregation/prefill.py",
        "SchedulerDisaggregationPrefillMixin",
        "process_disagg_prefill_transfer_queue",
        os=os,
        time=SimpleNamespace(perf_counter=lambda: 200.0),
        KVPoll=states,
        _PrefillTransferDeadlinePoller=poller,
        poll_and_all_reduce_attn_cp_tp_group=collective,
        FINISH_ABORT=abort_type,
        maybe_release_metadata_buffer=lambda req, _: released.append(req),
        logger=logger,
    )
    poll_statuses = _load(
        "srt/disaggregation/prefill.py",
        "SchedulerDisaggregationPrefillMixin",
        "poll_prefill_transfer_statuses",
        os=os,
        time=SimpleNamespace(perf_counter=lambda: 200.0),
        _PrefillTransferDeadlinePoller=poller,
        poll_and_all_reduce_attn_cp_tp_group=collective,
    )
    for req in requests:
        scheduler = SimpleNamespace(
            attn_cp_cpu_group=object(),
            attn_tp_cpu_group=object(),
            handle_inflight_transfer_failure=failed.append,
            output_streamer=SimpleNamespace(stream_output=lambda reqs, *_: streamed.extend(reqs)),
            req_to_metadata_buffer_idx_allocator=object(),
        )
        scheduler.poll_prefill_transfer_statuses = MethodType(poll_statuses, scheduler)
        _attach_transfer_queue(scheduler, req, process, failed.append, abort_type)
        assert process(scheduler) == [req]
        assert not _transfer_queue(scheduler)
    assert failed == released == streamed == requests


@requires_sglang_0521
def test_pp_transfer_deadlines_enter_terminal_intersection_before_release(monkeypatch):
    states = _load("srt/disaggregation/base/conn.py", "KVPoll")
    monkeypatch.setenv("SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT", "100")
    logger = SimpleNamespace(error=lambda *_: None, warning_once=lambda *_: None)
    poller = _load("srt/disaggregation/prefill.py", "_PrefillTransferDeadlinePoller", KVPoll=states, logger=logger)
    abort_type = _abort_type()
    clock = SimpleNamespace(now=200.0)
    requests = [
        [
            SimpleNamespace(
                rid="request",
                disagg_kv_sender=_transport(states.Transferring, states),
                pending_bootstrap=False,
                finished_reason=abort_type(),
                return_logprob=False,
                time_stats=SimpleNamespace(
                    prefill_transfer_queue_entry_time=1.0 if (pp, tp) == (0, 0) else 150.0,
                    set_completion_time=lambda: None,
                ),
            )
            for tp in range(2)
        ]
        for pp in range(2)
    ]

    def collective(pollers, cp_group, tp_group):
        local = [poller(req, clock.now, 100.0).poll() for req in requests[tp_group]]
        assert pollers[0].poll() in local
        return [min(local)]

    namespace = dict(
        os=os,
        time=SimpleNamespace(perf_counter=lambda: clock.now),
        KVPoll=states,
        _PrefillTransferDeadlinePoller=poller,
        poll_and_all_reduce_attn_cp_tp_group=collective,
    )
    poll_statuses = _load(
        "srt/disaggregation/prefill.py",
        "SchedulerDisaggregationPrefillMixin",
        "poll_prefill_transfer_statuses",
        **namespace,
    )
    transferred = _load(
        "srt/managers/scheduler_pp_mixin.py",
        "SchedulerPPMixin",
        "_pp_pd_get_prefill_transferred_ids",
        KVPoll=states,
    )
    failed, released, streamed = [], [], []
    process = _load(
        "srt/disaggregation/prefill.py",
        "SchedulerDisaggregationPrefillMixin",
        "process_disagg_prefill_transfer_queue",
        **namespace,
        FINISH_ABORT=abort_type,
        logger=logger,
        maybe_release_metadata_buffer=lambda req, _: released.append(req),
    )
    schedulers = []
    for pp, ranks in enumerate(requests):
        stage = []
        for req in ranks:
            scheduler = SimpleNamespace(
                attn_cp_cpu_group=pp,
                attn_tp_cpu_group=pp,
                pp_group=SimpleNamespace(is_first_rank=pp == 0),
                handle_inflight_transfer_failure=failed.append,
                output_streamer=SimpleNamespace(stream_output=lambda reqs, *_: streamed.extend(reqs)),
                req_to_metadata_buffer_idx_allocator=object(),
            )
            scheduler.poll_prefill_transfer_statuses = MethodType(poll_statuses, scheduler)
            _attach_transfer_queue(scheduler, req, process, failed.append, abort_type)
            stage.append(scheduler)
        schedulers.append(stage)

    # v1 propagates failed=True even to a stage whose local sender succeeded.
    use_outcomes = hasattr(schedulers[0][0], "disagg_prefill_transfer_queue")
    for now, expected in (
        (200.0, {} if use_outcomes else []),
        (300.0, {"request": True} if use_outcomes else ["request"]),
    ):
        if now == 300.0 and use_outcomes:
            for req in requests[1]:
                req.disagg_kv_sender.status = states.Success
        clock.now = now
        consensus = []
        for stage in schedulers:
            results = []
            for scheduler in stage:
                scheduler._pp_recv_pyobj_from_prev_stage = lambda: consensus
                results.append(transferred(scheduler))
            assert results[0] == results[1]
            consensus = results[0]
        assert consensus == expected
        for stage in schedulers:
            for scheduler in stage:
                req = _transfer_queue(scheduler)[0]
                assert process(scheduler, rids_to_check=consensus) == ([req] if expected else [])
                assert list(_transfer_queue(scheduler)) == ([] if expected else [req])
        if not expected:
            assert failed == released == streamed == []
    assert failed == released == streamed == [req for stage in requests for req in stage]


@pytest.mark.parametrize("return_routes", [True, False])
def test_prefill_success_collects_routes_before_releasing_slots(return_routes):
    torch = pytest.importorskip("torch")
    states = _load("srt/disaggregation/base/conn.py", "KVPoll")
    events, streamed = [], []
    routes = torch.arange(6, dtype=torch.int32).reshape(3, 1, 2)
    expected = routes.clone()
    req = SimpleNamespace(
        rid="pd-routes",
        pending_bootstrap=False,
        finished_reason=None,
        return_logprob=False,
        return_routed_experts=return_routes,
        routed_experts=None,
        routed_experts_start_len=0,
        next_routed_experts_row=0,
        routed_experts_history=(),
        origin_input_ids=[1, 2, 3],
        output_ids_through_stop=[4],
        req_pool_idx=0,
        kv=SimpleNamespace(req_pool_idx=0),
        cache_request_handle=object(),
        bootstrap_host="fake",
        disagg_kv_sender=SimpleNamespace(clear=lambda: None),
        time_stats=SimpleNamespace(
            set_prefill_kv_transfer_finish_time=lambda: None,
            set_completion_time=lambda: None,
        ),
    )

    def get_topk(**kwargs):
        assert req.finished_reason is None
        assert kwargs["req_pool_idx"] == 0 and kwargs["seqlen"] == 4
        events.append("collect")
        return routes[kwargs["start_len"] : kwargs["seqlen"] - 1].clone()

    collect = _load(
        "srt/managers/scheduler_components/batch_result_processor.py",
        "SchedulerBatchResultProcessor",
        "_maybe_collect_routed_experts",
        get_global_experts_capturer=lambda: SimpleNamespace(has_host_cache=True, get_topk=get_topk),
    )

    def release(*_):
        events.append("release")
        routes.fill_(-1)
        req.req_pool_idx = req.kv.req_pool_idx = None

    def stream(reqs, *_):
        events.append("output")
        streamed.extend(reqs)

    abort_type = _abort_type()
    process = _load(
        "srt/disaggregation/prefill.py",
        "SchedulerDisaggregationPrefillMixin",
        "process_disagg_prefill_transfer_queue",
        os=os,
        time=SimpleNamespace(perf_counter=lambda: 0),
        KVPoll=states,
        FINISH_ABORT=abort_type,
        FINISH_LENGTH=lambda length: SimpleNamespace(length=length),
        FAKE_BOOTSTRAP_HOST="fake",
        CacheRequestOutcome=SimpleNamespace(SUCCESS="success"),
        poll_and_all_reduce_attn_cp_tp_group=lambda *_: [states.Success],
        release_kv_cache=release,
        maybe_release_metadata_buffer=lambda *_: None,
    )
    processor = SimpleNamespace(req_to_token_pool=object())
    processor._maybe_collect_routed_experts = MethodType(collect, processor)
    scheduler = SimpleNamespace(
        poll_prefill_transfer_statuses=lambda: [states.Success],
        attn_cp_cpu_group=None,
        attn_tp_cpu_group=None,
        batch_result_processor=processor,
        tree_cache=SimpleNamespace(finish=lambda *_: None),
        req_to_metadata_buffer_idx_allocator=None,
        output_streamer=SimpleNamespace(stream_output=stream),
    )
    _attach_transfer_queue(scheduler, req, process, release, abort_type)
    assert process(scheduler, rids_to_check={req.rid: False}) == streamed == [req]
    assert not _transfer_queue(scheduler)
    assert req.finished_reason.length == 0
    assert events == (["collect"] if return_routes else []) + ["release", "output"]
    if return_routes:
        torch.testing.assert_close(req.routed_experts, expected)
    else:
        assert req.routed_experts is None


def test_first_token_stop_collects_before_decode_releases_slots():
    events = []
    req = SimpleNamespace(
        time_stats=SimpleNamespace(set_decode_prebuilt_finish_time=lambda: None, set_quick_finish_time=lambda: None),
        update_finish_state=lambda: None,
        finished=lambda: True,
    )
    namespace = {
        "DisaggregationMode": SimpleNamespace(DECODE="decode"),
        "get_disagg": lambda: SimpleNamespace(disaggregation_decode_enable_radix_cache=False),
        "get_memory": lambda: SimpleNamespace(enable_hisparse=False),
        "release_kv_cache": lambda *_: events.append("release"),
    }
    process = _load(
        "srt/managers/scheduler_components/batch_result_processor.py",
        "SchedulerBatchResultProcessor",
        "process_batch_result_prebuilt",
        **namespace,
    )
    process(
        SimpleNamespace(
            disaggregation_mode="decode",
            _maybe_collect_routed_experts=lambda _: events.append("collect"),
            tree_cache=None,
            request_retirer=SimpleNamespace(release=lambda req, *, checkpoint: events.append("release")),
            output_streamer=SimpleNamespace(stream_output=lambda *_: events.append("output")),
        ),
        SimpleNamespace(reqs=[req], return_logprob=False),
    )
    assert events == ["collect", "release", "output"]
