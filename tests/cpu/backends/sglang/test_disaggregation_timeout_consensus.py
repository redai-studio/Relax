# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check PD transfer deadlines, rank consensus and request retirement."""

from array import array
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.disaggregation import prefill, utils
from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler_components import batch_result_processor, request_retirer
from sglang.srt.managers.scheduler_components.batch_result_processor import SchedulerBatchResultProcessor
from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, ListKind, move
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.sampling.sampling_params import SamplingParams


def _request(mode: DisaggregationMode, *, return_routes: bool = False) -> Req:
    params = SamplingParams(max_new_tokens=1)
    params.normalize(tokenizer=None)
    req = Req(
        rid="request",
        origin_input_text="",
        origin_input_ids=array("q", [1, 2, 3]),
        sampling_params=params,
        bootstrap_host=FAKE_BOOTSTRAP_HOST,
        bootstrap_room=1,
        disagg_mode=mode,
        return_routed_experts=return_routes,
    )
    req.output_ids.append(4)
    req.kv.req_pool_idx = 0
    return req


def _retirer() -> request_retirer.RequestRetirer:
    return request_retirer.RequestRetirer(
        tree_cache=SimpleNamespace(finish=lambda *_: None),
        beam_coordinator=SimpleNamespace(retire_group=lambda req: None),
        hisparse_coordinator=None,
        uocr_runtime=None,
        send_abort_output=None,
        stream_output=None,
    )


@pytest.fixture
def prefill_env(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    clock = SimpleNamespace(now=200.0)
    monkeypatch.setenv("SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT", "100")
    monkeypatch.setattr(prefill, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    monkeypatch.setattr(prefill, "get_parallel", lambda: SimpleNamespace(tp_rank=0))

    # Each TP rank uses its peer request as the group. CP has a single rank.
    def all_reduce_flags(flags, group, op):
        assert op == torch.distributed.ReduceOp.MIN
        if group is None:
            return flags
        peer = prefill._PrefillTransferDeadlinePoller(group, clock.now, 100.0)
        return [min(flags[0], peer.poll())]

    monkeypatch.setattr(utils, "all_reduce_flags", all_reduce_flags)
    return clock


def _scheduler(
    req: Req, processor: SimpleNamespace, peer: Req | None = None
) -> prefill.SchedulerDisaggregationPrefillMixin:
    scheduler = prefill.SchedulerDisaggregationPrefillMixin()
    scheduler.scheduler_stage_metrics = None
    scheduler.attn_tp_cpu_group = peer
    scheduler.attn_cp_cpu_group = None
    scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
    scheduler.batch_result_processor = processor
    scheduler.output_streamer = processor.output_streamer
    scheduler.request_retirer = processor.request_retirer
    scheduler._release_mm_inputs = lambda req: None
    scheduler.req_to_metadata_buffer_idx_allocator = utils.ReqToMetadataIdxAllocator(1)
    req.metadata_buffer_index = scheduler.req_to_metadata_buffer_idx_allocator.alloc()
    scheduler.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
    move([req], scheduler.disagg_prefill_transfer_queue)
    return scheduler


@pytest.fixture
def processor(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    events = []
    routes = torch.arange(6, dtype=torch.int32).reshape(3, 1, 2)

    def get_topk(*, req_pool_idx, seqlen, start_len, req_to_token_pool):
        assert (req_pool_idx, seqlen, start_len) == (0, 4, 0)
        assert req_to_token_pool is processor.req_to_token_pool
        events.append("collect")
        return routes.clone()

    def collect(req: Req) -> None:
        if processor.disaggregation_mode == DisaggregationMode.PREFILL:
            assert req.finished_reason is None
        SchedulerBatchResultProcessor._maybe_collect_routed_experts(processor, req)

    def release_kv(req, cache, *, checkpoint):
        assert checkpoint == isinstance(req.finished_reason, FINISH_LENGTH)
        assert req.kv.req_pool_idx == 0
        events.append(("release", req))
        # Reusing the slot must not corrupt routes already collected for output.
        routes.fill_(-1)
        req.kv.req_pool_idx = None

    def stream(reqs, *_):
        events.extend(("output", req) for req in reqs)

    capturer = SimpleNamespace(has_host_cache=True, get_topk=get_topk)
    monkeypatch.setattr(batch_result_processor, "get_global_experts_capturer", lambda: capturer)
    monkeypatch.setattr(request_retirer, "release_kv_cache", release_kv)
    processor = SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL,
        _maybe_collect_routed_experts=collect,
        events=events,
        expected_routes=routes.clone(),
        req_to_token_pool=object(),
        request_retirer=_retirer(),
        output_streamer=SimpleNamespace(stream_output=stream),
    )
    return processor


def _stage(processor: SimpleNamespace, first_entry: float) -> list:
    requests = []
    for entry in (first_entry, 150.0):
        req = _request(DisaggregationMode.PREFILL)
        req.time_stats.prefill_transfer_queue_entry_time = entry
        req.disagg_kv_sender = SimpleNamespace(poll=lambda: KVPoll.Transferring, failure_exception=lambda: None)
        requests.append(req)
    left, right = requests
    return [_scheduler(left, processor, right), _scheduler(right, processor, left)]


def _assert_aborted(scheduler, req: Req) -> None:
    assert isinstance(req.finished_reason, FINISH_ABORT)
    assert not scheduler.disagg_prefill_transfer_queue
    assert req.owner_list is None
    assert req.metadata_buffer_index == -1
    assert scheduler.req_to_metadata_buffer_idx_allocator.available_size() == 1


def test_prefill_one_rank_deadline_retires_request_on_all_ranks(prefill_env, processor) -> None:
    ranks = _stage(processor, first_entry=1.0)
    # At t=200 the two senders have waited 199s and 50s respectively.
    polls = [rank.poll_prefill_transfer_statuses() for rank in ranks]
    assert polls == [[KVPoll.Failed], [KVPoll.Failed]]
    assert [poll.local[0] for poll in polls] == [KVPoll.Failed, KVPoll.Transferring]

    expected = []
    for rank in ranks:
        req = rank.disagg_prefill_transfer_queue[0]
        assert rank.process_disagg_prefill_transfer_queue() == [req]
        _assert_aborted(rank, req)
        expected.extend([("release", req), ("output", req)])
    assert processor.events == expected


def _consensus(stage: list, previous: dict | None = None) -> dict:
    results = []
    for rank in stage:
        rank.pp_group = SimpleNamespace(is_first_rank=previous is None)
        rank._pp_recv_pyobj_from_prev_stage = lambda: previous
        results.append(SchedulerPPMixin._pp_pd_get_prefill_transferred_ids(rank))
    assert results[0] == results[1]
    return results[0]


def test_pp_transfer_deadlines_enter_terminal_intersection_before_release(prefill_env, processor) -> None:
    first = _stage(processor, first_entry=1.0)
    last = _stage(processor, first_entry=150.0)
    ranks = first + last
    requests = [rank.disagg_prefill_transfer_queue[0] for rank in ranks]

    # One stage has failed, but the other is still sending.
    first_result = _consensus(first)
    assert first_result == {"request": True}
    consensus = _consensus(last, first_result)
    assert consensus == {}
    for rank, req in zip(ranks, requests, strict=True):
        assert rank.process_disagg_prefill_transfer_queue(rids_to_check=consensus) == []
        assert list(rank.disagg_prefill_transfer_queue) == [req]
        assert req.finished_reason is None
        assert req.metadata_buffer_index == 0
    assert processor.events == []

    # The last stage succeeds locally, but must honor the first stage's failure.
    prefill_env.now = 300.0
    for rank in last:
        rank.disagg_prefill_transfer_queue[0].disagg_kv_sender.poll = lambda: KVPoll.Success
    assert all(rank.poll_prefill_transfer_statuses() == [KVPoll.Success] for rank in last)
    assert _consensus(last, {}) == {}
    assert _consensus(first, {"request": False}) == {"request": True}
    consensus = _consensus(last, _consensus(first))
    assert consensus == {"request": True}
    expected = []
    for rank, req in zip(ranks, requests, strict=True):
        assert rank.process_disagg_prefill_transfer_queue(rids_to_check=consensus) == [req]
        _assert_aborted(rank, req)
        expected.extend([("release", req), ("output", req)])
    assert processor.events == expected


@pytest.mark.parametrize("return_routes", [True, False])
def test_prefill_success_collects_routes_before_releasing_slots(prefill_env, processor, return_routes: bool) -> None:
    req = _request(DisaggregationMode.PREFILL, return_routes=return_routes)
    req.disagg_kv_sender = SimpleNamespace(poll=lambda: KVPoll.Success, clear=lambda: None)
    scheduler = _scheduler(req, processor)
    assert scheduler.process_disagg_prefill_transfer_queue(rids_to_check={req.rid: False}) == [req]
    assert not scheduler.disagg_prefill_transfer_queue
    assert req.metadata_buffer_index == -1
    assert scheduler.req_to_metadata_buffer_idx_allocator.available_size() == 1
    assert isinstance(req.finished_reason, FINISH_LENGTH)
    assert req.finished_reason.length == 0
    expected = ["collect"] if return_routes else []
    assert processor.events == [*expected, ("release", req), ("output", req)]
    if return_routes:
        torch.testing.assert_close(req.routed_experts, processor.expected_routes)
    else:
        assert req.routed_experts is None


def test_first_token_stop_collects_before_decode_releases_slots(monkeypatch: pytest.MonkeyPatch, processor) -> None:
    config = SimpleNamespace(disaggregation_decode_enable_radix_cache=False)
    monkeypatch.setattr(batch_result_processor, "get_disagg", lambda: config)
    processor.disaggregation_mode = DisaggregationMode.DECODE
    req = _request(DisaggregationMode.DECODE, return_routes=True)
    batch = SimpleNamespace(reqs=[req], return_logprob=False)
    SchedulerBatchResultProcessor.process_batch_result_prebuilt(processor, batch)
    assert isinstance(req.finished_reason, FINISH_LENGTH)
    assert req.finished_reason.length == 1
    assert processor.events == ["collect", ("release", req), ("output", req)]
    torch.testing.assert_close(req.routed_experts, processor.expected_routes)
