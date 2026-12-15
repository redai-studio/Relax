# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""PD transfer consensus and route collection before a request gives up its KV
slot."""

from array import array
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("sglang")


def _request(*, entry_time=0.0, return_routes=False):
    from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    params = SamplingParams(max_new_tokens=1)
    params.normalize(tokenizer=None)
    req = Req(
        "request",
        "",
        array("q", [1, 2, 3]),
        params,
        bootstrap_host=FAKE_BOOTSTRAP_HOST,
        return_routed_experts=return_routes,
    )
    req.output_ids.append(4)
    req.metadata_buffer_index = 7
    req.time_stats.prefill_transfer_queue_entry_time = entry_time
    req.disagg_kv_sender = Mock()
    return req


def _scheduler(req):
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
    from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, ListKind, move
    from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer

    scheduler = SchedulerDisaggregationPrefillMixin()
    scheduler.scheduler_stage_metrics = None
    scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
    scheduler.output_streamer = Mock()
    scheduler.req_to_metadata_buffer_idx_allocator = Mock()
    scheduler._release_mm_inputs = Mock()
    scheduler.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
    move([req], scheduler.disagg_prefill_transfer_queue)
    scheduler.request_retirer = RequestRetirer(
        tree_cache=Mock(),
        beam_coordinator=Mock(),
        hisparse_coordinator=None,
        uocr_runtime=None,
        send_abort_output=Mock(),
        stream_output=scheduler.output_streamer.stream_output,
    )
    return scheduler


@pytest.fixture
def transfer_stage(monkeypatch):
    from sglang.srt.disaggregation import prefill

    dist = torch.distributed
    clock = SimpleNamespace(now=200.0)
    monkeypatch.setenv("SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT", "100")
    monkeypatch.setattr(prefill, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    monkeypatch.setattr(prefill, "get_parallel", lambda: SimpleNamespace(tp_rank=0))

    # Two local Gloo ranks exercise the real MIN collective without joining the
    # test process to a global group. Bound the wait if a rank misses a poll.
    timeout = timedelta(seconds=10)
    store = dist.HashStore()
    with ThreadPoolExecutor(max_workers=2) as pool:
        groups = list(pool.map(lambda rank: dist.ProcessGroupGloo(store, rank, 2, timeout), range(2)))
        cp = dist.ProcessGroupGloo(dist.HashStore(), 0, 1, timeout)

        def make_stage(pp):
            stage = []
            for tp, group in enumerate(groups):
                req = _request(entry_time=1.0 if (pp, tp) == (0, 0) else 150.0)
                req.disagg_kv_sender.poll.return_value = prefill.KVPoll.Transferring
                scheduler = _scheduler(req)
                scheduler.attn_cp_cpu_group = cp
                scheduler.attn_tp_cpu_group = group
                scheduler.pp_group = SimpleNamespace(is_first_rank=pp == 0)
                stage.append(scheduler)
            return stage

        yield clock, make_stage, pool


def _assert_failed(scheduler, req):
    from sglang.srt.managers.req_types import FINISH_ABORT
    from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome

    assert not scheduler.disagg_prefill_transfer_queue
    assert req.owner_list is None
    assert isinstance(req.finished_reason, FINISH_ABORT)
    scheduler.request_retirer.tree_cache.finish.assert_called_once_with(
        req.cache_request_handle, CacheRequestOutcome.ABORT
    )
    scheduler.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(7)
    assert req.metadata_buffer_index == -1
    outputs = scheduler.output_streamer.stream_output.call_args_list
    assert [item for call in outputs for item in call.args[0]] == [req]


def test_prefill_one_rank_deadline_retires_request_on_all_ranks(transfer_stage):
    from sglang.srt.disaggregation.prefill import KVPoll, _PrefillTransferDeadlinePoller

    clock, make_stage, pool = transfer_stage
    stage = make_stage(0)
    requests = [scheduler.disagg_prefill_transfer_queue[0] for scheduler in stage]
    local = [_PrefillTransferDeadlinePoller(req, clock.now, 100.0).poll() for req in requests]
    assert local == [KVPoll.Failed, KVPoll.Transferring]
    done = list(pool.map(lambda s: s.process_disagg_prefill_transfer_queue(), stage))
    assert done == [[req] for req in requests]
    for scheduler, req in zip(stage, requests):
        _assert_failed(scheduler, req)


def test_pp_transfer_deadlines_enter_terminal_intersection_before_release(transfer_stage):
    from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin

    clock, make_stage, pool = transfer_stage
    stages = [make_stage(0), make_stage(1)]
    for now, expected in ((200.0, {}), (300.0, {"request": True})):
        clock.now = now
        consensus = {}
        for stage in stages:
            for scheduler in stage:
                scheduler._pp_recv_pyobj_from_prev_stage = Mock(return_value=consensus)
            results = list(pool.map(SchedulerPPMixin._pp_pd_get_prefill_transferred_ids, stage))
            assert results[0] == results[1]
            consensus = results[0]
        assert consensus == expected
        for stage in stages:
            requests = [scheduler.disagg_prefill_transfer_queue[0] for scheduler in stage]
            done = list(pool.map(lambda s: s.process_disagg_prefill_transfer_queue(rids_to_check=consensus), stage))
            for scheduler, req, result in zip(stage, requests, done):
                if expected:
                    assert result == [req]
                    _assert_failed(scheduler, req)
                else:
                    assert result == []
                    assert list(scheduler.disagg_prefill_transfer_queue) == [req]
                    assert req.finished_reason is None
                    scheduler.request_retirer.tree_cache.finish.assert_not_called()
                    scheduler.req_to_metadata_buffer_idx_allocator.free.assert_not_called()
                    assert not any(call.args[0] for call in scheduler.output_streamer.stream_output.call_args_list)


@pytest.mark.parametrize("return_routes", [True, False])
def test_prefill_success_collects_routes_before_releasing_slots(monkeypatch, return_routes):
    from sglang.srt.disaggregation.prefill import KVPoll
    from sglang.srt.managers.scheduler_components import batch_result_processor, request_retirer

    events, streamed = [], []
    routes = torch.arange(6, dtype=torch.int32).reshape(3, 1, 2)
    expected = routes.clone()
    req = _request(return_routes=return_routes)
    req.kv.req_pool_idx = 0

    def get_topk(**kwargs):
        assert req.finished_reason is None
        assert kwargs["req_pool_idx"] == 0 and kwargs["seqlen"] == 4
        events.append("collect")
        return routes[kwargs["start_len"] : kwargs["seqlen"] - 1].clone()

    def release(request, tree_cache, *, checkpoint):
        assert checkpoint and request is req
        events.append("release")
        routes.fill_(-1)
        req.kv.req_pool_idx = None

    def stream(reqs, *_):
        events.append("output")
        streamed.extend(reqs)

    capturer = SimpleNamespace(has_host_cache=True, get_topk=get_topk)
    monkeypatch.setattr(batch_result_processor, "get_global_experts_capturer", lambda: capturer)
    monkeypatch.setattr(request_retirer, "release_kv_cache", release)
    processor = SimpleNamespace(req_to_token_pool=object())
    processor._maybe_collect_routed_experts = MethodType(
        batch_result_processor.SchedulerBatchResultProcessor._maybe_collect_routed_experts, processor
    )
    scheduler = _scheduler(req)
    scheduler.batch_result_processor = processor
    scheduler.output_streamer.stream_output.side_effect = stream
    scheduler.poll_prefill_transfer_statuses = lambda: [KVPoll.Success]
    assert scheduler.process_disagg_prefill_transfer_queue(rids_to_check={req.rid: False}) == streamed == [req]
    assert not scheduler.disagg_prefill_transfer_queue
    assert events == (["collect"] if return_routes else []) + ["release", "output"]
    if return_routes:
        torch.testing.assert_close(req.routed_experts, expected)
    else:
        assert req.routed_experts is None


def test_first_token_stop_collects_before_decode_releases_slots(monkeypatch):
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.managers.scheduler_components import batch_result_processor

    events = []
    req = _request(return_routes=True)
    monkeypatch.setattr(
        batch_result_processor, "get_disagg", lambda: SimpleNamespace(disaggregation_decode_enable_radix_cache=False)
    )
    processor = SimpleNamespace(
        disaggregation_mode=DisaggregationMode.DECODE,
        _maybe_collect_routed_experts=lambda _: events.append("collect"),
        request_retirer=SimpleNamespace(release=lambda req, *, checkpoint: events.append("release")),
        output_streamer=SimpleNamespace(stream_output=lambda *_: events.append("output")),
    )
    batch_result_processor.SchedulerBatchResultProcessor.process_batch_result_prebuilt(
        processor, SimpleNamespace(reqs=[req], return_logprob=False)
    )
    assert req.finished()
    assert events == ["collect", "release", "output"]
