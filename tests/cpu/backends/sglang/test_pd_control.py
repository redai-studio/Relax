# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""PD cancellation must survive the wire and consensus without hiding real
failures."""

import asyncio
import json
import threading
from collections import defaultdict
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp
from packaging.version import Version


sglang = pytest.importorskip("sglang")
if Version(sglang.__version__) < Version("1.0.0"):
    pytest.skip("Requires the SGLang v1 patch", allow_module_level=True)
else:
    from sglang.srt.disaggregation.base import KVPoll
    from sglang.srt.disaggregation.common.conn import (
        AbortNotification,
        KVPeerTokenizerAbort,
    )
    from sglang.srt.disaggregation.decode import (
        DecodePreallocQueue,
        DecodeRequest,
        DecodeTransferQueue,
        HiCacheRestoreResult,
    )
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, MooncakeKVReceiver, MooncakeKVSender
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin, _abort_sender
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, ListKind
    from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
    from sglang.srt.managers.tokenizer_manager import RequestAbortedError, TokenizerManager
    from sglang.test.scheduler_test_utils import FakeReq, decode_queue, leaving_retirer


def _item(room, rid):
    mgr = MooncakeKVManager.__new__(MooncakeKVManager)
    mgr.failure_lock = threading.Lock()
    mgr.failure_records = {}
    mgr.request_status = {room: KVPoll.Transferring}
    mgr.deferred_bootstrap = None
    mgr.defer_decode_allocation = False
    mgr.prefill_response_tracker = {}
    mgr.required_prefill_response_num_table = {}
    mgr.addr_to_rooms_tracker = defaultdict(set)
    mgr.enable_deferred_decode_kv_release = False
    mgr._prefill_unique_rank = lambda: 0
    mgr._deferred_abort_generation = 0
    mgr._deferred_abort_ack_tracker = {}
    mgr._send_records = None
    mgr.transfer_infos = {}
    mgr.req_to_decode_prefix_len = {}
    mgr._staging_ctx = None
    mgr._maybe_ack_drained_abort = Mock()
    receiver = MooncakeKVReceiver.__new__(MooncakeKVReceiver)
    receiver._owns_bootstrap_room = True
    receiver._lifecycle_lock = threading.RLock()
    receiver.kv_mgr = mgr
    receiver.bootstrap_room = room
    receiver.bootstrap_addr = "prefill"
    receiver.conclude_state = None
    receiver.abort_notified = True
    req = FakeReq(
        rid=rid,
        bootstrap_room=room,
        return_logprob=False,
        finished_reason=None,
        time_stats=SimpleNamespace(
            decode_prealloc_queue_entry_time=0, decode_transfer_queue_entry_time=0, trace_ctx=Mock()
        ),
    )
    req.finish_outside_step = lambda reason: setattr(req, "finished_reason", reason)
    return DecodeRequest(req, receiver, metadata_buffer_index=room)


def _queue(items, handshake, group, pp=False):
    queue_type = DecodePreallocQueue if handshake else DecodeTransferQueue
    q = queue_type.__new__(queue_type)
    q.queue = decode_queue(ListKind.PD_PREALLOC if handshake else ListKind.PD_RECEIVING, items)
    q.scheduler = SchedulerPPMixin()
    q.scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
    q.scheduler.request_retirer = leaving_retirer()
    q.scheduler.enable_decode_hicache = q.scheduler.enable_hisparse = False
    q.scheduler.output_streamer = Mock()
    q.scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    q.scheduler.attn_cp_cpu_group = q.scheduler.attn_tp_cpu_group = q.gloo_group = group
    q.scheduler.disagg_decode_transfer_queue = q.scheduler.disagg_decode_prealloc_queue = q
    q.pp_size, q.tp_rank = (2 if pp else 1), 0
    q.enable_staging = q.enable_host_receive = q.enable_deferred_kv_release = False
    q.req_to_metadata_buffer_idx_allocator = q.metadata_buffers = Mock()
    q._clean_hicache_prefetch_resources = Mock()
    return q


@pytest.mark.parametrize("generation", [None, 15])
def test_typed_notifications_preserve_generation_and_reject_stale_acks(generation):
    msg = AbortNotification(7, "127.0.0.1", 9000, generation, "abc")
    frames = msg.to_zmq()
    if generation:
        assert frames[4] == b"15"
    assert frames[-2:] == [b"TOKENIZER_CANCEL_V1", b"abc"]
    assert AbortNotification.from_zmq(frames) == msg
    assert AbortNotification.from_zmq(frames[:-1]).tokenizer_rid is None
    assert AbortNotification.from_zmq(frames + [b"extra"]).tokenizer_rid is None
    assert AbortNotification.from_zmq(frames[:4]).tokenizer_rid is None
    mgr = _item(7, "abc").kv_receiver.kv_mgr
    mgr.enable_deferred_decode_kv_release = True
    old = mgr.register_deferred_abort_room(7)
    new = mgr.register_deferred_abort_room(7)
    for g in [None, old, new]:
        ack = [b"ABORT_ACK", b"7", b"0"]
        if g is not None:
            ack.append(str(g).encode())
        assert mgr.handle_abort_ack_message(ack)
        assert mgr.is_abort_release_safe(7, 1) == (g == new)


@pytest.mark.parametrize("stage", ["bootstrap", "transfer"])
@pytest.mark.parametrize("cause", ["peer", "local", "text", "mismatch", "timeout", "internal"])
def test_prefill_failure(stage, cause):
    item = _item(9, "abc")
    req = item.req
    mgr = item.kv_receiver.kv_mgr
    sender = MooncakeKVSender.__new__(MooncakeKVSender)
    sender.kv_mgr = mgr
    sender.bootstrap_room, sender.conclude_state, sender.trace_ctx = 9, None, Mock()
    req.disagg_kv_sender = sender
    scheduler = Mock(metrics_reporter=SimpleNamespace(enable_metrics=False))
    if cause == "local":
        _abort_sender(req, AbortReq(abort_all=True, from_tokenizer=True))
    elif cause == "internal":
        _abort_sender(req, AbortReq(rid="abc"))
    elif cause == "text":
        mgr.record_failure(9, str(KVPeerTokenizerAbort("abc")))
        mgr.update_status(9, KVPoll.Failed)
    else:
        rid = "abc" if cause != "mismatch" else "other"
        packet = AbortNotification(9, "127.0.0.1", 9000, 1, rid)
        mgr.enable_deferred_decode_kv_release = True
        mgr.register_deferred_ack_target = Mock()
        assert mgr._handle_abort_notification(packet.to_zmq())
        if cause == "timeout":
            mgr.record_failure(9, "timed out")
    with patch("sglang.srt.disaggregation.prefill.get_parallel", return_value=SimpleNamespace(pp_size=1, tp_rank=0)):
        if stage == "bootstrap":
            SchedulerDisaggregationPrefillMixin.handle_bootstrap_failure(scheduler, req, KVPoll.Failed)
        else:
            SchedulerDisaggregationPrefillMixin.handle_inflight_transfer_failure(scheduler, req, KVPoll.Failed)
    assert req.finished_reason.status_code == (499 if cause in ("local", "peer") else 500)


def _apply_status(mgr, reason, suffix=()):
    frames = mgr._encode_kv_status_message(bootstrap_room=7, status=KVPoll.Failed, failure_reason=reason)
    assert frames[-2:] == [b"TOKENIZER_STATUS_V1", reason.request_id.encode()]
    room, status, rank, decoded = mgr.parse_kv_status_message(frames + list(suffix))
    mgr.apply_prefill_status(bootstrap_room=room, status=status, prefill_rank=rank, failure_reason=decoded)


@pytest.mark.parametrize("cause", ["peer", "corrupt", "mismatch", "internal", "first", "last", "hicache", "prefix"])
def test_decode_status_proof(cause):
    item = _item(7, "abc")
    mgr = item.kv_receiver.kv_mgr
    if cause == "first":
        mgr.record_failure(7, "bad page")
    if cause in ("prefix", "internal"):
        item.abort_kv(AbortReq(rid="a" if cause == "prefix" else "abc", from_tokenizer=cause == "prefix"))
    else:
        reason = KVPeerTokenizerAbort("unrelated" if cause == "mismatch" else "abc")
        _apply_status(mgr, reason, [b"unexpected"] if cause == "corrupt" else [])
    if cause == "last":
        mgr.record_failure(7, "bad page")
    if cause == "hicache":
        item.hicache_restore_status = HiCacheRestoreResult.FAILED
    with patch.object(dist, "get_world_size", return_value=1):
        q = _queue([item], True, None)
        q._update_handshake_waiters()
    assert item.req.finished_reason.status_code == (499 if cause == "peer" else 500)


@pytest.mark.asyncio
async def test_batch_abort_skips_an_already_reused_sibling_rid():
    manager = TokenizerManager.__new__(TokenizerManager)
    old, replacement = SimpleNamespace(dispatched=True, abort_sent=False), object()
    manager.rid_to_state = {"a": object(), "b": old, "c": object()}
    cancelled = asyncio.Event()
    manager.logical_rid_to_child_rids = {}
    manager.enable_metrics = False
    manager._dispatch_to_scheduler = Mock(side_effect=lambda message: cancelled.set())
    owners = list(manager.rid_to_state.values())

    async def response(rid):
        if rid == "a":
            del manager.rid_to_state["a"]
        else:
            await asyncio.wait_for(cancelled.wait(), 2)
            if rid == "b":
                assert manager.rid_to_state.pop(rid) is old
            else:
                yield {}
                return
        raise RequestAbortedError(f"Request {rid} was aborted")

    # An earlier child can finish before later children are dispatched.
    manager.rid_to_state["c"] = replacement
    with pytest.raises(RequestAbortedError):
        await manager._collect_batch_responses([response(r) for r in "abc"], list("abc"), owners)
    manager._dispatch_to_scheduler.assert_called_once()
    sent = manager._dispatch_to_scheduler.call_args.args[0]
    assert sent.from_tokenizer and sent.rid == "b" and not sent.abort_all
    assert manager.rid_to_state == {"c": replacement}

    # A different request can share the cancelled sibling's prefix.
    sibling, unrelated = _item(1, "b"), _item(2, "b2")
    for entry in (sibling, unrelated):
        entry.kv_receiver.kv_mgr.request_status[entry.req.bootstrap_room] = KVPoll.Bootstrapping
    queue = _queue([sibling, unrelated], True, None)
    with patch("sglang.srt.disaggregation.decode.get_parallel", return_value=SimpleNamespace(pp_size=1)):
        queue._abort_prealloc(sent)
    with patch.object(dist, "get_world_size", return_value=1):
        queue._update_handshake_waiters()
    assert sibling.req.finished_reason.status_code == 499
    assert unrelated.req.finished_reason is None
    assert AbortReq(rid="b").matches("b2")
    assert AbortReq(abort_all=True).matches("other")


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [False, True])
async def test_non_streaming_openai_cancellation_preserves_499(chat):
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion

    manager = TokenizerManager.__new__(TokenizerManager)
    manager.rid_to_state = {}
    manager._lora_draining_requests = {}
    state = SimpleNamespace(obj=SimpleNamespace(rid="cancelled"), lifecycle_id=object())

    async def response(*args):
        finish = {"type": "abort", "status_code": 499, "message": "cancelled"}
        yield await manager._handle_abort_finish_reason({"meta_info": {"finish_reason": finish}}, state, False)

    manager.generate_request = response
    handler = OpenAIServingChat if chat else OpenAIServingCompletion
    serving = handler.__new__(handler)
    serving.tokenizer_manager = manager
    serving._encoding_adapter = serving._doc_splitter = None
    result = await serving._handle_non_streaming_request(state.obj, SimpleNamespace(stream=False), None)
    assert result.status_code == 499
    assert json.loads(result.body)["code"] == 499


@pytest.mark.parametrize("pp", [True, False])
def test_decode_staging_failure_precedes_tokenizer_abort(pp):
    import torch
    from sglang.srt.disaggregation.common.staging_handler import DecodeStagingContext, DecodeStagingHandler

    item = _item(7, "abc")
    receiver = item.kv_receiver
    receiver.require_staging = True
    receiver.chunk_staging_infos = []
    receiver.kv_mgr._staging_ctx = DecodeStagingContext()
    queue = _queue([item], False, None, pp)
    queue.enable_staging = True
    buffers = {"page_size": 16, "k_buffers": [SimpleNamespace(device=torch.device("cpu:0"))]}
    handler = queue.staging_handler = DecodeStagingHandler(
        receiver.kv_mgr, Mock(_scatter_stream=None), buffers, 1, 1, 0, queue.scheduler
    )
    # Misalignment is known before PP consensus. A missing scatter only
    # surfaces when the transfer queue polls after all ranks report success.
    item.req.kv = SimpleNamespace(cache_protected_len=1 if pp else 0)
    handler.register_decode_req(7, item)
    if not pp:
        handler.completion_timeout = 0
        receiver.chunk_staging_infos = [(1,)]
        handler.submit_last_scatter_async(7)
        receiver.kv_mgr.update_status(7, KVPoll.Success)
    queue._abort_receiving(AbortReq(rid="abc", from_tokenizer=True))
    with patch.object(dist, "get_world_size", return_value=1):
        verdict = None
        if pp:
            queue.scheduler.pp_group = SimpleNamespace(is_first_rank=True)
            verdict = queue.scheduler._pp_pd_get_decode_transferred_ids()
            assert verdict["abc"] is True
        queue.move_transferred_with_outcomes(queue.scheduler.waiting_queue, verdict)
    assert handler.is_failed(item)
    assert item.req.finished_reason.status_code == 500


def test_pp_timeout_precedes_candidate_filter(monkeypatch):
    item = _item(7, "expired")
    item.req.time_stats.decode_transfer_queue_entry_time = 1
    monkeypatch.setenv("SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT", "0")
    queue = _queue([item], False, None, pp=True)
    with patch.object(dist, "get_world_size", return_value=1):
        _, outcomes = queue.move_transferred_with_outcomes(queue.scheduler.waiting_queue, {})
        assert not outcomes and item.req.finished_reason is None
        assert item.kv_receiver.poll() == KVPoll.Failed
        queue.move_transferred_with_outcomes(queue.scheduler.waiting_queue, {"expired": True})
    assert item.req.finished_reason.status_code == 500


def _run_consensus(rank, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=90))
    try:
        stage_group = dist.new_group([0])
        other_group = dist.new_group([1])
        # A remote failure may be reduced by TP or by CP after TP.
        local = stage_group if rank == 0 else other_group
        for tp, cp in ((local, dist.group.WORLD), (dist.group.WORLD, local)):
            for name in ("controlled", "unknown", "real"):
                item = _item(12, name)
                req = item.req
                sender = MooncakeKVSender.__new__(MooncakeKVSender)
                sender.kv_mgr = item.kv_receiver.kv_mgr
                sender.bootstrap_room, sender.conclude_state, sender.trace_ctx = 12, None, Mock()
                req.disagg_kv_sender = sender
                scheduler = Mock(metrics_reporter=SimpleNamespace(enable_metrics=False))
                scheduler.attn_tp_cpu_group, scheduler.attn_cp_cpu_group = tp, cp
                if not rank:
                    _abort_sender(req, AbortReq(rid=name, from_tokenizer=True))
                elif name != "controlled":
                    if name == "real":
                        sender.kv_mgr.record_failure(12, "link down")
                    sender.kv_mgr.update_status(12, KVPoll.Failed)
                poll = sender.kv_mgr.request_status[12]
                with patch(
                    "sglang.srt.disaggregation.prefill.get_parallel",
                    return_value=SimpleNamespace(pp_size=1, tp_rank=rank),
                ):
                    SchedulerDisaggregationPrefillMixin.handle_bootstrap_failure(scheduler, req, poll)
                assert req.finished_reason.status_code == (499 if name == "controlled" else 500)
        for pp in (False, True):
            group = (stage_group if rank == 0 else other_group) if pp else dist.group.WORLD
            for handshake in (False, True):
                items = [_item(i + 1, rid) for i, rid in enumerate(("cancelled", "timeout", "unknown"))]
                for item in items:
                    mgr = item.kv_receiver.kv_mgr
                    room, rid = item.req.bootstrap_room, item.req.rid
                    if rank and rid == "unknown":
                        mgr.update_status(room, KVPoll.Failed)
                    else:
                        item.abort_kv(AbortReq(rid=rid, from_tokenizer=True))
                        if rank and rid == "timeout":
                            mgr.record_failure(room, "timed out")
                if not pp:
                    # This rank has no local failure. Only the other TP rank's
                    # exact control and this round's active poll permit 499.
                    items.append(_item(4, "active"))
                    if not rank:
                        items[-1].abort_kv(AbortReq(rid="active", from_tokenizer=True))
                q = _queue(items, handshake, group, pp)
                scheduler = q.scheduler
                verdict = None
                if pp:
                    scheduler.pp_group = SimpleNamespace(is_first_rank=rank == 0)
                    prev = [None]
                    if rank:
                        dist.recv_object_list(prev, src=0)
                        scheduler._pp_recv_pyobj_from_prev_stage = lambda: prev[0]
                    stage = (
                        scheduler._pp_pd_get_prealloc_ids()
                        if handshake
                        else scheduler._pp_pd_get_decode_transferred_ids()
                    )
                    if not rank:
                        dist.send_object_list([stage], dst=1)
                    result = [stage]
                    dist.broadcast_object_list(result, src=1)
                    verdict = result[0]
                if handshake:
                    q._update_handshake_waiters(None, *(verdict or (None, None)))
                else:
                    q.move_transferred_with_outcomes(scheduler.waiting_queue, verdict)
                codes = [item.req.finished_reason.status_code for item in items]
                assert codes == ([499, 500, 500] if pp else [499, 500, 500, 499]), (rank, pp, handshake, codes)

        # Only one TP rank has seen the peer's cancellation. The other must
        # notify prefill and hold the host buffer without inventing a failure.
        for transport_error in (False, True):
            item = _item(7, "host")
            item.host_staged = True
            receiver = item.kv_receiver
            receiver.abort_notified = False
            receiver.bootstrap_infos = [{}]
            receiver._send_abort_notification = Mock()
            if rank == 0:
                _apply_status(receiver.kv_mgr, KVPeerTokenizerAbort("host"))
            elif transport_error:
                receiver.kv_mgr.record_failure(7, "link down")
                receiver.kv_mgr.update_status(7, KVPoll.Failed)
            queue = _queue([item], False, dist.group.WORLD)
            queue.enable_host_receive = True
            queue.deferred_kv_release_timeout = 60
            queue._deferred_releases = IndexedReqList(ListKind.PD_RELEASING, req_of=lambda entry: entry[0].req)
            queue.scheduler.metrics_reporter.enable_metrics = True
            queue.scheduler.metrics_collector = Mock()
            queue.move_transferred_with_outcomes(queue.scheduler.waiting_queue)
            assert item.req.finished_reason.status_code == (500 if transport_error else 499)
            assert queue.scheduler.metrics_collector.increment_transfer_failed_reqs.call_count == int(transport_error)
            receiver._send_abort_notification.assert_called_once()
            assert queue.num_pending_deferred_releases() == 1
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_cross_rank_failure_consensus(tmp_path):
    mp.spawn(_run_consensus, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
