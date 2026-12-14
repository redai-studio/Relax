# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the real P/D publisher and inventory with CPU capture/storage
boundaries."""

import asyncio
import sys
from copy import deepcopy
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from relax.distributed.replay_manager.backend import sglang
from relax.distributed.replay_manager.backend.pd_sglang import PDManifest
from relax.distributed.replay_manager.config import ReplayConfig
from relax.distributed.replay_manager.core import ReplayInventory, ReplayManager
from relax.distributed.replay_manager.ref_data import moe_route_spans, token_digest, validate_sample
from relax.distributed.replay_manager.storage import TQReplayStorage
from tests.cpu.distributed.replay_manager.test_reference import MemoryBody


@pytest.fixture
def pd_replay(monkeypatch, request):
    config = ReplayConfig(delivery="reference", run_id="a", chunk_rows=getattr(request, "param", 2))
    body = MemoryBody()
    inventory = ReplayInventory(config, body.delete)
    store = TQReplayStorage(config, inventory=inventory)
    store._backend = body
    manager = ReplayManager(config=config, store_factory=lambda: store)
    monkeypatch.setattr(sglang, "replay_data_manager", manager)
    for rank in (0, 1):
        inventory.register_engine_publisher(rank, f"engine-{rank}")

    def request(phase, rid, *, start=0, prompt=None, output=None, final=True, asynchronous=False):
        prompt = [10, 11, 12] if prompt is None else prompt
        output = ([13] if phase == "prefill" else [13, 14, 15, 16]) if output is None else output
        target = len(prompt) + len(output) - 1
        req = SimpleNamespace(
            rid=rid,
            origin_input_ids=prompt,
            output_ids=output,
            req_pool_idx=0,
            return_routed_experts=True,
            routed_experts_start_len=start,
        )
        # Poison rows not computed by this engine. Reading a D prompt row must fail codec validation.
        values = torch.full((max(target, len(prompt)), 2, 2), -999, dtype=torch.int32)
        begin, end = (0, len(prompt)) if phase == "prefill" else (len(prompt), max(len(prompt), target))
        rows = torch.arange(begin, end, dtype=torch.int32).reshape(-1, 1, 1)
        values[begin:end] = (rows + torch.tensor([[0, 10], [20, 30]], dtype=torch.int32)) % 256
        processor = SimpleNamespace(
            disaggregation_mode=phase,
            req_to_token_pool=SimpleNamespace(req_to_token=torch.arange(len(values)).reshape(1, -1)),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(num_experts=256)),
        )
        capturer = SimpleNamespace(host_cache=SimpleNamespace(buffer=values))
        result = sglang._advance_publication(
            processor,
            req,
            target,
            {"moe": lambda: capturer},
            final=final,
            asynchronous=asynchronous,
            engine_publisher=(0, "engine-0") if phase == "prefill" else (1, "engine-1"),
        )
        return req, result.get("moe")

    state = SimpleNamespace(manager=manager, store=store, inventory=inventory, body=body, request=request)
    try:
        yield state
    finally:
        store.close_run()
        if store._writer is not None:
            store._writer.close()


def combined(p, d):
    """A fake HTTP peer supplies only its wire contract, never production merge
    logic."""
    result = deepcopy(d)
    data = result["replay_pd"]
    data["phase"] = "merged"
    prefix = p["replay_pd"]["segments"]
    data["segments"] = (
        [s for s in prefix if s["stop"] < data["prompt_tokens"]] if not data["completion_tokens"] else prefix
    ) + data["segments"]
    return result


@pytest.mark.parametrize("completion,start,prompt", [(4, 0, 3), (4, 1, 3), (4, 3, 3), (1, 0, 3), (0, 0, 3), (1, 0, 1)])
async def test_pd_publishes_only_owned_rows_and_hands_off_all_records(pd_replay, completion, start, prompt):
    state = pd_replay
    producer = state.manager.register_producer({"moe"})
    payload = {**producer.request_options(), "routed_experts_start_len": start}
    prompt_ids = list(range(10, 10 + prompt))
    output = list(range(10 + prompt, 10 + prompt + completion))
    all_p = []

    async def send(*args, **kwargs):
        _, p = state.request("prefill", payload["rid"], prompt=prompt_ids, output=[10 + prompt], start=start)
        _, d = state.request("decode", payload["rid"], prompt=prompt_ids, output=output, start=start)
        all_p.extend(sglang.SGLangProducer.response_refs({"routed_experts": p}))
        return {"meta_info": {"routed_experts": combined(p, d)}}

    result = await sglang.post_generation_request(
        state.manager, send, "/generate", payload, headers=None, fail_fast_no_workers=False
    )
    meta = result["meta_info"]
    refs = producer.response_refs(meta)
    assert len(refs) <= 3
    await producer.adopt_response(refs, "session")
    tokens = (prompt_ids + output)[start:]
    manifest = producer.accept_route_refs(meta, SimpleNamespace(), tokens)
    validate_sample(manifest, tokens)
    spans = moe_route_spans(manifest["moe"])
    for layer in range(2):
        actual = np.empty((len(tokens) - 1, 2), dtype=np.int64)
        with state.store.reader([s.ref for s in spans]) as reader:
            for index, span in enumerate(spans):
                reader.read_into(index, layer, np.arange(span.ref.rows), actual, np.arange(span.start, span.stop))
        rows = np.arange(start, prompt + completion - 1)
        np.testing.assert_array_equal(actual, np.stack([rows + 20 * layer, rows + 20 * layer + 10], axis=1))
    if completion == 0:
        assert all_p[-1].record not in state.inventory.snapshot()["objects"]
    assert not state.inventory._response_attempts
    state.store.discard(refs)
    assert not state.body.blocks and not state.inventory.snapshot()["objects"]


async def test_pd_normalized_training_tokens_preserve_each_capture_identity(pd_replay):
    state = pd_replay
    rid = sglang.AGENTIC_R3_REQUEST_PREFIX + "normalize"
    state.inventory.open_response_attempt(rid)
    _, p = state.request("prefill", rid)
    _, d = state.request("decode", rid)
    meta = {"routed_experts": combined(p, d)}
    captured, trained = [10, 11, 12, 13, 14, 15, 16], [20, 21, 22, 23, 24, 25, 26]
    producer = state.manager.register_producer({"moe"})
    with producer.response_route_spans(
        meta, SimpleNamespace(num_layers=2, moe_router_topk=2), trained, captured, 0, required=True
    ) as spans:
        assert len(spans) == 3
        for span in spans:
            assert span.ref.tokens == token_digest(captured[span.start : span.stop + 1])
            assert span.training_tokens == token_digest(trained[span.start : span.stop + 1])
    state.inventory.finish_response_attempt(rid)
    assert not state.body.blocks


@pytest.mark.parametrize(
    "delivery",
    ["cancel-before-seal", "cancel-after-prefill", "cancel-after-both", "cancel-after-accept", "response-lost"],
)
async def test_pd_cancel_fences_late_engines_and_reclaims_both_sides(pd_replay, monkeypatch, delivery):
    import httpx

    state = pd_replay
    payload = state.manager.register_producer({"moe"}).request_options()
    rid = payload["rid"]
    entered = asyncio.Event()

    async def send(*args, **kwargs):
        p = d = None
        if delivery != "cancel-before-seal":
            _, p = state.request("prefill", rid)
        if delivery in {"cancel-after-both", "cancel-after-accept", "response-lost"}:
            _, d = state.request("decode", rid)
        entered.set()
        if delivery == "response-lost":
            raise httpx.ReadError("lost combined response")
        if delivery == "cancel-after-accept":
            return {"meta_info": {"routed_experts": combined(p, d)}}
        await asyncio.Event().wait()

    invoke = state.store.invoke_async

    async def cancel_after_accept(method, *args, **kwargs):
        result = await invoke(method, *args, **kwargs)
        if method == "finish_response_attempt" and len(args) == 2:
            raise asyncio.CancelledError
        return result

    if delivery == "cancel-after-accept":
        monkeypatch.setattr(state.store, "invoke_async", cancel_after_accept)
    task = asyncio.create_task(
        sglang.post_generation_request(
            state.manager, send, "/generate", payload, headers=None, fail_fast_no_workers=False
        )
    )
    await asyncio.wait_for(entered.wait(), 5)
    if delivery.startswith("cancel-") and delivery != "cancel-after-accept":
        task.cancel()
    with pytest.raises(httpx.ReadError if delivery == "response-lost" else asyncio.CancelledError):
        await task
    assert not state.inventory._response_attempts
    assert not state.body.blocks and not state.inventory.snapshot()["objects"]
    # The cancelled HTTP receiver is gone while either engine may still seal its body.
    state.request("prefill", rid)
    state.request("decode", rid)
    assert not state.body.blocks and not state.inventory.snapshot()["objects"]


@pytest.mark.parametrize("forged_rid", [False, True])
async def test_pd_rejects_foreign_records_without_reclaiming_their_owner(pd_replay, forged_rid):
    state = pd_replay
    producer = state.manager.register_producer({"moe"})
    own, foreign = producer.request_options(), producer.request_options()
    state.inventory.open_response_attempt(foreign["rid"])
    _, p = state.request("prefill", foreign["rid"])
    _, d = state.request("decode", foreign["rid"])
    wire = combined(p, d)
    if forged_rid:
        wire["replay_pd"]["rid"] = own["rid"]
    records = set(state.inventory.snapshot()["objects"])

    async def send(*args, **kwargs):
        state.request("prefill", own["rid"])
        return {"meta_info": {"routed_experts": wire}}

    with pytest.raises(ValueError, match="different request|not owned"):
        await sglang.post_generation_request(
            state.manager, send, "/generate", own, headers=None, fail_fast_no_workers=False
        )
    assert set(state.inventory.snapshot()["objects"]) == records
    assert set(state.inventory._response_attempts) == {foreign["rid"]}
    state.inventory.finish_response_attempt(foreign["rid"])
    assert not state.body.blocks


@pytest.mark.parametrize(
    "queue_name",
    [
        "disagg_prefill_bootstrap_queue",
        "disagg_prefill_inflight_queue",
        "disagg_decode_prealloc_queue",
        "disagg_decode_transfer_queue",
        "retracted_queue",
    ],
)
def test_pd_queue_abort_drains_unsealed_publications(pd_replay, monkeypatch, queue_name):
    state = pd_replay
    rid = sglang.AGENTIC_R3_REQUEST_PREFIX + "abort"
    state.inventory.open_response_attempt(rid)
    phase = "prefill" if "prefill" in queue_name else "decode"
    req, _ = state.request(phase, rid, final=False)
    req.finished = lambda: False

    class Scheduler:
        def abort_request(self, notice):
            self.waiting_queue.clear()

    module = ModuleType("sglang.srt.managers.scheduler")
    module.Scheduler = Scheduler
    monkeypatch.setitem(sys.modules, module.__name__, module)
    scheduler = Scheduler()
    scheduler.waiting_queue = []
    if queue_name == "disagg_prefill_inflight_queue":
        scheduler.disagg_prefill_inflight_queue = [req]
    elif queue_name == "retracted_queue":
        scheduler.disagg_decode_prealloc_queue = SimpleNamespace(queue=[], retracted_queue=[req])
    else:
        setattr(
            scheduler, queue_name, SimpleNamespace(queue=[req if phase == "prefill" else SimpleNamespace(req=req)])
        )
    assert state.inventory.snapshot()["objects"]
    sglang._install_abort_patch()
    scheduler.abort_request(SimpleNamespace(rid=rid, abort_all=False))
    assert not req._relax_replay_streams
    assert not state.body.blocks and not state.inventory.snapshot()["objects"]
    state.inventory.finish_response_attempt(rid)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize(
    "tp,attn_tp,attn_cp,pp,owns", [(2, 0, 0, 0, True), (3, 1, 0, 0, False), (0, 0, 1, 0, False), (0, 0, 0, 1, False)]
)
def test_pd_scheduler_publishes_once_per_attention_dp_replica(
    pd_replay, monkeypatch, phase, tp, attn_tp, attn_cp, pp, owns
):
    import json

    state = pd_replay
    parallel = SimpleNamespace(tp_rank=tp, attn_tp_rank=attn_tp, attn_cp_rank=attn_cp, pp_rank=pp)
    runtime = ModuleType("sglang.srt.runtime_context")
    runtime.get_parallel = lambda: parallel
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)

    class Req(SimpleNamespace):
        def finished(self):
            return True

        def reset_for_retract(self):
            pass

        def set_finish_with_abort(self):
            pass

    class Scheduler:
        def _maybe_collect_routed_experts(self, req):
            raise AssertionError("P/D reference requests must not fall back to inline capture")

        def process_batch_result_prefill(self, batch, result):
            pass

        process_batch_result_decode = process_batch_result_prefill

        def abort_request(self, notice):
            pass

        def stream_output(self, reqs, return_logprob, skip_req=None):
            pass

        def process_input_requests(self, reqs):
            pass

        def maybe_sleep_on_idle(self):
            pass

    class Capturer:
        def on_forward_end(self, *args, **kwargs):
            return "snapshot"

    values = torch.arange(24, dtype=torch.int32).reshape(6, 2, 2)
    module = ModuleType("sglang.srt.managers.scheduler")
    module.Scheduler = Scheduler
    module.get_global_experts_capturer = lambda: SimpleNamespace(host_cache=SimpleNamespace(buffer=values))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    schedule_batch = ModuleType("sglang.srt.managers.schedule_batch")
    schedule_batch.Req = Req
    monkeypatch.setitem(sys.modules, schedule_batch.__name__, schedule_batch)
    capture_module = ModuleType("sglang.srt.state_capturer.routed_experts")
    capture_module.RoutedExpertsCapturer = Capturer
    monkeypatch.setitem(sys.modules, capture_module.__name__, capture_module)
    monkeypatch.setattr(sglang, "_scheduler_contract", lambda: (module.__name__, "Scheduler", "_"))
    rank = 0 if phase == "prefill" else 1
    monkeypatch.setenv("RELAX_REPLAY_ENGINE_PUBLISHER", json.dumps([rank, f"engine-{rank}"]))
    sglang.install_scheduler_patch(state.manager, kinds=frozenset({"moe"}))
    rid = sglang.ROUTE_ATTEMPT_PREFIX + "dp1"
    state.inventory.open_response_attempt(rid)
    req = Req(
        rid=rid,
        origin_input_ids=[10, 11, 12],
        output_ids=[13] if phase == "prefill" else [13, 14, 15, 16],
        req_pool_idx=0,
        return_routed_experts=True,
        routed_experts_start_len=1,
    )
    processor = Scheduler()
    processor.disaggregation_mode = SimpleNamespace(value=phase)
    processor.req_to_token_pool = SimpleNamespace(req_to_token=torch.arange(6).reshape(1, -1))
    processor._maybe_collect_routed_experts(req)
    assert Capturer().on_forward_end() == ("snapshot" if owns else None)
    if owns:
        result = req._relax_replay_finish["moe"].result(timeout=5).to_dict()
        manifest = PDManifest.from_dict(result)
        assert manifest.phase == phase
        assert all(span.start >= (1 if phase == "prefill" else 3) for span in manifest.segments)
        assert state.inventory.snapshot()["objects"]
    else:
        assert req.routed_experts is None
        assert not state.inventory.snapshot()["objects"]
    state.inventory.finish_response_attempt(rid)
    assert not state.body.blocks


async def test_pd_abort_waits_for_inflight_body_writes(pd_replay, monkeypatch):
    from threading import Event

    state = pd_replay
    started, release = Event(), Event()
    write = state.body.write_many

    def blocked_write(keys, values):
        started.set()
        assert release.wait(timeout=10)
        write(keys, values)

    monkeypatch.setattr(state.body, "write_many", blocked_write)
    rid = sglang.AGENTIC_R3_REQUEST_PREFIX + "blocked-writer"
    state.inventory.open_response_attempt(rid)
    req, future = state.request("prefill", rid, asynchronous=True)
    assert await asyncio.to_thread(started.wait, 5)
    assert not future.done()
    state.inventory.finish_response_attempt(rid)
    abort = asyncio.create_task(asyncio.to_thread(sglang._abort_request_publication, req))
    try:
        await asyncio.sleep(0.02)
        assert not abort.done()
    finally:
        release.set()
    await asyncio.wait_for(abort, 5)
    assert future.done()
    assert not state.body.blocks and not state.inventory.snapshot()["objects"]


async def test_agentic_resume_adopts_and_merges_every_pd_segment(pd_replay, monkeypatch):
    from relax.agentic.session.replay import ReplayHoldings
    from relax.agentic.session.state import InflightRequest
    from relax.distributed import replay_manager
    from relax.distributed.replay_manager.ref_data import moe_route_manifest

    state = pd_replay
    monkeypatch.setattr(replay_manager, "replay_data_manager", state.manager)
    args = SimpleNamespace(use_rollout_routing_replay=True, num_layers=2, moe_router_topk=2)
    holdings = ReplayHoldings()
    ir = InflightRequest(
        request_id="session-ir",
        parent_state_hash="",
        rollout_id=0,
        kind="generate",
        abort_count=0,
        waiter=asyncio.get_running_loop().create_future(),
        wall_started_at=0,
        history_train_token_prefix=[10, 11, 12],
        history_rollout_token_prefix=[10, 11, 12],
    )
    for turn, prompt, output in ((0, [10, 11, 12], [13, 14, 15, 16]), (1, list(range(10, 17)), [17, 18])):
        rid = sglang.AGENTIC_R3_REQUEST_PREFIX + f"resume-{turn}"
        state.inventory.open_response_attempt(rid)
        start = ir.referenced_route_rows
        _, p = state.request("prefill", rid, prompt=prompt, output=[output[0]], start=start)
        _, d = state.request("decode", rid, prompt=prompt, output=output, start=start)
        meta = {"routed_experts": combined(p, d)}
        producer = state.manager.register_producer({"moe"})
        refs = producer.response_refs(meta)
        state.inventory.validate_response_attempt(rid, refs)
        state.inventory.finish_response_attempt(rid, [ref.record for ref in refs])
        assert await holdings.adopt_response(args, "session", meta, lambda: True, cleanup_timeout=5)
        ir.pending_token_delta.extend(output)
        holdings.apply_response(
            args, ir, SimpleNamespace(meta_info=meta, new_tokens=output, raw_output_ids=output, finish_type="length")
        )
        tokens = ir.history_train_token_prefix + ir.pending_token_delta
        validate_sample({"moe": moe_route_manifest(ir.pending_routed_experts, tokens)}, tokens)
        assert len(ir.pending_routed_experts) == (3 if turn == 0 else 5)
        assert set(holdings.refs) == {span.ref.record for span in ir.pending_routed_experts}
    await holdings.discard()
    assert not state.inventory.snapshot()["objects"] and not state.body.blocks
