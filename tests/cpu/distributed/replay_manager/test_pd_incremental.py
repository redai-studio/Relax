# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU contracts for native P-result dispatch; only SGLang/GPU and body I/O are
isolated."""

import sys
from threading import Event
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from relax.distributed.replay_manager.backend import sglang
from relax.distributed.replay_manager.backend.pd_sglang import PDManifest
from relax.distributed.replay_manager.config import ReplayConfig
from relax.distributed.replay_manager.core import ReplayInventory, ReplayManager
from relax.distributed.replay_manager.ref_data import token_digest
from relax.distributed.replay_manager.storage import TQReplayStorage
from tests.cpu.distributed.replay_manager.test_reference import MemoryBody


def pd_scheduler(
    monkeypatch, *, layout="component", prompt=13, start=0, owner=True, chunk_rows=4, cached_prefix=0, **settings
):
    config = ReplayConfig(delivery="reference", run_id="a", chunk_rows=chunk_rows, **settings)
    body = MemoryBody()
    inventory = ReplayInventory(config, body.delete)
    store = TQReplayStorage(config, inventory=inventory)
    store._backend = body
    manager = ReplayManager(config=config, store_factory=lambda: store)
    monkeypatch.setattr(sglang, "replay_data_manager", manager)
    monkeypatch.delenv("RELAX_REPLAY_ENGINE_PUBLISHER", raising=False)
    parallel = SimpleNamespace(tp_rank=4 if owner else 5, attn_tp_rank=0 if owner else 1, attn_cp_rank=0, pp_rank=0)
    runtime = ModuleType("sglang.srt.runtime_context")
    runtime.get_parallel = lambda: parallel
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)

    class Req(SimpleNamespace):
        def finished(self):
            return self.finished_reason is not None

        def reset_for_retract(self):
            self.retraction_count += 1
            self.is_retracted = True

        def set_finish_with_abort(self):
            self.finished_reason = SimpleNamespace()

    class Collector:
        def maybe_collect_routed_experts(self, req):
            raise AssertionError("The native collector must not replace reference publication")

        _maybe_collect_routed_experts = maybe_collect_routed_experts

        def process_batch_result_prefill(self, batch, result):
            pass

        process_batch_result_decode = process_batch_result_prefill

    class Scheduler(Collector):
        max_running_requests = 4

        def process_batch_result_disagg_prefill(self, batch, result):
            # External GPU boundary: the real method also finalizes the completed
            # capture before native bookkeeping. No publication is implemented here.
            result.copy_done.synchronize()
            if result.routed_experts_output is not None:
                result.routed_experts_output.finalize()
                result.routed_experts_output = None
            self.native_results += 1
            if self.fail_result:
                raise RuntimeError("native P result failed")
            return self.native_results

        def abort_request(self, notice):
            self.waiting_queue.clear()

        def stream_output(self, reqs, return_logprob, skip_req=None):
            self.emitted.extend(req for req in reqs if req is not skip_req)

        def process_input_requests(self, reqs):
            pass

        def maybe_sleep_on_idle(self):
            pass

    class Processor(Collector):
        def __init__(self, scheduler):
            self.scheduler = scheduler

        def __getattr__(self, name):
            return getattr(self.scheduler, name)

    class Capturer:
        def on_forward_end(self, *args, **kwargs):
            return "capture"

    values = torch.full((prompt + 7, 2, 2), -999, dtype=torch.int32)
    expected = (np.arange(prompt * 4).reshape(prompt, 2, 2) + 3).astype(np.int32) % 256
    slots = np.random.default_rng(7).permutation(prompt + 7)[:prompt]
    capturer = SimpleNamespace(host_cache=SimpleNamespace(buffer=values))
    values[slots[:cached_prefix]] = torch.from_numpy(expected[:cached_prefix])
    module = ModuleType("sglang.srt.managers.scheduler")
    module.Scheduler = Scheduler
    module.get_global_experts_capturer = lambda: capturer
    monkeypatch.setitem(sys.modules, module.__name__, module)
    contract = module
    if layout == "component":
        contract = ModuleType("sglang.srt.managers.scheduler_components.batch_result_processor")
        contract.SchedulerBatchResultProcessor = Processor
        contract.get_global_experts_capturer = lambda: capturer
        monkeypatch.setitem(sys.modules, contract.__name__, contract)
    monkeypatch.setattr(
        sglang,
        "_scheduler_contract",
        lambda: (
            contract.__name__,
            "SchedulerBatchResultProcessor" if layout == "component" else "Scheduler",
            "_" if layout == "component" else "",
        ),
    )
    schedule_batch = ModuleType("sglang.srt.managers.schedule_batch")
    schedule_batch.Req = Req
    monkeypatch.setitem(sys.modules, schedule_batch.__name__, schedule_batch)
    capture_module = ModuleType("sglang.srt.state_capturer.routed_experts")
    capture_module.RoutedExpertsCapturer = Capturer
    monkeypatch.setitem(sys.modules, capture_module.__name__, capture_module)
    sglang.install_scheduler_patch(manager, kinds=frozenset({"moe"}))
    # Reinstalling must preserve one publication per row.
    sglang.install_scheduler_patch(manager, kinds=frozenset({"moe"}))
    scheduler = Scheduler()
    scheduler.__dict__.update(parallel.__dict__)
    scheduler.disaggregation_mode = "prefill"
    scheduler.req_to_token_pool = SimpleNamespace(req_to_token=torch.tensor(slots).reshape(1, -1))
    scheduler.model_config = SimpleNamespace(hf_text_config=SimpleNamespace(num_experts=256))
    scheduler.native_results = 0
    scheduler.fail_result = False
    scheduler.emitted = []
    scheduler.waiting_queue = []
    scheduler.running_batch = SimpleNamespace(reqs=[])
    scheduler.batch_result_processor = Processor(scheduler) if layout == "component" else scheduler
    request = Req(
        **manager.register_producer({"moe"}).request_options(),
        origin_input_ids=list(range(10, 10 + prompt)),
        output_ids=[],
        req_pool_idx=0,
        routed_experts_start_len=start,
        finished_reason=None,
        is_retracted=False,
        retraction_count=0,
    )
    inventory.open_response_attempt(request.rid)
    computed = cached_prefix

    def advance(stop):
        nonlocal computed
        synced = False

        def synchronize():
            nonlocal synced
            synced = True

        def finalize():
            assert synced
            values[slots[computed:stop]] = torch.from_numpy(expected[computed:stop])

        batch = SimpleNamespace(
            reqs=[request], seq_lens_cpu=[stop], prefix_lens=[computed], extend_lens=[stop - computed]
        )
        result = SimpleNamespace(
            copy_done=SimpleNamespace(synchronize=synchronize),
            routed_experts_output=SimpleNamespace(finalize=finalize, out_cache_loc=torch.tensor(slots[computed:stop])),
        )
        count = scheduler.process_batch_result_disagg_prefill(batch, result)
        computed = stop
        return count

    def finish():
        request.output_ids.append(10 + prompt)
        collector = scheduler.batch_result_processor
        method = "_maybe_collect_routed_experts" if layout == "component" else "maybe_collect_routed_experts"
        getattr(collector, method)(request)
        return request._relax_replay_finish["moe"].result(timeout=5)

    return SimpleNamespace(
        manager=manager,
        store=store,
        inventory=inventory,
        body=body,
        scheduler=scheduler,
        req=request,
        values=values,
        slots=slots,
        expected=expected,
        advance=advance,
        finish=finish,
        capturer=capturer,
    )


@pytest.mark.parametrize("layout", ["legacy", "component"])
@pytest.mark.parametrize("prompt,start", [(13, 0), (13, 5), (1, 0), (13, 13)])
def test_pd_result_publishes_stable_chunks_before_kv_completion(monkeypatch, layout, prompt, start):
    state = pd_scheduler(monkeypatch, layout=layout, prompt=prompt, start=start)
    stops = sorted({min(prompt, start + 5), prompt})
    try:
        for index, stop in enumerate(stops, 1):
            assert state.advance(stop) == index
            stable = max(0, min(stop - 1, prompt - 1) - start) // 4 * 4
            publications = getattr(state.req, "_relax_replay_streams", {}).get("moe")
            if stable:
                assert publications is not None, "P result dispatch never started incremental replay publication"
                publication = publications.publications[start]
                for future in publication._futures:
                    future.result(timeout=5)
                assert sum(value.nbytes for value in state.body.blocks.values()) == stable * 2 * 2
                assert all(item["manifest"] is None for item in state.inventory.state["objects"].values())
                # Native KV rows can be reused after the snapshot. Sealing must
                # retain the original published bytes instead of rereading them.
                state.values[state.slots[start : start + stable]] = -999
        manifest = state.finish()
        assert isinstance(manifest, PDManifest)
        assert manifest.prompt == prompt and manifest.start == start and manifest.completion == 1
        assert sum(span.ref.rows for span in manifest.segments) == prompt - start
        for span in manifest.segments:
            assert span.ref.tokens == token_digest(
                [*state.req.origin_input_ids, *state.req.output_ids][span.start : span.stop + 1]
            )
        for layer in range(2):
            actual = np.empty((prompt - start, 2), dtype=np.int32)
            with state.store.reader([span.ref for span in manifest.segments]) as reader:
                for i, span in enumerate(manifest.segments):
                    rows = np.arange(span.ref.rows)
                    reader.read_into(i, layer, rows, actual, np.arange(span.start - start, span.stop - start))
            np.testing.assert_array_equal(actual, state.expected[start:prompt, layer])
        state.inventory.finish_response_attempt(state.req.rid)
        assert not state.body.blocks and not state.inventory.state["objects"]
    finally:
        state.store.close_run()
        if state.store._writer is not None:
            state.store._writer.close()


@pytest.mark.parametrize("failure", ["native-result", "retract", "abort"])
def test_pd_incremental_publication_reclaims_interrupted_chunks(monkeypatch, failure):
    state = pd_scheduler(monkeypatch)
    try:
        state.advance(5)
        assert state.inventory.state["objects"], "No intermediate publication to exercise cleanup"
        if failure == "native-result":
            state.scheduler.fail_result = True
            with pytest.raises(RuntimeError, match="native P result failed"):
                state.advance(9)
        elif failure == "retract":
            state.req.reset_for_retract()
        else:
            state.scheduler.waiting_queue = [state.req]
            state.scheduler.abort_request(SimpleNamespace(rid=state.req.rid, abort_all=False))
        assert not state.req._relax_replay_streams
        assert not state.body.blocks and not state.inventory.state["objects"]
        state.inventory.finish_response_attempt(state.req.rid)
    finally:
        state.store.close_run()
        if state.store._writer is not None:
            state.store._writer.close()


def test_pd_non_owner_preserves_native_results_without_publication(monkeypatch):
    state = pd_scheduler(monkeypatch, owner=False)
    try:
        assert state.advance(5) == 1
        assert not state.body.blocks and not state.inventory.state["objects"]
        assert not getattr(state.req, "_relax_replay_streams", {})
        state.inventory.finish_response_attempt(state.req.rid)
    finally:
        state.store.close_run()


def test_pd_incremental_result_does_not_wait_for_body_ack_within_budget(monkeypatch):
    state = pd_scheduler(monkeypatch, publication_bytes=128)
    entered, release = Event(), Event()
    write = state.body.write_many

    def paused_write(keys, values):
        entered.set()
        assert release.wait(timeout=5)
        write(keys, values)

    state.body.write_many = paused_write
    try:
        assert state.advance(5) == 1
        assert entered.wait(timeout=2), "P did not submit body writes until KV completion"
        assert not release.is_set() and not state.body.blocks
        assert state.store._writer.pending_bytes <= 128
        release.set()
        state.advance(13)
        state.finish()
        state.inventory.finish_response_attempt(state.req.rid)
        assert not state.body.blocks and not state.inventory.state["objects"]
    finally:
        release.set()
        state.store.close_run()
        if state.store._writer is not None:
            state.store._writer.close()


@pytest.mark.parametrize("cached_prefix,start", [(0, 0), (5, 5)])
def test_pd_incremental_reuses_async_cpu_slots_without_reading_gpu_mapping(monkeypatch, cached_prefix, start):
    state = pd_scheduler(monkeypatch, cached_prefix=cached_prefix, start=start)

    class ForbiddenMapping:
        def __getitem__(self, index):
            raise AssertionError("Incremental publication introduced a GPU slot-table read")

    state.scheduler.req_to_token_pool.req_to_token = ForbiddenMapping()
    try:
        state.advance(min(13, cached_prefix + 5))
        state.advance(13)
        manifest = state.finish()
        for layer in range(2):
            actual = np.empty((13 - start, 2), dtype=np.int32)
            with state.store.reader([span.ref for span in manifest.segments]) as reader:
                for i, span in enumerate(manifest.segments):
                    rows = np.arange(span.ref.rows)
                    reader.read_into(i, layer, rows, actual, np.arange(span.start - start, span.stop - start))
            np.testing.assert_array_equal(actual, state.expected[start:, layer])
        state.inventory.finish_response_attempt(state.req.rid)
        assert not state.body.blocks
    finally:
        state.store.close_run()
        if state.store._writer is not None:
            state.store._writer.close()


@pytest.mark.parametrize("missing", ["cached-prefix", "capture-api", "gpu-capture", "split-capture"])
def test_pd_incremental_missing_cpu_slots_keeps_terminal_fallback(monkeypatch, missing):
    state = pd_scheduler(monkeypatch, cached_prefix=5 if missing == "cached-prefix" else 0)
    original = state.scheduler.req_to_token_pool.req_to_token
    terminal = False

    class TerminalMapping:
        def __getitem__(self, index):
            assert terminal, "Missing CPU metadata caused an extra prefill GPU slot-table read"
            return original[index]

    state.scheduler.req_to_token_pool.req_to_token = TerminalMapping()
    try:
        if missing != "cached-prefix":
            # Older supported capture APIs can finalize host routes without
            # exposing the already-copied slot vector to the adapter.
            result = SimpleNamespace(
                copy_done=SimpleNamespace(synchronize=lambda: None),
                routed_experts_output=SimpleNamespace(
                    finalize=lambda: state.values.__setitem__(state.slots, torch.from_numpy(state.expected))
                ),
            )
            if missing == "gpu-capture":
                result.routed_experts_output.out_cache_loc = SimpleNamespace(device=SimpleNamespace(type="cuda"))
            elif missing == "split-capture":
                result.routed_experts_output.out_cache_loc = torch.tensor(state.slots[:2])
            batch = SimpleNamespace(reqs=[state.req], seq_lens_cpu=[13], prefix_lens=[0], extend_lens=[13])
            state.scheduler.process_batch_result_disagg_prefill(batch, result)
        else:
            state.advance(9)
            state.advance(13)
        assert not state.body.blocks and not state.inventory.state["objects"]
        terminal = True
        manifest = state.finish()
        for layer in range(2):
            actual = np.empty((13, 2), dtype=np.int32)
            with state.store.reader([span.ref for span in manifest.segments]) as reader:
                for i, span in enumerate(manifest.segments):
                    rows = np.arange(span.ref.rows)
                    reader.read_into(i, layer, rows, actual, np.arange(span.start, span.stop))
            np.testing.assert_array_equal(actual, state.expected[:, layer])
        state.inventory.finish_response_attempt(state.req.rid)
        assert not state.body.blocks
    finally:
        state.store.close_run()
        if state.store._writer is not None:
            state.store._writer.close()


def test_pd_incremental_splits_cpu_capture_slots_between_requests(monkeypatch):
    state = pd_scheduler(monkeypatch, prompt=9)
    remaining = np.array(sorted(set(range(len(state.values))) - set(state.slots)))[:5]
    second = type(state.req)(
        **{
            **vars(state.req),
            "rid": "second-p-request",
            "req_pool_idx": 1,
            "origin_input_ids": [30, 31, 32, 33, 34],
            "output_ids": [],
        }
    )
    state.inventory.open_response_attempt(second.rid)
    second_expected = (np.arange(20).reshape(5, 2, 2) + 101).astype(np.int32)
    state.scheduler.req_to_token_pool.req_to_token = torch.tensor(np.stack([state.slots, np.r_[remaining, [-1] * 4]]))

    def result(slots, finalize):
        return SimpleNamespace(
            copy_done=SimpleNamespace(synchronize=lambda: None),
            routed_experts_output=SimpleNamespace(out_cache_loc=torch.tensor(slots), finalize=finalize),
        )

    def first_capture():
        state.values[state.slots[:5]] = torch.from_numpy(state.expected[:5])
        state.values[remaining] = torch.from_numpy(second_expected)

    try:
        state.scheduler.process_batch_result_disagg_prefill(
            SimpleNamespace(reqs=[state.req, second], seq_lens_cpu=[5, 5], prefix_lens=[0, 0], extend_lens=[5, 5]),
            result(np.r_[state.slots[:5], remaining], first_capture),
        )
        for req in [state.req, second]:
            publication = req._relax_replay_streams["moe"].publications[0]
            assert publication.rows == 4
            for future in publication._futures:
                future.result(timeout=5)
        state.scheduler.process_batch_result_disagg_prefill(
            SimpleNamespace(reqs=[state.req], seq_lens_cpu=[9], prefix_lens=[5], extend_lens=[4]),
            result(
                state.slots[5:9],
                lambda: state.values.__setitem__(state.slots[5:9], torch.from_numpy(state.expected[5:9])),
            ),
        )
        first_manifest = state.finish()
        second.output_ids.append(35)
        state.scheduler.batch_result_processor._maybe_collect_routed_experts(second)
        second_manifest = second._relax_replay_finish["moe"].result(timeout=5)
        for req, manifest, expected in [
            (state.req, first_manifest, state.expected),
            (second, second_manifest, second_expected),
        ]:
            for layer in range(2):
                actual = np.empty((len(expected), 2), dtype=np.int32)
                with state.store.reader([span.ref for span in manifest.segments]) as reader:
                    for i, span in enumerate(manifest.segments):
                        rows = np.arange(span.ref.rows)
                        reader.read_into(i, layer, rows, actual, np.arange(span.start, span.stop))
                np.testing.assert_array_equal(actual, expected[:, layer])
            state.inventory.finish_response_attempt(req.rid)
        assert not state.body.blocks and not state.inventory.state["objects"]
    finally:
        state.store.close_run()
        if state.store._writer is not None:
            state.store._writer.close()
