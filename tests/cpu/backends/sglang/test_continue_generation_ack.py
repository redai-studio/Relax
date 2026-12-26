# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
import torch.distributed as dist

from relax.distributed.checkpoint_service.backends import device_direct


def _require_v1_continue_ack():
    io_struct = pytest.importorskip("sglang.srt.managers.io_struct")
    if not hasattr(io_struct, "ContinueGenerationReqOutput"):
        pytest.skip("Requires SGLang v1.0.0 ContinueGenerationReqOutput patch")
    return io_struct


def _make_scheduler(pause_state, finalize_fn, *, tp_cpu_group=None, dp_tp_cpu_group=None, rust_server=None):
    from sglang.srt.managers.scheduler import Scheduler

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.weight_updater = SimpleNamespace(
        finalize_pending_bf16_weights=finalize_fn,
        clear_mm_embedding_cache_after_update=Mock(),
    )
    scheduler.disaggregation_mode = None
    scheduler.disagg_decode_prealloc_queue = None
    scheduler.pause_state = pause_state
    scheduler.tp_cpu_group = tp_cpu_group
    scheduler.dp_tp_cpu_group = dp_tp_cpu_group
    scheduler.rust_server = rust_server
    return scheduler


def test_scheduler_continue_generation_opt_in_ack_and_native_passthrough():
    io_struct = _require_v1_continue_ack()
    from sglang.srt.managers.scheduler_components.pause_state import PauseState

    pause_state = PauseState()
    pause_state.pause()
    attempts = {"n": 0}

    def flaky_finalize():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise AssertionError

    sched = _make_scheduler(pause_state, flaky_finalize)
    sync_req = io_struct.ContinueGenerationReqInput(torch_empty_cache=False, wait_for_completion=True, pause_seq=7)

    # Empty-message exception must still fail and keep scheduler paused.
    first = sched.continue_generation(sync_req)
    assert first.success is False
    assert "AssertionError" in first.message
    assert first.pause_seq == 7
    assert pause_state.paused is True

    second = sched.continue_generation(sync_req)
    assert second.success is True
    assert second.pause_seq == 7
    assert pause_state.paused is False

    # Native default (wait_for_completion=False) returns None and preserves upstream behavior.
    pause_state.pause()
    native_req = io_struct.ContinueGenerationReqInput(torch_empty_cache=False)
    assert sched.continue_generation(native_req) is None
    assert pause_state.paused is False

    # wait_for_completion=True rejects unsupported pp_size > 1 without resuming.
    pause_state.pause()
    sched.pp_group = SimpleNamespace(world_size=2)
    pp_out = sched.continue_generation(sync_req)
    assert pp_out.success is False
    assert "pp_size == 1" in pp_out.message
    assert pause_state.paused is True


def test_scheduler_continue_generation_uses_full_tp_cpu_group(monkeypatch):
    io_struct = _require_v1_continue_ack()
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.managers.scheduler_components.pause_state import PauseState

    pause_state = PauseState()
    pause_state.pause()
    full_tp_group = object()
    sub_dp_tp_group = object()
    prealloc_queue = SimpleNamespace(enqueue_held_rebootstrap=Mock())
    sched = _make_scheduler(pause_state, lambda: None, tp_cpu_group=full_tp_group, dp_tp_cpu_group=sub_dp_tp_group)
    sched.disaggregation_mode = DisaggregationMode.DECODE
    sched.disagg_decode_prealloc_queue = prealloc_queue

    used_groups = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)

    peer_err = ["rank1 finalize failed"]

    def fake_all_gather(out, local_err, group=None):
        used_groups.append(group)
        out[0] = local_err
        out[1] = peer_err[0]

    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather)
    out = sched.continue_generation(
        io_struct.ContinueGenerationReqInput(torch_empty_cache=False, wait_for_completion=True)
    )
    assert used_groups == [full_tp_group]
    assert out.success is False
    assert "rank1 finalize failed" in out.message
    assert pause_state.paused is True
    prealloc_queue.enqueue_held_rebootstrap.assert_not_called()

    peer_err[0] = None
    ok = sched.continue_generation(
        io_struct.ContinueGenerationReqInput(torch_empty_cache=False, wait_for_completion=True)
    )
    assert ok.success is True
    assert pause_state.paused is False
    prealloc_queue.enqueue_held_rebootstrap.assert_called_once()


@pytest.mark.parametrize("multi_tokenizer", [False, True])
def test_tokenizer_manager_opt_in_continue_waits_for_ack_and_guards_stale_pause(multi_tokenizer):
    io_struct = _require_v1_continue_ack()
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    events = []
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.server_args = SimpleNamespace(pp_size=1, dp_size=1, attn_dp_size=1)
    tm.tokenizer_ipc_name = "ipc://worker-0" if multi_tokenizer else None
    tm.is_pause = True
    tm.is_pause_cond = asyncio.Condition()
    tm.auto_create_handle_loop = Mock()

    async def fake_comm(obj):
        events.append(("scheduler_ack", tm.is_pause))
        return [io_struct.ContinueGenerationReqOutput(success=True, pause_seq=3)]

    async def fake_router(_obj):
        raise AssertionError("opt-in continue_generation must not call _pause_continue_through_router")

    tm.continue_generation_communicator = fake_comm
    tm._pause_continue_through_router = fake_router

    sync_req = io_struct.ContinueGenerationReqInput(torch_empty_cache=False, wait_for_completion=True)
    asyncio.run(tm.continue_generation(sync_req))
    assert events[0] == ("scheduler_ack", True)
    if multi_tokenizer:
        # In multi-tokenizer mode, MultiTokenizerRouter broadcasts unpause directly on ACK.
        assert tm.is_pause is True
    else:
        assert tm.is_pause is False

    # Scheduler failure must raise and leave tokenizer paused without router unpause.
    tm.is_pause = True
    events.clear()
    tm.continue_generation_communicator = AsyncMock(
        return_value=[io_struct.ContinueGenerationReqOutput(success=False, message="tp1 failed")]
    )
    with pytest.raises(RuntimeError, match="tp1 failed"):
        asyncio.run(tm.continue_generation(sync_req))
    assert tm.is_pause is True
    assert events == []

    # Unsupported topology (pp_size / dp_size / attn_dp_size > 1) rejected before dispatch,
    # including resolved runtime parallel overrides (e.g. --dwdp-size) when raw server_args stay 1.
    tm.server_args = SimpleNamespace(pp_size=1, dp_size=1, attn_dp_size=2)
    with pytest.raises(ValueError, match="pp_size == 1"):
        asyncio.run(tm.continue_generation(sync_req))
    tm.server_args = SimpleNamespace(pp_size=1, dp_size=1, attn_dp_size=1)

    from sglang.srt.runtime_context import get_parallel

    with (
        get_parallel().override(pp_size=1, dp_size=1, attn_dp_size=2),
        pytest.raises(ValueError, match="pp_size == 1"),
    ):
        asyncio.run(tm.continue_generation(sync_req))

    # Concurrent pause arriving while continue_generation awaits ACK must keep tokenizer paused,
    # and a second queued wait_for_completion continue must be dropped rather than dispatched to Scheduler.
    if not multi_tokenizer:

        async def _check_stale_continue_does_not_unpause() -> None:
            tm.is_pause = True
            gate = asyncio.Event()
            entered = asyncio.Event()
            dispatched = 0

            async def slow_comm(_obj):
                nonlocal dispatched
                dispatched += 1
                entered.set()
                await gate.wait()
                return [io_struct.ContinueGenerationReqOutput(success=True)]

            async def fake_dispatch(_obj):
                return None

            tm.continue_generation_communicator = slow_comm
            tm._async_dispatch_to_scheduler = fake_dispatch
            t_cont_a = asyncio.create_task(tm.continue_generation(sync_req))
            await entered.wait()
            t_cont_b = asyncio.create_task(tm.continue_generation(sync_req))
            await asyncio.sleep(0)
            await tm.pause_generation(io_struct.PauseGenerationReqInput(mode="in_place"))
            gate.set()
            await asyncio.gather(t_cont_a, t_cont_b)
            assert dispatched == 1
            assert tm.is_pause is True

        asyncio.run(_check_stale_continue_does_not_unpause())


def test_multi_tokenizer_router_opt_in_continue_stale_ack_and_concurrent_pause():
    io_struct = _require_v1_continue_ack()
    from sglang.srt.managers.multi_tokenizer_mixin import MultiTokenizerRouter
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    sent: list[tuple[str, object]] = []
    router = MultiTokenizerRouter.__new__(MultiTokenizerRouter)
    router.all_worker_ipcs = ["ipc://worker-a", "ipc://worker-b"]
    router.socket_mapping = SimpleNamespace(send_output=lambda ipc, obj: sent.append((ipc, obj)))
    router._pause_seq = 1

    # Matching ACK broadcasts unpause (resolve_future=False) to all workers before replying to worker-a.
    ack_ok = io_struct.ContinueGenerationReqOutput(success=True, pause_seq=1, http_worker_ipc="ipc://worker-a")
    asyncio.run(router._distribute_result_to_workers(ack_ok))
    assert len(sent) == 3
    assert isinstance(sent[0][1], io_struct.PauseContinueBroadcastReq)
    assert isinstance(sent[1][1], io_struct.PauseContinueBroadcastReq)
    assert sent[0][1].is_pause is False and sent[0][1].resolve_future is False
    assert sent[2] == ("ipc://worker-a", ack_ok)

    # Stale ACK (pause_seq=1 after router moved to pause_seq=2) must NOT emit any broadcast.
    sent.clear()
    router._pause_seq = 2
    asyncio.run(router._distribute_result_to_workers(ack_ok))
    assert sent == [("ipc://worker-a", ack_ok)]

    # Failed ACK must NOT emit any broadcast.
    sent.clear()
    ack_fail = io_struct.ContinueGenerationReqOutput(
        success=False, message="err", pause_seq=2, http_worker_ipc="ipc://worker-a"
    )
    asyncio.run(router._distribute_result_to_workers(ack_fail))
    assert sent == [("ipc://worker-a", ack_fail)]

    # resolve_future=False must not prematurely complete a concurrent Pause's _pause_continue_future.
    async def _check_no_premature_future_resolve() -> None:
        tm = TokenizerManager.__new__(TokenizerManager)
        tm.is_pause = True
        tm._pause_seq = 1
        tm.is_pause_cond = asyncio.Condition()
        pending_pause = asyncio.get_running_loop().create_future()
        tm._pause_continue_future = pending_pause
        await tm._apply_pause_continue_broadcast(
            io_struct.PauseContinueBroadcastReq(is_pause=False, pause_seq=1, resolve_future=False)
        )
        assert tm.is_pause is False
        assert not pending_pause.done()
        await tm._apply_pause_continue_broadcast(
            io_struct.PauseContinueBroadcastReq(is_pause=True, pause_seq=2, resolve_future=True)
        )
        assert tm.is_pause is True
        assert pending_pause.done()

    asyncio.run(_check_no_premature_future_resolve())


def test_dsv4_compressor_ape_reload_preserves_untouched_words(monkeypatch):
    _require_v1_continue_ack()
    compressor_mod = importlib.import_module("sglang.srt.layers.attention.dsv4.compressor")
    monkeypatch.setattr(compressor_mod, "_is_npu", False)

    comp = compressor_mod.Compressor.__new__(compressor_mod.Compressor)
    torch.nn.Module.__init__(comp)
    comp.overlap = True
    comp.ratio = 4
    comp.ape_converted = False
    comp.ape = torch.nn.Parameter(torch.zeros((4, 2), dtype=torch.bfloat16), requires_grad=False)

    base = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.bfloat16)
    comp.load_ape_weight(comp.ape, base.clone())
    expected_base = torch.cat(torch.chunk(base, 2, dim=-1), dim=0).view(4, -1)
    assert torch.equal(comp.ape.data, expected_base)
    assert comp.ape_converted is True

    # Simulate partial delta reload via NaN-masked write on the real comp.ape Parameter:
    # untouched elements arrive as NaN and must preserve their previously installed words.
    delta_mask = torch.full_like(base, float("nan"))
    delta_mask[0, 1] = 99
    updated = base.clone()
    updated[0, 1] = 99

    class _NanMaskedTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data.clone(), require_grad=False)

        def copy_(self, src: torch.Tensor, non_blocking: bool = False):
            valid = ~torch.isnan(src)
            merged = torch.where(valid, src, self.as_subclass(torch.Tensor))
            super().copy_(merged, non_blocking=non_blocking)
            return self

    comp.ape = torch.nn.Parameter(_NanMaskedTensor(comp.ape.data), requires_grad=False)
    comp.load_ape_weight(comp.ape, delta_mask)
    expected_updated = torch.cat(torch.chunk(updated, 2, dim=-1), dim=0).view(4, -1)
    assert torch.equal(comp.ape.data.as_subclass(torch.Tensor), expected_updated)


def test_dcs_batch_request_applies_timeout_to_continue_generation():
    backend = object.__new__(device_direct.DeviceDirectBackend)
    backend.timeout_seconds = 123
    calls = []
    engine = SimpleNamespace(
        make_request=SimpleNamespace(remote=lambda ep, payload, **kw: calls.append((ep, payload, kw)) or "ref")
    )
    backend.rollout_engines = {0: engine}

    assert backend._batch_request("/continue_generation") == ["ref"]
    assert calls == [("/continue_generation", None, {"timeout": 123.0})]

    calls.clear()
    assert backend._batch_request("/pause_generation") == ["ref"]
    assert calls == [("/pause_generation", None, {})]
