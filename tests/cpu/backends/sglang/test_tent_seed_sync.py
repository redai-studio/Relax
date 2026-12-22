# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for Mooncake-TENT SGLang seed weight-cloning loader and hooks."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
import torch

import relax.backends.sglang.tent_seed_sync as tent_mod
from relax.backends.sglang.tent_seed_sync import (
    TENT_SEED_SYNC_LOADER,
    TentSeedSyncPhase,
    coalesce_transfer_spans,
    compute_layout_digest,
    decode_tent_control_response,
    encode_tent_control_payload,
    execute_tent_batch_transfer,
    get_cuda_malloc_segments,
    install_tent_seed_sync_hook,
    is_tent_seed_sync_enabled,
    tent_seed_sync_loader,
)


def _patch_sglang_weight_updater_env(monkeypatch, *, tp_size: int = 2, all_gather_fn=None):
    from sglang.srt.managers.scheduler_components import weight_updater as sglang_sched_wu
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
    from sglang.srt.model_executor.model_runner_components import weight_updater as sglang_runner_wu
    from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater
    from sglang.srt.utils import MultiprocessingSerializer

    monkeypatch.setattr(sglang_runner_wu, "get_model", lambda: SimpleNamespace(weight_cache_mode="off"))
    monkeypatch.setattr(sglang_runner_wu, "_unsupported_derived_weight_cache_error", lambda _m=None: None)
    monkeypatch.setattr(sglang_runner_wu, "monkey_patch_torch_reductions", lambda: None)
    monkeypatch.setattr(sglang_sched_wu.torch.distributed, "barrier", lambda *a, **kw: None)
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda _dev=None: SimpleNamespace(current_device=lambda: "cpu", synchronize=lambda: None),
    )
    fake_parallel = SimpleNamespace(
        tp_rank=0,
        tp_size=tp_size,
        pp_size=1,
        tp_group=SimpleNamespace(cpu_group="fake_tp_cpu_group"),
    )
    monkeypatch.setattr("sglang.srt.runtime_context.get_parallel", lambda: fake_parallel, raising=False)
    monkeypatch.setattr(sglang_sched_wu, "get_parallel", lambda: fake_parallel, raising=False)
    monkeypatch.setattr(sglang_runner_wu, "get_parallel", lambda: fake_parallel, raising=False)
    if all_gather_fn is not None:
        monkeypatch.setattr(tent_mod.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(tent_mod.dist, "get_rank", lambda group=None: 0)
        monkeypatch.setattr(tent_mod.dist, "get_world_size", lambda group=None: tp_size)
        monkeypatch.setattr(tent_mod.dist, "all_gather_object", all_gather_fn)
    install_tent_seed_sync_hook(SchedulerWeightUpdaterManager, WeightUpdater)
    return SchedulerWeightUpdaterManager, WeightUpdater, MultiprocessingSerializer


def _build_scheduler_updater(
    SchedulerWeightUpdaterManager,
    WeightUpdater,
    MultiprocessingSerializer,
    model,
    *,
    flush_cache_fn=None,
    committed_versions=None,
    recapture_fn=None,
    draft_worker=None,
):
    runner_obj = SimpleNamespace(model=model)
    if recapture_fn is not None:
        runner_obj.recapture_cuda_graph = recapture_fn
    runner_wu = WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=SimpleNamespace(),
        custom_weight_loaders={TENT_SEED_SYNC_LOADER: tent_seed_sync_loader},
        get_model=lambda: model,
        update_model_fields=lambda *a, **kw: None,
        recapture_cuda_graph=recapture_fn or (lambda: None),
        get_model_runner=lambda: runner_obj,
    )
    runner_obj.weight_updater = runner_wu
    tp_worker = SimpleNamespace(
        model_runner=runner_obj,
        weight_update_runners=lambda: [("target", runner_obj)],
        deserialize_own_rank=lambda payloads: MultiprocessingSerializer.deserialize(payloads[0]),
    )
    return SchedulerWeightUpdaterManager(
        tp_worker=tp_worker,
        draft_worker=None,
        memory_saver_adapter=None,
        flush_cache=flush_cache_fn or (lambda **kw: True),
        is_fully_idle=lambda: True,
        scheduler=SimpleNamespace(
            draft_worker=draft_worker,
            wait_for_launched_forward=lambda: None,
            record_weight_version_change=lambda new_version=None: (
                committed_versions.append(new_version)
                if committed_versions is not None and new_version is not None
                else None
            ),
        ),
        metrics_collector=None,
    )


def test_tent_seed_sync_coalesce_spans_and_allocator_segments():
    """Coalescing must respect cudaMalloc segment boundaries, and allocator
    snapshots must resolve physical segment base/size."""
    c_src, c_dst, c_len = coalesce_transfer_spans(
        [1000, 1128, 1256],
        [2000, 2128, 2256],
        [128, 128, 128],
        [(1000, 256), (1256, 256)],
        [(2000, 256), (2256, 256)],
        max_span_bytes=1024,
    )
    assert (c_src, c_dst, c_len) == ([1000, 1256], [2000, 2256], [256, 128])

    model = torch.nn.Linear(16, 8, bias=True)
    tensors = dict(model.named_parameters())
    seg_base = min(t.data_ptr() for t in tensors.values()) - 64
    fake_snapshot = [
        {
            "address": seg_base,
            "total_size": 4096,
            "blocks": [{"address": t.data_ptr(), "size": 512, "state": "active_allocated"} for t in tensors.values()],
        }
    ]
    assert get_cuda_malloc_segments(tensors, snapshot_provider=lambda: fake_snapshot) == [(seg_base, 4096)]


def test_tent_seed_sync_dispatcher_aggregates_tp_failures_and_flush_errors(monkeypatch):
    """Verify TP rank failure aggregation across both loader execution and
    post-update cache flush, plus fail-closed TP group query failure."""
    phase_mode = {"step": "loader_fail"}
    committed_versions: list[str] = []
    flushed: list[bool] = []

    def fake_all_gather(output_list, obj, group=None):
        output_list[0] = dict(obj, tp_rank=0)
        if phase_mode["step"] == "loader_fail":
            output_list[1] = {
                "tp_rank": 1,
                "ok": False,
                "phase": TentSeedSyncPhase.IN_FLIGHT_TERMINATED,
                "terminated_confirmed": True,
                "error": "RuntimeError: rank 1 RDMA slice failed",
            }
        elif "phase" in obj:
            output_list[1] = dict(obj, tp_rank=1, ok=True, terminated_confirmed=True)
        else:
            output_list[1] = {"tp_rank": 1, "ok": False, "error": "Cache flush failed after updating weights"}

    SchedCls, RunnerCls, SerCls = _patch_sglang_weight_updater_env(
        monkeypatch, tp_size=2, all_gather_fn=fake_all_gather
    )
    model = torch.nn.Linear(8, 4, bias=False)
    sched_wu = _build_scheduler_updater(
        SchedCls,
        RunnerCls,
        SerCls,
        model,
        flush_cache_fn=lambda **kw: (flushed.append(True), True)[1],
        committed_versions=committed_versions,
    )
    bound_handler = sched_wu.update_weights_from_tensor

    req_retire = SimpleNamespace(
        load_format=TENT_SEED_SYNC_LOADER,
        serialized_named_tensors=encode_tent_control_payload([{"op": "retire_target"}, {"op": "retire_target"}]),
        selector="target",
        disable_draft_model=True,
        flush_cache=True,
        torch_empty_cache=False,
        weight_version="v9",
    )
    out = bound_handler(req_retire)
    parsed = decode_tent_control_response(
        {"success": out.success, "message": out.message}, op="retire_target", expected_tp_size=2
    )
    assert (out.success, parsed["success"], parsed["failed_ranks"]) == (False, False, [1])
    assert parsed["phase"] == TentSeedSyncPhase.IN_FLIGHT_TERMINATED
    assert parsed["all_terminated_confirmed"] is True
    assert committed_versions == [] and flushed == []

    # Rank-1 flush_cache failure during finalize_target blocks version commit
    phase_mode["step"] = "flush_fail"
    model._relax_tent_target_state = {"engine": None, "segments": []}
    req_fin = SimpleNamespace(
        load_format=TENT_SEED_SYNC_LOADER,
        serialized_named_tensors=encode_tent_control_payload([{"op": "finalize_target"}, {"op": "finalize_target"}]),
        selector="target",
        disable_draft_model=True,
        flush_cache=True,
        torch_empty_cache=False,
        weight_version="v9",
    )
    out_fin = sched_wu.update_weights_from_tensor(req_fin)
    dec_fin = decode_tent_control_response(
        {"success": out_fin.success, "message": out_fin.message}, op="finalize_target", expected_tp_size=2
    )
    assert out_fin.success is False and committed_versions == []
    assert dec_fin["phase"] == TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN
    assert dec_fin["all_terminated_confirmed"] is False and dec_fin["failed_ranks"] == [1]

    # Broken tp_cpu_group fails closed
    monkeypatch.setattr(tent_mod.dist, "get_rank", lambda group=None: (_ for _ in ()).throw(RuntimeError("broken")))
    broken_out = tent_mod._run_and_aggregate_tp_flush_cache(
        SimpleNamespace(
            tp_cpu_group="broken", flush_cache_after_weight_update=lambda req, ok=True, msg="": (True, msg)
        ),
        SimpleNamespace(flush_cache=True),
        {
            "success": True,
            "phase": TentSeedSyncPhase.COMPLETED,
            "all_terminated_confirmed": True,
            "failed_ranks": [],
            "error": "",
            "ranks": [],
        },
    )
    assert broken_out["success"] is False and broken_out["phase"] == TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN


def test_tent_seed_sync_execute_batch_transfer_lifecycle_and_uncertain_cuda_sync(monkeypatch):
    """Verify multi-batch polling, pre-submit failure, polling deadline,
    close_segment on completion, and uncertain phase retention on CUDA sync
    error."""
    fake_tent = SimpleNamespace(
        OpCode=SimpleNamespace(WRITE="WRITE", READ="READ"),
        PRIO_HIGH=0,
        TransportType=SimpleNamespace(UNSPEC=0),
        IntentType=SimpleNamespace(WEIGHT_LOADING=0),
        Request=lambda *args: args,
        TransferStatusEnum=SimpleNamespace(
            INITIAL="INITIAL",
            PENDING="PENDING",
            IN_PROGRESS="IN_PROGRESS",
            COMPLETED="COMPLETED",
            FAILED="FAILED",
            CANCELED="CANCELED",
            INVALID="INVALID",
            TIMEOUT="TIMEOUT",
        ),
    )
    monkeypatch.setitem(sys.modules, "tent", fake_tent)
    polled, freed, closed = [], [], []

    class _Engine:
        def __init__(self, b1_state="FAILED", b2_state="COMPLETED", *, free_raises=False, alloc_zero=False):
            self._next = 1
            self._states = {1: b1_state, 2: b2_state}
            self._free_raises = free_raises
            self._alloc_zero = alloc_zero

        def open_segment(self, _sid: str) -> int:
            return 7

        def close_segment(self, handle: int) -> int:
            closed.append(handle)
            return 0

        def allocate_transfer_batch(self, _count: int) -> int:
            if self._alloc_zero:
                return 0
            bid = self._next
            self._next += 1
            return bid

        def submit_transfer(self, _bid: int, _reqs: list) -> None:
            pass

        def get_transfer_status_overall(self, bid: int):
            polled.append(bid)
            return SimpleNamespace(state=self._states[bid])

        def free_transfer_batch(self, bid: int) -> int:
            freed.append(bid)
            if self._free_raises and bid == 2:
                raise RuntimeError("busy")
            return 0

    for b1, b2, fr in [("FAILED", "TIMEOUT", False), ("FAILED", "COMPLETED", True), ("FAILED", "COMPLETED", False)]:
        polled.clear()
        freed.clear()
        ok, term, _ = execute_tent_batch_transfer(
            _Engine(b1, b2, free_raises=fr), "WRITE", "t:1", [100, 200], [300, 400], [64, 64], chunk_size=1
        )
        assert (ok, term, polled, freed) == (False, False, [1, 2], [1, 2])

    # Pre-submit allocation failure -> terminated=True
    assert execute_tent_batch_transfer(_Engine(alloc_zero=True), "WRITE", "t:1", [100], [300], [64], chunk_size=1)[
        :2
    ] == (False, True)

    # Pending polling deadline -> terminated=False
    ok_to, term_to, err_to = execute_tent_batch_transfer(
        _Engine("PENDING", "PENDING"), "WRITE", "t:1", [100], [300], [64], timeout_s=0.01
    )
    assert (ok_to, term_to) == (False, False) and "polling timed out" in err_to

    # Completed -> close_segment invoked
    closed.clear()
    assert execute_tent_batch_transfer(_Engine("COMPLETED", "COMPLETED"), "WRITE", "t:1", [100], [300], [64]) == (
        True,
        True,
        "",
    )
    assert closed == [7]

    # CUDA sync error preserves IN_FLIGHT_UNCERTAIN
    model = torch.nn.Linear(4, 2, bias=False)
    tensors = dict(model.named_parameters())
    digest = compute_layout_digest(tensors, tp_rank=0, tp_size=1)
    segs = [(int(t.data_ptr()), int(t.numel() * t.element_size())) for t in tensors.values()]
    model._relax_tent_seed_state = {
        "engine": object(),
        "session_id": "seed:15000",
        "protocol": "tent:rdma",
        "transport_mode": "auto",
        "layout_digest": digest,
        "segments": segs,
        "storage_ids": {k: t.untyped_storage()._cdata for k, t in tensors.items()},
        "t_reg_ms": 1.0,
    }
    monkeypatch.setattr(tent_mod, "execute_tent_batch_transfer", lambda *a, **kw: (False, False, "timed out"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("CUDA err")))
    cmd = json.dumps(
        {
            "op": "transfer_push",
            "peer_rank_info": {
                "session_id": "t:1",
                "layout_digest": digest,
                "ptrs": [s[0] for s in segs],
                "lengths": [s[1] for s in segs],
                "segments": segs,
            },
        }
    )
    rep = tent_seed_sync_loader(
        model, [(cmd, torch.empty(0, dtype=torch.uint8))], tp_rank=0, tp_size=1, tp_cpu_group=None
    )
    assert (rep["success"], rep["phase"], rep["all_terminated_confirmed"]) == (
        False,
        TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN,
        False,
    )


def test_tent_seed_sync_mode_gating_response_decoding_and_nccl_post_load_support(monkeypatch):
    """Verify mode gating, response decoding, ReadTimeout classification, and
    F48 registration/invocation of refresh_post_load even when TENT
    backend='nccl'."""
    from relax.backends.sglang.sglang_engine import SGLangEngine

    base_mode_kw = dict(
        fully_async=True,
        hybrid=False,
        colocate=False,
        rollout_external=False,
        enable_mtp_training=False,
        sglang_pp_size=1,
    )
    for kw in [
        {"hybrid": True},
        {"colocate": True},
        {"rollout_external": True},
        {"enable_mtp_training": True},
        {"sglang_pp_size": 2},
        {"rollout_num_gpus_per_engine": 16, "num_gpus_per_node": 8},
    ]:
        args = SimpleNamespace(**{**base_mode_kw, **kw})
        assert is_tent_seed_sync_enabled(args) is False

    pure_args = SimpleNamespace(
        fully_async=True,
        hybrid=False,
        colocate=False,
        rollout_external=False,
        enable_mtp_training=False,
        sglang_pp_size=1,
        rollout_num_gpus_per_engine=4,
        num_gpus_per_node=8,
    )
    assert is_tent_seed_sync_enabled(pure_args) is True

    wrapped = (
        json.dumps(
            {
                "success": True,
                "phase": TentSeedSyncPhase.COMPLETED,
                "all_terminated_confirmed": True,
                "failed_ranks": [],
                "error": "",
                "ranks": [{"tp_rank": r, "ok": True, "terminated_confirmed": True} for r in range(2)],
            }
        )
        + " Weight version updated to v1."
    )
    assert decode_tent_control_response(
        {"success": True, "message": wrapped}, op="finalize_target", expected_tp_size=2
    )["success"]
    for bad_msg in [
        "Success Weight version updated to v1.",
        json.dumps({"success": False, "phase": "in_flight_terminated", "all_terminated_confirmed": True, "ranks": []}),
    ]:
        dec = decode_tent_control_response(
            {"success": False, "message": bad_msg}, op="transfer_push", expected_tp_size=2
        )
        assert (dec["success"], dec["phase"], dec["all_terminated_confirmed"]) == (
            False,
            TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN,
            False,
        )

    engine = object.__new__(SGLangEngine)
    engine.args = SimpleNamespace(**{**pure_args.__dict__, "scale_weight_sync_backend": "nccl"})
    engine.node_rank = 0
    engine.server_host = "seed-node"
    engine.server_port = 30000
    engine._sync_nextn_draft = False
    engine._tent_seed_sync_supported = True

    posted: list[dict] = []

    def fake_post(url, json=None, headers=None, timeout=None):
        posted.append(json)
        raise requests.exceptions.ReadTimeout("timed out")

    monkeypatch.setattr(requests, "post", fake_post)
    # Under backend='nccl', export_seed is gated pre-write without HTTP, whereas refresh_post_load is allowed!
    pre_nccl = engine.tent_seed_sync_control([{"op": "export_seed"}], timeout=10.0)
    assert pre_nccl["loader_unavailable"] is True and posted == []

    refresh_nccl = engine.tent_seed_sync_control(
        [{"op": "refresh_post_load"}], timeout=10.0, flush_cache=True, weight_version="v3"
    )
    assert len(posted) == 1 and posted[0]["flush_cache"] is True and posted[0]["weight_version"] == "v3"
    assert refresh_nccl["phase"] == TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN

    engine._sync_nextn_draft = True
    posted.clear()
    res_draft = engine.tent_seed_sync_control([{"op": "prepare_target"}], timeout=10.0)
    assert posted == [] and res_draft["phase"] == TentSeedSyncPhase.PRE_WRITE


def test_tent_seed_sync_layout_digest_eplb_and_retire_state(monkeypatch):
    """Verify layout digest (shape/TP/strided/EPLB fingerprint), dynamic EPLB
    pre-write rejection (F57), and MR retirement state preservation (F51)."""
    m1, m2 = torch.nn.Linear(8, 4, bias=False), torch.nn.Linear(8, 8, bias=False)
    p1 = dict(m1.named_parameters())
    assert compute_layout_digest(p1, 0, 4) != compute_layout_digest(dict(m2.named_parameters()), 0, 4)
    assert compute_layout_digest(p1, 0, 4) != compute_layout_digest(p1, 1, 4)
    assert compute_layout_digest(p1, 0, 4, eplb_fingerprint="map_a") != compute_layout_digest(
        p1, 0, 4, eplb_fingerprint="map_b"
    )

    # Dynamic EPLB rejected in both export_seed and refresh_post_load (F57)
    eplb_model = torch.nn.Linear(4, 4, bias=False)
    monkeypatch.setattr(tent_mod, "is_eplb_dynamic", lambda: True)
    eplb_pre = tent_mod._run_rank_command(eplb_model, {"op": "export_seed"}, tp_rank=0, tp_size=1)
    assert eplb_pre["ok"] is False and eplb_pre["phase"] == TentSeedSyncPhase.PRE_WRITE
    assert "Dynamic EPLB" in eplb_pre["error"]
    eplb_ref = tent_mod._run_rank_command(eplb_model, {"op": "refresh_post_load"}, tp_rank=0, tp_size=1)
    assert eplb_ref["ok"] is False and eplb_ref["phase"] == TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN

    monkeypatch.setattr(tent_mod, "is_eplb_dynamic", lambda: False)

    # Non-contiguous parameter rejected pre-write
    class _Strided(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.arange(8, dtype=torch.float32)[::2], requires_grad=False)

    rep_strided = tent_seed_sync_loader(
        _Strided(),
        [(json.dumps({"op": "prepare_target"}), torch.empty(0, dtype=torch.uint8))],
        tp_rank=0,
        tp_size=1,
        tp_cpu_group=None,
    )
    assert rep_strided["success"] is False and "Non-contiguous" in rep_strided["error"]

    # MR deregistration failure preserves target/seed state until deregistration succeeds
    fail_unreg = {"v": True}

    class _FakeEng:
        def register_local_memory_batch(self, a, s):
            return 0

        def unregister_local_memory_batch(self, a, s):
            return -1 if fail_unreg["v"] else 0

    t_mod = torch.nn.Linear(4, 4, bias=False)
    t_mod._relax_tent_target_state = {"engine": _FakeEng(), "segments": [(1000, 4096)]}
    assert tent_mod._run_rank_command(t_mod, {"op": "retire_target"}, 0, 1)["ok"] is False
    assert (
        tent_mod._run_rank_command(t_mod, {"op": "prepare_target"}, 0, 1)["phase"]
        == TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN
    )
    fail_unreg["v"] = False
    assert tent_mod._run_rank_command(t_mod, {"op": "retire_target"}, 0, 1)["ok"] is True
    assert not hasattr(t_mod, "_relax_tent_target_state")

    fail_unreg["v"] = True
    old_seed_eng = _FakeEng()
    s_mod = torch.nn.Linear(4, 4, bias=False)
    s_mod._relax_tent_seed_state = {
        "engine": old_seed_eng,
        "session_id": "s:1",
        "protocol": "rdma",
        "transport_mode": "rdma",
        "layout_digest": "stale",
        "storage_ids": {},
        "segments": [(1000, 4096)],
    }
    monkeypatch.setattr(tent_mod, "_unsupported_derived_weight_error", lambda _m: None)
    monkeypatch.setattr(tent_mod, "create_tent_engine", lambda *a, **kw: (_FakeEng(), "s:2", "tcp"))
    monkeypatch.setattr(tent_mod, "get_cuda_malloc_segments", lambda _t: [(2000, 4096)])
    assert tent_mod._run_rank_command(s_mod, {"op": "export_seed", "transport_mode": "tcp"}, 0, 1)["ok"] is False
    assert s_mod._relax_tent_seed_state["engine"] is old_seed_eng
    fail_unreg["v"] = False
    assert tent_mod._run_rank_command(s_mod, {"op": "export_seed", "transport_mode": "tcp"}, 0, 1)["ok"] is True
    assert s_mod._relax_tent_seed_state["session_id"] == "s:2"


def test_tent_seed_sync_parent_tokenizer_hook_bypasses_writer_lock_only_for_readonly(monkeypatch):
    """Read-only export_seed/transfer_push requests must bypass writer_lock via
    task-local ContextVar while concurrent prepare_target still blocks on
    writer_lock behind active reader_lock."""
    from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
    from sglang.srt.utils.aio_rwlock import RWLock

    import relax.backends.sglang.sglang_engine as sglang_engine_mod

    monkeypatch.setitem(
        sys.modules, "sglang.srt.entrypoints.http_server", SimpleNamespace(launch_server=lambda *a, **k: None)
    )
    monkeypatch.setattr("sglang.srt.utils.kill_itself_when_parent_died", lambda: None)
    monkeypatch.setattr(
        "sglang.srt.managers.tokenizer_control_mixin.get_parallel",
        lambda: SimpleNamespace(dp_size=1, enable_dp_attention=False),
        raising=False,
    )
    sglang_engine_mod._launch_server_with_patches(
        SimpleNamespace(custom_weight_loader=[TENT_SEED_SYNC_LOADER], enable_trace=False), os.getppid()
    )

    class _Host(TokenizerControlMixin):
        def __init__(self, comm_fn):
            self.model_update_lock = RWLock()
            self.is_pause = False
            self.is_pause_cond = asyncio.Condition()
            self.mm_processor = None
            self._comm_fn = comm_fn

        def auto_create_handle_loop(self):
            return None

        async def update_weights_from_tensor_communicator(self, obj):
            return await self._comm_fn(obj)

    def _req(op: str):
        return SimpleNamespace(
            load_format=TENT_SEED_SYNC_LOADER,
            weight_version=None,
            flush_cache=False,
            abort_all_requests=False,
            serialized_named_tensors=encode_tent_control_payload([{"op": op}]),
        )

    async def _scenario():
        ro_entered, ro_release, mut_entered = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def _comm(obj):
            if tent_mod._is_readonly_tent_seed_request(obj):
                ro_entered.set()
                await ro_release.wait()
                return [SimpleNamespace(success=True, message="ro")]
            mut_entered.set()
            return [SimpleNamespace(success=True, message="mut")]

        mgr = _Host(_comm)
        await mgr.model_update_lock.acquire_reader()
        try:
            t_ro = asyncio.create_task(mgr.update_weights_from_tensor(_req("export_seed")))
            await asyncio.wait_for(ro_entered.wait(), timeout=2.0)
            t_mut = asyncio.create_task(mgr.update_weights_from_tensor(_req("prepare_target")))
            await asyncio.sleep(0.03)
            assert not mut_entered.is_set()
            ro_release.set()
            assert (await asyncio.wait_for(t_ro, timeout=2.0)) == (True, "ro")
            await asyncio.sleep(0.02)
            assert not mut_entered.is_set()
        finally:
            await mgr.model_update_lock.release_reader()
        assert (await asyncio.wait_for(t_mut, timeout=2.0)) == (True, "mut")

    asyncio.run(_scenario())


def test_tent_seed_sync_post_load_refresh_buffer_rebind_and_adaptive_eagle(monkeypatch):
    """F48 + F55 + buffer pointer snapshot:

    1) refresh_post_load (even with flush_cache=False, weight_version=None)
    runs    post_load_weights, detects register_buffer pointer replacement,
    recaptures    CUDA graphs, and refreshes EagleDraftWorker.init_lm_head. 2)
    Multi-step adaptive EAGLE delegates to spec_worker.init_cuda_graphs()
    without corrupting multi-step _states, and raises if init_cuda_graphs is
    absent on multi-step _states.
    """

    class _BufferRebindMLAModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.kv_b_proj = torch.nn.Linear(4, 8, bias=False)
            self.register_buffer("w_kc", torch.zeros(4, 4))
            self.post_load_calls = 0

        def post_load_weights(self) -> None:
            self.post_load_calls += 1
            # Replace registered buffer in _buffers (not vars(self)) with a new storage pointer
            self.register_buffer("w_kc", self.kv_b_proj.weight.detach()[:4].clone())

    def fake_all_gather(output_list, obj, group=None):
        output_list[0] = dict(obj, tp_rank=0)
        output_list[1] = dict(obj, tp_rank=1)

    SchedCls, RunnerCls, SerCls = _patch_sglang_weight_updater_env(
        monkeypatch, tp_size=2, all_gather_fn=fake_all_gather
    )
    monkeypatch.setattr(
        "sglang.srt.model_loader.loader.post_load_weights", lambda m: m.post_load_weights(), raising=False
    )

    model = _BufferRebindMLAModel()
    events: list[str] = []
    state_k1 = SimpleNamespace(cuda_graph_runner="old_g1")
    state_k2 = SimpleNamespace(cuda_graph_runner="old_g2")
    inner_draft = SimpleNamespace(init_lm_head=lambda: events.append("draft_init_lm_head"))

    def rebuild_adaptive_graphs():
        events.append("spec_worker_init_cuda_graphs")
        state_k1.cuda_graph_runner = "rebuilt_g1"
        state_k2.cuda_graph_runner = "rebuilt_g2"

    eagle_worker = SimpleNamespace(
        draft_worker=inner_draft,
        adaptive_controller=SimpleNamespace(_states={1: state_k1, 2: state_k2}),
        init_cuda_graphs=rebuild_adaptive_graphs,
    )
    committed: list[str] = []
    sched_wu = _build_scheduler_updater(
        SchedCls,
        RunnerCls,
        SerCls,
        model,
        committed_versions=committed,
        recapture_fn=lambda: events.append("target_recapture"),
        draft_worker=eagle_worker,
    )

    # Bare refresh_post_load (flush_cache=False, weight_version=None) MUST still run post-finalize actions (F48)!
    req_refresh = SimpleNamespace(
        serialized_named_tensors=encode_tent_control_payload(
            [{"op": "refresh_post_load"}, {"op": "refresh_post_load"}]
        ),
        load_format=TENT_SEED_SYNC_LOADER,
        flush_cache=False,
        torch_empty_cache=False,
        weight_version=None,
        selector="target",
        disable_draft_model=True,
    )
    out = sched_wu.update_weights_from_tensor(req_refresh)
    assert out.success is True
    assert model.post_load_calls == 1
    assert torch.equal(model.w_kc, model.kv_b_proj.weight.detach()[:4])
    assert events == ["draft_init_lm_head", "target_recapture", "spec_worker_init_cuda_graphs"]
    assert (state_k1.cuda_graph_runner, state_k2.cuda_graph_runner) == ("rebuilt_g1", "rebuilt_g2")
    assert committed == []

    # Multi-step adaptive _states without spec_worker.init_cuda_graphs must fail closed (F55)
    broken_eagle = SimpleNamespace(
        draft_worker=SimpleNamespace(_capture_cuda_graphs=lambda: None, cuda_graph_runner="old"),
        adaptive_controller=SimpleNamespace(
            _states={1: SimpleNamespace(cuda_graph_runner="g1"), 2: SimpleNamespace(cuda_graph_runner="g2")}
        ),
    )
    with pytest.raises(RuntimeError, match="exposes multiple step states without spec_worker.init_cuda_graphs"):
        tent_mod._recapture_spec_draft_cuda_graphs(SimpleNamespace(draft_worker=broken_eagle, scheduler=None))


def test_build_mooncake_tent_collect_runtime_artifacts_skips_non_bundled_ldd_lines(monkeypatch, tmp_path):
    """_collect_runtime_artifacts must bundle whitelisted libs without probing
    unrelated ldd lines or libcuda."""
    script_path = Path(__file__).resolve().parents[4] / "docker" / "scripts" / "build_mooncake_tent.py"
    spec = importlib.util.spec_from_file_location("build_mooncake_tent", script_path)
    assert spec is not None and spec.loader is not None
    build_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_mod)

    build_dir = tmp_path / "build"
    tent_dir = build_dir / "mooncake-transfer-engine" / "tent" / "src" / "python"
    metrics_dir = build_dir / "mooncake-transfer-engine" / "tent" / "src" / "metrics"
    tent_dir.mkdir(parents=True)
    metrics_dir.mkdir(parents=True)
    (tent_dir / "tent.cpython-312-x86_64-linux-gnu.so").write_bytes(b"\x7fELF")
    (metrics_dir / "libtent_metrics.so").write_bytes(b"\x7fELF")
    bundled_lib = tmp_path / "liburing.so.2"
    bundled_lib.write_bytes(b"\x7fELF")

    ldd_stdout = "\n".join(
        [
            "\tlinux-vdso.so.1 (0x00007fff9d5fe000)",
            "\tlibcuda.so.1 => not found",
            "\tlibc.so.6 => /nonexistent_never_probed/libc.so.6 (0x00007f0000100000)",
            f"\tliburing.so.2 => {bundled_lib} (0x00007f0000200000)",
        ]
    )
    monkeypatch.setattr(build_mod.shutil, "which", lambda name: "/usr/bin/ldd" if name == "ldd" else None)
    monkeypatch.setattr(
        build_mod.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=ldd_stdout, stderr="")
    )
    probed: list[str] = []
    orig_is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda self: (probed.append(str(self)), orig_is_file(self))[1])

    artifacts = dict(build_mod._collect_runtime_artifacts(build_dir))
    assert artifacts.get("liburing.so.2") == bundled_lib.resolve()
    assert "libc.so.6" not in artifacts and "libcuda.so.1" not in artifacts
    assert all("nonexistent_never_probed" not in p for p in probed)
