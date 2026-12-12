# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for Mooncake-TENT SGLang seed weight-cloning loader and hooks."""

from __future__ import annotations

import json
from types import SimpleNamespace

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
    resolve_scale_weight_sync_backend,
    tent_seed_sync_loader,
)


def test_tent_seed_sync_coalesce_spans_does_not_cross_segment_boundaries():
    """Tensors that are virtually adjacent across two distinct cudaMalloc
    segments must not be merged into a single TENT Request (which would cross
    an MR boundary and fail with TransferStatusEnum.FAILED)."""
    src_segs = [(1000, 256), (1256, 256)]
    dst_segs = [(2000, 256), (2256, 256)]
    src_ptrs = [1000, 1128, 1256]
    dst_ptrs = [2000, 2128, 2256]
    lengths = [128, 128, 128]

    c_src, c_dst, c_len = coalesce_transfer_spans(src_ptrs, dst_ptrs, lengths, src_segs, dst_segs, max_span_bytes=1024)
    assert c_src == [1000, 1256]
    assert c_dst == [2000, 2256]
    assert c_len == [256, 128]


def test_tent_seed_sync_get_cuda_malloc_segments_uses_allocator_snapshot():
    """Memory registration must use the physical cudaMalloc segment base and
    total_size from memory_snapshot() when a parameter resides inside it."""
    model = torch.nn.Linear(16, 8, bias=True)
    tensors = dict(model.named_parameters())
    w_ptr = tensors["weight"].data_ptr()
    b_ptr = tensors["bias"].data_ptr()
    seg_base = min(w_ptr, b_ptr) - 64

    fake_snapshot = [
        {
            "address": seg_base,
            "total_size": 4096,
            "blocks": [
                {"address": w_ptr, "size": 512, "state": "active_allocated"},
                {"address": b_ptr, "size": 64, "state": "active_allocated"},
            ],
        }
    ]
    segs = get_cuda_malloc_segments(tensors, snapshot_provider=lambda: fake_snapshot)
    assert segs == [(seg_base, 4096)]


def test_tent_seed_sync_encode_and_sglang_dispatcher_aggregates_tp_rank1_failure(monkeypatch):
    """End-to-end check for F1, F2, and F12:

    1. encode_tent_control_payload serializes a [(name, tensor)] sequence that
       SGLang v0.5.21's MultiprocessingSerializer.deserialize + WeightUpdater
       unpacks without ValueError.
    2. Even when TypeBasedDispatcher binds SchedulerWeightUpdaterManager's
       update_weights_from_tensor method at startup, the installed TENT hook
       propagates a TP rank 1 failure gathered via dist.all_gather_object at
       tp_size=2 and blocks weight_version commit and cache flush.
    """
    from sglang.srt.managers.scheduler_components import weight_updater as sglang_sched_wu
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
    from sglang.srt.model_executor.model_runner_components import weight_updater as sglang_runner_wu
    from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater
    from sglang.srt.utils import MultiprocessingSerializer

    model = torch.nn.Linear(8, 4, bias=False)
    committed_versions: list[str] = []
    flushed: list[bool] = []

    monkeypatch.setattr(sglang_runner_wu, "get_model", lambda: SimpleNamespace(weight_cache_mode="off"))
    monkeypatch.setattr(sglang_runner_wu, "_unsupported_derived_weight_cache_error", lambda _m=None: None)
    monkeypatch.setattr(sglang_runner_wu, "monkey_patch_torch_reductions", lambda: None)
    monkeypatch.setattr(sglang_sched_wu.torch.distributed, "barrier", lambda *a, **kw: None)
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda _dev: SimpleNamespace(current_device=lambda: "cpu"),
    )

    def fake_all_gather_object(output_list, obj, group=None):
        assert group == "fake_tp_cpu_group"
        assert len(output_list) == 2
        output_list[0] = obj
        output_list[1] = {
            "tp_rank": 1,
            "ok": False,
            "phase": TentSeedSyncPhase.IN_FLIGHT_TERMINATED,
            "terminated_confirmed": True,
            "error": "RuntimeError: rank 1 RDMA slice failed",
        }

    monkeypatch.setattr(tent_mod.dist, "all_gather_object", fake_all_gather_object)
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel",
        lambda: SimpleNamespace(
            tp_rank=0,
            tp_size=2,
            pp_size=1,
            tp_group=SimpleNamespace(cpu_group="fake_tp_cpu_group"),
        ),
        raising=False,
    )

    install_tent_seed_sync_hook()

    runner_updater = WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=SimpleNamespace(),
        custom_weight_loaders={TENT_SEED_SYNC_LOADER: tent_seed_sync_loader},
        get_model=lambda: model,
        update_model_fields=lambda *a, **kw: None,
        recapture_cuda_graph=lambda: None,
        get_model_runner=lambda: SimpleNamespace(model=model),
    )

    scheduler_updater = SchedulerWeightUpdaterManager(
        tp_worker=SimpleNamespace(
            deserialize_own_rank=lambda payloads: MultiprocessingSerializer.deserialize(payloads[0]),
            weight_update_runners=lambda: [("target", SimpleNamespace(weight_updater=runner_updater))],
        ),
        draft_worker=None,
        tp_cpu_group="fake_tp_cpu_group",
        memory_saver_adapter=None,
        flush_cache=lambda empty_cache=False: (flushed.append(True), True)[1],
        is_fully_idle=lambda: True,
        scheduler=SimpleNamespace(
            record_weight_version_change=lambda new_version=None: (
                committed_versions.append(new_version) if new_version is not None else None
            )
        ),
    )
    # Bind production SchedulerWeightUpdaterManager handler into dispatch table before request arrival.
    bound_handler = scheduler_updater.update_weights_from_tensor

    serialized_payloads = encode_tent_control_payload([{"op": "retire_target"}, {"op": "retire_target"}])
    req = SimpleNamespace(
        load_format=TENT_SEED_SYNC_LOADER,
        serialized_named_tensors=serialized_payloads,
        selector="target",
        disable_draft_model=True,
        flush_cache=True,
        torch_empty_cache=False,
        weight_version="v9",
    )
    out = bound_handler(req)
    parsed = decode_tent_control_response(
        {"success": out.success, "message": out.message},
        op="retire_target",
        expected_tp_size=2,
    )

    assert out.success is False
    assert parsed["success"] is False
    assert parsed["failed_ranks"] == [1]
    assert parsed["phase"] == TentSeedSyncPhase.IN_FLIGHT_TERMINATED
    assert parsed["all_terminated_confirmed"] is True
    assert committed_versions == []
    assert flushed == []


def test_tent_seed_sync_execute_batch_transfer_waits_for_all_batches_and_free_status(monkeypatch):
    """F3: When multiple TENT batches are submitted and batch 1 fails,
    execute_tent_batch_transfer must still poll batch 2 to a terminal state and
    confirm free_transfer_batch succeeds for all batches before reporting
    terminated_confirmed=True."""
    fake_tent = SimpleNamespace(
        OpCode=SimpleNamespace(WRITE="WRITE", READ="READ"),
        PRIO_HIGH=0,
        TransportType=SimpleNamespace(UNSPEC=0),
        IntentType=SimpleNamespace(WEIGHT_LOADING=0),
        Request=lambda *args: args,
        TransferStatusEnum=SimpleNamespace(
            INITIAL="INITIAL",
            PENDING="PENDING",
            COMPLETED="COMPLETED",
            FAILED="FAILED",
            CANCELED="CANCELED",
            INVALID="INVALID",
            TIMEOUT="TIMEOUT",
        ),
    )
    monkeypatch.setitem(__import__("sys").modules, "tent", fake_tent)

    polled_bids: list[int] = []
    freed_bids: list[int] = []

    class FakeEngine:
        def __init__(self, second_batch_state: str, free_raises: bool = False):
            self._next_bid = 1
            self._second_state = second_batch_state
            self._free_raises = free_raises

        def open_segment(self, sid: str) -> int:
            return 42

        def allocate_transfer_batch(self, count: int) -> int:
            bid = self._next_bid
            self._next_bid += 1
            return bid

        def submit_transfer(self, bid: int, reqs: list) -> None:
            pass

        def get_transfer_status_overall(self, bid: int):
            polled_bids.append(bid)
            state = "FAILED" if bid == 1 else self._second_state
            return SimpleNamespace(state=state)

        def free_transfer_batch(self, bid: int) -> int:
            freed_bids.append(bid)
            if self._free_raises and bid == 2:
                raise RuntimeError("batch 2 still has pending tasks")
            return 0

    # Case 1: batch 1 fails, batch 2 times out -> terminated_confirmed MUST be False
    ok, terminated, _ = execute_tent_batch_transfer(
        FakeEngine("TIMEOUT"), "WRITE", "target:15000", [100, 200], [300, 400], [64, 64], chunk_size=1
    )
    assert ok is False
    assert terminated is False
    assert polled_bids == [1, 2]
    assert freed_bids == [1, 2]

    # Case 2: batch 1 fails, batch 2 completes, but free_transfer_batch(2) raises -> terminated_confirmed MUST be False
    polled_bids.clear()
    freed_bids.clear()
    ok, terminated, _ = execute_tent_batch_transfer(
        FakeEngine("COMPLETED", free_raises=True),
        "WRITE",
        "target:15000",
        [100, 200],
        [300, 400],
        [64, 64],
        chunk_size=1,
    )
    assert ok is False
    assert terminated is False

    # Case 3: batch 1 fails (FAILED), batch 2 completes -> because Mooncake masks TIMEOUT with FAILED
    # and RDMA freeSubBatch may defer slices with outstanding CQEs to orphan_slices_, a FAILED batch
    # cannot prove all DMA writes have stopped -> terminated_confirmed MUST be False!
    polled_bids.clear()
    freed_bids.clear()
    ok, terminated, _ = execute_tent_batch_transfer(
        FakeEngine("COMPLETED", free_raises=False),
        "WRITE",
        "target:15000",
        [100, 200],
        [300, 400],
        [64, 64],
        chunk_size=1,
    )
    assert ok is False
    assert terminated is False

    # Case 4: pre-submit error (open_segment or allocate_transfer_batch fails before submit_transfer)
    # -> no writes were submitted, so terminated_confirmed is True
    class PreSubmitFailEngine(FakeEngine):
        def allocate_transfer_batch(self, count: int) -> int:
            return 0

    ok, terminated, _ = execute_tent_batch_transfer(
        PreSubmitFailEngine("COMPLETED"),
        "WRITE",
        "target:15000",
        [100],
        [300],
        [64],
        chunk_size=1,
    )
    assert ok is False
    assert terminated is True


def test_tent_seed_sync_preserves_uncertain_state_when_cuda_sync_raises(monkeypatch):
    """F11: If execute_tent_batch_transfer returns an unconfirmed state (terminated=False)
    and subsequent torch.cuda.synchronize() raises an exception, the loader must
    keep phase=IN_FLIGHT_UNCERTAIN and terminated_confirmed=False rather than
    downgrading to PRE_WRITE."""
    model = torch.nn.Linear(4, 2, bias=False)
    tensors = dict(model.named_parameters())
    digest = compute_layout_digest(tensors, tp_rank=0, tp_size=1)
    model._relax_tent_seed_state = {
        "engine": object(),
        "session_id": "seed:15000",
        "protocol": "tent:rdma",
        "transport_mode": "auto",
        "layout_digest": digest,
        "segments": [(int(t.data_ptr()), int(t.numel() * t.element_size())) for t in tensors.values()],
        "storage_ids": {k: t.untyped_storage()._cdata for k, t in tensors.items()},
        "t_reg_ms": 1.0,
    }
    monkeypatch.setattr(
        tent_mod,
        "execute_tent_batch_transfer",
        lambda *a, **kw: (False, False, "TENT transfer batch 1 timed out"),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("CUDA error after timeout")),
    )

    cmd = json.dumps(
        {
            "op": "transfer_push",
            "peer_rank_info": {
                "session_id": "target:15000",
                "layout_digest": digest,
                "ptrs": [int(t.data_ptr()) for t in tensors.values()],
                "lengths": [int(t.numel() * t.element_size()) for t in tensors.values()],
                "segments": model._relax_tent_seed_state["segments"],
            },
        }
    )
    reply = tent_seed_sync_loader(
        model,
        [(cmd, torch.empty(0, dtype=torch.uint8))],
        tp_rank=0,
        tp_size=1,
        tp_cpu_group=None,
    )
    assert reply["success"] is False
    assert reply["phase"] == TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN
    assert reply["all_terminated_confirmed"] is False


def test_tent_seed_sync_mode_gating_and_http_read_timeout_classification(monkeypatch):
    """F7, F8, F9: Verify mode gating excludes Hybrid/Colocate/External/MTP,
    explicitly selects selector='target', and classifies HTTP ReadTimeout
    during transfer_push as IN_FLIGHT_UNCERTAIN."""
    from relax.backends.sglang.sglang_engine import SGLangEngine

    # Hybrid mode sets args.fully_async=True and args.hybrid=True -> must resolve to 'nccl'
    assert resolve_scale_weight_sync_backend(SimpleNamespace(fully_async=True, hybrid=True, colocate=False)) == "nccl"
    assert is_tent_seed_sync_enabled(SimpleNamespace(fully_async=True, hybrid=True, colocate=False)) is False
    # Colocate mode -> 'nccl'
    assert is_tent_seed_sync_enabled(SimpleNamespace(fully_async=True, hybrid=False, colocate=True)) is False
    # External rollout -> 'nccl'
    assert (
        is_tent_seed_sync_enabled(
            SimpleNamespace(fully_async=True, hybrid=False, colocate=False, rollout_external=True)
        )
        is False
    )
    # Trainable MTP draft -> 'nccl'
    assert (
        is_tent_seed_sync_enabled(
            SimpleNamespace(fully_async=True, hybrid=False, colocate=False, enable_mtp_training=True)
        )
        is False
    )
    # Multi-stage PP (sglang_pp_size > 1) -> 'nccl'
    assert (
        is_tent_seed_sync_enabled(SimpleNamespace(fully_async=True, hybrid=False, colocate=False, sglang_pp_size=2))
        is False
    )
    # Pure Fully Async -> True
    pure_args = SimpleNamespace(
        fully_async=True,
        hybrid=False,
        colocate=False,
        rollout_external=False,
        enable_mtp_training=False,
        sglang_pp_size=1,
    )
    assert is_tent_seed_sync_enabled(pure_args) is True

    # TokenizerControlMixin appends " Weight version updated to v1." to finalize_target JSON reply
    raw_json = json.dumps(
        {
            "success": True,
            "phase": TentSeedSyncPhase.COMPLETED,
            "all_terminated_confirmed": True,
            "failed_ranks": [],
            "error": "",
            "ranks": [
                {"tp_rank": 0, "ok": True, "phase": TentSeedSyncPhase.COMPLETED, "terminated_confirmed": True},
                {"tp_rank": 1, "ok": True, "phase": TentSeedSyncPhase.COMPLETED, "terminated_confirmed": True},
            ],
        },
        separators=(",", ":"),
    )
    wrapped_msg = f"{raw_json} Weight version updated to v1."
    decoded_ok = decode_tent_control_response(
        {"success": True, "message": wrapped_msg},
        op="finalize_target",
        expected_tp_size=2,
    )
    assert decoded_ok["success"] is True
    assert len(decoded_ok["ranks"]) == 2

    # Missing structured per-rank receipt on transfer_push/finalize_target must fail closed as IN_FLIGHT_UNCERTAIN
    decoded_missing = decode_tent_control_response(
        {"success": True, "message": "Success Weight version updated to v1."},
        op="transfer_push",
        expected_tp_size=2,
    )
    assert decoded_missing["success"] is False
    assert decoded_missing["phase"] == TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN
    assert decoded_missing["all_terminated_confirmed"] is False

    # Even if a write failure response claims all_terminated_confirmed=True, an empty ranks=[] list
    # lacks per-rank termination proof and must fail closed as IN_FLIGHT_UNCERTAIN (F17).
    empty_ranks_fail = json.dumps(
        {
            "success": False,
            "phase": TentSeedSyncPhase.IN_FLIGHT_TERMINATED,
            "all_terminated_confirmed": True,
            "failed_ranks": [1],
            "error": "rank 1 failed",
            "ranks": [],
        },
        separators=(",", ":"),
    )
    decoded_empty_ranks = decode_tent_control_response(
        {"success": False, "message": empty_ranks_fail},
        op="transfer_push",
        expected_tp_size=2,
    )
    assert decoded_empty_ranks["success"] is False
    assert decoded_empty_ranks["phase"] == TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN
    assert decoded_empty_ranks["all_terminated_confirmed"] is False

    engine = object.__new__(SGLangEngine)
    engine.args = pure_args
    engine.node_rank = 0
    engine.server_host = "seed-node"
    engine.server_port = 30000
    engine._sync_nextn_draft = False
    engine._tent_seed_sync_supported = True

    posted_payloads: list[dict] = []

    def fake_post(url, json=None, timeout=None):
        posted_payloads.append(json)
        raise requests.exceptions.ReadTimeout("HTTP read timed out while transfer_push in progress")

    monkeypatch.setattr(requests, "post", fake_post)
    res = engine.tent_seed_sync_control([{"op": "transfer_push"}], timeout=30.0)
    assert posted_payloads[0]["selector"] == "target"
    assert posted_payloads[0]["disable_draft_model"] is True
    assert res["success"] is False
    assert res["phase"] == TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN
    assert res["all_terminated_confirmed"] is False

    # Trainable NEXTN draft engine must return PRE_WRITE before sending any HTTP request
    engine._sync_nextn_draft = True
    posted_payloads.clear()
    res_draft = engine.tent_seed_sync_control([{"op": "prepare_target"}], timeout=30.0)
    assert posted_payloads == []
    assert res_draft["success"] is False
    assert res_draft["phase"] == TentSeedSyncPhase.PRE_WRITE
    assert res_draft["all_terminated_confirmed"] is True


def test_tent_seed_sync_layout_digest_detects_shape_and_tp_mismatch():
    """Layout digest must change if any parameter shape, stride, contiguity,
    dtype, or TP rank changes, and non-contiguous parameters must be rejected
    pre-write."""
    m1 = torch.nn.Linear(8, 4, bias=False)
    m2 = torch.nn.Linear(8, 8, bias=False)
    d_base = compute_layout_digest(dict(m1.named_parameters()), tp_rank=0, tp_size=4)
    d_shape = compute_layout_digest(dict(m2.named_parameters()), tp_rank=0, tp_size=4)
    d_rank = compute_layout_digest(dict(m1.named_parameters()), tp_rank=1, tp_size=4)
    assert d_base != d_shape
    assert d_base != d_rank

    # Non-contiguous strided parameter [0, 2, 4, 6] vs contiguous (4,) tensor
    strided = torch.arange(8, dtype=torch.float32)[::2]
    contig = torch.tensor([0.0, 2.0, 4.0, 6.0], dtype=torch.float32)
    assert strided.shape == contig.shape
    assert not strided.is_contiguous()
    assert compute_layout_digest({"w": strided}, 0, 1) != compute_layout_digest({"w": contig}, 0, 1)

    class _StridedModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(strided, requires_grad=False)

    s_model = _StridedModel()
    for op in ("export_seed", "prepare_target", "transfer_push"):
        cmd = json.dumps({"op": op, "hostname": "127.0.0.1"})
        reply = tent_seed_sync_loader(
            s_model,
            [(cmd, torch.empty(0, dtype=torch.uint8))],
            tp_rank=0,
            tp_size=1,
            tp_cpu_group=None,
        )
        assert reply["success"] is False
        assert reply["phase"] == TentSeedSyncPhase.PRE_WRITE
        assert reply["all_terminated_confirmed"] is True
        assert "Non-contiguous" in reply["error"]


def test_tent_seed_sync_finalize_target_propagates_rank1_flush_cache_failure_and_blocks_commit(monkeypatch):
    """Item 1: If rank 1's flush_cache returns False during finalize_target at
    tp_size=2, the scheduler hook must propagate the failure across all TP
    ranks before committing weight_version or returning a success receipt."""
    from sglang.srt.managers.scheduler_components import weight_updater as sglang_sched_wu
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
    from sglang.srt.model_executor.model_runner_components import weight_updater as sglang_runner_wu
    from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater
    from sglang.srt.utils import MultiprocessingSerializer

    model = torch.nn.Linear(8, 4, bias=False)
    model._relax_tent_target_state = {"engine": None, "segments": []}
    committed_versions: list[str] = []

    monkeypatch.setattr(sglang_runner_wu, "get_model", lambda: SimpleNamespace(weight_cache_mode="off"))
    monkeypatch.setattr(sglang_runner_wu, "_unsupported_derived_weight_cache_error", lambda _m=None: None)
    monkeypatch.setattr(sglang_runner_wu, "monkey_patch_torch_reductions", lambda: None)
    monkeypatch.setattr(sglang_sched_wu.torch.distributed, "barrier", lambda *a, **kw: None)
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda _dev: SimpleNamespace(current_device=lambda: "cpu"),
    )

    def fake_all_gather_object(output_list, obj, group=None):
        output_list[0] = dict(obj, tp_rank=0)
        if "phase" in obj:
            # First all_gather_object inside tent_seed_sync_loader: both ranks deregistered MRs
            output_list[1] = dict(obj, tp_rank=1, ok=True, terminated_confirmed=True)
        else:
            # Second all_gather_object inside scheduler hook: rank 1 flush_cache failed!
            output_list[1] = {
                "tp_rank": 1,
                "ok": False,
                "error": "Cache flush failed after updating weights",
            }

    monkeypatch.setattr(tent_mod.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(tent_mod.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(tent_mod.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(tent_mod.dist, "all_gather_object", fake_all_gather_object)

    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel",
        lambda: SimpleNamespace(
            tp_rank=0,
            tp_size=2,
            pp_size=1,
            tp_group=SimpleNamespace(cpu_group="fake_tp_cpu_group"),
        ),
        raising=False,
    )

    install_tent_seed_sync_hook(SchedulerWeightUpdaterManager, WeightUpdater)

    runner_wu = WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=SimpleNamespace(),
        custom_weight_loaders={TENT_SEED_SYNC_LOADER: tent_seed_sync_loader},
        get_model=lambda: model,
        update_model_fields=lambda *a, **kw: None,
        recapture_cuda_graph=lambda: None,
        get_model_runner=lambda: SimpleNamespace(model=model),
    )
    tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(model=model, weight_updater=runner_wu),
        weight_update_runners=lambda: [("target", SimpleNamespace(weight_updater=runner_wu))],
        deserialize_own_rank=lambda payloads: MultiprocessingSerializer.deserialize(payloads[0]),
    )
    sched_wu = SchedulerWeightUpdaterManager(
        tp_worker=tp_worker,
        draft_worker=None,
        tp_cpu_group="fake_tp_cpu_group",
        memory_saver_adapter=None,
        flush_cache=lambda **kw: True,  # Rank 0 succeeds, while Rank 1 fails in fake_all_gather_object
        is_fully_idle=lambda: True,
        scheduler=SimpleNamespace(
            record_weight_version_change=lambda new_version=None: (
                committed_versions.append(new_version) if new_version is not None else None
            )
        ),
        metrics_collector=None,
    )

    payloads = encode_tent_control_payload([{"op": "finalize_target"}, {"op": "finalize_target"}])
    req = SimpleNamespace(
        serialized_named_tensors=payloads,
        load_format=TENT_SEED_SYNC_LOADER,
        flush_cache=True,
        torch_empty_cache=False,
        weight_version="v9",
        selector="target",
        disable_draft_model=True,
    )
    out = sched_wu.update_weights_from_tensor(req)
    assert out.success is False
    assert committed_versions == []
    decoded = decode_tent_control_response(
        {"success": out.success, "message": out.message},
        op="finalize_target",
        expected_tp_size=2,
    )
    assert decoded["success"] is False
    assert decoded["phase"] == TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN
    assert decoded["all_terminated_confirmed"] is False
    assert decoded["failed_ranks"] == [1]
    assert "Cache flush failed after updating weights" in decoded["error"]


def test_tent_seed_sync_execute_batch_transfer_enforces_polling_deadline(monkeypatch):
    """Item 3b: When a transfer batch remains in PENDING,
    execute_tent_batch_transfer must terminate once timeout_s elapses, free the
    batch, and return (False, False, ...) so the synchronous seed scheduler
    handler never hangs."""
    fake_tent = SimpleNamespace(
        OpCode=SimpleNamespace(WRITE=1, READ=2),
        PRIO_HIGH=0,
        TransportType=SimpleNamespace(UNSPEC=0),
        IntentType=SimpleNamespace(WEIGHT_LOADING=0),
        TransferStatusEnum=SimpleNamespace(
            INITIAL=0,
            PENDING=1,
            IN_PROGRESS=2,
            COMPLETED=3,
            FAILED=4,
            CANCELED=5,
            INVALID=6,
            TIMEOUT=7,
        ),
        Request=lambda *args: args,
    )
    monkeypatch.setitem(__import__("sys").modules, "tent", fake_tent)

    freed_bids: list[int] = []

    class _PendingEngine:
        def open_segment(self, peer_sid):
            return 1

        def allocate_transfer_batch(self, count):
            return 99

        def submit_transfer(self, bid, reqs):
            pass

        def get_transfer_status_overall(self, bid):
            return SimpleNamespace(state=fake_tent.TransferStatusEnum.PENDING)

        def free_transfer_batch(self, bid):
            freed_bids.append(bid)
            return 0

    ok, terminated, err = execute_tent_batch_transfer(
        _PendingEngine(),
        "WRITE",
        "target:15000",
        [1000],
        [2000],
        [128],
        timeout_s=0.01,
    )
    assert ok is False
    assert terminated is False
    assert freed_bids == [99]
    assert "polling timed out" in err


def test_tent_seed_sync_retire_state_preserves_unretired_state_and_readonly_seed_bypasses_writer_lock():
    """Round-4 Items 2 & 3:

    1. When unregister_local_memory_batch fails, _retire_state must preserve
       _relax_tent_target_state so a subsequent retire_target or prepare_target
       does not falsely report success.
    2. Read-only seed commands (export_seed, transfer_push) must bypass
       TokenizerControlMixin's model_update_lock.writer_lock while target
       commands (prepare_target, finalize_target, retire_target) still acquire
       writer_lock.
    3. Multi-node single-replica TP (rollout_num_gpus_per_engine > num_gpus_per_node)
       resolves to 'nccl', whereas single-node-per-replica TP4 (4 <= 8) resolves
       to 'auto'/'tent'.
    """
    model = torch.nn.Linear(4, 4, bias=False)

    class _FailingUnregEngine:
        def __init__(self):
            self.fail = True

        def unregister_local_memory_batch(self, addrs, sizes):
            if self.fail:
                raise RuntimeError("ibv_dereg_mr busy")
            return 0

    unreg_eng = _FailingUnregEngine()
    model._relax_tent_target_state = {"engine": unreg_eng, "segments": [(1000, 4096)]}

    r1 = tent_mod._run_rank_command(model, {"op": "retire_target"}, tp_rank=0, tp_size=1)
    assert r1["ok"] is False
    assert r1["terminated_confirmed"] is False
    assert hasattr(model, "_relax_tent_target_state")

    # A second retire_target while deregistration still fails must STILL report ok=False
    r2 = tent_mod._run_rank_command(model, {"op": "retire_target"}, tp_rank=0, tp_size=1)
    assert r2["ok"] is False
    assert r2["terminated_confirmed"] is False

    # And prepare_target must refuse to overwrite an unretired target state
    r_prep = tent_mod._run_rank_command(model, {"op": "prepare_target"}, tp_rank=0, tp_size=1)
    assert r_prep["ok"] is False
    assert r_prep["phase"] == TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN

    # Once deregistration succeeds, the state is retired and removed
    unreg_eng.fail = False
    r3 = tent_mod._run_rank_command(model, {"op": "retire_target"}, tp_rank=0, tp_size=1)
    assert r3["ok"] is True
    assert not hasattr(model, "_relax_tent_target_state")

    # Multi-node single-replica TP (8 GPUs/node, 16 GPUs/engine) -> nccl; TP4 (4 <= 8) -> auto
    args_multinode_tp = SimpleNamespace(
        fully_async=True,
        hybrid=False,
        colocate=False,
        rollout_external=False,
        enable_mtp_training=False,
        sglang_pp_size=1,
        rollout_num_gpus_per_engine=16,
        num_gpus_per_node=8,
    )
    assert resolve_scale_weight_sync_backend(args_multinode_tp) == "nccl"
    args_tp4 = SimpleNamespace(**{**args_multinode_tp.__dict__, "rollout_num_gpus_per_engine": 4})
    assert resolve_scale_weight_sync_backend(args_tp4) == "auto"

    # Read-only seed commands vs target commands on _is_readonly_tent_seed_request
    seed_export_req = SimpleNamespace(
        load_format=TENT_SEED_SYNC_LOADER,
        weight_version=None,
        flush_cache=False,
        abort_all_requests=False,
        serialized_named_tensors=encode_tent_control_payload([{"op": "export_seed"}]),
    )
    seed_push_req = SimpleNamespace(
        load_format=TENT_SEED_SYNC_LOADER,
        weight_version=None,
        flush_cache=False,
        abort_all_requests=False,
        serialized_named_tensors=encode_tent_control_payload([{"op": "transfer_push"}]),
    )
    target_prep_req = SimpleNamespace(
        load_format=TENT_SEED_SYNC_LOADER,
        weight_version=None,
        flush_cache=False,
        abort_all_requests=False,
        serialized_named_tensors=encode_tent_control_payload([{"op": "prepare_target"}]),
    )
    assert tent_mod._is_readonly_tent_seed_request(seed_export_req) is True
    assert tent_mod._is_readonly_tent_seed_request(seed_push_req) is True
    assert tent_mod._is_readonly_tent_seed_request(target_prep_req) is False


def test_tent_seed_sync_parent_tokenizer_hook_bypasses_writer_lock_while_reader_lock_held():
    """Round-5 Issue 2: When an in-flight generation holds
    TokenizerManager.model_update_lock.reader_lock in the parent process, read-
    only TENT seed requests (export_seed, transfer_push) must bypass
    writer_lock on both TokenizerControlMixin and TokenizerCommunicatorMixin,
    while write/target requests still acquire writer_lock."""
    import asyncio

    writer_attempts: list[str] = []

    class _FakeRWLock:
        def __init__(self) -> None:
            self.reader_count = 0
            self.writer_acquired = False

        @property
        def writer_lock(self):
            lock = self

            class _WriterCtx:
                async def __aenter__(self_ctx):
                    writer_attempts.append("enter_writer")
                    if lock.reader_count > 0:
                        raise RuntimeError("Deadlock: writer_lock blocked by active reader_lock")
                    lock.writer_acquired = True
                    return None

                async def __aexit__(self_ctx, exc_type, exc, tb):
                    lock.writer_acquired = False
                    return False

            return _WriterCtx()

    class _FakeTokenizerMixin:
        def __init__(self) -> None:
            self.model_update_lock = _FakeRWLock()
            self.is_pause = False

        async def update_weights_from_tensor(self, obj, request=None):
            if not self.is_pause:
                async with self.model_update_lock.writer_lock:
                    return True, f"updated:{obj.load_format}"
            return True, f"paused:{obj.load_format}"

    tent_mod._install_tokenizer_control_hook(_FakeTokenizerMixin)
    mgr = _FakeTokenizerMixin()
    # Simulate an active in-flight generation holding reader_lock
    mgr.model_update_lock.reader_count = 1

    seed_export_req = SimpleNamespace(
        load_format=TENT_SEED_SYNC_LOADER,
        weight_version=None,
        flush_cache=False,
        abort_all_requests=False,
        serialized_named_tensors=encode_tent_control_payload([{"op": "export_seed"}]),
    )
    seed_push_req = SimpleNamespace(
        load_format=TENT_SEED_SYNC_LOADER,
        weight_version=None,
        flush_cache=False,
        abort_all_requests=False,
        serialized_named_tensors=encode_tent_control_payload([{"op": "transfer_push"}]),
    )
    target_prep_req = SimpleNamespace(
        load_format=TENT_SEED_SYNC_LOADER,
        weight_version=None,
        flush_cache=False,
        abort_all_requests=False,
        serialized_named_tensors=encode_tent_control_payload([{"op": "prepare_target"}]),
    )

    # Read-only seed requests complete immediately without touching real writer_lock
    ok_exp, msg_exp = asyncio.run(mgr.update_weights_from_tensor(seed_export_req))
    ok_push, msg_push = asyncio.run(mgr.update_weights_from_tensor(seed_push_req))
    assert ok_exp is True and msg_exp == f"updated:{TENT_SEED_SYNC_LOADER}"
    assert ok_push is True and msg_push == f"updated:{TENT_SEED_SYNC_LOADER}"
    assert writer_attempts == []
    # Original model_update_lock is restored after the call
    assert isinstance(mgr.model_update_lock, _FakeRWLock)

    # Target/write requests MUST still attempt writer_lock (and block when reader_lock is held)
    try:
        asyncio.run(mgr.update_weights_from_tensor(target_prep_req))
        raise AssertionError("Expected target request to acquire writer_lock")
    except RuntimeError as exc:
        assert "writer_lock blocked by active reader_lock" in str(exc)
    assert writer_attempts == ["enter_writer"]

