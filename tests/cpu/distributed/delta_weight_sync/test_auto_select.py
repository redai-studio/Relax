# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU / Gloo tests for PR 3 auto_select calibration and pause-window
retire."""

from __future__ import annotations

import socket
from contextlib import closing
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.backends.sglang.delta_weight_sync.delta_loader import (
    _get_state,
    control,
    decode_command,
    encode_command,
    install_reply_forwarder,
)
from relax.distributed.delta_weight_sync.auto_select import AutoSelectController, AutoSelectPhase
from relax.distributed.delta_weight_sync.codec import DeltaWeight, schema_digest
from relax.distributed.delta_weight_sync.config import DeltaSyncConfig
from relax.distributed.delta_weight_sync.driver import EngineEndpoint, ShardDeltaExporter


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _ToyModel(torch.nn.Module):
    def __init__(self, values: torch.Tensor) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(values.clone())

    def load_weights(self, weights):
        for name, tensor in weights:
            if name == "weight":
                self.weight.data.copy_(tensor)


class _ToySource:
    """Minimal source matching ShardDeltaExporter's contract."""

    def __init__(self) -> None:
        self.schema: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}

    def param_filter_override(self, *, active: bool | None) -> None:
        pass

    def frozen_shards(self) -> set[str]:
        return set()

    def prepare(self, group: Any) -> None:
        pass

    def preserved_native_names(self) -> set[str]:
        return set()

    def chunks(self, live_shards, prev_inputs, **_kwargs):
        cur = live_shards["weight"]
        prev = prev_inputs.get("weight")
        diff = torch.nonzero(cur.view(torch.uint16) != prev.view(torch.uint16), as_tuple=False).view(-1)
        if diff.numel() == 0:
            return
        yield [
            DeltaWeight(
                name="weight",
                shape=tuple(cur.shape),
                dtype=cur.dtype,
                positions=diff.to(torch.int32),
                values=cur.view(-1)[diff].clone(),
            )
        ]


class _FakeUpdaterManager:
    def __init__(self, model: torch.nn.Module) -> None:
        self.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(model=model))

    def update_weights_from_tensor(self, recv_req: Any) -> Any:
        from sglang.srt.utils import MultiprocessingSerializer

        weights = MultiprocessingSerializer.deserialize(recv_req.serialized_named_tensors[0])
        control(self.tp_worker.model_runner.model, weights)
        return SimpleNamespace(success=True, message="ok")

    def update_weights_from_distributed(self, recv_req: Any) -> Any:
        return SimpleNamespace(success=True, message="ok")

    def record_weight_version_after_update(self, weight_version: Any) -> None:
        pass


def test_auto_select_disabled_cases():
    assert AutoSelectController(DeltaSyncConfig(auto_select=True)).enabled is True
    assert AutoSelectController(DeltaSyncConfig(auto_select=False)).enabled is False
    assert AutoSelectController(DeltaSyncConfig(auto_select=False)).phase == AutoSelectPhase.DECIDED_DELTA
    assert AutoSelectController(DeltaSyncConfig(auto_select=True, full_only=True)).enabled is False
    assert AutoSelectController(DeltaSyncConfig(auto_select=True, verify_every=1)).enabled is False


def test_native_catalog_observer_and_adopt_native_base():
    model = _ToyModel(torch.zeros(8, dtype=torch.bfloat16))
    mgr = _FakeUpdaterManager(model)
    install_reply_forwarder(_FakeUpdaterManager)

    req = SimpleNamespace(
        names=["weight"],
        shapes=[[8]],
        dtypes=["bfloat16"],
        weight_version="2",
    )
    res = mgr.update_weights_from_distributed(req)
    assert res.success is True
    state = _get_state(model)
    assert state.native_version == "2"
    assert state.native_catalog == {"weight": ([8], "bfloat16")}

    digest = schema_digest({"weight": ([8], "bfloat16")})
    control(
        model,
        encode_command(
            "begin",
            {
                "version": "3",
                "seed": False,
                "base": "2",
                "adopt_native_base": True,
                "expected_schema_digest": digest,
                "expected_schema_count": 1,
            },
        ),
    )
    assert state.committed_version == "2"

    with pytest.raises(RuntimeError, match="Cannot adopt native FULL base"):
        control(
            model,
            encode_command(
                "begin",
                {
                    "version": "4",
                    "seed": False,
                    "base": "99",
                    "adopt_native_base": True,
                    "expected_schema_digest": digest,
                    "expected_schema_count": 1,
                },
            ),
        )


def _receiver_proc(req_q: Any, resp_q: Any) -> None:
    """Dedicated OS process simulating an SGLang TP0 worker."""
    model = _ToyModel(torch.zeros(8, dtype=torch.bfloat16))
    mgr = _FakeUpdaterManager(model)
    install_reply_forwarder(_FakeUpdaterManager)
    while True:
        item = req_q.get()
        if item is None:
            break
        kind = item[0]
        if kind == "native":
            _, values_list, version = item
            model.weight.data.copy_(torch.tensor(values_list, dtype=torch.bfloat16))
            mgr.update_weights_from_distributed(
                SimpleNamespace(names=["weight"], shapes=[[8]], dtypes=["bfloat16"], weight_version=version)
            )
            resp_q.put({"ok": True})
        elif kind == "rpc":
            _, serialized_list, weight_version = item
            from sglang.srt.utils import MultiprocessingSerializer

            cmd = decode_command(MultiprocessingSerializer.deserialize(serialized_list[0]))
            try:
                res = mgr.update_weights_from_tensor(SimpleNamespace(serialized_named_tensors=serialized_list))
                msg = res.message
                if cmd["op"] == "finalize" and weight_version is not None:
                    msg = f"{msg} Weight version updated to {weight_version}."
                resp_q.put({"success": res.success, "message": msg, "op": cmd["op"]})
            except Exception as exc:
                resp_q.put({"success": False, "message": f"{type(exc).__name__}: {exc}", "op": cmd["op"]})
        elif kind == "inspect":
            st = _get_state(model)
            resp_q.put(
                {
                    "weight": model.weight.data.float().tolist(),
                    "has_group": st.sync_group is not None,
                    "committed": st.committed_version,
                }
            )


def _gloo_auto_select_worker(
    rank: int, world_size: int, port: int, scenario: str, req_q: Any, resp_q: Any, result_q: Any
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        gloo = dist.new_group(backend="gloo")
        cfg = DeltaSyncConfig(transport="gloo", auto_select=True, sender_pipeline=False, sync_timeout_s=20)
        source = _ToySource()
        rpc_ops: list[str] = []

        def fake_rpc(_ep, serialized_list, *, timeout_s: float, weight_version: str | None = None):
            req_q.put(("rpc", serialized_list, weight_version))
            out = resp_q.get(timeout=timeout_s)
            rpc_ops.append(out["op"])
            return {"success": out["success"], "message": out["message"]}

        exporter = ShardDeltaExporter(
            source,
            snapshot_budget_bytes=16 << 20,
            config=cfg,
            rpc_sender=fake_rpc,
            master_host_fn=lambda: "127.0.0.1",
        )
        ep = EngineEndpoint(actor_id="r0", base_url="http://127.0.0.1:1", tp_size=1)

        import relax.distributed.delta_weight_sync.driver as drv_mod

        orig_mono = drv_mod.time.monotonic
        live = torch.arange(8, dtype=torch.bfloat16)

        def _run_native_step(version: str, *, capture: bool, confirm: bool = True, dur: float = 1.0) -> None:
            with exporter.publication(gloo):
                exporter._pub_started = orig_mono() - dur
                if rank == 0:
                    req_q.put(("native", live.float().tolist(), version))
                    assert resp_q.get(timeout=10)["ok"] is True
                if exporter.should_record_native_catalog():
                    exporter.record_native_catalog([("weight", live)])
                if capture:
                    exporter.capture_native_baseline(lambda: {"weight": live}, version=version, group=gloo)
                    exporter.finish_delivery()
                if not confirm and rank == 0:
                    exporter.recipients_confirmed = False

        # Step 0: SEED (native FULL)
        assert exporter.auto_select.phase == AutoSelectPhase.SEED
        _run_native_step("1", capture=False, dur=5.0)
        assert exporter.auto_select.phase == AutoSelectPhase.PROBE_FULL

        if scenario == "abort_excludes_sample":
            _run_native_step("2", capture=True, confirm=False, dur=10.0)
            assert exporter.auto_select.phase == AutoSelectPhase.PROBE_FULL
            assert exporter.auto_select.probe_full_s is None

        # Step 1: PROBE_FULL (native FULL + baseline snapshot)
        full_dur = (
            10.0
            if scenario in ("delta_wins", "abort_excludes_sample", "probe_delta_abort_reuses_group")
            else (2.0 if scenario == "full_wins" else 4.0)
        )
        live = live + 1.0
        _run_native_step("2", capture=True, dur=full_dur)
        assert exporter.auto_select.phase == AutoSelectPhase.PROBE_DELTA
        assert exporter._acknowledged_bank is not None

        if scenario == "probe_delta_abort_reuses_group":
            # PROBE_DELTA v3 finalizes on receiver, then Router confirmation fails ->
            # falls back to PROBE_FULL while keeping sync_group alive; native FULL v4
            # commits a new baseline and v5 MUST adopt native v4 even with reconnected=False.
            live = live.clone()
            live[2] = 42.0
            with exporter.publication(gloo):
                res_abort = exporter.synchronize(
                    lambda: {"weight": live}, endpoints=[ep] if rank == 0 else [], version="3", group=gloo
                )
                exporter.finish_delivery()
                if rank == 0:
                    exporter.recipients_confirmed = False
            assert res_abort["mode"] == "delta"
            assert exporter.auto_select.phase == AutoSelectPhase.PROBE_FULL
            if rank == 0:
                assert exporter.sync_group is not None
            live = live + 1.0
            _run_native_step("4", capture=True, dur=10.0)
            assert exporter.auto_select.phase == AutoSelectPhase.PROBE_DELTA

        # Step 2: PROBE_DELTA (sparse delta adopting native base — NO re-seed!)
        live = live.clone()
        live[3] = 99.0
        delta_ver = "5" if scenario == "probe_delta_abort_reuses_group" else "3"
        delta_dur = (
            2.0
            if scenario in ("delta_wins", "abort_excludes_sample", "probe_delta_abort_reuses_group")
            else (5.0 if scenario == "full_wins" else 4.0)
        )
        fixed_t = orig_mono()
        if scenario == "tie_picks_full":
            drv_mod.time.monotonic = lambda: fixed_t
            exporter.auto_select.probe_full_s = 4.0
        try:
            with exporter.publication(gloo):
                res = exporter.synchronize(
                    lambda: {"weight": live}, endpoints=[ep] if rank == 0 else [], version=delta_ver, group=gloo
                )
                exporter.finish_delivery()
                # Pin synthetic outer duration after real sync so cold-import time does not skew verdict.
                exporter._pub_started = (fixed_t if scenario == "tie_picks_full" else orig_mono()) - delta_dur
        finally:
            drv_mod.time.monotonic = orig_mono

        assert res["mode"] == "delta"
        if rank == 0:
            req_q.put(("inspect",))
            snap = resp_q.get(timeout=10)
            assert snap["weight"] == live.float().tolist()

        if scenario in ("delta_wins", "abort_excludes_sample", "probe_delta_abort_reuses_group"):
            assert exporter.auto_select.phase == AutoSelectPhase.DECIDED_DELTA
            assert exporter.pending_retire is False
            assert exporter._acknowledged_bank is not None
            assert "retire" not in rpc_ops
        else:
            assert exporter.auto_select.phase == AutoSelectPhase.DECIDED_FULL
            assert exporter.pending_retire is True
            # Sender snapshots freed immediately upon verdict, WITHOUT calling retire during generation!
            assert exporter._acknowledged_bank is None
            assert exporter._spare_bank is None
            assert "retire" not in rpc_ops
            # Next pause window safely retires receiver & destroys sync group.
            exporter.retire_in_pause_window([ep] if rank == 0 else [], group=gloo)
            assert exporter.pending_retire is False
            assert exporter.sync_group is None
            if rank == 0:
                assert "retire" in rpc_ops
                req_q.put(("inspect",))
                snap2 = resp_q.get(timeout=10)
                assert snap2["has_group"] is False

        if rank == 0:
            result_q.put((scenario, exporter.auto_select.phase.value, list(rpc_ops)))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "scenario",
    ["delta_wins", "full_wins", "tie_picks_full", "abort_excludes_sample", "probe_delta_abort_reuses_group"],
)
def test_auto_select_gloo_end_to_end(scenario: str):
    port = _free_port()
    ctx = mp.get_context("spawn")
    req_q = ctx.Queue()
    resp_q = ctx.Queue()
    result_q = ctx.Queue()
    recv = ctx.Process(target=_receiver_proc, args=(req_q, resp_q))
    recv.start()
    try:
        mp.spawn(_gloo_auto_select_worker, args=(2, port, scenario, req_q, resp_q, result_q), nprocs=2, join=True)
        got_scenario, phase, rpc_ops = result_q.get(timeout=15)
        assert got_scenario == scenario
        if scenario in ("delta_wins", "abort_excludes_sample", "probe_delta_abort_reuses_group"):
            assert phase == "decided_delta"
            assert "retire" not in rpc_ops
        else:
            assert phase == "decided_full"
            assert "retire" in rpc_ops
    finally:
        req_q.put(None)
        recv.join(timeout=10)
        if recv.is_alive():
            recv.kill()


def test_guarded_native_bucket_defers_lock_acquire_and_release_errors(monkeypatch):
    from relax.distributed.checkpoint_service.backends.device_direct import DeviceDirectBackend

    backend = DeviceDirectBackend.__new__(DeviceDirectBackend)
    backend._guard_native_rollout_sync = True
    backend._native_rollout_sync_error = None
    backend._group_name = "g0"
    backend.weight_version = 1
    backend.rollout_topology = {}
    backend._model_update_groups = None
    backend.delta_exporter = None

    class _FailingLock:
        def __init__(self, *, fail_acquire: bool) -> None:
            self.fail_acquire = fail_acquire
            self.acquire = SimpleNamespace(remote=lambda: "acq")
            self.release = SimpleNamespace(remote=lambda: "rel")

    monkeypatch.setattr(
        "relax.distributed.checkpoint_service.backends.device_direct.ray.get",
        lambda ref: (_ for _ in ()).throw(RuntimeError("lock acquire failed")) if ref == "acq" else True,
    )
    backend.lock = _FailingLock(fail_acquire=True)
    # Must defer error instead of raising out of mid-pass bucket loop.
    backend._update_bucket_weights_from_distributed([("w", torch.zeros(2, dtype=torch.bfloat16))])
    assert isinstance(backend._native_rollout_sync_error, RuntimeError)
    assert "lock acquire failed" in str(backend._native_rollout_sync_error)
    # Subsequent mid-pass buckets short-circuit cleanly while error is recorded.
    backend._update_bucket_weights_from_distributed([("w2", torch.zeros(2, dtype=torch.bfloat16))])

    # Lock release error after completed broadcast is also deferred under guard.
    backend._native_rollout_sync_error = None
    backend._batch_request = lambda *_a, **_kw: []
    monkeypatch.setattr(
        "relax.distributed.checkpoint_service.backends.device_direct.ray.get",
        lambda ref: (
            (_ for _ in ()).throw(RuntimeError("lock release failed"))
            if ref == "rel"
            else (True if ref == "acq" else [])
        ),
    )
    backend._update_bucket_weights_from_distributed([])
    assert isinstance(backend._native_rollout_sync_error, RuntimeError)
    assert "lock release failed" in str(backend._native_rollout_sync_error)
