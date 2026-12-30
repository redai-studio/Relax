# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU/Gloo tests for 4-step auto_select and safe pause-window retire."""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.backends.sglang.delta_weight_sync import delta_loader
from relax.distributed.delta_weight_sync import transport
from relax.distributed.delta_weight_sync.auto_select import AutoSelectController, AutoSelectPhase
from relax.distributed.delta_weight_sync.codec import DeltaWeight, schema_digest
from relax.distributed.delta_weight_sync.config import DeltaSyncConfig
from relax.distributed.delta_weight_sync.driver import EngineEndpoint, NativeFullFallback, ShardDeltaExporter
from relax.distributed.delta_weight_sync.sparse_gather import changed_words


def _ok_reply(op: str, replies: list[dict]) -> dict:
    return {"success": True, "message": json.dumps({"op": op, "replies": replies})}


@contextmanager
def _single_rank_gloo():
    dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


class _ToyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16), requires_grad=False)

    def load_weights(self, weights) -> None:
        for name, tensor in weights:
            assert name == "layer.0.w"
            self.w.data.copy_(tensor)


class _ToySource:
    def __init__(self) -> None:
        self.schema: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}

    param_filter_override = lambda self, *, active: None
    frozen_shards = lambda self: set()
    preserved_native_names = lambda self: set()
    prepare = lambda self, group: None

    def seed(self, shards, *, backup_done=None):
        items = list(shards.items())
        self.schema = {k: (tuple(v.shape), v.dtype) for k, v in items}
        yield items

    def dense_chunks(self, entries, *, verify: bool = False, max_bytes: int | None = None):
        yield [DeltaWeight(k, tuple(v.shape), v.dtype, None, v.reshape(-1), verify=verify) for k, v in entries]

    def chunks(self, live_shards, prev_inputs, **kwargs):
        cur, prev = live_shards["layer.0.w"], prev_inputs["layer.0.w"]
        idx = torch.nonzero(changed_words(cur, prev).reshape(-1), as_tuple=False).reshape(-1).to(torch.int32)
        if idx.numel():
            yield [DeltaWeight("layer.0.w", tuple(cur.shape), cur.dtype, idx, cur.reshape(-1)[idx.long()])]


class _FakeUpdaterManager:
    def __init__(self, model: torch.nn.Module) -> None:
        self._model = model

    def _select_runners(self, _mode: str):
        return [(0, SimpleNamespace(weight_updater=SimpleNamespace(get_model=lambda: self._model)))]

    def update_weights_from_distributed(self, recv_req: Any):
        return SimpleNamespace(success=True, message="ok")

    def record_weight_version_after_update(self, weight_version: Any):
        return None

    def update_weights_from_tensor(self, weights):
        delta_loader.control(self._model, weights)
        return SimpleNamespace(success=True, message="ok")


def _make_stub_backend(monkeypatch, *, topology: dict, delta_exporter: Any):
    from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
    from relax.distributed.checkpoint_service.backends import device_direct

    be = object.__new__(device_direct.DeviceDirectBackend)
    be.args = SimpleNamespace(
        rollout_num_gpus_per_engine=1,
        hybrid=False,
        offload_rollout=False,
        train_backend="megatron",
        qwen_ple_skip_frozen_sync=False,
    )
    be.role_info = SimpleNamespace(role_name="actor")
    be.model, be.weight_version, be.delta_exporter = [], 1, delta_exporter
    be.param_filter = WeightSyncFilter(be.args, [])
    be.rollout_topology = dict(topology)
    be.rollout_engines = {
        int(k): SimpleNamespace(
            health=SimpleNamespace(remote=lambda **_kw: True),
            make_request=SimpleNamespace(remote=lambda *_a, **_kw: {"success": True}),
            flush_cache=SimpleNamespace(remote=lambda **_kw: None),
        )
        for k in topology
    }
    be._model_update_groups = object()
    be._rollout_topology_signature = be._rollout_topology_signature_of(topology)
    be._native_group_topology_signature = be._rollout_topology_signature
    be._is_pp_src_rank = True
    be._group_name = "slime-pp_0"
    be._weights_getter = lambda: {"layer.0.w": torch.ones((4, 4), dtype=torch.bfloat16)}
    be._lora_enabled = be._lora_merge_mode = be._lora_adapter_mode = be._lora_skip_rollout_base = False
    be._managed_lora_publisher = be.quantization_config = None
    be._use_bridge = be._use_shard_p2p = be._skip_empty_actor_fwd_ref_sync = False
    be._raw_sync_world_size = be._raw_target_world_size = 1
    be._megatron = SimpleNamespace(
        mpu=SimpleNamespace(
            get_data_parallel_rank=lambda **_kw: 0,
            get_tensor_model_parallel_rank=lambda: 0,
            get_pipeline_model_parallel_rank=lambda: 0,
        )
    )
    be._healthcheck_rollout_engines = lambda *_a, **_kw: set()
    be._run_distributed_weight_passes = lambda **_kw: None
    monkeypatch.setattr(device_direct.ray, "get", lambda x, **_kw: x)
    monkeypatch.setattr(device_direct.ray, "kill", lambda *_a, **_kw: None)
    monkeypatch.setattr(device_direct.device_module, "empty_cache", lambda: None)
    return device_direct, be


@pytest.mark.parametrize(
    ("overrides", "expected_enabled"),
    [
        ({}, True),
        ({"auto_select": False}, False),
        ({"auto_select": True, "full_only": True}, False),
        ({"auto_select": True, "verify_every": 1}, False),
        ({"auto_select": True, "anchor_interval": 1}, False),
    ],
)
def test_auto_select_disabled_cases(overrides, expected_enabled):
    ctrl = AutoSelectController(DeltaSyncConfig(**overrides))
    assert ctrl.enabled is expected_enabled
    assert ctrl.phase == (AutoSelectPhase.SEED if expected_enabled else AutoSelectPhase.DECIDED_DELTA)


def test_native_catalog_observer_and_adopt_native_base():
    model = _ToyModel()
    delta_loader.install_reply_forwarder(_FakeUpdaterManager)
    mgr = _FakeUpdaterManager(model)
    assert mgr.update_weights_from_tensor(delta_loader.encode_command("observe_native", {"enabled": True})).success
    req = SimpleNamespace(names=["layer.0.w"], shapes=[[4, 4]], dtypes=["bfloat16"], weight_version="1")
    mgr.update_weights_from_distributed(req)
    mgr.record_weight_version_after_update("2")

    # Adopting matching catalog succeeds and allows a subsequent normal delta begin(base="2").
    digest = schema_digest({"layer.0.w": ([4, 4], "bfloat16")})
    res = mgr.update_weights_from_tensor(
        delta_loader.encode_command(
            "begin",
            {
                "version": "3",
                "seed": False,
                "base": "2",
                "verify": False,
                "adopt_native_base": True,
                "expected_schema_digest": digest,
                "expected_schema_count": 1,
            },
        )
    )
    assert res.success is True
    follow_up = mgr.update_weights_from_tensor(
        delta_loader.encode_command("begin", {"version": "3b", "seed": False, "base": "2", "verify": False})
    )
    assert follow_up.success is True

    # Mismatched digest or version fails cleanly without adopting.
    bad = mgr.update_weights_from_tensor(
        delta_loader.encode_command(
            "begin",
            {
                "version": "4",
                "seed": False,
                "base": "2",
                "verify": False,
                "adopt_native_base": True,
                "expected_schema_digest": "wrong",
                "expected_schema_count": 1,
            },
        )
    )
    assert bad.success is False and "Cannot adopt native FULL base" in bad.message


def _receiver_proc(req_q: Any, resp_q: Any) -> None:
    from sglang.srt.utils import MultiprocessingSerializer

    dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
    model = _ToyModel()
    model._relax_delta_tp_context = (0, 1, 1, 1, None)
    delta_loader.install_reply_forwarder(_FakeUpdaterManager)
    mgr = _FakeUpdaterManager(model)
    try:
        while (item := req_q.get(timeout=60)) is not None:
            kind, payload = item
            if kind == "native":
                name, tensor, version = payload
                model.w.data.copy_(tensor)
                mgr.update_weights_from_distributed(
                    SimpleNamespace(
                        names=[name], shapes=[list(tensor.shape)], dtypes=["bfloat16"], weight_version=version
                    )
                )
                resp_q.put({"ok": True})
            elif kind == "rpc":
                res = mgr.update_weights_from_tensor(MultiprocessingSerializer.deserialize(payload))
                resp_q.put({"success": res.success, "message": res.message})
            elif kind == "state":
                st = delta_loader._get_state(model)
                resp_q.put((model.w.detach().clone(), st.sync_group is None, st.committed_version))
    finally:
        dist.destroy_process_group()


def _gloo_auto_select_worker(rank: int, init_method: str, scenario: str, req_q: Any, resp_q: Any, out_q: Any) -> None:
    if rank == 0:
        from sglang.srt.utils import MultiprocessingSerializer  # noqa: F401 - warm before deadline starts

    dist.init_process_group(backend="gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        group = dist.new_group(ranks=[0, 1], backend="gloo")
        ep = EngineEndpoint("eng-0", "http://127.0.0.1:0", 1)
        cfg = DeltaSyncConfig(
            transport="gloo",
            auto_select=True,
            staging_budget_bytes=1 << 20,
            receiver_gpu_budget_bytes=4 << 20,
            bucket_bytes=1 << 20,
            sync_timeout_s=60,
        )
        exp = ShardDeltaExporter(_ToySource(), snapshot_budget_bytes=8 << 20, config=cfg)

        if rank == 0:

            def http_handler(req: httpx.Request) -> httpx.Response:
                if req.url.path == "/server_info":
                    return httpx.Response(200, json={"custom_weight_loader": [delta_loader.DELTA_LOADER]})
                req_q.put(("rpc", json.loads(req.content)["serialized_named_tensors"][0]))
                return httpx.Response(200, json=resp_q.get(timeout=30))

            exp._http_client = httpx.Client(transport=httpx.MockTransport(http_handler))
            exp._resolve_host = lambda: "127.0.0.1"

        import relax.distributed.delta_weight_sync.driver as drv_mod

        orig_mono = drv_mod.time.monotonic

        def step_native(w: torch.Tensor, version: str, dur_s: float, *, confirm: bool = True) -> None:
            try:
                with exp.publication(group):
                    exp._pub_started = 0.0
                    if exp.auto_select.should_record_native_catalog():
                        exp.enable_native_observation([ep], group=group)
                        exp.record_native_catalog([("layer.0.w", w)])
                    if rank == 0:
                        req_q.put(("native", ("layer.0.w", w.clone(), version)))
                        assert resp_q.get(timeout=15)["ok"]
                    if exp.auto_select.should_capture_baseline():
                        exp.capture_native_baseline(lambda: {"layer.0.w": w}, version=version, group=group)
                        exp.finish_delivery()
                    drv_mod.time.monotonic = lambda: dur_s if rank == 0 else 999.0
                    exp.recipients_confirmed = confirm
            finally:
                drv_mod.time.monotonic = orig_mono

        def step_delta(w: torch.Tensor, version: str, dur_s: float, *, confirm: bool = True) -> dict:
            res: dict = {}
            with exp.publication(group):
                exp._pub_started = 0.0
                res = exp.synchronize(lambda: {"layer.0.w": w}, endpoints=[ep], version=version, group=group)
                exp.finish_delivery()
                drv_mod.time.monotonic = lambda: dur_s if rank == 0 else 999.0
                exp.recipients_confirmed = confirm
            drv_mod.time.monotonic = orig_mono
            return res

        w0 = torch.zeros((4, 4), dtype=torch.bfloat16)
        w1 = torch.ones((4, 4), dtype=torch.bfloat16)
        w2 = w1.clone()
        w2[0, 0] = 7.0

        # Step 0: SEED -> PROBE_FULL
        step_native(w0, "0", dur_s=5.0)
        assert exp.auto_select.phase == AutoSelectPhase.PROBE_FULL

        if scenario == "topo_reset":
            exp.on_topology_changed()
            assert exp.auto_select.phase == AutoSelectPhase.SEED
            step_native(w0, "0b", dur_s=5.0)
            assert exp.auto_select.phase == AutoSelectPhase.PROBE_FULL

        # Step 1: PROBE_FULL -> PROBE_DELTA (stages baseline snapshot)
        step_native(w1, "1", dur_s=2.0)
        assert exp.auto_select.phase == AutoSelectPhase.PROBE_DELTA

        if scenario == "abort_retry":
            step_delta(w2, "2", dur_s=0.5, confirm=False)
            assert exp.auto_select.phase == AutoSelectPhase.PROBE_FULL
            step_native(w1, "2b", dur_s=2.0)
            assert exp.auto_select.phase == AutoSelectPhase.PROBE_DELTA

        # Step 2: PROBE_DELTA adopts native baseline directly without re-seeding.
        delta_dur = (
            0.5 if scenario in ("delta_faster", "topo_reset", "abort_retry") else (2.0 if scenario == "tie" else 3.0)
        )
        res = step_delta(w2, "3", dur_s=delta_dur)
        assert res["mode"] == "delta"

        if delta_dur < 2.0:
            assert exp.auto_select.phase == AutoSelectPhase.DECIDED_DELTA
            assert exp.auto_select.pending_retire is False and exp._acknowledged_bank is not None
            if scenario == "topo_reset":
                # Rollback republishes to restored engines before the outer publication commits.
                with exp.publication(group):
                    exp.synchronize(lambda: {"layer.0.w": w1}, endpoints=[ep], version="4", group=group)
                    exp.finish_delivery()
                    candidate_bank = exp._pending_bank
                    exp.on_topology_changed()
                    restored = EngineEndpoint("restored", ep.base_url, ep.tp_size)
                    exp.synchronize(lambda: {"layer.0.w": w2}, endpoints=[restored], version="5", group=group)
                    assert exp._pending_bank is candidate_bank
                    assert not exp._pending_delivered
                    exp.finish_delivery()
                assert exp.acknowledged_version == "5"
        else:
            assert exp.auto_select.phase == AutoSelectPhase.DECIDED_FULL
            assert exp.auto_select.pending_retire is True and exp._acknowledged_bank is None
            # Next pause window retires receiver cleanly.
            exp.retire_in_pause_window([ep], group=group)
            assert exp.auto_select.pending_retire is False and exp.sync_group is None

        if rank == 0:
            req_q.put(("state", None))
            rx_w, rx_closed, _ = resp_q.get(timeout=10)
            assert torch.equal(rx_w, w2)
            assert rx_closed is (delta_dur >= 2.0)
        exp.disconnect(group=group, retire_receivers=(delta_dur < 2.0))
        out_q.put((rank, exp.auto_select.phase.value))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("scenario", ["delta_faster", "full_faster", "tie", "topo_reset", "abort_retry"])
def test_auto_select_gloo_end_to_end(scenario: str, tmp_path):
    ctx = mp.get_context("spawn")
    req_q, resp_q, out_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
    rx = ctx.Process(target=_receiver_proc, args=(req_q, resp_q))
    rx.start()
    try:
        init_method = (tmp_path / "gloo").as_uri()
        mp.spawn(_gloo_auto_select_worker, args=(init_method, scenario, req_q, resp_q, out_q), nprocs=2, join=True)
        res = dict(out_q.get(timeout=10) for _ in range(2))
        assert res[0] == res[1]
    finally:
        req_q.put(None)
        rx.join(timeout=15)
        assert rx.exitcode == 0


def test_topology_change_in_decided_delta_invalidates_stale_native_group(monkeypatch):
    topo_a = {"0": {"ip": "127.0.0.1", "port": 8000, "metadata": {"actor_id": "a", "num_gpus_per_engine": 1}}}
    topo_b = {"0": {"ip": "127.0.0.1", "port": 8001, "metadata": {"actor_id": "b", "num_gpus_per_engine": 1}}}
    exp = ShardDeltaExporter(
        _ToySource(), snapshot_budget_bytes=8 << 20, config=DeltaSyncConfig(transport="gloo", auto_select=False)
    )
    device_direct, be = _make_stub_backend(monkeypatch, topology=topo_a, delta_exporter=exp)
    rebuilds: list[str] = []
    be._rebuild_rollout_process_group = lambda: (
        rebuilds.append(be.rollout_topology["0"]["metadata"]["actor_id"])
        or setattr(be, "_native_group_topology_signature", be._rollout_topology_signature_of(be.rollout_topology))
    )
    be._cleanup_rollout_engines = lambda: be.rollout_engines.clear()
    be._create_rollout_engines = lambda topo: be.rollout_engines.update({int(k): SimpleNamespace() for k in topo})

    with _single_rank_gloo() as gloo:
        monkeypatch.setattr(device_direct, "get_gloo_group", lambda: gloo)
        be.init_process_group_for_rollout({"nodes": {"rollout": topo_b}})
        assert rebuilds == [] and be._native_group_topology_signature is None
        be._rebuild_native_rollout_groups_for_fallback()
        assert rebuilds == ["b"]


def test_pause_window_retire_retries_unconfirmed_and_preserves_group_on_destroy_error(monkeypatch):
    ep0, ep1 = EngineEndpoint("e0", "http://127.0.0.1:9100", 1), EngineEndpoint("e1", "http://127.0.0.1:9101", 1)
    fail_e1 = [True]
    seen_ports: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_ports.append(req.url.port)
        if req.url.port == 9101 and fail_e1[0]:
            raise httpx.ConnectError("transient")
        return httpx.Response(200, json=_ok_reply("retire", [{"tp_rank": 0, "retired": True}]))

    exp = ShardDeltaExporter(_ToySource(), snapshot_budget_bytes=8 << 20, config=DeltaSyncConfig(transport="gloo"))
    exp._http_client = httpx.Client(transport=httpx.MockTransport(handler))
    exp._endpoints = (ep0, ep1)
    fake_pg = object()
    grp = object.__new__(transport.GpuSyncGroup)
    grp.group = fake_pg
    exp.sync_group = grp
    destroy_fail = [True]
    orig_destroy = transport.dist.destroy_process_group

    def flaky_destroy(pg=None):
        if pg is fake_pg:
            if destroy_fail[0]:
                raise RuntimeError("busy")
            return None
        return orig_destroy(pg) if pg is not None else orig_destroy()

    monkeypatch.setattr(transport.dist, "destroy_process_group", flaky_destroy)
    with _single_rank_gloo() as gloo:
        # First pass: e1 fails retire and destroy fails -> only e1 retained, sync_group retained, pending_retire=True.
        exp.retire_in_pause_window([ep0, ep1], group=gloo)
        assert exp._endpoints == (ep1,) and exp.sync_group is grp and exp.auto_select.pending_retire is True

        # Second pass: e1 succeeds and destroy succeeds -> e0 NOT retried, pending_retire=False.
        seen_ports.clear()
        fail_e1[0] = destroy_fail[0] = False
        exp._http_client = httpx.Client(transport=httpx.MockTransport(handler))
        exp.retire_in_pause_window([ep0, ep1], group=gloo)
        assert (
            seen_ports == [9101]
            and exp._endpoints == ()
            and exp.sync_group is None
            and exp.auto_select.pending_retire is False
        )


@pytest.mark.parametrize(
    ("failure_site", "initial_phase", "expect_rebuild", "expect_sync_continue"),
    [
        ("synchronize", AutoSelectPhase.PROBE_DELTA, True, False),
        ("enable_native_observation", AutoSelectPhase.PROBE_FULL, False, False),
        ("capture_native_baseline", AutoSelectPhase.PROBE_FULL, False, True),
    ],
)
def test_permanent_full_fallback_retains_exporter_for_pause_window_retire_retry(
    monkeypatch, failure_site, initial_phase, expect_rebuild, expect_sync_continue
):
    topo = {"0": {"ip": "127.0.0.1", "port": 9200, "metadata": {"actor_id": "e0", "num_gpus_per_engine": 1}}}
    exp = ShardDeltaExporter(
        _ToySource(), snapshot_budget_bytes=8 << 20, config=DeltaSyncConfig(transport="gloo", auto_select=True)
    )
    exp.auto_select.phase = initial_phase
    ep0 = EngineEndpoint("e0", "http://127.0.0.1:9200", 1)
    exp._endpoints = (ep0,)
    fail_retire = [True]

    def retire_h(req: httpx.Request) -> httpx.Response:
        if fail_retire[0]:
            raise httpx.ConnectError("down")
        return httpx.Response(200, json=_ok_reply("retire", [{"tp_rank": 0, "retired": True}]))

    exp._http_client = httpx.Client(transport=httpx.MockTransport(retire_h))
    if failure_site == "capture_native_baseline":
        monkeypatch.setattr(exp, "enable_native_observation", lambda *_a, **_kw: None)
    monkeypatch.setattr(exp, failure_site, lambda *_a, **_kw: (_ for _ in ()).throw(NativeFullFallback("budget")))
    device_direct, be = _make_stub_backend(monkeypatch, topology=topo, delta_exporter=exp)
    rebuild_calls: list[bool] = []
    be._rebuild_native_rollout_groups_for_fallback = lambda: rebuild_calls.append(True)
    continue_payloads: list[object] = []
    orig_ctrl = be._rollout_control_request

    def capture_ctrl(endpoint, payload=None):
        if endpoint == "/continue_generation":
            continue_payloads.append(payload)
        return orig_ctrl(endpoint, payload)

    be._rollout_control_request = capture_ctrl

    with _single_rank_gloo() as gloo:
        monkeypatch.setattr(device_direct, "get_gloo_group", lambda: gloo)
        with exp.publication(gloo):
            be.update_weights_for_rollout(rollout_only=True, actor_fwd_only=False)
        # First retire failed -> exporter retained with pending_retire=True and DECIDED_FULL.
        assert (
            be.delta_exporter is exp
            and exp.auto_select.is_decided_full
            and exp.auto_select.pending_retire is True
            and bool(rebuild_calls) is expect_rebuild
            and continue_payloads[-1] == ({"wait_for_completion": True} if expect_sync_continue else None)
        )

        # Next pause window succeeds -> exporter detached.
        fail_retire[0] = False
        exp._http_client = httpx.Client(transport=httpx.MockTransport(retire_h))
        be.update_weights_for_rollout(rollout_only=True, actor_fwd_only=False)
        assert be.delta_exporter is None


def test_native_bucket_lock_acquire_failure_skips_release(monkeypatch):
    from relax.distributed.checkpoint_service.backends import device_direct

    released: list[bool] = []
    be = object.__new__(device_direct.DeviceDirectBackend)
    be.lock = SimpleNamespace(
        acquire=SimpleNamespace(remote=lambda: (_ for _ in ()).throw(RuntimeError("lock actor dead"))),
        release=SimpleNamespace(remote=lambda: released.append(True)),
    )
    monkeypatch.setattr(device_direct.ray, "get", lambda x, **_kw: x)
    with pytest.raises(RuntimeError, match="lock actor dead"):
        be._update_bucket_weights_from_distributed([("w", torch.ones(1))])
    assert released == []


def test_reset_inference_transport_preserves_active_delta_and_drops_decided_full(monkeypatch):
    topo = {"0": {"ip": "127.0.0.1", "port": 9200, "metadata": {"num_gpus_per_engine": 1}}}
    exp_active = ShardDeltaExporter(
        SimpleNamespace(schema={}, frozen_shards=set),
        snapshot_budget_bytes=1 << 20,
        config=DeltaSyncConfig(transport="gloo", auto_select=False, verify_every=1),
    )
    exp_active._force_full = False
    device_direct, be = _make_stub_backend(monkeypatch, topology=topo, delta_exporter=exp_active)
    be._model_update_groups = None
    be.rollout_engines = {}
    be._close_shard_p2p = lambda: None

    be.reset_inference_transport("rollout")
    assert be.delta_exporter is exp_active
    assert exp_active.auto_select.phase == AutoSelectPhase.DECIDED_DELTA
    assert exp_active._force_full is True

    exp_full = ShardDeltaExporter(
        SimpleNamespace(schema={}, frozen_shards=set),
        snapshot_budget_bytes=1 << 20,
        config=DeltaSyncConfig(transport="gloo", auto_select=True),
    )
    exp_full.auto_select.phase = AutoSelectPhase.DECIDED_FULL
    be.delta_exporter = exp_full
    be.reset_inference_transport("rollout")
    assert be.delta_exporter is None


def test_native_partial_bucket_failure_taints_and_rejects_adopt_native_base():
    from relax.backends.sglang.delta_weight_sync import delta_loader
    from relax.distributed.delta_weight_sync.codec import schema_digest

    model = torch.nn.Linear(2, 2, bias=False).to(torch.bfloat16)
    model._relax_delta_tp_context = (1, 1, 1, 1, None)

    class _FakeManager:
        def __init__(self):
            self.fail_next = False

        def _select_runners(self, _sel):
            return [("target", SimpleNamespace(weight_updater=SimpleNamespace(get_model=lambda: model)))]

        def update_weights_from_tensor(self, *_a, **_kw):
            return SimpleNamespace(success=True, message="")

        def update_weights_from_distributed(self, recv_req):
            if self.fail_next:
                self.fail_next = False
                return SimpleNamespace(success=False, message="tp1 bucket A failed")
            return SimpleNamespace(success=True, message="ok")

        def record_weight_version_after_update(self, _version):
            return None

        def finalize_pending_bf16_weights(self):
            return None

    delta_loader.install_reply_forwarder(_FakeManager)
    mgr = _FakeManager()
    delta_loader.control(model, delta_loader.encode_command("observe_native", {"enabled": True}))

    # SEED (v="1"): both frozen PLE ("ple") and ordinary ("w") buckets succeed.
    req_ple1 = SimpleNamespace(names=["ple"], shapes=[[2, 2]], dtypes=["bfloat16"], weight_version="1")
    req_w1 = SimpleNamespace(names=["w"], shapes=[[2, 2]], dtypes=["bfloat16"], weight_version="1")
    assert mgr.update_weights_from_distributed(req_ple1).success is True
    assert mgr.update_weights_from_distributed(req_w1).success is True
    mgr.finalize_pending_bf16_weights()

    # PROBE_FULL (v="1b"): frozen PLE is skipped by param_filter; only "w" is sent and succeeds.
    # Previously confirmed frozen "ple" must persist across clean native versions so adoption passes.
    req_w1b = SimpleNamespace(names=["w"], shapes=[[2, 2]], dtypes=["bfloat16"], weight_version="1b")
    assert mgr.update_weights_from_distributed(req_w1b).success is True
    full_schema = {"ple": ([2, 2], "bfloat16"), "w": ([2, 2], "bfloat16")}
    cmd_frozen_ok = delta_loader.encode_command(
        "begin",
        {
            "version": "1c",
            "seed": False,
            "base": "1b",
            "adopt_native_base": True,
            "expected_schema_count": 2,
            "expected_schema_digest": schema_digest(full_schema),
        },
    )
    delta_loader.control(model, cmd_frozen_ok)

    # PROBE_FULL (v="2"): bucket A fails on this TP rank, then bucket B succeeds.
    mgr.fail_next = True
    req_a2 = SimpleNamespace(names=["ple"], shapes=[[2, 2]], dtypes=["bfloat16"], weight_version="2")
    req_b2 = SimpleNamespace(names=["w"], shapes=[[2, 2]], dtypes=["bfloat16"], weight_version="2")
    assert mgr.update_weights_from_distributed(req_a2).success is False
    assert mgr.update_weights_from_distributed(req_b2).success is True
    mgr.record_weight_version_after_update("2")

    # Attempting to adopt v="2" as native baseline must fail despite bucket B succeeding.
    cmd = delta_loader.encode_command(
        "begin",
        {
            "version": "3",
            "seed": False,
            "base": "2",
            "adopt_native_base": True,
            "expected_schema_count": 2,
            "expected_schema_digest": schema_digest(full_schema),
        },
    )
    with pytest.raises(delta_loader._DeltaControlError, match="tainted=True"):
        delta_loader.control(model, cmd)

    # A subsequent clean FULL publication (v="4") covering all buckets clears taint and can be adopted.
    req_a4 = SimpleNamespace(names=["ple"], shapes=[[2, 2]], dtypes=["bfloat16"], weight_version="4")
    req_b4 = SimpleNamespace(names=["w"], shapes=[[2, 2]], dtypes=["bfloat16"], weight_version="4")
    assert mgr.update_weights_from_distributed(req_a4).success is True
    assert mgr.update_weights_from_distributed(req_b4).success is True
    cmd_ok = delta_loader.encode_command(
        "begin",
        {
            "version": "5",
            "seed": False,
            "base": "4",
            "adopt_native_base": True,
            "expected_schema_count": 2,
            "expected_schema_digest": schema_digest(full_schema),
        },
    )
    delta_loader.control(model, cmd_ok)


def _tp2_native_failure_worker(rank: int, init_method: str, result_q) -> None:
    dist.init_process_group(backend="gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        tp_group = dist.new_group(ranks=[0, 1], backend="gloo")
        model = _ToyModel()
        model._relax_delta_tp_context = (rank, 2, 1, 1, tp_group)

        class _TpManager:
            def _select_runners(self, _sel):
                return [("target", SimpleNamespace(weight_updater=SimpleNamespace(get_model=lambda: model)))]

            def update_weights_from_tensor(self, *_a, **_kw):
                return SimpleNamespace(success=True, message="")

            def update_weights_from_distributed(self, recv_req):
                if rank == 1 and recv_req.weight_version == "1":
                    return SimpleNamespace(success=False, message="tp1 bucket failed")
                if rank == 1 and recv_req.weight_version == "2":
                    raise RuntimeError("tp1 raised")
                return SimpleNamespace(success=True, message="ok")

            def record_weight_version_after_update(self, _version):
                return None

        delta_loader.install_reply_forwarder(_TpManager)
        mgr = _TpManager()
        delta_loader.control(model, delta_loader.encode_command("observe_native", {"enabled": True}))

        # Case 1: TP1 returns success=False -> TP0 must immediately return success=False and taint both ranks.
        res1 = mgr.update_weights_from_distributed(
            SimpleNamespace(names=["layer.0.w"], shapes=[[4, 4]], dtypes=["bfloat16"], weight_version="1")
        )
        tainted1 = False
        try:
            delta_loader.control(
                model,
                delta_loader.encode_command(
                    "begin",
                    {
                        "version": "1d",
                        "seed": False,
                        "base": "1",
                        "adopt_native_base": True,
                        "expected_schema_count": 1,
                        "expected_schema_digest": schema_digest({"layer.0.w": ([4, 4], "bfloat16")}),
                    },
                ),
            )
        except delta_loader._DeltaControlError as exc:
            tainted1 = "tainted=True" in str(exc)

        # Case 2: TP1 raises RuntimeError -> TP0 still gets success=False synchronously while TP1 re-raises.
        raised2 = False
        res2_ok = None
        res2_msg = ""
        try:
            r2 = mgr.update_weights_from_distributed(
                SimpleNamespace(names=["layer.0.w"], shapes=[[4, 4]], dtypes=["bfloat16"], weight_version="2")
            )
            res2_ok, res2_msg = r2.success, r2.message
        except RuntimeError as exc:
            raised2 = "tp1 raised" in str(exc)

        result_q.put((rank, res1.success, res1.message, tainted1, raised2, res2_ok, res2_msg))
    finally:
        dist.destroy_process_group()


def test_wrapped_dist_gathers_non_leader_tp_failure_across_ranks(tmp_path):
    q = mp.get_context("spawn").Queue()
    mp.spawn(_tp2_native_failure_worker, args=((tmp_path / "gloo").as_uri(), q), nprocs=2, join=True)
    results = {item[0]: item[1:] for item in (q.get(timeout=10), q.get(timeout=10))}
    assert results[0][0] is False and "tp1 bucket failed" in results[0][1] and results[0][2] is True
    assert results[1][0] is False and "tp1 bucket failed" in results[1][1] and results[1][2] is True
    assert results[0][3] is False and results[0][4] is False and "tp1 raised" in results[0][5]
    assert results[1][3] is True


def test_auto_select_seed_and_probe_full_request_sync_continue_ack(monkeypatch):
    topo = {"0": {"ip": "127.0.0.1", "port": 9200, "metadata": {"actor_id": "e0", "num_gpus_per_engine": 1}}}
    exp = ShardDeltaExporter(
        _ToySource(), snapshot_budget_bytes=8 << 20, config=DeltaSyncConfig(transport="gloo", auto_select=True)
    )
    assert exp.auto_select.phase == AutoSelectPhase.SEED
    exp._http_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: (
                httpx.Response(200, json={"custom_weight_loader": [delta_loader.DELTA_LOADER]})
                if req.url.path == "/server_info"
                else httpx.Response(200, json=_ok_reply("observe_native", [{"tp_rank": 0, "observe_native": True}]))
            )
        )
    )
    device_direct, be = _make_stub_backend(monkeypatch, topology=topo, delta_exporter=exp)
    control_calls: list[tuple[str, object]] = []
    be._rollout_control_request = lambda ep, payload=None: control_calls.append((ep, payload))

    with _single_rank_gloo() as gloo:
        monkeypatch.setattr(device_direct, "get_gloo_group", lambda: gloo)
        be.update_weights_for_rollout(rollout_only=True, actor_fwd_only=False)

    assert ("/continue_generation", {"wait_for_completion": True}) in control_calls


def test_retire_stops_native_catalog_observation_and_budget_fallback_sends_retire(monkeypatch):
    from relax.backends.sglang.delta_weight_sync import delta_loader

    model = torch.nn.Linear(2, 2, bias=False).to(torch.bfloat16)
    model._relax_delta_tp_context = (0, 1, 1, 1, None)
    all_gather_calls: list[dict] = []
    orig_all_gather = delta_loader._all_gather_tp

    def tracking_all_gather(entry, cpu_group):
        all_gather_calls.append(entry)
        return orig_all_gather(entry, cpu_group)

    class _ObsManager:
        def _select_runners(self, _sel):
            return [("target", SimpleNamespace(weight_updater=SimpleNamespace(get_model=lambda: model)))]

        def update_weights_from_tensor(self, *_a, **_kw):
            return SimpleNamespace(success=True, message="")

        def update_weights_from_distributed(self, _recv_req):
            return SimpleNamespace(success=True, message="ok")

        def record_weight_version_after_update(self, _version):
            return None

    delta_loader.install_reply_forwarder(_ObsManager)
    mgr = _ObsManager()
    monkeypatch.setattr(delta_loader, "_all_gather_tp", tracking_all_gather)

    # F18: observe_native defaults to False -> engines without delta_exporter skip _all_gather_tp and catalog writes.
    st = delta_loader._get_state(model)
    req0 = SimpleNamespace(names=["w"], shapes=[[2, 2]], dtypes=["bfloat16"], weight_version="0")
    assert mgr.update_weights_from_distributed(req0).success is True
    assert st.observe_native is False and st.native_catalog == {} and all_gather_calls == []

    # Enabling observe_native records native_catalog and aggregates TP status.
    delta_loader.control(model, delta_loader.encode_command("observe_native", {"enabled": True}))
    all_gather_calls.clear()
    req1 = SimpleNamespace(names=["w"], shapes=[[2, 2]], dtypes=["bfloat16"], weight_version="1")
    assert mgr.update_weights_from_distributed(req1).success is True
    assert st.native_catalog == {"w": ([2, 2], "bfloat16")} and len(all_gather_calls) == 1

    # Retire stops both native_catalog recording and per-bucket _all_gather_tp calls.
    delta_loader.control(model, delta_loader.encode_command("retire"))
    assert st.observe_native is False and st.native_catalog == {}
    all_gather_calls.clear()
    req2 = SimpleNamespace(names=["w"], shapes=[[2, 2]], dtypes=["bfloat16"], weight_version="2")
    assert mgr.update_weights_from_distributed(req2).success is True
    mgr.record_weight_version_after_update("2")
    assert st.native_catalog == {} and st.native_version is None and all_gather_calls == []

    # F16: unprobed/rejected engine without DELTA_LOADER must NEVER receive POST /update_weights_from_tensor (retire).
    ep_bad = EngineEndpoint("e_bad", "http://127.0.0.1:9204", 1)
    bad_posts: list[str] = []
    exp_bad = ShardDeltaExporter(
        _ToySource(), snapshot_budget_bytes=8 << 20, config=DeltaSyncConfig(transport="gloo", auto_select=True)
    )
    exp_bad._http_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: (
                httpx.Response(200, json={"custom_weight_loader": []})
                if req.url.path == "/server_info"
                else (bad_posts.append(req.url.path) or httpx.Response(500))
            )
        )
    )
    with _single_rank_gloo() as gloo:
        with pytest.raises(NativeFullFallback, match="DELTA_LOADER|custom_weight_loader|does not register"):
            exp_bad.enable_native_observation([ep_bad], group=gloo)
        exp_bad.retire_in_pause_window([ep_bad], group=gloo)
    assert bad_posts == [] and exp_bad.auto_select.pending_retire is False

    # Budget fallback during capture_native_baseline retires verified observed endpoints before detaching.
    topo = {"0": {"ip": "127.0.0.1", "port": 9205, "metadata": {"actor_id": "e0", "num_gpus_per_engine": 1}}}
    exp = ShardDeltaExporter(
        _ToySource(), snapshot_budget_bytes=8 << 20, config=DeltaSyncConfig(transport="gloo", auto_select=True)
    )
    exp.auto_select.phase = AutoSelectPhase.PROBE_FULL
    seen_ops: list[tuple[str, int]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/server_info":
            seen_ops.append(("server_info", req.url.port))
            return httpx.Response(200, json={"custom_weight_loader": [delta_loader.DELTA_LOADER]})
        seen_ops.append(("rpc", req.url.port))
        op = "observe_native" if len(seen_ops) == 2 else "retire"
        reply = (
            [{"tp_rank": 0, "observe_native": True}] if op == "observe_native" else [{"tp_rank": 0, "retired": True}]
        )
        return httpx.Response(200, json=_ok_reply(op, reply))

    exp._http_client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        exp, "capture_native_baseline", lambda *_a, **_kw: (_ for _ in ()).throw(NativeFullFallback("budget"))
    )
    device_direct, be = _make_stub_backend(monkeypatch, topology=topo, delta_exporter=exp)
    with _single_rank_gloo() as gloo:
        monkeypatch.setattr(device_direct, "get_gloo_group", lambda: gloo)
        be.update_weights_for_rollout(rollout_only=True, actor_fwd_only=False)
    assert seen_ops == [("server_info", 9205), ("rpc", 9205), ("rpc", 9205)]
    assert be.delta_exporter is None and exp.auto_select.phase == AutoSelectPhase.DECIDED_FULL


def test_hard_error_retire_invalidates_observed_endpoints_for_retry(monkeypatch):
    ep = EngineEndpoint("e0", "http://127.0.0.1:9206", 1)
    exp = ShardDeltaExporter(
        _ToySource(), snapshot_budget_bytes=8 << 20, config=DeltaSyncConfig(transport="gloo", auto_select=True)
    )
    exp._observed_endpoints = (ep,)
    retired_calls: list[EngineEndpoint] = []

    monkeypatch.setattr(exp, "_connect_if_needed", lambda *_a, **_kw: (False, None))
    monkeypatch.setattr(exp, "_submit_rpc", lambda *_a, **_kw: [])
    monkeypatch.setattr(exp, "_await_rpc", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("begin boom")))
    monkeypatch.setattr(exp, "_retire_receivers_best_effort", lambda eps, **_kw: retired_calls.extend(eps) or ())

    with _single_rank_gloo() as gloo, pytest.raises(RuntimeError, match="begin boom"):
        exp.synchronize(
            lambda: {"w": torch.ones((2, 2), dtype=torch.bfloat16)}, endpoints=[ep], version="1", group=gloo
        )
    assert retired_calls == [ep]
    assert exp._observed_endpoints == ()
