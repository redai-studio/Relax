# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU and Gloo tests for core delta weight sync primitives."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections import Counter
from concurrent.futures import Future
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import httpx
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.distributed.delta_weight_sync import driver as drv_mod
from relax.distributed.delta_weight_sync import transport
from relax.distributed.delta_weight_sync.codec import (
    _BITMAP_MAX_NUMEL,
    DeltaWeight,
    WireBucket,
    _select_encoding,
    checksum,
    encode,
    frame_flushes,
    receiver_workspace_bytes,
)
from relax.distributed.delta_weight_sync.config import DeltaSyncConfig
from relax.distributed.delta_weight_sync.driver import (
    EngineEndpoint,
    NativeFullFallback,
    ShardDeltaExporter,
    _parse_control_reply,
)
from relax.distributed.delta_weight_sync.snapshot import PinnedShardBank, ShardBackup, shard_bank_layout
from relax.distributed.delta_weight_sync.sparse_gather import (
    GatherQueue,
    changed_words,
    gather_slot_entries_to_rank0,
    shard_delta_indices,
)


_LOADER = "relax.backends.sglang.delta_weight_sync.delta_loader.control"
_INFO_OK = {"custom_weight_loader": [_LOADER]}


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ok_reply(op: str, replies: list[dict]) -> dict:
    return {"success": True, "message": json.dumps({"op": op, "replies": replies})}


def _make_exporter(handler=None, *, source=None, config=None, budget: int = 64 << 20) -> ShardDeltaExporter:
    exp = ShardDeltaExporter(
        source or SimpleNamespace(schema={}, frozen_shards=set),
        snapshot_budget_bytes=budget,
        config=config or DeltaSyncConfig(transport="gloo"),
    )
    if handler is not None:
        exp._http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return exp


def _dw(name: str, shape: tuple[int, ...], pos, vals, *, atomic: bool = False) -> DeltaWeight:
    p = None if pos is None else torch.as_tensor(pos, dtype=torch.int32)
    return DeltaWeight(name, shape, torch.bfloat16, p, torch.as_tensor(vals, dtype=torch.bfloat16), atomic=atomic)


def test_delta_sync_config_inline_and_file(tmp_path):
    inline = DeltaSyncConfig.load({"transport": "nccl_socket", "verify_every": 2, "staging_budget_bytes": 64 << 20})
    assert (inline.transport, inline.verify_every, inline.staging_budget_bytes) == ("nccl_socket", 2, 64 << 20)
    cfg_path = tmp_path / "delta.json"
    cfg_path.write_text(json.dumps({"transport": "gloo", "bucket_bytes": 16 << 20, "full_only": True}))
    loaded = DeltaSyncConfig.load(str(cfg_path))
    assert (loaded.transport, loaded.bucket_bytes, loaded.full_only) == ("gloo", 16 << 20, True)
    with pytest.raises(ValueError, match="Unknown"):
        DeltaSyncConfig.load({"nonexistent_field": 1})
    with pytest.raises(ValueError, match="staging_budget_bytes"):
        DeltaSyncConfig.load({"staging_budget_bytes": 2 << 30, "receiver_gpu_budget_bytes": 1 << 30})


def test_codec_encode_coalesce_bitmap_and_workspace():
    from relax.backends.sglang.delta_weight_sync.nan_mask import apply_flush

    d1, r1 = encode([_dw("l.0", (2, 4), [0, 3, 7], [1.0, -0.0, 2.5])], max_bytes=1 << 20)
    d2, r2 = encode([_dw("l.1", (2, 2), [1, 2], [0.5, -1.5])], max_bytes=1 << 20)
    bkt = WireBucket(1 << 20, coalesce=True, workspace_budget_bytes=1 << 20)
    assert bkt.offer(d1, r1) is None and bkt.offer(d2, r2) is None
    flushes = list(frame_flushes(*bkt.finish()))
    assert len(flushes) == 2 and all(
        checksum(p, v) == s["checksum"] and s["encoding"] == "indices" for s, p, v in flushes
    )

    ad, ar = encode(
        [
            _dw("m.wq_a.weight", (2, 2), None, [1.0] * 4, atomic=True),
            _dw("m.wkv.weight", (2, 2), None, [0.0] * 4, atomic=True),
        ],
        max_bytes=1 << 20,
        atomic=True,
    )
    af = list(frame_flushes(ad, ar))
    assert (
        len(af) == 1
        and af[0][0]["atomic"]
        and [p["name"] for p in af[0][0]["params"]] == ["m.wq_a.weight", "m.wkv.weight"]
    )

    assert receiver_workspace_bytes(d1["tensors"], flushes=d1["flushes"]) == 104
    assert WireBucket(1 << 20, coalesce=True, workspace_budget_bytes=104).offer(d1, r1) is None
    with pytest.raises(ValueError, match="workspace budget"):
        WireBucket(1 << 20, coalesce=True, workspace_budget_bytes=103).offer(d1, r1)

    shape, numel = (512, 512), 512 * 512
    low_pos, low_vals = torch.arange(0, 2600, dtype=torch.int32), torch.ones(2600, dtype=torch.bfloat16)
    low_dir, _ = encode([DeltaWeight("low.w", shape, torch.bfloat16, low_pos, low_vals)], max_bytes=4 << 20)
    assert low_dir["flushes"][0]["encoding"] == "indices"

    high_pos = torch.arange(0, numel, 4, dtype=torch.int32).flip(0)
    high_vals = torch.linspace(-3.0, 3.0, high_pos.numel(), dtype=torch.bfloat16)
    high_vals[0] = -0.0
    high_dir, high_raw = encode([DeltaWeight("high.w", shape, torch.bfloat16, high_pos, high_vals)], max_bytes=4 << 20)
    assert high_dir["flushes"][0]["encoding"] == "bitmap" and high_raw.numel() < 6 * high_pos.numel()

    mixed_dir, _ = encode(
        [
            DeltaWeight("a.w", shape, torch.bfloat16, low_pos, low_vals),
            DeltaWeight("b.w", shape, torch.bfloat16, high_pos, high_vals),
            DeltaWeight("c.w", shape, torch.bfloat16, low_pos, low_vals),
            DeltaWeight("d.w", shape, torch.bfloat16, high_pos, high_vals),
        ],
        max_bytes=8 << 20,
    )
    assert [f["encoding"] for f in mixed_dir["flushes"]] == ["indices", "bitmap"]

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.full(shape, 9.0, dtype=torch.bfloat16), requires_grad=False)

        def load_weights(self, weights):
            for _, t in weights:
                self.w.data.copy_(t)

    model = _M()
    apply_flush(model, *next(frame_flushes(high_dir, high_raw)))
    flat = model.w.data.reshape(-1)
    assert torch.equal(flat[high_pos.long()].view(torch.int16), high_vals.view(torch.int16))
    untouched = torch.ones(numel, dtype=torch.bool)
    untouched[high_pos.long()] = False
    assert torch.all(flat[untouched] == 9.0)

    # Split same-name & giant vocab (> _BITMAP_MAX_NUMEL) stay on indices; incremental workspace flushes accurately.
    split_dir, _ = encode(
        [
            DeltaWeight("high.w", shape, torch.bfloat16, high_pos[:1024], high_vals[:1024]),
            DeltaWeight("high.w", shape, torch.bfloat16, high_pos[1024:], high_vals[1024:]),
        ],
        max_bytes=4 << 20,
    )
    assert all(f["encoding"] == "indices" for f in split_dir["flushes"]) and 151936 * 5120 > _BITMAP_MAX_NUMEL
    giant = SimpleNamespace(
        full=False, name="e", shape=(151936, 5120), values=SimpleNamespace(numel=lambda: 80_000_000)
    )
    assert _select_encoding(giant, Counter({"e": 1})) == "indices"
    g_entry = {"name": "g", "dtype": "bfloat16", "shape": [147456, 8192], "full": False, "count": 83_886_080}
    g_flush = [{"start": 0, "stop": 1, "encoding": "bitmap", "atomic": False}]
    assert receiver_workspace_bytes([g_entry], flushes=g_flush) > (12 << 30)

    f0_dir, f0_raw = encode([_dw("l.0", (64, 64), [0], [1.0])], max_bytes=1 << 20)
    f1_dir, f1_raw = encode([_dw("l.1", (64, 64), [0], [1.0])], max_bytes=1 << 20)
    wb = WireBucket(1 << 20, coalesce=True, workspace_budget_bytes=48 << 10)
    assert wb.offer(f0_dir, f0_raw) is None
    flushed = wb.offer(f1_dir, f1_raw)
    assert flushed is not None and [t["name"] for t in flushed[0]["tensors"]] == ["l.0"]
    assert [t["name"] for t in wb.finish()[0]["tensors"]] == ["l.1"]


def test_snapshot_bank_spare_reuse_and_signed_zero():
    t1, t2 = torch.arange(16, dtype=torch.bfloat16).view(4, 4), torch.arange(12, dtype=torch.float32).view(3, 4)
    slabs, charged = shard_bank_layout([("a", t1), ("b", t2)], bucket_bytes=1 << 20)
    b1 = ShardBackup(slabs, charged, None, 64 << 20)
    b1.finish()
    assert isinstance(b1.storage, PinnedShardBank) and torch.equal(b1.targets["a"], t1)
    slabs2, charged2 = shard_bank_layout([("a", t1 + 1), ("b", t2)], bucket_bytes=1 << 20)
    b2 = ShardBackup(slabs2, charged2, b1.storage, 64 << 20)
    b2.finish()
    assert b2.storage is b1.storage and torch.equal(b2.targets["a"], t1 + 1)

    # Single-slab fallback when per-slab power-of-two rounding exceeds one rounded allocation.
    t300m = torch.empty(300 << 20, dtype=torch.uint8, device="meta")
    slabs3, charged3 = shard_bank_layout([(f"t{i}", t300m) for i in range(3)], bucket_bytes=512 << 20)
    assert len(slabs3) == 1 and charged3 == (1 << 30)
    slabs13, charged13 = shard_bank_layout([(f"t{i}", t300m) for i in range(13)], bucket_bytes=512 << 20)
    assert len(slabs13) == 1 and charged13 == (4 << 30)

    exp = _make_exporter(config=DeltaSyncConfig(transport="gloo", bucket_bytes=1 << 20))
    raw = {"train.w": torch.ones(64, dtype=torch.bfloat16), "frozen.w": torch.zeros(1024, dtype=torch.bfloat16)}
    s1, _ = exp._snapshot_shards(raw, frozen={"frozen.w"}, device=torch.device("cpu"))
    s1.finish()
    assert "frozen.w" not in s1.targets and exp._spare_future is not None
    exp._acknowledged_bank = s1.storage
    s2, _ = exp._snapshot_shards(raw, frozen={"frozen.w"}, device=torch.device("cpu"))
    s2.finish()
    assert exp._spare_future is None and s2.storage is not s1.storage
    exp.disconnect()
    assert exp._spare_pool is None and exp._spare_bank is None

    tight = _make_exporter(budget=192, config=DeltaSyncConfig(transport="gloo", bucket_bytes=1024))
    with pytest.raises(NativeFullFallback, match="Double snapshot requirement"):
        tight._snapshot_shards({"w": torch.ones(64, dtype=torch.bfloat16)}, frozen=set(), device=torch.device("cpu"))

    p0, n0 = torch.tensor([0.0, 1.0], dtype=torch.bfloat16), torch.tensor([-0.0, 1.0], dtype=torch.bfloat16)
    assert changed_words(p0, n0).tolist() == [True, False]
    idx, vals = shard_delta_indices(n0, p0)
    assert idx.tolist() == [0]
    assert vals.view(torch.int16).tolist() == [torch.tensor(-0.0, dtype=torch.bfloat16).view(torch.int16).item()]
    idx_nan, vals_nan = shard_delta_indices(torch.tensor([float("nan"), 1.0], dtype=torch.bfloat16), p0)
    assert idx_nan.tolist() == [0] and torch.isnan(vals_nan).all()


def _gloo_gather_worker(rank: int, world_size: int, port: int, result_q) -> None:
    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
        idx = torch.tensor([0, 2] if rank == 0 else [1, 3], dtype=torch.int64)
        val = torch.tensor([1.0, 2.0] if rank == 0 else [3.0, 4.0], dtype=torch.bfloat16)
        out: list[tuple[list[int], list[float]]] = []
        gather_slot_entries_to_rank0(
            idx,
            val,
            torch.tensor([2], dtype=torch.int64),
            group=group,
            max_round_bytes=1 << 20,
            consume=lambda _slot, p, v: out.append((p.tolist(), v.float().tolist())),
        )
        if rank == 0:
            result_q.put(out[0])
    finally:
        dist.destroy_process_group()


def _gloo_asymmetric_budget_worker(rank: int, world: int, port: int, result_q) -> None:
    from relax.backends.megatron.weight_update.delta_weight_sync.source import BridgeShardSource

    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    try:
        group = dist.new_group(ranks=list(range(world)), backend="gloo")
        src = BridgeShardSource(iterator=SimpleNamespace(), param_filter=None)
        # Rank 0 models the publisher DP replica (gather_group size=2); rank 1 models a non-publisher DP replica (None).
        gather_group = SimpleNamespace(size=lambda: 2) if rank == 0 else None
        src.index = [SimpleNamespace(spec=SimpleNamespace(gather_group=gather_group), slots=[], native_full_slots=())]
        src.output_dtypes = [torch.bfloat16]
        src.schema = {}
        err_msg = ""
        try:
            list(
                src.chunks(
                    current={},
                    previous=SimpleNamespace(),
                    metadata_group=group,
                    device=torch.device("cpu"),
                    max_round_bytes=8,
                    staging_budget_bytes=8,
                )
            )
        except ValueError as exc:
            err_msg = str(exc)
        result_q.put((rank, err_msg))
    finally:
        dist.destroy_process_group()


def test_sparse_gather_gloo_two_ranks():
    q = mp.get_context("spawn").Queue()
    mp.spawn(_gloo_gather_worker, args=(2, _free_port(), q), nprocs=2, join=True)
    assert q.get(timeout=10) == ([0, 2, 1, 3], [1.0, 2.0, 3.0, 4.0])

    # Tiny gather budget must reject empty-local ranks AND non-publisher DP replicas symmetrically.
    queue = GatherQueue(max_round_bytes=8, is_root=True, consume=lambda *_a: None)
    fake_pg = SimpleNamespace(size=lambda: 2)
    with pytest.raises(ValueError, match="Sparse gather budget"):
        queue.put(
            fake_pg,
            ["slot0"],
            "bfloat16",
            torch.tensor([0], dtype=torch.int64),
            torch.empty(0, dtype=torch.int32),
            torch.empty(0, dtype=torch.bfloat16),
        )

    q2 = mp.get_context("spawn").Queue()
    mp.spawn(_gloo_asymmetric_budget_worker, args=(2, _free_port(), q2), nprocs=2, join=True)
    msgs = dict((q2.get(timeout=10), q2.get(timeout=10)))
    assert "Sparse gather budget" in msgs[0] and "Sparse gather budget" in msgs[1]


def test_parse_control_reply_and_frozen_shards():
    from relax.backends.megatron.weight_update.delta_weight_sync.source import BridgeShardSource

    ok = {"success": True, "message": '{"op":"finalize","replies":[{"version":"7"}]} Weight version updated to 7.'}
    assert _parse_control_reply(ok, expected_op="finalize", expected_tp=1) == [{"version": "7"}]
    for op, msg in (
        ("finalize", '{"op":"finalize","replies":[{"version":"7"}]} Weight version updated to 7.{"extra":1}'),
        ("finalize", '{"op":"finalize","replies":[{"version":"7"}]} Weight version updated to 7'),
        ("apply_frame", '{"op":"apply_frame","replies":[{"ok":true}]} Weight version updated to 7.'),
    ):
        with pytest.raises(RuntimeError, match="Unexpected trailing data"):
            _parse_control_reply({"success": True, "message": msg}, expected_op=op, expected_tp=1)

    class _Chunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("ple_weight", torch.zeros(4, dtype=torch.bfloat16))

    it = SimpleNamespace(
        model=[_Chunk()],
        host_ple_sources={"local_ple": "decoder.layers.1.ple", "other_pp_ple": "decoder.layers.0.ple"},
        _vanilla_key_map={"local_ple": "vp_stages.0.ple_weight", "other_pp_ple": "vp_stages.0.missing_weight"},
    )
    src = BridgeShardSource(iterator=it, param_filter=None)
    assert src.frozen_shards() == {"vp_stages.0.ple_weight"} and src.frozen_rows == frozenset({"decoder.layers.1.ple"})


def test_local_rollout_engine_http_auth_endpoints_and_deadline(monkeypatch):
    from relax.distributed.checkpoint_service.backends import device_direct

    seen: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        log_message = lambda self, *_a: None

        def do_GET(self):
            seen.append(f"GET {self.path}")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"internal_states":[{"ok":true}]}' if self.path == "/get_server_info" else b"{}")

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            seen.append(f"POST {self.path}")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"success":true}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        be = object.__new__(device_direct.DeviceDirectBackend)
        be.args = SimpleNamespace(
            hybrid=False,
            offload_rollout=False,
            rollout_num_gpus_per_engine=2,
            sglang_api_key="client-api-tok",
            sglang_admin_api_key="default-admin-tok",
        )
        be.delta_exporter, be.rollout_engines = object(), {}
        be.rollout_topology = {
            0: {"ip": "127.0.0.1", "port": server.server_port, "metadata": {"actor_id": "a0"}},
            1: {
                "ip": "127.0.0.1",
                "port": server.server_port,
                "metadata": {"actor_id": "a1", "weight_versioned_hicache": True},
            },
        }
        monkeypatch.setattr("relax.backends.sglang.hicache_weight_namespace.load_hicache_admin_key", lambda: "hi-tok")
        eps = be._build_delta_endpoints()
        assert eps[0].headers == (("Authorization", "Bearer default-admin-tok"),)
        assert eps[0].api_headers == (("Authorization", "Bearer client-api-tok"),)
        assert eps[1].headers == (("Authorization", "Bearer hi-tok"),)

        node = {"ip": "127.0.0.1", "port": server.server_port, "metadata": {}}
        be._create_rollout_engines({0: node})
        assert isinstance(be.rollout_engines[0], device_direct._LocalRolloutEngine)
        assert (
            be._healthcheck_rollout_engines(generate=False) == set() == be._healthcheck_rollout_engines(generate=True)
        )
        assert device_direct._await_rollout_futures(be._batch_request("/pause_generation")) == [{"success": True}]
        device_direct._await_rollout_futures([be.rollout_engines[0].flush_cache.remote()])
        be._cleanup_rollout_engines()
        be._create_rollout_engines({i: node for i in range(6)})
        assert be._local_rollout_pool_workers >= 6
        be._cleanup_rollout_engines()
        assert {"GET /get_server_info", "GET /health_generate", "POST /pause_generation", "GET /flush_cache"} <= set(
            seen
        )

        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            device_direct._await_rollout_futures([Future(), Future()], timeout=0.05)
        assert time.monotonic() - t0 < 0.25
    finally:
        if getattr(be, "_local_rollout_pool", None) is not None:
            be._local_rollout_pool.shutdown(wait=True)
        server.shutdown()
        server.server_close()


def _probe_resp(reply: dict) -> httpx.Response:
    return httpx.Response(200, json=_ok_reply("probe_env", [reply]))


@pytest.mark.parametrize(
    ("info_body", "probe_resp", "match_reason"),
    [
        ({"custom_weight_loader": []}, None, "custom_weight_loader"),
        ({**_INFO_OK, "speculative_algorithm": "EAGLE"}, None, "speculative_algorithm"),
        ({**_INFO_OK, "quantization": "fp8"}, None, "quantization"),
        ({**_INFO_OK, "enable_lora": True}, None, "LoRA"),
        ({**_INFO_OK, "dtype": "float16"}, None, "dtype"),
        ({**_INFO_OK, "attn_dp_size": 2}, None, "parallelism"),
        (
            _INFO_OK,
            httpx.Response(400, json={"success": False, "message": "unknown custom_weight_loader"}),
            "probe_env",
        ),
        (
            _INFO_OK,
            _probe_resp(
                {"tp_size": 1, "pp_size": 1, "dp_size": 1, "reordered_weight_layout": "use_flashinfer_trtllm_moe"}
            ),
            "reordered weight layout",
        ),
        (_INFO_OK, _probe_resp({"tp_size": 1, "pp_size": 2, "dp_size": 1}), "Unsupported inference parallelism"),
        (
            _INFO_OK,
            _probe_resp({"tp_size": 1, "pp_size": 1, "dp_size": 1, "nccl_cumem_enable": "1", "nccl_net": ""}),
            "NCCL_CUMEM_ENABLE mismatch",
        ),
    ],
)
def test_http_connect_fallback_and_auth_headers(monkeypatch, info_body, probe_resp, match_reason):
    monkeypatch.setenv("NCCL_CUMEM_ENABLE", "0")
    ep = EngineEndpoint(
        "ext-0",
        "http://127.0.0.1:9990",
        1,
        headers=(("Authorization", "Bearer admin-secret"),),
        api_headers=(("Authorization", "Bearer api-secret"),),
    )
    seen_auth: dict[str, str | None] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth[request.url.path] = request.headers.get("Authorization")
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info_body)
        assert probe_resp is not None
        return probe_resp

    t_mode = "nccl_socket" if "NCCL_CUMEM" in match_reason else "gloo"
    exp = _make_exporter(handler, config=DeltaSyncConfig(transport=t_mode))
    try:
        reconn, reason = exp._connect_if_needed([ep], device=torch.device("cpu"), deadline=time.monotonic() + 10)
        assert reconn is False and reason is not None and match_reason in reason
        assert seen_auth["/server_info"] == "Bearer api-secret"
        if probe_resp is not None:
            assert seen_auth["/update_weights_from_tensor"] == "Bearer admin-secret"
    finally:
        exp.disconnect(retire_receivers=False)


def test_http_connect_error_classification_and_address_reuse():
    ep0, ep1 = EngineEndpoint("ext-0", "http://127.0.0.1:9990", 1), EngineEndpoint("ext-1", "http://127.0.0.1:9991", 1)

    def mixed_h(req: httpx.Request) -> httpx.Response:
        if req.url.port == 9991:
            raise httpx.ReadTimeout("to")
        return httpx.Response(200, json={"custom_weight_loader": []})

    exp = _make_exporter(mixed_h)
    with pytest.raises(httpx.ReadTimeout):
        exp._connect_if_needed([ep0, ep1], device=torch.device("cpu"), deadline=time.monotonic() + 10)
    exp.disconnect(retire_receivers=False)

    for resp in (
        httpx.Response(503),
        httpx.Response(400, json={"success": False, "message": "Delta receiver control failed: broken"}),
    ):
        exp_e = _make_exporter(
            lambda req, r=resp: httpx.Response(200, json=_INFO_OK) if req.url.path == "/server_info" else r
        )
        with pytest.raises((httpx.HTTPStatusError, RuntimeError)):
            exp_e._connect_if_needed([ep0], device=torch.device("cpu"), deadline=time.monotonic() + 10)
        exp_e.disconnect(retire_receivers=False)

    ep_a, ep_b, b_posts = (
        EngineEndpoint("eng-A", "http://127.0.0.1:9990", 1),
        EngineEndpoint("eng-B", "http://127.0.0.1:9990", 1),
        0,
    )

    def reuse_h(req: httpx.Request) -> httpx.Response:
        nonlocal b_posts
        if req.url.path == "/server_info":
            return httpx.Response(200, json={"custom_weight_loader": []})
        b_posts += 1
        raise AssertionError("Must not POST retire")

    exp_r = _make_exporter(reuse_h)
    exp_r._endpoints = (ep_a,)
    assert exp_r._connect_if_needed([ep_b], device=torch.device("cpu"), deadline=time.monotonic() + 10)[0] is False
    assert exp_r._endpoints == ()
    exp_r.disconnect(active_endpoints=[ep_b])
    assert b_posts == 0


def test_driver_lifecycle_pool_layout_and_pipelined_error_priority(monkeypatch):
    from relax.backends.megatron.weight_update.delta_weight_sync.projection import (
        _NAN_POOL,
        _nan_block,
        clear_nan_pool,
    )
    from relax.backends.sglang.delta_weight_sync.delta_loader import _detect_reordered_weight_layout, decode_command
    from relax.distributed.checkpoint_service.backends import device_direct

    class _FakeMoE(torch.nn.Module):
        def __init__(self, *, trtllm: bool = False, interleaved: bool = False):
            super().__init__()
            self.quant_method = SimpleNamespace(use_flashinfer_trtllm_moe=trtllm, w13_swiglu_interleaved=interleaved)

    assert _detect_reordered_weight_layout(_FakeMoE(trtllm=True)) == "use_flashinfer_trtllm_moe"
    assert _detect_reordered_weight_layout(_FakeMoE(interleaved=True)) == "w13_swiglu_interleaved"
    assert _detect_reordered_weight_layout(_FakeMoE()) is None

    exp = _make_exporter(source=SimpleNamespace(schema={}, frozen_shards=set, clear_cache=clear_nan_pool))
    _, pool4 = exp._ensure_client(4)
    _, pool6 = exp._ensure_client(6)
    assert pool6 is not pool4 and exp._pool_workers == 6
    barrier = threading.Barrier(6)
    assert len([f.result(timeout=5.0) for f in [pool6.submit(barrier.wait, 5.0) for _ in range(6)]]) == 6
    _nan_block((4, 4), torch.bfloat16, torch.device("cpu"))
    assert _NAN_POOL
    exp.disconnect()
    assert not _NAN_POOL

    fake_pg, destroyed = object(), []
    monkeypatch.setattr(transport, "init_process_group", lambda **_kw: fake_pg)
    monkeypatch.setattr(transport.dist, "broadcast", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("warmup")))
    monkeypatch.setattr(transport.dist, "destroy_process_group", lambda pg: destroyed.append(pg))
    conn = {
        "transport": "gloo",
        "group_name": "relax-delta-warmup",
        "init_method": "tcp://127.0.0.1:1",
        "world_size": 2,
    }
    with pytest.raises(RuntimeError, match="warmup"):
        transport.GpuSyncGroup(conn, rank=0, device="cpu", timeout_s=5.0)
    assert destroyed == [fake_pg]

    ep_ok, ep_bad = (
        EngineEndpoint("ok-0", "http://127.0.0.1:9100", 1),
        EngineEndpoint("bad-1", "http://127.0.0.1:9101", 1),
    )

    def ret_h(req: httpx.Request) -> httpx.Response:
        if req.url.port == 9101:
            raise httpx.ConnectError("down")
        return httpx.Response(200, json=_ok_reply("retire", [{"tp_rank": 0, "retired": True}]))

    exp_ret = _make_exporter(ret_h)
    assert exp_ret._retire_receivers_best_effort([ep_ok]) == ()
    assert exp_ret._retire_receivers_best_effort([ep_ok, ep_bad]) == (ep_bad,)
    slow_fut, done_fut = Future(), Future()
    done_fut.set_result(_ok_reply("retire", [{"tp_rank": 0, "retired": True}]))
    monkeypatch.setattr(exp_ret, "_submit_rpc", lambda *_a, **_kw: [slow_fut, done_fut])
    assert exp_ret._retire_receivers_best_effort([ep_bad, ep_ok], timeout_s=0.05) == (ep_bad,)
    exp_ret.disconnect(retire_receivers=False)

    retire_seen: list[str] = []
    exp_close = _make_exporter(lambda req: retire_seen.append(str(req.url)) or httpx.Response(200, json={}))
    grp = object.__new__(transport.GpuSyncGroup)
    grp.group = fake_pg
    exp_close.sync_group, exp_close._endpoints = grp, (ep_ok,)
    orig_destroy = transport.dist.destroy_process_group
    monkeypatch.setattr(
        transport.dist,
        "destroy_process_group",
        lambda pg=None: (_ for _ in ()).throw(RuntimeError("destroy fail")) if pg is fake_pg else orig_destroy(pg),
    )
    with pytest.raises(RuntimeError, match="destroy fail"):
        exp_close.disconnect(retire_receivers=False, raise_on_close_error=True)
    assert retire_seen == [] and exp_close.sync_group is grp and grp.group is fake_pg
    monkeypatch.undo()

    be = object.__new__(device_direct.DeviceDirectBackend)
    be.args = SimpleNamespace(
        rollout_num_gpus_per_engine=1, hybrid=False, offload_rollout=False, train_backend="megatron"
    )
    be.role_info, be.delta_exporter, be._model_update_groups = object(), object(), None
    topo = {"nodes": {"rollout": {"0": {"ip": "127.0.0.1", "port": 8000, "metadata": {"num_gpus_per_engine": 1}}}}}
    be._rollout_topology_signature = be._rollout_topology_signature_of(topo["nodes"]["rollout"])
    be.rollout_engines = {0: SimpleNamespace()}
    mpu_stub = SimpleNamespace(
        get_data_parallel_rank=lambda **_kw: 0,
        get_tensor_model_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_rank=lambda: 0,
    )
    be._megatron = SimpleNamespace(mpu=mpu_stub)
    be._healthcheck_rollout_engines = lambda timeout_seconds=5, *, generate=None: set()
    rebuilds, bcast_decisions = [], []
    be._rebuild_rollout_process_group = lambda: rebuilds.append(True)
    pp1 = {
        "rank": 1,
        "source": True,
        "pp_rank": 1,
        "sig_ok": True,
        "has_native_group": False,
        "has_engines": False,
        "error": None,
    }
    monkeypatch.setattr(device_direct, "get_gloo_group", lambda: object())
    monkeypatch.setattr(device_direct.dist, "get_rank", lambda *_a, **_kw: 0)
    monkeypatch.setattr(device_direct.dist, "get_world_size", lambda *_a, **_kw: 2)
    monkeypatch.setattr(
        device_direct.dist, "all_gather_object", lambda out, val, **_kw: out.__setitem__(slice(None), [val, pp1])
    )
    monkeypatch.setattr(
        device_direct.dist, "broadcast_object_list", lambda box, **_kw: bcast_decisions.append(dict(box[0]))
    )
    be.init_process_group_for_rollout(topo)
    assert (
        bcast_decisions == [{"error": None, "rebuild": False, "topology": topo["nodes"]["rollout"]}] and not rebuilds
    )
    monkeypatch.undo()

    dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        world, frame_calls = dist.group.WORLD, {"n": 0}

        def pipe_handler(request: httpx.Request) -> httpx.Response:
            from sglang.srt.utils import MultiprocessingSerializer

            ser = json.loads(request.content)["serialized_named_tensors"][0]
            op = decode_command(MultiprocessingSerializer.deserialize(ser))["op"]
            if op == "begin":
                return httpx.Response(200, json=_ok_reply("begin", [{"tp_rank": 0}]))
            if op == "apply_frame":
                frame_calls["n"] += 1
                return httpx.Response(
                    200, json={"success": False, "message": "Delta receiver control failed: apply_frame: OOM"}
                )
            return httpx.Response(200, json=_ok_reply("retire", [{"tp_rank": 0, "retired": True}]))

        class _PipeSrc:
            def __init__(self, fail_prepare: bool) -> None:
                self.schema, self._fail_prepare = {}, fail_prepare

            frozen_shards = lambda self: set()
            param_filter_override = lambda self, *, active: None

            def seed(self, shards, *, backup_done=None):
                self.schema = {k: (tuple(v.shape), v.dtype) for k, v in shards.items()}
                for k, v in shards.items():
                    yield [(k, v)]

            def dense_chunks(self, chunk, **_kw):
                for name, t in chunk:
                    yield [DeltaWeight(name, tuple(t.shape), t.dtype, None, t.reshape(-1))]

            def prepare(self, _group):
                if self._fail_prepare:
                    raise NativeFullFallback("exceeds int32 range")

        cfg = DeltaSyncConfig(
            transport="gloo",
            sender_pipeline=True,
            staging_budget_bytes=64,
            receiver_gpu_budget_bytes=64,
            bucket_bytes=1024,
        )
        fake_grp = SimpleNamespace(
            broadcast_async=lambda _r: None, wait=lambda _w, deadline: None, abort=lambda: None, close=lambda: None
        )
        for fail_prepare, shards in (
            (False, {"small": torch.ones(4, dtype=torch.bfloat16), "huge": torch.ones(64, dtype=torch.bfloat16)}),
            (True, {"small": torch.ones(4, dtype=torch.bfloat16)}),
        ):
            frame_calls["n"] = 0
            exp_p = _make_exporter(pipe_handler, source=_PipeSrc(fail_prepare), config=cfg, budget=1 << 20)
            exp_p.sync_group, exp_p._topology_sig, exp_p._force_full = fake_grp, (ep_ok.signature,), False
            with pytest.raises(drv_mod._ControlReplyError, match="apply_frame: OOM"):
                exp_p.synchronize(lambda s=shards: s, endpoints=[ep_ok], version="1", group=world)
            assert frame_calls["n"] == 1
            exp_p.disconnect(retire_receivers=False)
    finally:
        dist.destroy_process_group()


def _mixed_error_consensus_worker(rank: int, port: int, result_q) -> None:
    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=3)
    try:
        gloo = dist.new_group(backend="gloo")
        err = NativeFullFallback("budget") if rank == 0 else (RuntimeError("alloc") if rank == 1 else None)
        try:
            ShardDeltaExporter._sync_group_error(gloo, rank, err)
            result_q.put((rank, "ok"))
        except BaseException as exc:
            result_q.put((rank, type(exc).__name__))
    finally:
        dist.destroy_process_group()


def test_sync_group_error_mixed_fallback_and_hard_error_raises_hard_uniformly():
    q = mp.get_context("spawn").Queue()
    mp.spawn(_mixed_error_consensus_worker, args=(_free_port(), q), nprocs=3, join=True)
    assert sorted(q.get(timeout=15) for _ in range(3)) == [
        (0, "RuntimeError"),
        (1, "RuntimeError"),
        (2, "RuntimeError"),
    ]


def test_device_direct_init_sets_lora_before_delta_exporter_and_host_ple_detection(monkeypatch):
    from relax.backends.megatron.weight_update.common import is_host_ple_table
    from relax.distributed.checkpoint_service.backends import device_direct

    ple_real = "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1")
    assert is_host_ple_table(ple_real) is True
    assert is_host_ple_table("decoder.layers.0.linear.weight") is False
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "0")
    assert is_host_ple_table(ple_real) is False

    seen_lora: list[bool] = []
    monkeypatch.setattr(device_direct.device_module, "set_device", lambda _d: None)
    monkeypatch.setattr(device_direct, "is_lora_enabled", lambda _a: False)
    monkeypatch.setattr(
        "relax.backends.megatron.weight_update.delta_weight_sync.factory.validate_fully_async_inference_topology",
        lambda _a: None,
    )
    monkeypatch.setattr(
        "relax.backends.megatron.weight_update.delta_weight_sync.factory.create_delta_exporter",
        lambda *_a, **_kw: seen_lora.append(True) or "fake-delta",
    )
    args = SimpleNamespace(
        megatron_to_hf_mode="vanilla",
        train_backend="megatron",
        qwen_ple_skip_frozen_sync=False,
        use_shard_p2p_weight_sync=False,
        rollout_num_gpus_per_engine=1,
    )
    be = device_direct.DeviceDirectBackend(
        args=args,
        backend_type=device_direct.BackendType.GLOO,
        model=[torch.nn.Linear(2, 2)],
        role_info=SimpleNamespace(role_name="actor"),
        model_name="qwen",
        quantization_config=None,
    )
    be.http_client.close()
    be._thread_pool.shutdown(wait=False)
    assert be._lora_enabled is False
    assert seen_lora == [True]
    assert be.delta_exporter == "fake-delta"


def test_delta_endpoints_cached_hicache_headers_multimodel_topology_and_atomic_budget(monkeypatch):
    from relax.backends.megatron.weight_update.delta_weight_sync import factory
    from relax.distributed.checkpoint_service.backends import device_direct

    # F9: _build_delta_endpoints reuses cached engine admin headers without hitting disk key loader.
    be = object.__new__(device_direct.DeviceDirectBackend)
    be.args = SimpleNamespace(rollout_num_gpus_per_engine=1, sglang_api_key=None, train_backend="megatron")
    be.rollout_admin_headers = {}
    be.rollout_topology = {
        "0": {"ip": "127.0.0.1", "port": 9100, "metadata": {"weight_versioned_hicache": True, "actor_id": "e0"}}
    }
    be.rollout_engines = {0: SimpleNamespace(_admin_request_kwargs={"headers": {"Authorization": "Bearer cached-k"}})}
    monkeypatch.setattr(
        "relax.backends.sglang.hicache_weight_namespace.load_hicache_admin_key",
        lambda: (_ for _ in ()).throw(AssertionError("must not re-read disk key when cached")),
    )
    eps = be._build_delta_endpoints()
    assert eps[0].headers == (("Authorization", "Bearer cached-k"),)

    # Multi-model sglang_config validates all DCS-registered models: all pp_size=1 falls back to native FULL,
    # while a DCS-registered models[1] with pp_size=2 fails fast before native FULL init can hang.
    policy_m = SimpleNamespace(
        resolve=lambda _a: None,
        engine_groups=[SimpleNamespace(worker_type="regular", num_gpus_per_engine=2, overrides={"pp_size": 1})],
    )
    ok_aux_m = SimpleNamespace(
        resolve=lambda _a: None,
        engine_groups=[SimpleNamespace(worker_type="regular", num_gpus_per_engine=2, overrides={"pp_size": 1})],
    )
    bad_aux_m = SimpleNamespace(
        resolve=lambda _a: None,
        engine_groups=[SimpleNamespace(worker_type="regular", num_gpus_per_engine=2, overrides={"pp_size": 2})],
    )
    args = SimpleNamespace(
        memory_weight_sync_config={"transport": "gloo"},
        fully_async=True,
        hybrid=False,
        use_shard_p2p_weight_sync=False,
        sglang_config="multi.yaml",
        sglang_pp_size=1,
        sglang_dp_size=1,
        bf16=True,
        megatron_to_hf_mode="bridge",
    )
    resolved_ok = SimpleNamespace(models=[policy_m, ok_aux_m])
    monkeypatch.setattr("relax.distributed.ray.rollout._resolve_sglang_config", lambda _a: resolved_ok)
    assert factory.validate_fully_async_inference_topology(args) is resolved_ok
    assert factory.delta_sync_config(args, None) is None

    resolved_bad = SimpleNamespace(models=[policy_m, bad_aux_m])
    monkeypatch.setattr("relax.distributed.ray.rollout._resolve_sglang_config", lambda _a: resolved_bad)
    with pytest.raises(ValueError, match="sglang_config pp_size=2"):
        factory.validate_fully_async_inference_topology(args)

    # Host budget <= 16 MiB control reserve must cleanly retain native FULL rather than raising.
    low_budget_args = SimpleNamespace(
        memory_weight_sync_config={"transport": "gloo", "host_budget_bytes": 16 << 20},
        fully_async=True,
        hybrid=False,
        use_shard_p2p_weight_sync=False,
        sglang_config=None,
        sglang_pp_size=1,
        sglang_dp_size=1,
        sglang_attn_dp_size=1,
        bf16=True,
        megatron_to_hf_mode="bridge",
    )
    assert (
        factory.create_delta_exporter(
            low_budget_args, [], model_name="qwen3", quantization_config=None, param_filter=None
        )
        is None
    )

    # F13: WireBucket rejects dense atomic fusion frames exceeding 2x native peak against dense_limit.
    w1 = DeltaWeight("wq", (64, 64), torch.bfloat16, None, torch.zeros(4096, dtype=torch.bfloat16), atomic=True)
    w2 = DeltaWeight("wkv", (64, 64), torch.bfloat16, None, torch.zeros(4096, dtype=torch.bfloat16), atomic=True)
    directory, raw = encode([w1, w2], max_bytes=1 << 20, atomic=True, dense_max_bytes=1 << 20)
    bucket = WireBucket(limit=24_000, dense_limit=24_000, workspace_budget_bytes=8_000)
    with pytest.raises(ValueError, match="receiver workspace budget"):
        bucket.offer(directory, raw)
