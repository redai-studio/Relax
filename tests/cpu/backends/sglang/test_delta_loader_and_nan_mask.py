# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU/Gloo end-to-end tests for SGLang delta_loader and nan_mask."""

from __future__ import annotations

import errno
import json
import socket
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.backends.sglang.delta_weight_sync import delta_loader
from relax.backends.sglang.delta_weight_sync.nan_mask import apply_flush
from relax.distributed.delta_weight_sync.codec import DeltaWeight, encode, frame_flushes
from relax.distributed.delta_weight_sync.config import DeltaSyncConfig
from relax.distributed.delta_weight_sync.driver import EngineEndpoint, ShardDeltaExporter
from relax.distributed.delta_weight_sync.sparse_gather import changed_words


def _ok_reply(op: str, replies: list[dict]) -> dict:
    return {"success": True, "message": json.dumps({"op": op, "replies": replies})}


class _FakeTPModel(torch.nn.Module):
    def __init__(self, tp_rank: int, tp_size: int) -> None:
        super().__init__()
        self.tp_rank, self.tp_size = tp_rank, tp_size
        self.w = torch.nn.Parameter(torch.zeros((4 // tp_size, 4), dtype=torch.bfloat16), requires_grad=False)
        self.fused = torch.nn.Parameter(torch.zeros((4, 2), dtype=torch.bfloat16), requires_grad=False)
        self.bias = torch.nn.Parameter(torch.zeros((4,), dtype=torch.bfloat16), requires_grad=False)

    def load_weights(self, weights) -> None:
        pending_pair: dict[str, torch.Tensor] = {}
        rows = 4 // self.tp_size
        r0, r1 = self.tp_rank * rows, (self.tp_rank + 1) * rows
        for name, tensor in weights:
            if name == "layer.0.w":
                self.w.data.copy_(tensor[r0:r1])
            elif name == "layer.0.bias":
                self.bias.data[:] = tensor
            elif name in ("layer.0.attn.wq_a.weight", "layer.0.attn.wkv.weight"):
                pending_pair[name] = tensor
                if len(pending_pair) == 2:
                    self.fused.data[:2].copy_(pending_pair["layer.0.attn.wq_a.weight"])
                    self.fused.data[2:].copy_(pending_pair["layer.0.attn.wkv.weight"])
                    pending_pair.clear()
            else:
                raise KeyError(f"Unexpected weight: {name}")
        assert not pending_pair, f"Unpaired fused weights: {list(pending_pair)}"


class _FakeV1Manager:
    def __init__(self, model: torch.nn.Module, *, fail_frame: bool = False, deserialize: bool = True) -> None:
        self._model, self._fail_frame, self._deserialize = model, fail_frame, deserialize

    def _select_runners(self, _mode: str):
        return [(0, SimpleNamespace(weight_updater=SimpleNamespace(get_model=lambda: self._model)))]

    def update_weights_from_tensor(self, payload):
        if self._deserialize:
            from sglang.srt.utils import MultiprocessingSerializer

            weights = MultiprocessingSerializer.deserialize(payload)
        else:
            weights = payload
        if self._fail_frame:
            cmd = delta_loader.decode_command(weights)
            if cmd["op"] == "apply_frame" and not cmd.get("seed"):
                self._model._relax_delta_state.active.version = "corrupted-for-test"
        delta_loader.control(self._model, weights)
        return SimpleNamespace(success=True, message="")


def test_nan_mask_signed_zero_atomic_and_checksum():
    model = _FakeTPModel(tp_rank=0, tp_size=1)
    model.w.data.fill_(5.0)
    model.bias.data.fill_(3.0)
    directory, raw = encode(
        [
            DeltaWeight(
                "layer.0.w",
                (4, 4),
                torch.bfloat16,
                torch.tensor([1], dtype=torch.int32),
                torch.tensor([-0.0], dtype=torch.bfloat16),
            ),
            DeltaWeight(
                "layer.0.bias",
                (4,),
                torch.bfloat16,
                torch.tensor([2], dtype=torch.int32),
                torch.tensor([7.0], dtype=torch.bfloat16),
            ),
        ],
        max_bytes=1 << 20,
    )
    spec, pos, vals = next(frame_flushes(directory, raw))
    apply_flush(model, spec, pos, vals)
    assert torch.equal(
        model.w.data[0, 1].view(torch.int16), torch.tensor(-0.0, dtype=torch.bfloat16).view(torch.int16)
    )
    assert model.w.data[0, 0].item() == 5.0 and model.bias.data.tolist() == [3.0, 3.0, 7.0, 3.0]
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        apply_flush(model, dict(spec, checksum=int(spec["checksum"]) ^ 1), pos, vals)
    corrupted = vals.clone()
    corrupted.view(torch.int16)[0] ^= 1
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        apply_flush(model, spec, pos, corrupted)


class _DummySource:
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

    def native_chunks(self, shards, *, backup_done=None):
        yield list(shards.items())

    def dense_chunks(self, entries, *, verify: bool = False, max_bytes: int | None = None):
        by_name, pair = dict(entries), ("layer.0.attn.wq_a.weight", "layer.0.attn.wkv.weight")
        ordinary = [
            DeltaWeight(k, tuple(v.shape), v.dtype, None, v.reshape(-1), verify=verify)
            for k, v in entries
            if k not in pair
        ]
        if ordinary:
            yield ordinary
        if all(k in by_name for k in pair):
            yield [
                DeltaWeight(k, tuple(by_name[k].shape), by_name[k].dtype, None, by_name[k].reshape(-1), verify, True)
                for k in pair
            ]

    def chunks(self, live_shards, prev_inputs, **kwargs):
        out = []
        for name in ("layer.0.w", "layer.0.bias"):
            cur, prev = live_shards[name], prev_inputs[name]
            idx = torch.nonzero(changed_words(cur, prev).reshape(-1), as_tuple=False).reshape(-1).to(torch.int32)
            if idx.numel():
                out.append(DeltaWeight(name, tuple(cur.shape), cur.dtype, idx, cur.reshape(-1)[idx.long()]))
        if out:
            yield out
        pair = ("layer.0.attn.wq_a.weight", "layer.0.attn.wkv.weight")
        if any(changed_words(live_shards[k], prev_inputs[k]).any() for k in pair):
            yield [
                DeltaWeight(
                    k, tuple(live_shards[k].shape), live_shards[k].dtype, None, live_shards[k].reshape(-1), False, True
                )
                for k in pair
            ]


def _tp_worker_main(tp_rank: int, tp_size: int, init_method: str, req_q, resp_q, fail_frame_rank: int | None) -> None:
    dist.init_process_group(backend="gloo", init_method=init_method, rank=tp_rank, world_size=tp_size)
    tp_cpu_group = dist.new_group(ranks=list(range(tp_size)), backend="gloo")
    model = _FakeTPModel(tp_rank=tp_rank, tp_size=tp_size)
    model._relax_delta_tp_context = (tp_rank, tp_size, 1, 1, tp_cpu_group)
    delta_loader.install_reply_forwarder(_FakeV1Manager)
    mgr = _FakeV1Manager(model, fail_frame=(fail_frame_rank == tp_rank))
    try:
        while (item := req_q.get(timeout=60)) is not None:
            if item == "SNAPSHOT":
                resp_q.put(
                    (tp_rank, model.w.detach().clone(), model.bias.detach().clone(), model.fused.detach().clone())
                )
                continue
            res = mgr.update_weights_from_tensor(item)
            if tp_rank == 0:
                resp_q.put({"success": res.success, "message": res.message})
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fail_frame_rank", [None, 1])
def test_e2e_gloo_multi_tp_seed_delta_verify_rollback_and_prepare_failure(fail_frame_rank, tmp_path, monkeypatch):
    tp_size = 2
    ctx = mp.get_context("spawn")
    req_qs, resp_q = [ctx.Queue() for _ in range(tp_size)], ctx.Queue()
    init_method = (tmp_path / "gloo").as_uri()
    procs = [
        ctx.Process(target=_tp_worker_main, args=(r, tp_size, init_method, req_qs[r], resp_q, fail_frame_rank))
        for r in range(tp_size)
    ]
    for p in procs:
        p.start()

    dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        gloo_group = dist.new_group(ranks=[0], backend="gloo")

        def http_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/server_info":
                return httpx.Response(200, json={"custom_weight_loader": [delta_loader.DELTA_LOADER]})
            ser_list = json.loads(request.content)["serialized_named_tensors"]
            assert len(ser_list) == tp_size
            for r in range(tp_size):
                req_qs[r].put(ser_list[r])
            return httpx.Response(200, json=resp_q.get(timeout=60))

        endpoint = EngineEndpoint(actor_id="eng-0", base_url="http://127.0.0.1:0", tp_size=tp_size)
        cfg = DeltaSyncConfig.load(
            {
                "transport": "gloo",
                "verify_every": 1,
                "staging_budget_bytes": 1 << 20,
                "receiver_gpu_budget_bytes": 4 << 20,
                "bucket_bytes": 1 << 20,
                "sync_timeout_s": 60,
            }
        )
        exporter = ShardDeltaExporter(_DummySource(), snapshot_budget_bytes=8 << 20, config=cfg)
        exporter._http_client = httpx.Client(transport=httpx.MockTransport(http_handler))
        exporter._resolve_host = lambda: "127.0.0.1"
        submit_rpc = exporter._submit_rpc

        def submit_with_port_check(endpoints, op, payloads=None, **kwargs):
            if op == "init_group":
                # Compete for the advertised port before any receiver can start connecting.
                addr = urlsplit(payloads[0]["init_method"])
                with socket.socket() as contender, pytest.raises(OSError) as exc:
                    contender.bind((addr.hostname, addr.port))
                assert exc.value.errno == errno.EADDRINUSE
            return submit_rpc(endpoints, op, payloads, **kwargs)

        monkeypatch.setattr(exporter, "_submit_rpc", submit_with_port_check)

        state = {
            "layer.0.w": torch.arange(16, dtype=torch.bfloat16).view(4, 4),
            "layer.0.bias": torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16),
            "layer.0.attn.wq_a.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            "layer.0.attn.wkv.weight": torch.full((2, 2), 2.0, dtype=torch.bfloat16),
        }
        with exporter.publication(gloo_group):
            res1 = exporter.synchronize(lambda: state, endpoints=[endpoint], version="1", group=gloo_group)
            exporter.finish_delivery()
        assert res1["mode"] == "seed"

        state = {k: v.clone() for k, v in state.items()}
        state["layer.0.w"][0, 1], state["layer.0.w"][3, 2] = -0.0, 99.0
        state["layer.0.bias"][1], state["layer.0.attn.wq_a.weight"][0, 0] = -7.5, 5.0

        if fail_frame_rank is not None:
            t0 = time.monotonic()
            with (
                pytest.raises(RuntimeError, match="version mismatch|apply_frame failed"),
                exporter.publication(gloo_group),
            ):
                exporter.synchronize(lambda: state, endpoints=[endpoint], version="2", group=gloo_group)
                exporter.finish_delivery()
            assert (
                time.monotonic() - t0 < 8.0 and exporter.acknowledged_version == "1" and exporter._force_full is True
            )
            return

        with exporter.publication(gloo_group):
            res2 = exporter.synchronize(lambda: state, endpoints=[endpoint], version="2", group=gloo_group)
            exporter.finish_delivery()
        assert res2["mode"] == "delta_verify" and res2["verified_bytes"] > 0

        state_next = {k: v.clone() for k, v in state.items()}
        state_next["layer.0.bias"][0] = 42.0
        with exporter.publication(gloo_group):
            exporter.synchronize(lambda: state_next, endpoints=[endpoint], version="3", group=gloo_group)
            exporter.finish_delivery()
            exporter.recipients_confirmed = False
        assert exporter.acknowledged_version == "2" and exporter._force_full is True

        for r in range(tp_size):
            req_qs[r].put("SNAPSHOT")
        snaps = {item[0]: item[1:] for item in (resp_q.get(timeout=10), resp_q.get(timeout=10))}
        assert torch.equal(torch.cat([snaps[0][0], snaps[1][0]], dim=0), state_next["layer.0.w"])
        assert torch.equal(snaps[0][1], state_next["layer.0.bias"])
        assert torch.equal(snaps[1][2][:2], state_next["layer.0.attn.wq_a.weight"])
        exporter.disconnect(group=gloo_group)
    finally:
        for q in req_qs:
            q.put(None)
        if dist.is_initialized():
            dist.destroy_process_group()
        for p in procs:
            p.join(timeout=15)
            assert p.exitcode == 0


def _two_train_rank_fail_worker(rank: int, init_method: str, out_q) -> None:
    dist.init_process_group(backend="gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        gloo_group = dist.new_group(ranks=[0, 1], backend="gloo")
        retired: list[bool] = []

        class _MultiChunkSource(_DummySource):
            def seed(self, shards, *, backup_done=None):
                items = list(shards.items())
                self.schema = {k: (tuple(v.shape), v.dtype) for k, v in items}
                yield [items[0]]
                dist.barrier(group=gloo_group)
                yield items[1:]

        def http_handler(request: httpx.Request) -> httpx.Response:
            from sglang.srt.utils import MultiprocessingSerializer

            op = delta_loader.decode_command(
                MultiprocessingSerializer.deserialize(json.loads(request.content)["serialized_named_tensors"][0])
            )["op"]
            if op == "begin":
                return httpx.Response(200, json=_ok_reply("begin", [{"tp_rank": 0}]))
            if op == "retire":
                retired.append(True)
                return httpx.Response(200, json=_ok_reply("retire", [{"tp_rank": 0}]))
            raise RuntimeError(f"Injected failure on op={op}")

        endpoint = EngineEndpoint(actor_id="eng-0", base_url="http://127.0.0.1:0", tp_size=1)
        cfg = DeltaSyncConfig.load(
            {
                "transport": "gloo",
                "staging_budget_bytes": 1 << 20,
                "receiver_gpu_budget_bytes": 2 << 20,
                "bucket_bytes": 1 << 20,
                "sync_timeout_s": 60,
            }
        )
        exporter = ShardDeltaExporter(_MultiChunkSource(), snapshot_budget_bytes=8 << 20, config=cfg)
        if rank == 0:
            exporter._http_client = httpx.Client(transport=httpx.MockTransport(http_handler))
            exporter.sync_group = SimpleNamespace(
                broadcast_async=lambda _r: None, wait=lambda _w, deadline: None, abort=lambda: None, close=lambda: None
            )
            exporter._topology_sig, exporter._force_full = (endpoint.signature,), False
        state = {
            "layer.0.w": torch.zeros((4, 4), dtype=torch.bfloat16),
            "layer.0.bias": torch.zeros((4,), dtype=torch.bfloat16),
        }
        try:
            exporter.synchronize(lambda: state, endpoints=[endpoint], version="1", group=gloo_group)
            out_q.put((rank, "unexpected_success", bool(retired)))
        except Exception as exc:
            out_q.put((rank, type(exc).__name__, bool(retired)))
    finally:
        dist.destroy_process_group()


def test_two_training_ranks_rank0_send_failure_syncs_exit_zero_deadlock(tmp_path):
    q = mp.get_context("spawn").Queue()
    t0 = time.monotonic()
    mp.spawn(_two_train_rank_fail_worker, args=((tmp_path / "gloo").as_uri(), q), nprocs=2, join=True)
    assert time.monotonic() - t0 < 45.0
    results = {r: (exc_name, ret) for r, exc_name, ret in (q.get(timeout=5), q.get(timeout=5))}
    assert results[0] == ("RuntimeError", True) and results[1][0] == "RuntimeError"


def test_large_dense_tensor_and_reply_forwarder_error():
    big = DeltaWeight("embed.weight", (128, 256), torch.bfloat16, None, torch.ones(128 * 256, dtype=torch.bfloat16))
    directory, raw = encode([big], max_bytes=32 << 10, dense_max_bytes=256 << 10)
    assert raw.numel() == 64 << 10 and directory["flushes"][0]["encoding"] == "dense"
    with pytest.raises(ValueError, match="exceeds admitted staging budget"):
        encode([big], max_bytes=32 << 10, dense_max_bytes=48 << 10)

    delta_loader.install_reply_forwarder(_FakeV1Manager)
    mgr = _FakeV1Manager(torch.nn.Linear(2, 2, bias=False), deserialize=False)
    res = mgr.update_weights_from_tensor(
        delta_loader.encode_command("begin", {"version": "2", "seed": False, "base": "1", "verify": False})
    )
    assert (
        res.success is False
        and "Delta receiver control failed:" in res.message
        and "Delta base version mismatch" in res.message
    )

    # F12: retire must propagate sync_group.close() failure and keep handle intact for retries.
    model2 = torch.nn.Linear(2, 2, bias=False)
    bad_group = SimpleNamespace(close=lambda: (_ for _ in ()).throw(RuntimeError("nccl close boom")))
    delta_loader._get_state(model2).sync_group = bad_group
    with pytest.raises(delta_loader._DeltaControlError, match="nccl close boom"):
        delta_loader.control(model2, delta_loader.encode_command("retire"))
    assert delta_loader._get_state(model2).sync_group is bad_group

    # F13 consecutive frames: shrink oversized retained slab before an atomic dense frame so slab + atomic <= budget.
    st2 = delta_loader._get_state(model2)
    st2.active = delta_loader._ActivePublication(version="1", seed=False, verify=False)
    st2.sync_group = SimpleNamespace()
    cmd0 = {
        "version": "1",
        "frame": 0,
        "staging_budget_bytes": 20_000,
        "receiver_gpu_budget_bytes": 24_000,
        "directory": {
            "bytes": 20_000,
            "flushes": [{"encoding": "dense", "value_offset": 0, "end": 20_000}],
            "tensors": [],
        },
    }
    delta_loader._prepare_frame(st2, cmd0, torch.device("cpu"))
    assert st2.active.receive_slab is not None and st2.active.receive_slab.numel() == 20_000
    st2.active.frames = 1
    cmd1 = {
        "version": "1",
        "frame": 1,
        "staging_budget_bytes": 20_000,
        "receiver_gpu_budget_bytes": 24_000,
        "directory": {
            "bytes": 12_000,
            "flushes": [{"encoding": "dense", "atomic": True, "value_offset": 0, "end": 12_000}],
            "tensors": [],
        },
    }
    delta_loader._prepare_frame(st2, cmd1, torch.device("cpu"))
    assert st2.active.receive_slab is not None and st2.active.receive_slab.numel() == 12_000
