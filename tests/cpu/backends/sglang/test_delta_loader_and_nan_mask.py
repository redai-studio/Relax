# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU/Gloo end-to-end tests for SGLang delta_loader and nan_mask."""

from __future__ import annotations

import json
import os
import socket
import time
from contextlib import closing

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.backends.sglang.delta_weight_sync import delta_loader
from relax.backends.sglang.delta_weight_sync.nan_mask import apply_flush
from relax.distributed.delta_weight_sync.codec import DeltaWeight, encode, frame_flushes
from relax.distributed.delta_weight_sync.config import DeltaSyncConfig
from relax.distributed.delta_weight_sync.driver import EngineEndpoint, NativeFullFallback, ShardDeltaExporter
from relax.distributed.delta_weight_sync.sparse_gather import changed_words


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeTPModel(torch.nn.Module):
    """Simulates SGLang TP slicing and fused pair loading (copy_ and
    __setitem__)."""

    def __init__(self, tp_rank: int, tp_size: int) -> None:
        super().__init__()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.w = torch.nn.Parameter(torch.zeros((4 // tp_size, 4), dtype=torch.bfloat16), requires_grad=False)
        self.fused = torch.nn.Parameter(torch.zeros((4, 2), dtype=torch.bfloat16), requires_grad=False)
        self.bias = torch.nn.Parameter(torch.zeros((4,), dtype=torch.bfloat16), requires_grad=False)

    def load_weights(self, weights) -> None:
        pending_pair: dict[str, torch.Tensor] = {}
        rows_per_rank = 4 // self.tp_size
        r0 = self.tp_rank * rows_per_rank
        r1 = r0 + rows_per_rank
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
        assert not pending_pair, f"Unpaired fused weights in load_weights call: {list(pending_pair)}"


def test_nan_mask_signed_zero_atomic_and_checksum():
    model = _FakeTPModel(tp_rank=0, tp_size=1)
    model.w.data.fill_(5.0)
    model.bias.data.fill_(3.0)

    # Sparse flush updates element (0, 1) to -0.0 and leaves others untouched.
    w_sparse = DeltaWeight(
        "layer.0.w",
        (4, 4),
        torch.bfloat16,
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([-0.0], dtype=torch.bfloat16),
    )
    b_sparse = DeltaWeight(
        "layer.0.bias",
        (4,),
        torch.bfloat16,
        torch.tensor([2], dtype=torch.int32),
        torch.tensor([7.0], dtype=torch.bfloat16),
    )
    directory, raw = encode([w_sparse, b_sparse], max_bytes=1 << 20)
    spec, pos, vals = next(frame_flushes(directory, raw))
    apply_flush(model, spec, pos, vals)

    assert torch.equal(
        model.w.data[0, 1].view(torch.int16),
        torch.tensor(-0.0, dtype=torch.bfloat16).view(torch.int16),
    )
    assert model.w.data[0, 0].item() == 5.0
    assert model.bias.data.tolist() == [3.0, 3.0, 7.0, 3.0]

    # Checksum mismatch is caught.
    bad_spec = dict(spec, checksum=int(spec["checksum"]) ^ 1)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        apply_flush(model, bad_spec, pos, vals)


class _DummySource:
    """Minimal BridgeShardSource stand-in for testing ShardDeltaExporter +
    delta_loader."""

    def __init__(self) -> None:
        self.schema: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}

    def param_filter_override(self, *, active: bool | None) -> None:
        return None

    def frozen_shards(self) -> set[str]:
        return set()

    def preserved_native_names(self) -> set[str]:
        return set()

    def seed(self, shards, *, backup_done=None):
        items = list(shards.items())
        self.schema = {k: (tuple(v.shape), v.dtype) for k, v in items}
        yield items

    def native_chunks(self, shards, *, backup_done=None):
        yield list(shards.items())

    def dense_chunks(self, entries, *, verify: bool = False, max_bytes: int | None = None):
        by_name = dict(entries)
        pair = ("layer.0.attn.wq_a.weight", "layer.0.attn.wkv.weight")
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

    def prepare(self, group) -> None:
        return None

    def chunks(self, live_shards, prev_inputs, **kwargs):
        out = []
        for name in ("layer.0.w", "layer.0.bias"):
            cur = live_shards[name]
            prev = prev_inputs[name]
            mask = changed_words(cur, prev).reshape(-1)
            idx = torch.nonzero(mask, as_tuple=False).reshape(-1).to(torch.int32)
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


def _tp_worker_main(
    tp_rank: int,
    tp_size: int,
    tp_port: int,
    req_q,
    resp_q,
    fail_frame_rank: int | None,
    env_overrides: dict[str, str],
) -> None:
    os.environ.update(env_overrides)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{tp_port}",
        rank=tp_rank,
        world_size=tp_size,
    )
    tp_cpu_group = dist.new_group(ranks=list(range(tp_size)), backend="gloo")
    model = _FakeTPModel(tp_rank=tp_rank, tp_size=tp_size)
    model._relax_delta_tp_context = (tp_rank, tp_size, 1, 1, tp_cpu_group)

    class _FakeManager:
        def __init__(self, m):
            self.tp_worker = type("W", (), {"model_runner": type("R", (), {"model": m})()})()

        def update_weights_from_tensor(self, serialized_tensor: str):
            from sglang.srt.utils import MultiprocessingSerializer

            weights = MultiprocessingSerializer.deserialize(serialized_tensor)
            try:
                if fail_frame_rank == tp_rank:
                    cmd = delta_loader.decode_command(weights)
                    if cmd["op"] == "apply_frame" and not cmd.get("seed"):
                        # Inject prepare error on a single TP rank before broadcast.
                        model._relax_delta_state.active.version = "corrupted-for-test"
                delta_loader.control(model, weights)
                return type("Res", (), {"success": True, "message": ""})()
            except Exception as exc:
                return type("Res", (), {"success": False, "message": str(exc)})()

    delta_loader.install_reply_forwarder(_FakeManager)
    mgr = _FakeManager(model)
    try:
        while True:
            item = req_q.get(timeout=30)
            if item is None:
                break
            if item == "SNAPSHOT":
                resp_q.put(
                    (
                        tp_rank,
                        model.w.detach().clone(),
                        model.bias.detach().clone(),
                        model.fused.detach().clone(),
                    )
                )
                continue
            res = mgr.update_weights_from_tensor(item)
            if tp_rank == 0:
                resp_q.put({"success": res.success, "message": res.message})
    finally:
        dist.destroy_process_group()


def _run_e2e_scenario(*, fail_frame_rank: int | None = None, worker_env: dict[str, str] | None = None):
    tp_size = 2
    tp_port = _free_port()
    actor_port = _free_port()
    ctx = mp.get_context("spawn")
    req_qs = [ctx.Queue() for _ in range(tp_size)]
    resp_q = ctx.Queue()

    procs = [
        ctx.Process(
            target=_tp_worker_main,
            args=(r, tp_size, tp_port, req_qs[r], resp_q, fail_frame_rank, worker_env or {}),
        )
        for r in range(tp_size)
    ]
    for p in procs:
        p.start()

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{actor_port}",
        rank=0,
        world_size=1,
    )
    try:
        gloo_group = dist.new_group(ranks=[0], backend="gloo")

        def rpc_sender(endpoint: EngineEndpoint, serialized_list: list[str], *, timeout_s: float, weight_version=None):
            assert len(serialized_list) == tp_size
            for r in range(tp_size):
                req_qs[r].put(serialized_list[r])
            return resp_q.get(timeout=timeout_s)

        endpoint = EngineEndpoint(actor_id="eng-0", base_url="http://127.0.0.1:0", tp_size=tp_size)
        source = _DummySource()
        cfg = DeltaSyncConfig.load(
            {
                "transport": "gloo",
                "verify_every": 1,
                "staging_budget_bytes": 1 << 20,
                "receiver_gpu_budget_bytes": 4 << 20,
                "bucket_bytes": 1 << 20,
                "sync_timeout_s": 15,
            }
        )
        exporter = ShardDeltaExporter(
            source,
            snapshot_budget_bytes=8 << 20,
            config=cfg,
            rpc_sender=rpc_sender,
            master_host_fn=lambda: "127.0.0.1",
        )

        state = {
            "layer.0.w": torch.arange(16, dtype=torch.bfloat16).view(4, 4),
            "layer.0.bias": torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16),
            "layer.0.attn.wq_a.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            "layer.0.attn.wkv.weight": torch.full((2, 2), 2.0, dtype=torch.bfloat16),
        }

        # 1. Seed step (committed via publication).
        with exporter.publication(gloo_group):
            res1 = exporter.synchronize(lambda: state, endpoints=[endpoint], version="1", group=gloo_group)
            exporter.finish_delivery()
        assert res1["mode"] == "seed"

        # 2. Mutate a subset of elements including -0.0 and run delta_verify.
        state = {k: v.clone() for k, v in state.items()}
        state["layer.0.w"][0, 1] = -0.0
        state["layer.0.w"][3, 2] = 99.0
        state["layer.0.bias"][1] = -7.5
        state["layer.0.attn.wq_a.weight"][0, 0] = 5.0

        if fail_frame_rank is not None:
            t0 = time.monotonic()
            with pytest.raises(RuntimeError, match="version mismatch|apply_frame failed"):
                with exporter.publication(gloo_group):
                    exporter.synchronize(lambda: state, endpoints=[endpoint], version="2", group=gloo_group)
                    exporter.finish_delivery()
            # Must fail fast without hanging on broadcast timeout.
            assert time.monotonic() - t0 < 8.0
            assert exporter.acknowledged_version == "1"
            assert exporter._force_full is True
            return

        with exporter.publication(gloo_group):
            res2 = exporter.synchronize(lambda: state, endpoints=[endpoint], version="2", group=gloo_group)
            exporter.finish_delivery()
        assert res2["mode"] == "delta_verify"
        assert res2["verified_bytes"] > 0

        # 3. Verify two-phase rollback when recipients_confirmed=False.
        state_next = {k: v.clone() for k, v in state.items()}
        state_next["layer.0.bias"][0] = 42.0
        with exporter.publication(gloo_group):
            exporter.synchronize(lambda: state_next, endpoints=[endpoint], version="3", group=gloo_group)
            exporter.finish_delivery()
            exporter.recipients_confirmed = False
        assert exporter.acknowledged_version == "2"
        assert exporter._force_full is True

        # Verify receiver tensors match state_next on both TP shards.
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


def test_e2e_gloo_multi_tp_seed_delta_verify_and_rollback():
    _run_e2e_scenario()


def test_e2e_gloo_single_tp_rank_prepare_failure_zero_deadlock():
    _run_e2e_scenario(fail_frame_rank=1)


def test_probe_env_nccl_cumem_mismatch_triggers_native_fallback(monkeypatch):
    monkeypatch.setenv("NCCL_CUMEM_ENABLE", "0")
    actor_port = _free_port()
    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{actor_port}", rank=0, world_size=1)
    gloo_group = dist.new_group(ranks=[0], backend="gloo")
    try:
        endpoint = EngineEndpoint(actor_id="eng-0", base_url="http://127.0.0.1:0", tp_size=1)
        cfg = DeltaSyncConfig.load({"transport": "nccl_socket"})

        def fake_rpc(_ep, _ser, *, timeout_s, weight_version=None):
            return {
                "success": True,
                "message": json.dumps(
                    {
                        "op": "probe_env",
                        "replies": [
                            {
                                "tp_rank": 0,
                                "tp_size": 1,
                                "pp_size": 1,
                                "dp_size": 1,
                                "nccl_cumem_enable": "1",
                                "nccl_net": "",
                                "device_type": "cuda",
                            }
                        ],
                    }
                ),
            }

        exporter = ShardDeltaExporter(
            _DummySource(),
            snapshot_budget_bytes=8 << 20,
            config=cfg,
            rpc_sender=fake_rpc,
            master_host_fn=lambda: "127.0.0.1",
        )
        with pytest.raises(NativeFullFallback, match="NCCL_CUMEM_ENABLE mismatch"):
            exporter.synchronize(
                lambda: {"a": torch.zeros(4, dtype=torch.bfloat16)},
                endpoints=[endpoint],
                version="1",
                group=gloo_group,
            )
    finally:
        dist.destroy_process_group()


def _two_train_rank_fail_worker(rank: int, port: int, out_q) -> None:
    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        gloo_group = dist.new_group(ranks=[0, 1], backend="gloo")
        retired = []

        class _MultiChunkSource(_DummySource):
            def seed(self, shards, *, backup_done=None):
                items = list(shards.items())
                self.schema = {k: (tuple(v.shape), v.dtype) for k, v in items}
                yield [items[0]]
                # Second collective barrier: would hang forever if rank 0 exited early!
                dist.barrier(group=gloo_group)
                yield items[1:]

        def fake_rpc(_ep, ser_list, *, timeout_s, weight_version=None):
            from sglang.srt.utils import MultiprocessingSerializer

            cmd = delta_loader.decode_command(MultiprocessingSerializer.deserialize(ser_list[0]))
            op = cmd["op"]
            if op == "probe_env":
                return {
                    "success": True,
                    "message": json.dumps(
                        {
                            "op": "probe_env",
                            "replies": [
                                {
                                    "tp_rank": 0,
                                    "tp_size": 1,
                                    "pp_size": 1,
                                    "dp_size": 1,
                                    "nccl_cumem_enable": "0",
                                    "nccl_net": "",
                                    "device_type": "cpu",
                                }
                            ],
                        }
                    ),
                }
            if op == "begin":
                return {"success": True, "message": json.dumps({"op": "begin", "replies": [{"tp_rank": 0}]})}
            if op == "retire":
                retired.append(True)
                return {"success": True, "message": json.dumps({"op": "retire", "replies": [{"tp_rank": 0}]})}
            raise RuntimeError(f"Injected failure on op={op}")

        endpoint = EngineEndpoint(actor_id="eng-0", base_url="http://127.0.0.1:0", tp_size=1)
        cfg = DeltaSyncConfig.load(
            {
                "transport": "gloo",
                "staging_budget_bytes": 1 << 20,
                "receiver_gpu_budget_bytes": 2 << 20,
                "bucket_bytes": 1 << 20,
                "sync_timeout_s": 10,
            }
        )
        exporter = ShardDeltaExporter(
            _MultiChunkSource(),
            snapshot_budget_bytes=8 << 20,
            config=cfg,
            rpc_sender=fake_rpc,
            master_host_fn=lambda: "127.0.0.1",
        )
        # Skip init_group handshake by injecting a dummy sync_group object on rank 0.
        if rank == 0:
            exporter.sync_group = type(
                "G",
                (),
                {
                    "broadcast_async": lambda self, raw: None,
                    "wait": lambda self, work, deadline: None,
                    "abort": lambda self: None,
                    "close": lambda self: None,
                },
            )()
            exporter._topology_sig = (endpoint.signature,)
            exporter._force_full = False
        exporter._force_full = False
        state = {
            "layer.0.w": torch.zeros((4, 4), dtype=torch.bfloat16),
            "layer.0.bias": torch.zeros((4,), dtype=torch.bfloat16),
        }
        try:
            exporter.synchronize(lambda: state, endpoints=[endpoint], version="1", group=gloo_group, force_full=True)
            out_q.put((rank, "unexpected_success", bool(retired)))
        except Exception as exc:
            out_q.put((rank, type(exc).__name__, bool(retired)))
    finally:
        dist.destroy_process_group()


def test_two_training_ranks_rank0_send_failure_syncs_exit_zero_deadlock():
    port = _free_port()
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    t0 = time.monotonic()
    mp.spawn(_two_train_rank_fail_worker, args=(port, out_q), nprocs=2, join=True)
    assert time.monotonic() - t0 < 15.0
    results = {r: (exc_name, ret) for r, exc_name, ret in (out_q.get(timeout=5), out_q.get(timeout=5))}
    assert results[0][0] == "RuntimeError"
    assert results[1][0] == "RuntimeError"
    assert results[0][1] is True


def test_large_dense_tensor_exceeds_staging_but_fits_receiver_budget():
    # Single 64 KiB dense tensor > 32 KiB staging_budget, <= 256 KiB receiver_gpu_budget.
    big = DeltaWeight("embed.weight", (128, 256), torch.bfloat16, None, torch.ones(128 * 256, dtype=torch.bfloat16))
    directory, raw = encode([big], max_bytes=32 << 10, dense_max_bytes=256 << 10)
    assert raw.numel() == 64 << 10
    assert directory["flushes"][0]["encoding"] == "dense"
    with pytest.raises(ValueError, match="exceeds admitted staging budget"):
        encode([big], max_bytes=32 << 10, dense_max_bytes=48 << 10)
