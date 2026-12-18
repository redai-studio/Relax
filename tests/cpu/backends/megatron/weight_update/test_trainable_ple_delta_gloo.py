# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU / Gloo tests for trainable PLE shard streaming & reassembly."""

from __future__ import annotations

import socket
from contextlib import ExitStack, closing
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.backends.megatron.weight_update.delta_weight_sync.source import BridgeShardSource
from relax.backends.sglang.delta_weight_sync.delta_loader import _get_state, control, encode_command
from relax.backends.sglang.delta_weight_sync.nan_mask import apply_flush
from relax.distributed.delta_weight_sync.codec import DeltaWeight, encode, frame_flushes


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _RecordingPLEModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("anchor", torch.zeros(1, dtype=torch.bfloat16))
        self.calls: list[list[tuple[str, torch.Tensor]]] = []

    def load_weights(self, weights):
        self.calls.append([(name, t.clone()) for name, t in weights])


def test_chunked_dense_encode_and_receiver_reassembly():
    model = _RecordingPLEModel()
    full_shard = torch.arange(24, dtype=torch.bfloat16).view(4, 6)
    flat = full_shard.reshape(-1)
    reassembly: dict[str, tuple[torch.Tensor, int]] = {}

    for lo in (0, 8, 16):
        w = DeltaWeight("model.ple.0.weight", (4, 6), torch.bfloat16, None, flat[lo : lo + 8], slice_start=lo)
        directory, raw = encode([w], max_bytes=256)
        spec, pos, vals = next(frame_flushes(directory, raw))
        apply_flush(model, spec, pos, vals, reassembly=reassembly)
        if lo < 16:
            assert not model.calls and "model.ple.0.weight" in reassembly

    assert reassembly == {} and len(model.calls) == 1
    got_name, got_tensor = model.calls[0][0]
    assert got_name == "model.ple.0.weight" and tuple(got_tensor.shape) == (4, 6)
    assert torch.equal(got_tensor, full_shard)

    bad = DeltaWeight("model.ple.1.weight", (4, 6), torch.bfloat16, None, flat[8:16], slice_start=8)
    bad_dir, bad_raw = encode([bad], max_bytes=256)
    bad_spec, bad_pos, bad_vals = next(frame_flushes(bad_dir, bad_raw))
    with pytest.raises(RuntimeError, match="Out-of-order dense slice"):
        apply_flush(model, bad_spec, bad_pos, bad_vals, reassembly={})

    control(model, encode_command("begin", {"version": "2", "seed": False, "base": None, "verify": False}))
    state = _get_state(model)
    assert state.active is not None
    state.active.reassembly["model.ple.2.weight"] = (torch.zeros((4, 6), dtype=torch.bfloat16), 8)
    with pytest.raises(RuntimeError, match="Incomplete reassembled tensors at finalize"):
        control(
            model, encode_command("finalize", {"version": "2", "frames": 0, "schema_digest": "", "schema_count": 0})
        )


def test_frozen_shards_excludes_trainable_ple_and_large_dense_stays_unsliced():
    class PLENGramEmbeddingMapping:
        pass

    class _Chunk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ple = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16))
            self.linear = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16))

    chunk = _Chunk()
    converter = SimpleNamespace(
        _bridge_task_map={
            "ple": SimpleNamespace(mapping=PLENGramEmbeddingMapping(), param_weight=chunk.ple),
            "linear": SimpleNamespace(mapping=object(), param_weight=chunk.linear),
        }
    )
    src = BridgeShardSource(
        iterator=SimpleNamespace(
            model=[chunk],
            host_ple_sources={},
            _vanilla_key_map={},
            _bridge_converter=converter,
            _hf_weight_fusion_groups=(),
        )
    )
    assert src.frozen_shards() == {"vp_stages.0.ple"}

    medium = torch.ones((16, 32), dtype=torch.bfloat16)
    huge = torch.ones((64, 32), dtype=torch.bfloat16)
    chunks = list(src.dense_chunks([("embed.weight", medium), ("huge.weight", huge)], max_bytes=512))
    assert [(len(b), b[0].name, b[0].slice_start) for b in chunks] == [
        (1, "embed.weight", None),
        (1, "huge.weight", None),
    ]


def _gloo_trainable_ple_e2e_worker(rank: int, port: int, result_q: Any) -> None:
    from megatron.core import parallel_state as mpu

    from relax.backends.sglang.delta_weight_sync.verify import InstalledWeightVerifier

    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        gloo = dist.new_group(backend="gloo")
        ple_name = "decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight"
        local_ple = torch.arange(32, dtype=torch.bfloat16).view(4, 8) + 2.0
        ordinary_w = torch.ones((2, 2), dtype=torch.bfloat16)

        class PLENGramEmbeddingMapping:
            pass

        class _Chunk(torch.nn.Module):
            def __init__(self, has_ple: bool) -> None:
                super().__init__()
                self.linear = torch.nn.Parameter(ordinary_w.clone())
                if has_ple:
                    self.ple = torch.nn.Parameter(local_ple.clone())

        chunk = _Chunk(has_ple=(rank == 1))

        class _FakeConverter:
            def __init__(self) -> None:
                self._bridge_task_map = (
                    {
                        ple_name: SimpleNamespace(
                            global_param_name=ple_name, mapping=PLENGramEmbeddingMapping(), param_weight=chunk.ple
                        )
                    }
                    if rank == 1
                    else {}
                )

            def init_tasks(self) -> None:
                return None

            def ple_shard_count(self, name: str) -> int:
                assert name == ple_name
                return 2

            def iter_ple_shards(self, name: str, local_rows: torch.Tensor, *, all_pp_stages: bool = False):
                assert name == ple_name and all_pp_stages is False
                yield ("model.ple.shard_0.weight", local_rows[:2].clone())
                yield ("model.ple.shard_1.weight", local_rows[2:].clone())

        class _FakeFilter:
            active = True
            patterns = ()

            def should_skip(self, _name: str) -> bool:
                return False

        seen_native: list[str] = []

        class _FakeIterator:
            def __init__(self) -> None:
                self.model, self.args = [chunk], SimpleNamespace()
                self.param_filter = _FakeFilter()
                self.host_ple_sources, self._vanilla_key_map = {}, {}
                self._bridge_converter = _FakeConverter()

            def get_hf_weight_chunks(self, _shards, *, backup_done=None):
                assert self.param_filter.should_skip(f"module.module.{ple_name}") is True
                assert self.param_filter.should_skip("module.module.decoder.linear.weight") is False
                seen_native.append("linear")
                yield [("model.linear.weight", ordinary_w)]

        with ExitStack() as stack:
            stack.enter_context(patch.object(mpu, "get_pipeline_model_parallel_rank", lambda: rank))
            stack.enter_context(patch.object(mpu, "get_data_parallel_rank", lambda **_kw: 0))
            stack.enter_context(patch.object(mpu, "get_tensor_model_parallel_rank", lambda: 0))

            src = BridgeShardSource(_FakeIterator(), param_filter=_FakeFilter())
            src.ensure_trainable_ple_exports(gloo)
            assert src.ple_exports == [(ple_name, "vp_stages.0.ple" if rank == 1 else None, rank == 1, rank == 1, 1)]
            current = {"vp_stages.0.ple": chunk.ple} if rank == 1 else {}

            # Seed + cross-PP bounded stream (2 shards x 2 slices = 4 non-empty batches)
            src.param_filter_override(active=False)
            assert len(list(src.seed(current))) == 1
            ple_seed = list(
                src.stream_trainable_ple(
                    current, metadata_group=gloo, device=torch.device("cpu"), max_bytes=32, record_schema=True
                )
            )
            src.param_filter_override(active=None)
            assert len([b for b in ple_seed if b]) == (4 if rank == 0 else 0)

            # Verify phase skips native PLE broadcast and replays bounded slices with verify=True
            _ = list(src.native_chunks(current))
            ple_verify = list(
                src.stream_trainable_ple(
                    current, metadata_group=gloo, device=torch.device("cpu"), max_bytes=32, verify=True
                )
            )
            if rank == 0:

                class _InstallModel(torch.nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.register_buffer("s0", torch.zeros((2, 8), dtype=torch.bfloat16))
                        self.register_buffer("s1", torch.zeros((2, 8), dtype=torch.bfloat16))
                        self.load_calls = 0

                    def load_weights(self, weights):
                        self.load_calls += 1
                        for name, t in weights:
                            (self.s0 if name == "model.ple.shard_0.weight" else self.s1).copy_(t)

                model, reassembly = _InstallModel(), {}
                for batch in (b for b in ple_seed if b):
                    d, r = encode(batch, max_bytes=128)
                    assert not d.get("verify", False)
                    apply_flush(model, *next(frame_flushes(d, r)), reassembly=reassembly)
                assert reassembly == {} and model.load_calls == 2
                assert torch.equal(model.s0, local_ple[:2]) and torch.equal(model.s1, local_ple[2:])

                verifier = InstalledWeightVerifier(model)
                for batch in (b for b in ple_verify if b):
                    d, r = encode(batch, max_bytes=128)
                    assert d.get("verify") is True
                    apply_flush(model, *next(frame_flushes(d, r)), reassembly=reassembly)
                assert reassembly == {} and verifier.finish(model) == 64

            # Nonfinite shard and missing local key raise ValueError uniformly on both ranks
            bad_current = {"vp_stages.0.ple": torch.full_like(local_ple, float("nan"))} if rank == 1 else {}
            with pytest.raises(ValueError, match="Nonfinite trainable PLE shard"):
                list(
                    src.stream_trainable_ple(
                        bad_current, metadata_group=gloo, device=torch.device("cpu"), max_bytes=32
                    )
                )

            p = torch.zeros((2, 4), dtype=torch.bfloat16)
            with pytest.raises(ValueError, match="No Actor-local weight"):
                src._prepare_trainable_ple(
                    [SimpleNamespace(megatron_name=ple_name, param=p)],
                    {id(p): "vp_stages.0.ple"} if rank == 0 else {},
                    {},
                    lambda _t: (0, 0, 0),
                    gloo,
                )

            result_q.put((rank, len(seen_native), sorted(src.schema.keys())))
    finally:
        dist.destroy_process_group()


def test_trainable_ple_seed_delta_verify_and_cross_pp_stream_gloo():
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_gloo_trainable_ple_e2e_worker, args=(port, q), nprocs=2, join=True)
    res = sorted(q.get(timeout=20) for _ in range(2))
    expected = ["model.linear.weight", "model.ple.shard_0.weight", "model.ple.shard_1.weight"]
    assert res == [(0, 2, expected), (1, 2, expected)]


def test_frozen_cpu_ple_not_classified_as_trainable_ple_export(monkeypatch):
    from relax.backends.megatron.weight_update.common import is_host_ple_table

    ple_name = "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1")
    assert is_host_ple_table(ple_name) is True

    ple_buf = torch.zeros((4, 2), dtype=torch.bfloat16)

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("ple_buf", ple_buf)

    class PLENGramEmbeddingMapping:
        num_shards = 2

    m = _FakeModel()
    mapping = PLENGramEmbeddingMapping()
    task = SimpleNamespace(global_param_name=ple_name, mapping=mapping, param_weight=ple_buf)
    conv = SimpleNamespace(
        init_tasks=lambda: None,
        _bridge_task_map={ple_name: task},
        _lookup_task=lambda _n: (ple_name, task),
    )
    it = SimpleNamespace(
        args=SimpleNamespace(),
        model=[m],
        _bridge_converter=conv,
        _vanilla_key_map={f"module.module.{ple_name}": "vp_stages.0.ple_buf"},
        host_ple_sources={f"module.module.{ple_name}": ple_name},
    )
    src = BridgeShardSource(it)
    dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        from megatron.core import parallel_state as mpu

        monkeypatch.setattr(mpu, "get_pipeline_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda **_kw: 0)
        monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
        src.ensure_trainable_ple_exports(dist.group.WORLD)
        assert ple_name in src.frozen_rows
        assert src.ple_exports == []
    finally:
        dist.destroy_process_group()
