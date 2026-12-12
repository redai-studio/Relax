# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU / Gloo tests for PR 4 trainable PLE shard streaming & reassembly."""

from __future__ import annotations

import socket
from contextlib import closing
from types import SimpleNamespace
from typing import Any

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

    # Split one 48-byte shard into 3 sequential slices of 8 elements each.
    for lo in (0, 8, 16):
        w = DeltaWeight("model.ple.0.weight", (4, 6), torch.bfloat16, None, flat[lo : lo + 8], slice_start=lo)
        directory, raw = encode([w], max_bytes=256)
        spec, pos, vals = next(frame_flushes(directory, raw))
        apply_flush(model, spec, pos, vals, reassembly=reassembly)
        if lo < 16:
            assert len(model.calls) == 0
            assert "model.ple.0.weight" in reassembly

    # Receiver invokes model.load_weights exactly once with the complete reassembled HF shard.
    assert reassembly == {}
    assert len(model.calls) == 1
    got_name, got_tensor = model.calls[0][0]
    assert got_name == "model.ple.0.weight"
    assert tuple(got_tensor.shape) == (4, 6)
    assert torch.equal(got_tensor, full_shard)

    # Out-of-order slice fails immediately.
    bad = DeltaWeight("model.ple.1.weight", (4, 6), torch.bfloat16, None, flat[8:16], slice_start=8)
    bad_dir, bad_raw = encode([bad], max_bytes=256)
    bad_spec, bad_pos, bad_vals = next(frame_flushes(bad_dir, bad_raw))
    with pytest.raises(RuntimeError, match="Out-of-order dense slice"):
        apply_flush(model, bad_spec, bad_pos, bad_vals, reassembly={})

    # Incomplete reassembly at finalize is rejected by delta_loader.
    control(model, encode_command("begin", {"version": "2", "seed": False, "base": None, "verify": False}))
    state = _get_state(model)
    assert state.active is not None
    state.active.reassembly["model.ple.2.weight"] = (torch.zeros((4, 6), dtype=torch.bfloat16), 8)
    with pytest.raises(RuntimeError, match="Incomplete reassembled tensors at finalize"):
        control(
            model,
            encode_command(
                "finalize",
                {"version": "2", "frames": 0, "schema_digest": "", "schema_count": 0, "preserve_names": []},
            ),
        )


def _gloo_trainable_ple_worker(rank: int, world_size: int, port: int, result_q: Any) -> None:
    """Two-rank Gloo test: rank 1 owns the trainable PLE table (simulating PP1
    rep_rank != 0), streams two HF shards in bounded slices to rank 0, which
    reassembles them identically on a receiver model."""
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        gloo = dist.new_group(backend="gloo")
        ple_name = "decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight"
        local_ple = torch.arange(32, dtype=torch.bfloat16).view(4, 8) + 1.0

        class _FakeBridgeConverter:
            def iter_ple_shards(self, name: str, local_rows: torch.Tensor, *, all_pp_stages: bool = False):
                assert name == ple_name
                assert all_pp_stages is False
                yield ("model.ple.shard_0.weight", local_rows[:2].clone())
                yield ("model.ple.shard_1.weight", local_rows[2:].clone())

        src = BridgeShardSource(
            iterator=SimpleNamespace(
                _bridge_converter=_FakeBridgeConverter(), host_ple_sources={}, _vanilla_key_map={}
            )
        )
        # Rank 1 is the sole owning PP stage and representative (rep_rank = 1 != 0).
        src.ple_exports = [(ple_name, "vp_stages.0.ple" if rank == 1 else None, rank == 1, rank == 1, 1)]

        current = {"vp_stages.0.ple": local_ple} if rank == 1 else {}
        # Force 32-byte shards (16 bf16 elems) to split across 2 bounded slices (max_bytes=32 => max_elems=8).
        chunks = list(src._stream_trainable_ple_chunks(current, gloo, torch.device("cpu"), max_bytes=32))
        if rank == 0:
            model = _RecordingPLEModel()
            reassembly: dict[str, tuple[torch.Tensor, int]] = {}
            non_empty = [c for c in chunks if c]
            assert len(non_empty) == 4  # 2 shards x 2 slices each
            for batch in non_empty:
                directory, raw = encode(batch, max_bytes=128)
                spec, pos, vals = next(frame_flushes(directory, raw))
                apply_flush(model, spec, pos, vals, reassembly=reassembly)
            assert reassembly == {}
            assert len(model.calls) == 2
            got = {k: v for call in model.calls for k, v in call}
            assert torch.equal(got["model.ple.shard_0.weight"], local_ple[:2])
            assert torch.equal(got["model.ple.shard_1.weight"], local_ple[2:])
            result_q.put(sorted(got.keys()))
    finally:
        dist.destroy_process_group()


def test_trainable_ple_cross_pp_stream_and_reassemble_gloo():
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_gloo_trainable_ple_worker, args=(2, port, q), nprocs=2, join=True)
    assert q.get(timeout=15) == ["model.ple.shard_0.weight", "model.ple.shard_1.weight"]


def test_frozen_shards_excludes_trainable_ple_before_prepare():
    class PLENGramEmbeddingMapping:
        pass

    class _Chunk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ple = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16), requires_grad=True)
            self.linear = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16), requires_grad=True)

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
        )
    )
    assert src.frozen_shards() == {"vp_stages.0.ple"}
