# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU and Gloo tests for core delta weight sync primitives."""

from __future__ import annotations

import json
import socket
from contextlib import closing

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.distributed.delta_weight_sync.codec import (
    DeltaWeight,
    WireBucket,
    checksum,
    encode,
    frame_flushes,
    receiver_workspace_bytes,
)
from relax.distributed.delta_weight_sync.config import DeltaSyncConfig
from relax.distributed.delta_weight_sync.snapshot import PinnedShardBank, ShardBackup, shard_bank_layout
from relax.distributed.delta_weight_sync.sparse_gather import (
    changed_words,
    gather_slot_entries_to_rank0,
    shard_delta_indices,
)


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_delta_sync_config_inline_and_file(tmp_path):
    inline = DeltaSyncConfig.load({"transport": "nccl_socket", "verify_every": 2, "staging_budget_bytes": 64 << 20})
    assert inline.transport == "nccl_socket"
    assert inline.verify_every == 2
    assert inline.staging_budget_bytes == 64 << 20

    cfg_path = tmp_path / "delta.json"
    cfg_path.write_text(json.dumps({"transport": "gloo", "bucket_bytes": 16 << 20, "full_only": True}))
    loaded = DeltaSyncConfig.load(str(cfg_path))
    assert loaded.transport == "gloo"
    assert loaded.bucket_bytes == 16 << 20
    assert loaded.full_only is True

    with pytest.raises(ValueError, match="Unknown"):
        DeltaSyncConfig.load({"nonexistent_field": 1})
    with pytest.raises(ValueError, match="staging_budget_bytes"):
        DeltaSyncConfig.load({"staging_budget_bytes": 2 << 30, "receiver_gpu_budget_bytes": 1 << 30})


def test_codec_encode_coalesce_and_checksum():
    vals1 = torch.tensor([1.0, -0.0, 2.5], dtype=torch.bfloat16)
    pos1 = torch.tensor([0, 3, 7], dtype=torch.int32)
    w1 = DeltaWeight("layer.0.weight", (2, 4), torch.bfloat16, pos1, vals1)
    vals2 = torch.tensor([0.5, -1.5], dtype=torch.bfloat16)
    pos2 = torch.tensor([1, 2], dtype=torch.int32)
    w2 = DeltaWeight("layer.1.weight", (2, 2), torch.bfloat16, pos2, vals2)

    d1, r1 = encode([w1], max_bytes=1 << 20)
    d2, r2 = encode([w2], max_bytes=1 << 20)
    bucket = WireBucket(1 << 20, coalesce=True, workspace_budget_bytes=1 << 20)
    assert bucket.offer(d1, r1) is None
    assert bucket.offer(d2, r2) is None
    merged_dir, merged_raw = bucket.finish()
    flushes = list(frame_flushes(merged_dir, merged_raw))
    assert len(flushes) == 2
    for spec, positions, values in flushes:
        assert checksum(positions, values) == spec["checksum"]
        assert spec["encoding"] == "indices"

    # Atomic dense group preserves both members in one flush.
    a = DeltaWeight("m.wq_a.weight", (2, 2), torch.bfloat16, None, torch.ones(4, dtype=torch.bfloat16), atomic=True)
    b = DeltaWeight("m.wkv.weight", (2, 2), torch.bfloat16, None, torch.zeros(4, dtype=torch.bfloat16), atomic=True)
    ad, ar = encode([a, b], max_bytes=1 << 20, atomic=True)
    atomic_flushes = list(frame_flushes(ad, ar))
    assert len(atomic_flushes) == 1
    assert atomic_flushes[0][0]["atomic"] is True
    assert [p["name"] for p in atomic_flushes[0][0]["params"]] == ["m.wq_a.weight", "m.wkv.weight"]

    # Workspace bound rejects sparse frames exceeding budget.
    ws = receiver_workspace_bytes(d1["tensors"], flushes=d1["flushes"])
    small_bucket = WireBucket(1 << 20, coalesce=True, workspace_budget_bytes=ws - 1)
    with pytest.raises(ValueError, match="workspace budget"):
        small_bucket.offer(d1, r1)


def test_snapshot_bank_layout_and_cpu_backup():
    t1 = torch.arange(16, dtype=torch.bfloat16).view(4, 4)
    t2 = torch.arange(12, dtype=torch.float32).view(3, 4)
    slabs, charged = shard_bank_layout([("a", t1), ("b", t2)], bucket_bytes=1 << 20)
    assert charged > 0
    backup = ShardBackup(slabs, charged, None, 64 << 20, 1 << 20)
    backup.finish()
    assert torch.equal(backup.targets["a"], t1)
    assert torch.equal(backup.targets["b"], t2)
    assert isinstance(backup.storage, PinnedShardBank)

    # Reuse spare bank without re-allocating storage.
    spare = backup.storage
    t1_next = t1 + 1
    slabs2, charged2 = shard_bank_layout([("a", t1_next), ("b", t2)], bucket_bytes=1 << 20)
    backup2 = ShardBackup(slabs2, charged2, spare, 64 << 20, 1 << 20)
    backup2.finish()
    assert backup2.storage is spare
    assert torch.equal(backup2.targets["a"], t1_next)


def test_changed_words_distinguishes_signed_zero():
    pos_zero = torch.tensor([0.0, 1.0], dtype=torch.bfloat16)
    neg_zero = torch.tensor([-0.0, 1.0], dtype=torch.bfloat16)
    mask = changed_words(pos_zero, neg_zero)
    assert mask.tolist() == [True, False]
    idx, vals = shard_delta_indices(neg_zero, pos_zero)
    assert idx.tolist() == [0]
    assert vals.view(torch.int16).tolist() == [torch.tensor(-0.0, dtype=torch.bfloat16).view(torch.int16).item()]

    with_nan = torch.tensor([float("nan"), 1.0], dtype=torch.bfloat16)
    idx_nan, vals_nan = shard_delta_indices(with_nan, pos_zero)
    assert idx_nan.tolist() == [0]
    assert torch.isnan(vals_nan).all()


def _gloo_gather_worker(rank: int, world_size: int, port: int, result_queue) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
        if rank == 0:
            idx = torch.tensor([0, 2], dtype=torch.int64)
            val = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        else:
            idx = torch.tensor([1, 3], dtype=torch.int64)
            val = torch.tensor([3.0, 4.0], dtype=torch.bfloat16)
        counts = torch.tensor([2], dtype=torch.int64)
        gathered = gather_slot_entries_to_rank0(
            idx,
            val,
            counts,
            group=group,
            max_round_bytes=1 << 20,
        )
        if rank == 0:
            assert gathered is not None
            pos, vals = gathered[0]
            result_queue.put((pos.tolist(), vals.float().tolist()))
    finally:
        dist.destroy_process_group()


def test_sparse_gather_gloo_two_ranks():
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_gloo_gather_worker, args=(2, port, q), nprocs=2, join=True)
    pos, vals = q.get(timeout=10)
    assert pos == [0, 2, 1, 3]
    assert vals == [1.0, 2.0, 3.0, 4.0]


def test_parse_control_reply_strict_finalize_suffix():
    from relax.distributed.delta_weight_sync.driver import _parse_control_reply

    ok = {
        "success": True,
        "message": '{"op":"finalize","replies":[{"version":"7"}]} Weight version updated to 7.',
    }
    assert _parse_control_reply(ok, expected_op="finalize", expected_tp=1) == [{"version": "7"}]
    for bad_op, bad_msg in (
        ("finalize", '{"op":"finalize","replies":[{"version":"7"}]} Weight version updated to 7.{"extra":1}'),
        ("finalize", '{"op":"finalize","replies":[{"version":"7"}]} Weight version updated to 7'),
        ("apply_frame", '{"op":"apply_frame","replies":[{"ok":true}]} Weight version updated to 7.'),
    ):
        with pytest.raises(RuntimeError, match="Unexpected trailing data"):
            _parse_control_reply({"success": True, "message": bad_msg}, expected_op=bad_op, expected_tp=1)


def test_frozen_shards_matches_exact_vanilla_key_per_pp_rank():
    from types import SimpleNamespace

    from relax.backends.megatron.weight_update.delta_weight_sync.source import BridgeShardSource

    class _Chunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("ple_weight", torch.zeros(4, dtype=torch.bfloat16))

    chunk = _Chunk()
    iterator = SimpleNamespace(
        model=[chunk],
        host_ple_sources={"local_ple": "decoder.layers.1.ple", "other_pp_ple": "decoder.layers.0.ple"},
        _vanilla_key_map={"local_ple": "vp_stages.0.ple_weight", "other_pp_ple": "vp_stages.0.missing_weight"},
    )
    src = BridgeShardSource(iterator=iterator, param_filter=None)
    assert src.frozen_shards() == {"vp_stages.0.ple_weight"}
    assert src.frozen_rows == frozenset({"decoder.layers.1.ple"})
