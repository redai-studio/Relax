# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU unit tests for Shard P2P (topology, SlotSchedule, staging, loader,
Colocate driver, flat backuper)."""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
import torch

from relax.backends.sglang.shard_p2p_loader import (
    control,
    deserialize_slot,
    deserialize_target_regions,
    encode_command,
    install_reply_forwarder,
    serialize_slot,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import ColocateShardP2PDriver
from relax.distributed.checkpoint_service.backends.shard_p2p.layout import MatrixShard, TensorRegion
from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import (
    SourceRegionSpec,
    TargetRegionSpec,
    build_slot_schedule,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.staging import (
    LocalIpcSignalChannel,
    execute_schedule_cpu_sim,
    pack_notif,
    unpack_notif,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.topology import (
    EndpointIdentity,
    build_host_allgather_groups,
    build_replica_ring_relays,
    select_source_owner,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.unified_source import (
    UnifiedMegatronSource,
    clip_vocab_region,
    extract_bf16_expert_regions,
)
from relax.utils.training.tensor_backuper import _allocate_snapshots


def test_topology_same_host_priority_and_cross_host_load_balance() -> None:
    actor_h0 = EndpointIdentity(rank=0, hostname="node0", boot_id="boot-0", local_rank=0)
    actor_h1 = EndpointIdentity(rank=1, hostname="node1", boot_id="boot-1", local_rank=0)
    actor_h2 = EndpointIdentity(rank=2, hostname="node2", boot_id="boot-2", local_rank=0)

    # Same-host replica MUST always win (fixes 122B Node 1 pulling ordinary TP cross-node)
    dst_h1 = EndpointIdentity(rank=10, hostname="node1", boot_id="boot-1", local_rank=0)
    for i in range(20):
        chosen = select_source_owner([actor_h0, actor_h1, actor_h2], dst_h1, f"layers.{i}.qkv")
        assert chosen.rank == 1

    # Cross-node destination must spread traffic across all Actor replicas (not DP0-only)
    dst_h3 = EndpointIdentity(rank=11, hostname="node3", boot_id="boot-3", local_rank=0)
    picks = {select_source_owner([actor_h0, actor_h1, actor_h2], dst_h3, f"layers.{i}.mlp").rank for i in range(60)}
    assert picks == {0, 1, 2}


def test_per_host_allgather_groups_work_across_multiple_hosts() -> None:
    # 2 physical rollout hosts x 2 TP2 replicas per host = 8 rollout ranks
    rollouts = [
        EndpointIdentity(rank=0, hostname="r0", boot_id="b0", local_rank=0, replica_id=0, tp_rank=0, pp_rank=0),
        EndpointIdentity(rank=1, hostname="r0", boot_id="b0", local_rank=1, replica_id=0, tp_rank=1, pp_rank=0),
        EndpointIdentity(rank=2, hostname="r0", boot_id="b0", local_rank=2, replica_id=1, tp_rank=0, pp_rank=0),
        EndpointIdentity(rank=3, hostname="r0", boot_id="b0", local_rank=3, replica_id=1, tp_rank=1, pp_rank=0),
        EndpointIdentity(rank=4, hostname="r1", boot_id="b1", local_rank=0, replica_id=2, tp_rank=0, pp_rank=0),
        EndpointIdentity(rank=5, hostname="r1", boot_id="b1", local_rank=1, replica_id=2, tp_rank=1, pp_rank=0),
        EndpointIdentity(rank=6, hostname="r1", boot_id="b1", local_rank=2, replica_id=3, tp_rank=0, pp_rank=0),
        EndpointIdentity(rank=7, hostname="r1", boot_id="b1", local_rank=3, replica_id=3, tp_rank=1, pp_rank=0),
    ]
    rank_to_leader, groups = build_host_allgather_groups(rollouts)
    # 4 intra-host groups: (host0, tp0), (host0, tp1), (host1, tp0), (host1, tp1)
    assert len(groups) == 4
    assert rank_to_leader == {0: 0, 1: 1, 2: 0, 3: 1, 4: 4, 5: 5, 6: 4, 7: 5}
    assert build_replica_ring_relays([0, 4, 8, 12, 16], num_source_replicas=1) == [
        (0, 4),
        (4, 8),
        (8, 12),
        (12, 16),
    ]


def test_multinode_schedule_and_bit_exact_cpu_simulation() -> None:
    """End-to-end 2-host Colocate simulation with:

    - DP2 ordinary TP (same-host IPC on both nodes, 0 cross-node ordinary traffic!)
    - EP4 column-sharded MoE W2 (concurrent cross-host multi-sender fan-in into shared rx_buf!)
    - PP0 embed_tokens & PP1 lm_head oversized matrix split across small 8 KiB slots!
    - Uncovered fallback parameter cleanly routed to fallback_logical_params!
    """
    actors = [
        EndpointIdentity(rank=0, hostname="n0", boot_id="b0", local_rank=0),
        EndpointIdentity(rank=1, hostname="n0", boot_id="b0", local_rank=1),
        EndpointIdentity(rank=2, hostname="n1", boot_id="b1", local_rank=0),
        EndpointIdentity(rank=3, hostname="n1", boot_id="b1", local_rank=1),
    ]
    rollouts = [
        EndpointIdentity(rank=0, hostname="n0", boot_id="b0", local_rank=0, replica_id=0, tp_rank=0),
        EndpointIdentity(rank=1, hostname="n0", boot_id="b0", local_rank=1, replica_id=0, tp_rank=1),
        EndpointIdentity(rank=2, hostname="n1", boot_id="b1", local_rank=0, replica_id=1, tp_rank=0),
        EndpointIdentity(rank=3, hostname="n1", boot_id="b1", local_rank=1, replica_id=1, tp_rank=1),
    ]

    # Ground-truth global BF16 matrices (stored as uint16 patterns for exact bit equality)
    torch.manual_seed(42)
    full_qkv = torch.randint(0, 65000, (64, 32), dtype=torch.int32).to(torch.uint16)  # 4 KiB
    full_embed = torch.randint(0, 65000, (256, 32), dtype=torch.int32).to(torch.uint16)  # 16 KiB (> 8 KiB slot!)
    full_lm_head = torch.randint(0, 65000, (256, 32), dtype=torch.int32).to(torch.uint16)  # 16 KiB
    # 4 experts, each W2 is (32, 32) bf16 = 2 KiB; Actor EP4 owns 1 expert per rank,
    # Rollout TP2 owns all 4 experts sliced along columns (16 cols per TP rank -> strided!)
    full_w2 = torch.randint(0, 65000, (4, 32, 32), dtype=torch.int32).to(torch.uint16)

    actor_weights: dict[int, dict[str, torch.Tensor]] = {r: {} for r in range(4)}
    rollout_weights: dict[int, dict[str, torch.Tensor]] = {r: {} for r in range(4)}
    src_regions: list[SourceRegionSpec] = []
    tgt_regions: list[TargetRegionSpec] = []

    # 1. Ordinary QKV: Actor DP2 (n0: ranks 0,1; n1: ranks 2,3) TP2 row-sharded (32 rows each)
    for dp_base in (0, 2):
        for tp in (0, 1):
            r = dp_base + tp
            shard = full_qkv[tp * 32 : (tp + 1) * 32, :].contiguous()
            actor_weights[r]["meg.qkv"] = shard
            src_regions.append(
                SourceRegionSpec(
                    source_rank=r,
                    source_param="meg.qkv",
                    logical_param="layers.0.qkv",
                    region=TensorRegion(MatrixShard((tp * 32, 0), (32, 32)), 32, 2, 0),
                    dtype="torch.bfloat16",
                )
            )
            rollout_weights[r]["sgl.qkv"] = torch.zeros_like(shard)
            tgt_regions.append(
                TargetRegionSpec(
                    target_rank=r,
                    target_param="sgl.qkv",
                    logical_param="layers.0.qkv",
                    region=TensorRegion(MatrixShard((tp * 32, 0), (32, 32)), 32, 2, 0),
                    dtype="torch.bfloat16",
                    nbytes=shard.numel() * 2,
                )
            )

    # 2. PP0 embed_tokens (only on node0 ranks 0,1) & PP1 lm_head (only on node1 ranks 2,3) -> cross-node!
    for tp in (0, 1):
        emb_shard = full_embed[tp * 128 : (tp + 1) * 128, :].contiguous()
        actor_weights[tp]["meg.embed"] = emb_shard
        src_regions.append(
            SourceRegionSpec(
                source_rank=tp,
                source_param="meg.embed",
                logical_param="model.embed_tokens.weight",
                region=TensorRegion(MatrixShard((tp * 128, 0), (128, 32)), 32, 2, 0),
                dtype="torch.bfloat16",
            )
        )
        lm_shard = full_lm_head[tp * 128 : (tp + 1) * 128, :].contiguous()
        actor_weights[2 + tp]["meg.lm_head"] = lm_shard
        src_regions.append(
            SourceRegionSpec(
                source_rank=2 + tp,
                source_param="meg.lm_head",
                logical_param="lm_head.weight",
                region=TensorRegion(MatrixShard((tp * 128, 0), (128, 32)), 32, 2, 0),
                dtype="torch.bfloat16",
            )
        )
        for rep_base in (0, 2):
            r = rep_base + tp
            rollout_weights[r]["sgl.embed"] = torch.zeros_like(emb_shard)
            rollout_weights[r]["sgl.lm_head"] = torch.zeros_like(lm_shard)
            tgt_regions.append(
                TargetRegionSpec(
                    target_rank=r,
                    target_param="sgl.embed",
                    logical_param="model.embed_tokens.weight",
                    region=TensorRegion(MatrixShard((tp * 128, 0), (128, 32)), 32, 2, 0),
                    dtype="torch.bfloat16",
                    nbytes=emb_shard.numel() * 2,
                )
            )
            tgt_regions.append(
                TargetRegionSpec(
                    target_rank=r,
                    target_param="sgl.lm_head",
                    logical_param="lm_head.weight",
                    region=TensorRegion(MatrixShard((tp * 128, 0), (128, 32)), 32, 2, 0),
                    dtype="torch.bfloat16",
                    nbytes=lm_shard.numel() * 2,
                )
            )

    # 3. EP4 MoE W2 (each Actor rank owns 1 expert; every Rollout rank needs 16 cols of ALL 4 experts)
    for e in range(4):
        actor_weights[e][f"meg.w2.e{e}"] = full_w2[e].contiguous()
        src_regions.append(
            SourceRegionSpec(
                source_rank=e,
                source_param=f"meg.w2.e{e}",
                logical_param=f"layers.0.experts.{e}.w2",
                region=TensorRegion(MatrixShard((0, 0), (32, 32)), 32, 2, 0),
                dtype="torch.bfloat16",
            )
        )
    for r in range(4):
        tp = r % 2
        rollout_weights[r]["sgl.w2"] = torch.zeros((4, 32, 16), dtype=torch.uint16)
        for e in range(4):
            tgt_regions.append(
                TargetRegionSpec(
                    target_rank=r,
                    target_param="sgl.w2",
                    logical_param=f"layers.0.experts.{e}.w2",
                    region=TensorRegion(MatrixShard((0, tp * 16), (32, 16)), 16, 2, e * 32 * 16),
                    dtype="torch.bfloat16",
                    nbytes=4 * 32 * 16 * 2,
                )
            )

    # Tiny slot_bytes = 8 KiB forces multi-slot splitting AND multi-sender RX lane partitioning!
    slot_bytes = 8 * 1024
    all_logical = [
        "layers.0.qkv",
        "model.embed_tokens.weight",
        "lm_head.weight",
        "layers.0.norm.weight",  # uncovered -> must go to fallback_logical_params
        *(f"layers.0.experts.{e}.w2" for e in range(4)),
    ]
    schedule = build_slot_schedule(
        actors,
        rollouts,
        src_regions,
        tgt_regions,
        slot_bytes=slot_bytes,
        all_logical_params=all_logical,
    )

    assert "layers.0.norm.weight" in schedule.fallback_logical_params
    assert schedule.direct_logical_params == set(all_logical) - {"layers.0.norm.weight"}
    # Verify every slot obeys strict bounded staging memory <= slot_bytes
    for slots in schedule.slots_by_src.values():
        for slot in slots:
            assert slot.source_chunk.total_bytes <= slot_bytes
            for pw in slot.remote_writes:
                assert pw.rx_offset + pw.nbytes <= slot_bytes
                assert pw.tx_offset + pw.nbytes <= slot_bytes
            # Ordinary QKV must NEVER cross nodes (same-host DP2 replica handles both nodes!)
            for dst_r, scats in slot.remote_scatters.items():
                assert all(op.dst_key != "sgl.qkv" for op in scats)

    # Verify JSON round-trip of TransferSlot serialization
    for slots in schedule.slots_by_src.values():
        for slot in slots:
            assert deserialize_slot(serialize_slot(slot)) == slot

    # Run full concurrent multi-sender CPU simulation (shared rx_buf per dst!)
    execute_schedule_cpu_sim(schedule.slots_by_src, actor_weights, rollout_weights, slot_bytes)

    # Bit-exact verification across ALL 4 Rollout ranks and ALL parameters!
    for r in range(4):
        tp = r % 2
        assert torch.equal(rollout_weights[r]["sgl.qkv"], full_qkv[tp * 32 : (tp + 1) * 32, :])
        assert torch.equal(rollout_weights[r]["sgl.embed"], full_embed[tp * 128 : (tp + 1) * 128, :])
        assert torch.equal(rollout_weights[r]["sgl.lm_head"], full_lm_head[tp * 128 : (tp + 1) * 128, :])
        assert torch.equal(rollout_weights[r]["sgl.w2"], full_w2[:, :, tp * 16 : (tp + 1) * 16])


def test_local_ipc_signal_channel_and_notif_encoding() -> None:
    assert unpack_notif(pack_notif(42, 119)) == (42, 119)
    name = f"rlxsp2p_t_{uuid.uuid4().hex[:8]}"
    sender = LocalIpcSignalChannel(name, create=True)
    receiver = LocalIpcSignalChannel(name, create=False)
    try:
        assert receiver.poll_ready() == []
        assert sender.poll_ack() == []
        # Verify back-to-back 2-slot ping-pong signals NEVER overwrite each other before polling
        for base in range(0, 20, 2):
            sender.signal_ready(7, base)
            sender.signal_ready(7, base + 1)
            assert receiver.poll_ready() == [(7, base), (7, base + 1)]
            assert receiver.poll_ready() == []
            receiver.signal_ack(7, base)
            receiver.signal_ack(7, base + 1)
            assert sender.poll_ack() == [(7, base), (7, base + 1)]
            assert sender.poll_ack() == []
    finally:
        receiver.close()
        sender.close()


def test_sglang_shard_p2p_loader_and_reply_forwarder_no_tms_interference() -> None:
    model = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)

    class _FakeManager:
        def __init__(self, m: torch.nn.Module) -> None:
            self.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(model=m))

        def update_weights_from_tensor(self, weights):
            control(self.tp_worker.model_runner.model, weights)
            return SimpleNamespace(success=True, message="")

    install_reply_forwarder(_FakeManager)
    mgr = _FakeManager(model)

    # 1. init_endpoint
    res = mgr.update_weights_from_tensor(encode_command("init_endpoint", {"slot_bytes": 4096, "allocate_rx": False}))
    assert res.success is True
    payload = json.loads(res.message)
    assert payload["op"] == "init_endpoint"
    assert "weight" in payload["replies"][0]["params"]

    # 2. bind_schedule
    res = mgr.update_weights_from_tensor(
        encode_command("bind_schedule", {"topology_fingerprint": "fp-abc", "slots_by_dst": {"0": []}})
    )
    assert json.loads(res.message)["replies"][0]["topology_fingerprint"] == "fp-abc"

    # 3. execute_sync
    res = mgr.update_weights_from_tensor(encode_command("execute_sync", {"version": 3}))
    assert json.loads(res.message)["replies"][0]["version"] == 3

    # 4. retire cleans up state cleanly
    res = mgr.update_weights_from_tensor(encode_command("retire"))
    assert json.loads(res.message)["replies"][0]["retired"] is True
    assert not hasattr(model, "_relax_shard_p2p_state")


def test_colocate_driver_zero_nccl_groups_and_cpu_fallback() -> None:
    driver = ColocateShardP2PDriver(
        rank=0,
        local_rank=0,
        world_size=1,
        gloo_group=None,
        slot_bytes=4096,
        device=torch.device("cpu"),
    )
    assert driver.process_groups_for_update == ()

    model = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

    def fake_rpc(_engine, weights):
        control(model, weights)
        return {"success": True, "message": model.__dict__.pop("_relax_shard_p2p_reply", "")}

    src_regions = [
        SourceRegionSpec(
            source_rank=0,
            source_param="weight",
            logical_param="weight",
            region=TensorRegion(MatrixShard((0, 0), (8, 8)), 8, 2, 0),
            dtype="torch.bfloat16",
        )
    ]

    def target_builder(replies):
        spec = replies[0]["params"]["weight"]
        return [
            TargetRegionSpec(
                target_rank=0,
                target_param="weight",
                logical_param="weight",
                region=TensorRegion(MatrixShard((0, 0), (8, 8)), 8, 2, 0),
                dtype=spec["dtype"],
                nbytes=spec["nbytes"],
            )
        ]

    sched = driver.plan_and_bind(
        rollout_engines=[object()],
        source_regions=src_regions,
        target_builder=target_builder,
        all_logical_params=["weight", "norm.weight"],
        rpc_caller=fake_rpc,
    )
    assert sched.direct_logical_params == frozenset({"weight"})
    assert sched.fallback_logical_params == frozenset({"norm.weight"})

    # CPU fallback gathers small params without touching GPU NCCL
    norm = torch.ones(8, dtype=torch.bfloat16)
    gathered = driver.gather_fallback_params_cpu({"norm.weight": norm})
    assert torch.equal(gathered["norm.weight"], norm)
    driver.close()


def test_tensor_backuper_packs_cpu_snapshots_contiguously(monkeypatch) -> None:
    from relax.utils.training import tensor_backuper

    monkeypatch.setattr(tensor_backuper, "_PIN_MEMORY", False)
    t1 = torch.arange(16, dtype=torch.bfloat16).view(4, 4)
    t2 = torch.arange(32, dtype=torch.bfloat16).view(4, 8)
    t3 = torch.arange(8, dtype=torch.float32)

    allocated = {
        name: snap for name, _, snap in _allocate_snapshots([("a", t1), ("b", t2), ("c", t3)], on_device=False)
    }
    assert allocated["a"].device.type == "cpu"
    assert allocated["b"].device.type == "cpu"
    assert allocated["a"].shape == (4, 4)
    assert allocated["b"].shape == (4, 8)
    # Same-dtype CPU snapshots share one contiguous underlying host allocation!
    assert allocated["a"].untyped_storage().data_ptr() == allocated["b"].untyped_storage().data_ptr()
    assert allocated["a"].untyped_storage().nbytes() == (16 + 32) * 2
    assert allocated["c"].dtype == torch.float32
    assert allocated["c"].untyped_storage().nbytes() == 8 * 4


def test_fused_target_connected_component_no_duplicate_writes_and_atomic_fallback() -> None:
    """Fused SGLang `qkv_proj` (q+k+v) must emit each write ONCE, and drop
    atomically if v is missing."""
    actor = [EndpointIdentity(rank=0, hostname="n0", boot_id="b0", local_rank=0)]
    rollout = [EndpointIdentity(rank=0, hostname="n0", boot_id="b0", local_rank=0, replica_id=0, tp_rank=0)]

    torch.manual_seed(7)
    q = torch.randint(0, 65000, (16, 8), dtype=torch.int32).to(torch.uint16)
    k = torch.randint(0, 65000, (8, 8), dtype=torch.int32).to(torch.uint16)
    v = torch.randint(0, 65000, (8, 8), dtype=torch.int32).to(torch.uint16)
    expected_qkv = torch.cat([q, k, v], dim=0)

    def _mk_src(name: str, t: torch.Tensor) -> SourceRegionSpec:
        return SourceRegionSpec(
            source_rank=0,
            source_param=f"meg.{name}",
            logical_param=f"layers.0.{name}",
            region=TensorRegion(MatrixShard((0, 0), tuple(t.shape)), t.shape[1], 2, 0),
            dtype="torch.bfloat16",
        )

    tgt_nbytes = expected_qkv.numel() * 2
    tgts = [
        TargetRegionSpec(
            target_rank=0,
            target_param="layers.0.qkv_proj.weight",
            logical_param="layers.0.q_proj",
            region=TensorRegion(MatrixShard((0, 0), (16, 8)), 8, 2, 0),
            dtype="torch.bfloat16",
            nbytes=tgt_nbytes,
        ),
        TargetRegionSpec(
            target_rank=0,
            target_param="layers.0.qkv_proj.weight",
            logical_param="layers.0.k_proj",
            region=TensorRegion(MatrixShard((0, 0), (8, 8)), 8, 2, 16 * 8),
            dtype="torch.bfloat16",
            nbytes=tgt_nbytes,
        ),
        TargetRegionSpec(
            target_rank=0,
            target_param="layers.0.qkv_proj.weight",
            logical_param="layers.0.v_proj",
            region=TensorRegion(MatrixShard((0, 0), (8, 8)), 8, 2, 24 * 8),
            dtype="torch.bfloat16",
            nbytes=tgt_nbytes,
        ),
    ]
    all_logical = ["layers.0.q_proj", "layers.0.k_proj", "layers.0.v_proj"]

    # Case 1: All 3 present -> total_local_bytes MUST equal exact single copy (NOT 3x!)
    full_srcs = [_mk_src("q_proj", q), _mk_src("k_proj", k), _mk_src("v_proj", v)]
    sched = build_slot_schedule(actor, rollout, full_srcs, tgts, slot_bytes=4096, all_logical_params=all_logical)
    assert sched.direct_logical_params == frozenset(all_logical)
    assert sched.total_local_bytes == tgt_nbytes
    dst_map = {0: {"layers.0.qkv_proj.weight": torch.zeros_like(expected_qkv)}}
    execute_schedule_cpu_sim(
        sched.slots_by_src,
        {0: {"meg.q_proj": q, "meg.k_proj": k, "meg.v_proj": v}},
        dst_map,
        4096,
    )
    assert torch.equal(dst_map[0]["layers.0.qkv_proj.weight"], expected_qkv)

    # Case 2: v_proj missing -> ENTIRE fused component drops atomically into fallback (0 partial writes!)
    partial_sched = build_slot_schedule(
        actor, rollout, full_srcs[:2], tgts, slot_bytes=4096, all_logical_params=all_logical
    )
    assert partial_sched.direct_logical_params == frozenset()
    assert partial_sched.fallback_logical_params == frozenset(all_logical)
    assert partial_sched.total_local_bytes == 0


def test_vocab_padding_clip_and_bf16_expert_extraction_with_flat_storage(monkeypatch) -> None:
    from relax.utils.training import tensor_backuper

    monkeypatch.setattr(tensor_backuper, "_PIN_MEMORY", False)
    # 1. Vocab padding clipping: Megatron padded 152064 (TP8 -> 19008 rows/rank) -> SGLang 151936
    clipped_r7 = clip_vocab_region(
        "module.module.embedding.word_embeddings.weight",
        {
            "hf": "model.embed_tokens.weight",
            "source": "module.module.embedding.word_embeddings.weight",
            "global_shape": [152064, 64],
            "offset": [7 * 19008, 0],
            "shape": [19008, 64],
            "storage_offset": 0,
            "stride": 64,
            "dtype": "torch.bfloat16",
            "itemsize": 2,
        },
        vocab_size=151936,
    )
    assert clipped_r7 is not None
    assert clipped_r7["global_shape"] == [151936, 64]
    assert clipped_r7["shape"] == [151936 - 7 * 19008, 64]

    # 2. BF16 expert extraction on ETP=2 with non-zero flat-packed tensor_backuper storage_offset
    raw_fc1 = torch.arange(2 * 8 * 16, dtype=torch.bfloat16).view(16, 16)
    raw_fc2 = torch.arange(16 * 8, dtype=torch.bfloat16).view(16, 8)
    packed = {
        name: snap
        for name, _, snap in _allocate_snapshots(
            [("pad", torch.zeros(32, dtype=torch.bfloat16)), ("fc1", raw_fc1), ("fc2", raw_fc2)],
            on_device=False,
        )
    }
    packed["fc1"].copy_(raw_fc1)
    packed["fc2"].copy_(raw_fc2)
    assert packed["fc1"].storage_offset() > 0  # lives inside flat pinned pool!

    m_fc1 = SimpleNamespace(hf_param="model.language_model.layers.0.mlp.experts.gate_up_proj")
    m_fc2 = SimpleNamespace(hf_param="model.language_model.layers.0.mlp.experts.down_proj")
    r_fc1 = extract_bf16_expert_regions(
        "module.decoder.layers.0.mlp.experts.linear_fc1.weight5",
        packed["fc1"],
        m_fc1,
        etp_rank=1,
        etp_size=2,
        transposes_down=False,
    )
    assert len(r_fc1) == 2
    assert r_fc1[0]["hf"] == "model.language_model.layers.0.mlp.experts.5.gate_proj.weight"
    assert r_fc1[0]["storage_offset"] == 0  # param-relative, NOT flat-pool storage_offset!
    assert r_fc1[0]["offset"] == [8, 0]
    assert r_fc1[0]["global_shape"] == [16, 16]
    assert r_fc1[1]["hf"] == "model.language_model.layers.0.mlp.experts.5.up_proj.weight"
    assert r_fc1[1]["storage_offset"] == 8 * 16

    r_fc2 = extract_bf16_expert_regions(
        "module.decoder.layers.0.mlp.experts.linear_fc2.weight5",
        packed["fc2"],
        m_fc2,
        etp_rank=1,
        etp_size=2,
        transposes_down=False,
    )
    assert len(r_fc2) == 1
    assert r_fc2[0]["hf"] == "model.language_model.layers.0.mlp.experts.5.down_proj.weight"
    assert r_fc2[0]["offset"] == [0, 8]
    assert r_fc2[0]["global_shape"] == [16, 16]


def test_unified_source_zero_nccl_gloo_fallback_and_target_deser() -> None:
    """Verify UnifiedMegatronSource skips direct params and exports only `<1%`
    fallback without NCCL."""
    norm_t = torch.arange(16, dtype=torch.bfloat16)
    fc1_t = torch.arange(16 * 8, dtype=torch.bfloat16).view(16, 8)
    info_fc1 = SimpleNamespace(
        name="module.decoder.layers.0.mlp.experts.linear_fc1.weight0",
        dtype=torch.bfloat16,
        shape=fc1_t.shape,
        size=fc1_t.numel() * 2,
        attrs={"tensor_model_parallel": False, "partition_dim": -1, "parallel_mode": None},
    )
    info_norm = SimpleNamespace(
        name="module.decoder.layers.0.input_layernorm.weight",
        dtype=torch.bfloat16,
        shape=norm_t.shape,
        size=norm_t.numel() * 2,
        attrs={"tensor_model_parallel": False, "partition_dim": -1, "parallel_mode": None},
    )

    class _FakeConverter:
        _bridge_expert_transposes_down = False

        def init_tasks(self) -> None:
            pass

        def _lookup_task(self, global_name: str):
            if "linear_fc1" in global_name:
                return global_name, SimpleNamespace(
                    mapping=SimpleNamespace(hf_param="model.layers.0.mlp.experts.gate_up_proj")
                )
            return global_name, None

        def convert(self, name: str, tensor: torch.Tensor):
            return [("model.layers.0.input_layernorm.weight", tensor)]

    fake_iter = SimpleNamespace(
        _bridge_converter=_FakeConverter(),
        _non_expert_buckets=[[info_norm]],
        _expert_buckets=[[info_fc1]],
        _vanilla_key_map={info_fc1.name: "v_fc1", info_norm.name: "v_norm"},
        _gdn_split_sizes={},
        _hf_weight_fusion_groups=(),
        param_filter=SimpleNamespace(should_skip=lambda _name: False),
    )
    src = UnifiedMegatronSource(fake_iter, SimpleNamespace(vocab_size=None, use_megatron_fsdp=False))
    weights = {"v_fc1": fc1_t, "v_norm": norm_t}
    regions, m2l, specs, tensors = src.collect_local_sources(0, weights, parallel_coords=(0, 0, 0, 0, 1, 0, 1))
    assert len(regions) == 2
    assert set(specs) == {
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
    }
    assert info_fc1.name in tensors

    direct_megatron, fb_bytes = src.finalize_fallback_plan(
        rank=0,
        world_size=1,
        gloo_group=None,
        local_megatron_to_logical=m2l,
        direct_logical_params=frozenset(specs.keys()),
        parallel_coords=(0, 0, 0, 0, 1, 0, 1),
    )
    assert direct_megatron == frozenset({info_fc1.name})
    assert fb_bytes == norm_t.numel() * 2

    chunks = list(src.iter_fallback_hf_chunks(weights, gloo_group=None, chunk_bytes=4096))
    assert len(chunks) == 1
    assert len(chunks[0]) == 1
    assert chunks[0][0][0] == "model.layers.0.input_layernorm.weight"
    assert torch.equal(chunks[0][0][1], norm_t)

    # Verify deserialize_target_regions round-trip
    deser = deserialize_target_regions(
        [
            {
                "rollout_rank": 0,
                "target_regions": [
                    {
                        "hf": "model.layers.0.mlp.experts.0.gate_proj.weight",
                        "param": "model.layers.0.mlp.experts.w13_weight",
                        "global_shape": [8, 8],
                        "offset": [0, 0],
                        "shape": [8, 8],
                        "storage_offset": 0,
                        "stride": 8,
                        "dtype": "torch.bfloat16",
                        "itemsize": 2,
                        "nbytes": 16 * 8 * 2,
                    }
                ],
            }
        ]
    )
    assert len(deser) == 1
    assert deser[0].target_param == "model.layers.0.mlp.experts.w13_weight"
    assert deser[0].nbytes == 16 * 8 * 2


def test_unified_source_tp_fallback_under_ep_gt_1_and_fail_loud(monkeypatch) -> None:
    """Regression: under TP=2, EP=8, DP=4, non-expert TP fallback params (e.g.
    A_log / conv1d / visual.qkv) share `(pp_r, dp_r)` even though `ep_r` differs
    across TP ranks — must elect exact 2-rank group `(0, 1)` (NOT all 8 ranks!)
    and fail loud if any TP shard is missing."""
    from types import SimpleNamespace

    import pytest
    import torch.distributed as dist

    from relax.distributed.checkpoint_service.backends.shard_p2p.unified_source import UnifiedMegatronSource

    info_a_log = SimpleNamespace(
        name="module.module.language_model.decoder.layers.0.self_attention.A_log",
        shape=(16,),
        dtype=torch.float32,
        size=16 * 4,
        attrs={"tensor_model_parallel": True, "partition_dim": 0},
    )

    class _IdentityConverter:
        def convert(self, name: str, tensor: torch.Tensor):
            return [(name.replace("module.module.language_model.decoder.", "model."), tensor)]

    fake_iter = SimpleNamespace(
        _bridge_converter=_IdentityConverter(),
        _non_expert_buckets=[[info_a_log]],
        _expert_buckets=[],
        _vanilla_key_map={info_a_log.name: "v_alog"},
    )
    src = UnifiedMegatronSource(fake_iter, SimpleNamespace(vocab_size=None, use_megatron_fsdp=False))

    # Simulate 8 ranks: TP=2, PP=1, DP=4, EP=8, ETP=1 -> rank r has (pp=0, ep=r, dp=r//2, tp=r%2, tp_sz=2, etp=0, etp_sz=1, edp=0)
    simulated_entries = [(r, (0, r, r // 2, r % 2, 2, 0, 1, 0), [info_a_log.name], {}) for r in range(8)]

    def fake_all_gather(out_list, _obj, group=None):
        out_list[:] = simulated_entries

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather)

    _direct, fb_bytes = src.finalize_fallback_plan(
        rank=0,
        world_size=8,
        gloo_group=object(),
        local_megatron_to_logical={},
        direct_logical_params=frozenset(),
        parallel_coords=(0, 0, 0, 0, 2, 0, 1, 0),
    )
    assert fb_bytes == info_a_log.size * 2

    # Missing tp=1 shard must raise RuntimeError (never silently concatenate partial/wrong shards)
    broken_entries = [(0, (0, 0, 0, 0, 2, 0, 1, 0), [info_a_log.name], {})]
    monkeypatch.setattr(
        dist, "all_gather_object", lambda out, _o, group=None: out.__setitem__(slice(None), broken_entries)
    )
    with pytest.raises(RuntimeError, match="complete TP group"):
        src.finalize_fallback_plan(
            rank=0,
            world_size=1,
            gloo_group=object(),
            local_megatron_to_logical={},
            direct_logical_params=frozenset(),
            parallel_coords=(0, 0, 0, 0, 2, 0, 1, 0),
        )

    # Restore full 8-rank plan and execute the real fallback iterator + production
    # _restore_tp_weight helper (never stubbing the restoration logic).
    pytest.importorskip("megatron.core", reason="TP fallback restoration requires Megatron Core", exc_type=ImportError)
    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather)
    src.finalize_fallback_plan(
        rank=0,
        world_size=8,
        gloo_group=object(),
        local_megatron_to_logical={},
        direct_logical_params=frozenset(),
        parallel_coords=(0, 0, 0, 0, 2, 0, 1, 0),
    )

    from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source as us

    tp0_shard = torch.arange(16, dtype=torch.float32)
    tp1_shard = torch.arange(100, 116, dtype=torch.float32)
    expected_full = torch.cat([tp0_shard, tp1_shard], dim=0)

    def _fake_gloo_gather(local_pairs, *, rank, world_size, gloo_group):
        if any(k.startswith("0\x00") for k, _ in local_pairs):
            return list(local_pairs) + [(f"1\x00{info_a_log.name}", tp1_shard)]
        return list(local_pairs)

    monkeypatch.setattr(us, "_gloo_gather_named_tensors", _fake_gloo_gather)
    chunks = list(src.iter_fallback_hf_chunks({"v_alog": tp0_shard}, gloo_group=object(), chunk_bytes=4096))
    assert len(chunks) == 1
    assert len(chunks[0]) == 1
    hf_name, restored = chunks[0][0]
    assert hf_name == "model.layers.0.self_attention.A_log"
    assert torch.equal(restored, expected_full)


def test_tensor_bitwise_fingerprint_detects_bitflip_swap_and_zero() -> None:
    from relax.backends.sglang.shard_p2p_loader import tensor_bitwise_fingerprint

    torch.manual_seed(123)
    base = torch.randn(32, 64, dtype=torch.bfloat16)
    fp_base = tensor_bitwise_fingerprint(base)
    assert fp_base == tensor_bitwise_fingerprint(base.clone())

    # Single-bit flip in raw uint16 representation must change fingerprint
    flipped = base.clone()
    raw = flipped.view(torch.int16)
    raw[5, 17] = raw[5, 17] ^ 1
    assert tensor_bitwise_fingerprint(flipped) != fp_base

    # Row swap (same multiset of values, different order) must change fingerprint
    swapped = base.clone()
    swapped[[0, 1]] = swapped[[1, 0]]
    assert tensor_bitwise_fingerprint(swapped) != fp_base

    # Odd byte-length tensor (tail bytes) must also be sensitive
    odd = torch.tensor([1, 2, 3, 4, 5], dtype=torch.uint8)
    odd2 = torch.tensor([1, 2, 3, 4, 6], dtype=torch.uint8)
    assert tensor_bitwise_fingerprint(odd) != tensor_bitwise_fingerprint(odd2)

    # All-zero tensor has zero accumulators
    zfp = tensor_bitwise_fingerprint(torch.zeros_like(base))
    assert zfp[0] == base.numel() * 2
    assert zfp[1] == 0 and zfp[3] == 0 and zfp[4] == 0


def test_staging_pool_peer_name_lookup_handles_bytes_and_str() -> None:
    """Regression: NIXL add_remote_agent() may return bytes while get_new_notifs()
    keys by str (or vice versa); lookup must resolve both."""
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import StagingPool

    pool = StagingPool(torch.device("cpu"), slot_bytes=1024)
    pool._peer_names[8] = b"rollout-sp2p-p0-t0-abc123"
    pool._peer_names[9] = "rollout-sp2p-p0-t1-def456"
    lookup = pool._peer_name_lookup()
    assert lookup[b"rollout-sp2p-p0-t0-abc123"] == 8
    assert lookup["rollout-sp2p-p0-t0-abc123"] == 8
    assert lookup["rollout-sp2p-p0-t1-def456"] == 9
    assert lookup[b"rollout-sp2p-p0-t1-def456"] == 9


def test_reloadable_process_group_deferred_cooldown(monkeypatch) -> None:
    """Verify `defer_delay=True` skips blocking sleep on destroy, skips sleep
    when reloading only retained live groups, and waits only remaining cooldown
    before recreating destroyed groups."""
    import os

    from relax.utils import reloadable_process_group as rpg

    pid = os.getpid()
    now = [100.0]
    sleeps: list[float] = []
    destroyed: list[object] = []
    created: list[list[int]] = []

    class _DummyGroup:
        def __init__(self, ranks: list[int], *, keep_alive: bool = False):
            self.group = object()
            self.group_info = {"ranks": ranks}
            self._keep_alive_for_weight_sync = keep_alive

    g_tp = _DummyGroup([0, 1], keep_alive=True)
    g_ep = _DummyGroup([0, 1, 2, 3], keep_alive=False)

    monkeypatch.setitem(rpg.ReloadableProcessGroup.GROUPS, pid, [g_tp, g_ep])
    rpg.ReloadableProcessGroup._RELOAD_COOLDOWN_DEADLINE.pop(pid, None)
    monkeypatch.setattr(rpg.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(rpg.time, "sleep", lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s)))
    monkeypatch.setattr(rpg.dist, "destroy_process_group", lambda g: destroyed.append(g))
    monkeypatch.setitem(
        rpg.old_new_group_dict,
        pid,
        lambda ranks, backend, timeout: (created.append(ranks), object())[1],
    )
    monkeypatch.setattr(rpg.device_utils, "get_dist_backend", lambda: "nccl")

    # 1. Destroy with defer_delay=True: destroys ONLY non-retained g_ep, sleeps 0s
    rpg.ReloadableProcessGroup.destroy_process_groups(post_destroy_delay=2.0, defer_delay=True)
    assert len(destroyed) == 1
    assert g_tp.group is not None and g_ep.group is None
    assert sleeps == []

    # 2. Reload only retained g_tp immediately (+0.2s): 0s sleep, 0 recreate, cooldown stays armed
    now[0] += 0.2
    rpg.ReloadableProcessGroup.reload_process_groups(process_groups=[g_tp])
    assert sleeps == []
    assert created == []

    # 3. Reload all (+0.5s total elapsed -> 1.5s remaining): sleeps exactly 1.5s then recreates g_ep
    now[0] += 0.3
    rpg.ReloadableProcessGroup.reload_process_groups()
    assert len(sleeps) == 1 and abs(sleeps[0] - 1.5) < 1e-6
    assert created == [[0, 1, 2, 3]]
    assert g_ep.group is not None

    # 4. Destroy again and wait > 2.0s (simulating rollout generation) -> 0s sleep on reload
    sleeps.clear()
    created.clear()
    rpg.ReloadableProcessGroup.destroy_process_groups(post_destroy_delay=2.0, defer_delay=True)
    now[0] += 5.0
    rpg.ReloadableProcessGroup.reload_process_groups()
    assert sleeps == []
    assert created == [[0, 1, 2, 3]]


def test_ensure_pool_skips_allocation_for_idle_rank() -> None:
    """In partial-colocate / MOPD layouts, Actor ranks with 0 direct slots
    (e.g. teacher-colocated GPUs) must allocate zero staging buffers."""
    from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import (
        ColocateShardP2PDriver,
    )

    driver = ColocateShardP2PDriver(
        rank=4,
        local_rank=4,
        world_size=8,
        gloo_group=None,
        slot_bytes=4096,
        device=torch.device("cpu"),
    )
    pool = driver.ensure_pool(need_h2d=False, need_tx=False)
    assert pool.h2d_buf is None
    assert pool.tx_bufs == []
    assert pool.rx_bufs == []
    assert pool.static_meta is None
    driver.close()


def test_shard_p2p_send_hf_chunk_stream_partial_colocate_mopd(monkeypatch) -> None:
    """Regression for MOPD (actor_gpus > rollout_gpus): _send_hf_chunk_stream
    must scope pack_error_group to _ipc_gather_group (not world gloo_group),
    keep empty chunks in lockstep, and propagate pack failures via
    _wait_for_ipc."""
    pytest.importorskip("megatron.core", reason="tensor weight updates require Megatron Core", exc_type=ImportError)
    pytest.importorskip(
        "sglang.srt.utils", reason="tensor weight updates require SGLang serialization", exc_type=ImportError
    )
    from relax.backends.megatron.weight_update.update_weight_from_tensor import (
        UpdateWeightFromTensor,
    )

    gather_group = object()
    seen_pack_groups: list[object] = []
    waited_calls: list[tuple[list[object], str | None, bool]] = []

    updater = object.__new__(UpdateWeightFromTensor)
    updater._ipc_gather_group = gather_group
    updater._ipc_engine = object()
    updater.use_distribute = False

    def _fake_send(tensors, *, dispatch_errors=None, pack_error_group=None):
        seen_pack_groups.append(pack_error_group)
        if tensors and tensors[0][0] == "boom":
            raise RuntimeError("pack failed on rollout rank")
        return ([f"ref:{len(tensors)}"], None)

    def _fake_wait(refs, *, error=None, all_ranks=False):
        waited_calls.append((list(refs), error, all_ranks))
        if error:
            raise RuntimeError(error)

    monkeypatch.setattr(updater, "_send_hf_params", _fake_send)
    monkeypatch.setattr(updater, "_wait_for_ipc", _fake_wait)

    # 1. Normal stream including an empty chunk: never skips collective wait, scopes pack_error_group
    chunks = [[("w0", torch.zeros(2))], [], [("w1", torch.ones(2))]]
    updater._send_hf_chunk_stream(iter(chunks))
    assert seen_pack_groups == [gather_group, gather_group, gather_group]
    assert len(waited_calls) == 4  # 3 chunks + final drain
    assert all(all_ranks for _, _, all_ranks in waited_calls)

    # 2. Non-rollout Teacher rank (_ipc_engine=None, _ipc_gather_group=None): still executes exact
    #    same number of all_ranks waits with pack_error_group=None
    seen_pack_groups.clear()
    waited_calls.clear()
    updater._ipc_engine = None
    updater._ipc_gather_group = None
    updater._send_hf_chunk_stream(iter(chunks))
    assert seen_pack_groups == [None, None, None]
    assert len(waited_calls) == 4

    # 3. Pack failure on rollout rank is caught and routed to _wait_for_ipc(all_ranks=True)
    waited_calls.clear()
    updater._ipc_engine = object()
    updater._ipc_gather_group = gather_group
    with pytest.raises(RuntimeError, match="pack failed on rollout rank"):
        updater._send_hf_chunk_stream(iter([[("boom", torch.zeros(1))]]))
    assert len(waited_calls) == 1
    assert waited_calls[0][1] == "pack failed on rollout rank"
    assert waited_calls[0][2] is True


def test_staging_pool_reconnect_disconnects_replaced_and_stale_peers() -> None:
    """Re-binding after rollout recovery must unregister replaced NIXL remote
    agents and disconnect removed peers instead of leaking stale metadata."""
    import base64

    from relax.backends.sglang.shard_p2p_loader import _handle_bind_schedule, _ShardP2PReceiverState
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import StagingPool

    class _FakeAgent:
        def __init__(self) -> None:
            self.added: list[bytes] = []
            self.removed: list[str] = []

        def add_remote_agent(self, raw: bytes) -> str:
            self.added.append(raw)
            return raw.decode("utf-8")

        def remove_remote_agent(self, name: str) -> None:
            self.removed.append(name)

        def release_xfer_handle(self, _hdl) -> None:
            pass

        def deregister_memory(self, _reg) -> None:
            pass

    agent = _FakeAgent()
    pool = StagingPool(torch.device("cpu"), slot_bytes=1024)
    pool.agent = agent

    meta_a_v1 = {"agent_metadata": base64.b64encode(b"actor-r0-v1").decode(), "rx_ptrs": [], "device_index": 0}
    meta_b_v1 = {"agent_metadata": base64.b64encode(b"actor-r1-v1").decode(), "rx_ptrs": [], "device_index": 1}
    meta_a_v2 = {"agent_metadata": base64.b64encode(b"actor-r0-v2").decode(), "rx_ptrs": [], "device_index": 0}

    model = torch.nn.Linear(2, 2)
    model._relax_shard_p2p_state = _ShardP2PReceiverState(
        pool=pool,
        rollout_rank=0,
        tp_rank=0,
        pp_rank=0,
        replica_id=0,
        identity={},
        needs_native_refresh=False,
    )

    # First bind: connects peers 0 and 1
    _handle_bind_schedule(model, {"actor_endpoints": {"0": meta_a_v1, "1": meta_b_v1}, "slots_by_dst": {}}, 0)
    assert agent.added == [b"actor-r0-v1", b"actor-r1-v1"]
    assert agent.removed == []

    # Same metadata re-bind: reuses unchanged peers with zero add/remove churn
    _handle_bind_schedule(model, {"actor_endpoints": {"0": meta_a_v1, "1": meta_b_v1}, "slots_by_dst": {}}, 0)
    assert agent.added == [b"actor-r0-v1", b"actor-r1-v1"]
    assert agent.removed == []

    # Recovery re-bind: peer 0 replaced by v2 UUID, peer 1 removed -> both old agents unregistered
    _handle_bind_schedule(model, {"actor_endpoints": {"0": meta_a_v2}, "slots_by_dst": {}}, 0)
    assert agent.removed == ["actor-r1-v1", "actor-r0-v1"]
    assert agent.added == [b"actor-r0-v1", b"actor-r1-v1", b"actor-r0-v2"]
    assert set(pool._peer_names.keys()) == {0}
    pool.close()
    assert agent.removed == ["actor-r1-v1", "actor-r0-v1", "actor-r0-v2"]


def test_colocate_driver_error_coordination_across_ranks(monkeypatch) -> None:
    """Verify sync_direct_weights propagates rank-0 RPC failures across all
    Actor ranks instead of letting peers hang on a bare barrier."""
    import torch.distributed as dist

    from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import ColocateShardP2PDriver

    # Simulate 2-rank Gloo collective: rank 0 fails in rpc_waiter, rank 1 has None error -> both raise!
    collected: list[str | None] = []

    def _fake_all_gather(out_list, local_err, group=None):
        # First barrier (launch) succeeds; second barrier (sync) carries rank 0's failure to all ranks.
        collected.append(local_err)
        out_list[:] = [local_err, None] if len(out_list) == 2 else [local_err]

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "all_gather_object", _fake_all_gather)

    driver = ColocateShardP2PDriver(
        rank=0, local_rank=0, world_size=2, gloo_group=object(), slot_bytes=1024, device=torch.device("cpu")
    )
    driver.ensure_pool(need_h2d=False, need_tx=False)
    driver.schedule = SimpleNamespace(slots_by_src={})

    # 1. Receiver failure on future 0 still drains sibling future 1 before raising across all ranks
    awaited_futs: list[str] = []

    def _wait_one(futs):
        assert len(futs) == 1
        fut = futs[0]
        awaited_futs.append(fut)
        if fut == "fut-0":
            return [{"success": False, "message": "receiver exploded"}]
        return [{"success": True, "message": '{"replies": []}'}]

    with pytest.raises(RuntimeError, match="receiver exploded"):
        driver.sync_direct_weights(
            version=1,
            source_tensors={},
            rollout_engines=["eng0", "eng1"],
            async_rpc_launcher=lambda eng, _cmd: f"fut-{0 if eng == 'eng0' else 1}",
            rpc_waiter=_wait_one,
        )
    # Launch stage saw None, sync stage saw the captured error, and BOTH futures were drained individually.
    assert awaited_futs == ["fut-0", "fut-1"]
    assert collected[0] is None
    assert collected[1] is not None and "receiver exploded" in collected[1]

    # 2. Launch failure on engine 1 drains already-submitted fut-0 individually before propagating launch error
    collected.clear()
    awaited_futs.clear()

    def _flaky_launch(eng, _cmd):
        if eng == "eng1":
            raise RuntimeError("eng1 unreachable")
        return "fut-0"

    with pytest.raises(RuntimeError, match="eng1 unreachable"):
        driver.sync_direct_weights(
            version=2,
            source_tensors={},
            rollout_engines=["eng0", "eng1"],
            async_rpc_launcher=_flaky_launch,
            rpc_waiter=_wait_one,
        )
    assert awaited_futs == ["fut-0"]
    assert collected == ["eng1 unreachable"]
    driver.close()


def test_connect_rollout_engines_disables_shard_p2p_on_yaml_speculative_receiver(monkeypatch) -> None:
    """When --sglang-config YAML overrides enable speculative decoding on a
    receiver without setting Actor args, connect_rollout_engines must query
    live receiver layouts and fall back to native sync."""
    pytest.importorskip("megatron.core", reason="tensor weight updates require Megatron Core", exc_type=ImportError)
    pytest.importorskip(
        "sglang.srt.utils", reason="tensor weight updates require SGLang serialization", exc_type=ImportError
    )
    from relax.backends.megatron.weight_update import update_weight_from_tensor as mod

    class _FakeRemote:
        def __init__(self, value):
            self._value = value

        def remote(self, *args, **kwargs):
            return self._value

    class _FakeEngine:
        def __init__(self, spec_algo):
            self.get_pid_and_node_id = _FakeRemote({"node_id": "node0", "pid": 1})
            self.get_expert_weight_sync_layout = _FakeRemote({"speculative_algorithm": spec_algo})

    updater = object.__new__(mod.UpdateWeightFromTensor)
    updater.args = SimpleNamespace(
        colocate=True,
        rollout_num_gpus_per_engine=1,
        use_direct_gpu_weight_sync=False,
        sglang_speculative_algorithm=None,
        enable_mtp_training=False,
    )
    updater.lora_enabled = False
    updater.lora_adapter_mode = False
    updater._hf_weight_iterator = SimpleNamespace(param_filter=SimpleNamespace(reset=lambda: None))
    updater._use_shard_p2p = True
    updater._shard_p2p_driver = None
    updater._shard_p2p_bound_engines = ()
    updater.actor_weight_retention_requested = False
    updater.actor_weight_retention_enabled = False
    updater.actor_weight_retention_fallback_reason = ""
    updater.quantization_config = None
    updater._route_experts = False
    updater._auto_route_candidate = False
    updater._ipc_placement = None
    updater._ipc_engine = None
    updater._ipc_gather_group = None
    updater._ipc_gather_src = None
    updater.use_distribute = False
    updater.distributed_rollout_engines = []
    updater.rollout_engines = []
    updater._configure_sync_process_groups = lambda: None
    updater._configure_direct_experts = lambda *a, **kw: None

    monkeypatch.setattr(mod.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "node0"))
    monkeypatch.setattr(mod.ray, "get", lambda refs: list(refs) if isinstance(refs, list) else refs)
    monkeypatch.setattr(mod, "get_gloo_group", lambda: object())
    monkeypatch.setattr(mod.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(mod.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(mod.dist, "all_gather_object", lambda out, obj, group=None: out.__setitem__(0, obj))
    monkeypatch.setattr(mod.dist, "broadcast_object_list", lambda obj, src=0, group=None: None)
    monkeypatch.setattr(mod.dist, "new_group", lambda ranks, backend=None: object())
    monkeypatch.setattr(mod, "agree_actor_weight_retention", lambda *a, **kw: False)

    updater.connect_rollout_engines(
        [_FakeEngine("EAGLE")],
        None,
        engine_gpu_counts=[1],
        engine_gpu_offsets=[0],
    )
    assert updater._use_shard_p2p is False


def _install_fake_sglang_and_bridge_modules(monkeypatch):
    """Register lightweight fake SGLang/Bridge layer classes in sys.modules for
    CPU end-to-end tests without requiring Megatron/SGLang installations."""
    import sys
    import types

    class UnquantizedLinearMethod:
        pass

    class UnquantizedEmbeddingMethod:
        pass

    class UnquantizedFusedMoEMethod:
        load_up_proj_weight_first = False

    class QKVParallelLinear(torch.nn.Module):
        def __init__(
            self,
            hidden_size: int,
            head_size: int,
            total_num_heads: int,
            total_num_kv_heads: int,
            *,
            tp_rank: int,
            tp_size: int,
            v_head_size: int | None = None,
        ):
            super().__init__()
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.total_num_heads = total_num_heads
            self.total_num_kv_heads = total_num_kv_heads
            self.head_size = head_size
            self.v_head_size = v_head_size if v_head_size is not None else head_size
            self.num_kv_head_replicas = max(1, tp_size // total_num_kv_heads)
            self.q_proj_shard_size = (total_num_heads // tp_size) * head_size
            local_kv_heads = max(1, total_num_kv_heads // tp_size)
            self.kv_proj_shard_size = local_kv_heads * head_size
            self.v_proj_shard_size = local_kv_heads * self.v_head_size
            self.use_presharded_weights = False
            self.quant_method = UnquantizedLinearMethod()
            rows = self.q_proj_shard_size + self.kv_proj_shard_size + self.v_proj_shard_size
            self.weight = torch.nn.Parameter(torch.zeros((rows, hidden_size), dtype=torch.bfloat16))
            self.weight.output_dim = 0
            self.weight.weight_loader = self.weight_loader

        def weight_loader(self, param, loaded_weight, shard_id):
            pass

    class RowParallelLinear(torch.nn.Module):
        def __init__(self, out_size: int, in_size: int, *, tp_rank: int, tp_size: int):
            super().__init__()
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.use_presharded_weights = False
            self.quant_method = UnquantizedLinearMethod()
            self.weight = torch.nn.Parameter(torch.zeros((out_size, in_size // tp_size), dtype=torch.bfloat16))
            self.weight.input_dim = 1
            self.weight.weight_loader = self.weight_loader

        def weight_loader(self, param, loaded_weight):
            pass

    class MergedColumnParallelLinear(torch.nn.Module):
        def __init__(self, in_size: int, output_sizes: list[int], *, tp_rank: int, tp_size: int):
            super().__init__()
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.output_sizes = list(output_sizes)
            self.output_partition_sizes = [s // tp_size for s in output_sizes]
            self.use_presharded_weights = False
            self.quant_method = UnquantizedLinearMethod()
            self.weight = torch.nn.Parameter(
                torch.zeros((sum(self.output_partition_sizes), in_size), dtype=torch.bfloat16)
            )
            self.weight.output_dim = 0
            self.weight.weight_loader = self.weight_loader

        def weight_loader(self, param, loaded_weight, shard_id):
            pass

    class VocabParallelEmbedding(torch.nn.Module):
        def __init__(self, org_vocab_size: int, hidden_size: int, *, tp_rank: int, tp_size: int):
            super().__init__()
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.org_vocab_size = org_vocab_size
            self.num_embeddings = org_vocab_size
            self.use_presharded_weights = False
            self.quant_method = UnquantizedEmbeddingMethod()
            shard = org_vocab_size // tp_size
            self.shard_indices = SimpleNamespace(
                org_vocab_start_index=tp_rank * shard,
                org_vocab_end_index=(tp_rank + 1) * shard,
            )
            self.weight = torch.nn.Parameter(torch.zeros((shard, hidden_size), dtype=torch.bfloat16))
            self.weight.output_dim = 0
            self.weight.weight_loader = self.weight_loader

        def weight_loader(self, param, loaded_weight):
            pass

    class ParallelLMHead(VocabParallelEmbedding):
        pass

    class FusedMoE(torch.nn.Module):
        def __init__(
            self,
            num_experts: int,
            hidden_size: int,
            intermediate_size: int,
            *,
            ep_rank: int,
            ep_size: int,
            layer_id: int = 0,
        ):
            super().__init__()
            self.scheme = None
            self.use_triton_kernels = False
            self.use_presharded_weights = False
            self.num_fused_shared_experts = 0
            self.moe_runner_config = SimpleNamespace(is_gated=True)
            self.quant_method = UnquantizedFusedMoEMethod()
            self._num_global_routed = num_experts
            self.layer_id = layer_id
            self.moe_tp_size = 1
            self.moe_tp_rank = 0
            self._ep_rank = ep_rank
            self._per_rank = num_experts // ep_size
            self.w13_weight = torch.nn.Parameter(
                torch.zeros((self._per_rank, 2 * intermediate_size, hidden_size), dtype=torch.bfloat16)
            )
            self.w2_weight = torch.nn.Parameter(
                torch.zeros((self._per_rank, hidden_size, intermediate_size), dtype=torch.bfloat16)
            )

        def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
            lo = self._ep_rank * self._per_rank
            hi = lo + self._per_rank
            return expert_id - lo if lo <= expert_id < hi else -1

    QKVParallelLinear.__module__ = "sglang.srt.layers.linear"
    RowParallelLinear.__module__ = "sglang.srt.layers.linear"
    MergedColumnParallelLinear.__module__ = "sglang.srt.layers.linear"
    VocabParallelEmbedding.__module__ = "sglang.srt.layers.vocab_parallel_embedding"
    ParallelLMHead.__module__ = "sglang.srt.layers.vocab_parallel_embedding"

    class QKVMapping:
        def __init__(self, hf_param: dict[str, str], tp_rank: int, tp_size: int):
            self.hf_param = hf_param
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.is_expert = False
            self.is_adapter = False

        def _get_config(self, module):
            return module.config

        def local_hf_params(self, *args, **kwargs):
            return []

    class ColumnParallelMapping:
        def __init__(self, hf_param: str, tp_rank: int, tp_size: int, shard_dim: int = 0):
            self.hf_param = hf_param
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.shard_dim = shard_dim
            self.is_expert = False
            self.is_adapter = False

        def local_hf_params(self, parameter, **_kwargs):
            full = list(parameter.shape)
            full[self.shard_dim] *= self.tp_size
            return [
                SimpleNamespace(
                    name=self.hf_param,
                    weight=parameter,
                    shard_dim=self.shard_dim,
                    global_weight_shape=tuple(full),
                    shard_group="tp",
                )
            ]

    class GatedMLPMapping:
        def __init__(self, gate: str, up: str, tp_rank: int, tp_size: int):
            self.hf_param = {"gate": gate, "up": up}
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.is_expert = False
            self.is_adapter = False

        def local_hf_params(self, parameter, **_kwargs):
            half = parameter.shape[0] // 2
            cols = parameter.shape[1]
            return [
                SimpleNamespace(
                    name=self.hf_param["gate"],
                    weight=parameter[:half],
                    shard_dim=0,
                    global_weight_shape=(half * self.tp_size, cols),
                    shard_group="tp",
                ),
                SimpleNamespace(
                    name=self.hf_param["up"],
                    weight=parameter[half:],
                    shard_dim=0,
                    global_weight_shape=(half * self.tp_size, cols),
                    shard_group="tp",
                ),
            ]

    fake_bridge_pm = types.ModuleType("megatron.bridge.models.conversion.param_mapping")
    fake_bridge_pm.QKVMapping = QKVMapping
    fake_bridge_pm._module_uses_fsdp = lambda _mod: False
    for mod_name in (
        "megatron",
        "megatron.bridge",
        "megatron.bridge.models",
        "megatron.bridge.models.conversion",
    ):
        monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.conversion.param_mapping", fake_bridge_pm)

    return SimpleNamespace(
        QKVParallelLinear=QKVParallelLinear,
        RowParallelLinear=RowParallelLinear,
        MergedColumnParallelLinear=MergedColumnParallelLinear,
        VocabParallelEmbedding=VocabParallelEmbedding,
        ParallelLMHead=ParallelLMHead,
        FusedMoE=FusedMoE,
        QKVMapping=QKVMapping,
        ColumnParallelMapping=ColumnParallelMapping,
        GatedMLPMapping=GatedMLPMapping,
    )


def _pack_megatron_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, heads: int, groups: int, qk_dim: int, v_dim: int
) -> torch.Tensor:
    per_group = heads // groups
    chunks = []
    for g in range(groups):
        chunks.append(q[g * per_group * qk_dim : (g + 1) * per_group * qk_dim])
        chunks.append(k[g * qk_dim : (g + 1) * qk_dim])
        chunks.append(v[g * v_dim : (g + 1) * v_dim])
    return torch.cat(chunks, dim=0).contiguous()


def test_vlm_prefix_vocab_padding_replicated_kv_qkv_and_moe_end_to_end(monkeypatch) -> None:
    """Truncated VLM-MoE end-to-end CPU verification:

    - `language_model.` namespace stripping + `hf_to_sglang_mapper` (`.block_sparse_moe.` -> `.mlp.`)
    - Megatron vocab padding clip (208 padded rows across Actor TP=4 -> 192 unpadded rows across SGLang TP=8)
    - Replicated-KV GQA QKV (4 KV groups -> SGLang TP=8 with num_kv_head_replicas=2)
    - Shared experts + o_proj + BF16 FusedMoE (Actor EP=4 -> SGLang EP=8, 8 experts)
    - Negative guards for index_q_proj, vision_tower q_proj, and attention_k_eq_v models.
    """
    from relax.backends.megatron.weight_update.tp_shard_source import local_tp_regions
    from relax.backends.sglang import shard_p2p_loader as loader_mod
    from relax.backends.sglang.tp_shard_adapters import target_parameter

    env = _install_fake_sglang_and_bridge_modules(monkeypatch)
    monkeypatch.setattr(loader_mod, "static_expert_layout", lambda: (env.FusedMoE, None))

    hidden = 32
    heads, groups, qk_dim = 16, 4, 4  # Q=64, K=16, V=16
    vocab_unpadded, vocab_padded = 192, 208  # Actor TP=4 -> 52 rows/rank; SGLang TP=8 -> 24 rows/rank
    inter = 16
    num_experts = 8
    actor_tp, rollout_tp = 4, 8

    torch.manual_seed(7)
    gold_embed = torch.randn((vocab_unpadded, hidden), dtype=torch.bfloat16)
    gold_lm_head = torch.randn((vocab_unpadded, hidden), dtype=torch.bfloat16)
    gold_q = torch.randn((heads * qk_dim, hidden), dtype=torch.bfloat16)
    gold_k = torch.randn((groups * qk_dim, hidden), dtype=torch.bfloat16)
    gold_v = torch.randn((groups * qk_dim, hidden), dtype=torch.bfloat16)
    gold_o = torch.randn((hidden, heads * qk_dim), dtype=torch.bfloat16)
    gold_sh_gate = torch.randn((inter, hidden), dtype=torch.bfloat16)
    gold_sh_up = torch.randn((inter, hidden), dtype=torch.bfloat16)
    gold_sh_down = torch.randn((hidden, inter), dtype=torch.bfloat16)
    gold_exp_w1 = [torch.randn((inter, hidden), dtype=torch.bfloat16) for _ in range(num_experts)]
    gold_exp_w3 = [torch.randn((inter, hidden), dtype=torch.bfloat16) for _ in range(num_experts)]
    gold_exp_w2 = [torch.randn((hidden, inter), dtype=torch.bfloat16) for _ in range(num_experts)]

    padded_embed = torch.cat(
        [gold_embed, torch.full((vocab_padded - vocab_unpadded, hidden), 9.0, dtype=torch.bfloat16)]
    )
    padded_head = torch.cat(
        [gold_lm_head, torch.full((vocab_padded - vocab_unpadded, hidden), -9.0, dtype=torch.bfloat16)]
    )
    packed_qkv_full = _pack_megatron_qkv(
        gold_q, gold_k, gold_v, heads=heads, groups=groups, qk_dim=qk_dim, v_dim=qk_dim
    )

    attn_cfg = SimpleNamespace(
        hidden_size=hidden,
        num_attention_heads=heads,
        num_query_groups=groups,
        kv_channels=qk_dim,
        attention_output_gate=False,
    )

    actor_eps = [EndpointIdentity(rank=r, hostname="n0", boot_id="b0", local_rank=r) for r in range(actor_tp)]
    source_regions: list[SourceRegionSpec] = []
    source_tensors_by_rank: dict[int, dict[str, torch.Tensor]] = {r: {} for r in range(actor_tp)}
    candidate_specs: dict[str, dict[str, object]] = {}

    def _add_items(rank: int, src_name: str, tensor: torch.Tensor, items: list[dict]) -> None:
        source_tensors_by_rank[rank][src_name] = tensor
        for raw in items:
            clipped = clip_vocab_region(src_name, raw, vocab_unpadded)
            if clipped is None:
                continue
            hf = clipped["hf"]
            candidate_specs.setdefault(hf, {"shape": list(clipped["global_shape"]), "dtype": clipped["dtype"]})
            source_regions.append(
                SourceRegionSpec(
                    source_rank=rank,
                    source_param=src_name,
                    logical_param=hf,
                    region=TensorRegion.from_descriptor(clipped, itemsize=clipped["itemsize"]),
                    dtype=clipped["dtype"],
                )
            )

    for r in range(actor_tp):
        embed_shard = padded_embed.chunk(actor_tp, dim=0)[r].contiguous()
        head_shard = padded_head.chunk(actor_tp, dim=0)[r].contiguous()
        qkv_shard = packed_qkv_full.chunk(actor_tp, dim=0)[r].contiguous()
        qkv_shard.partition_dim = 0
        qkv_shard.partition_stride = 1
        o_shard = gold_o.chunk(actor_tp, dim=1)[r].contiguous()
        sh_fc1_shard = torch.cat(
            [gold_sh_gate.chunk(actor_tp, dim=0)[r], gold_sh_up.chunk(actor_tp, dim=0)[r]], dim=0
        ).contiguous()
        sh_fc2_shard = gold_sh_down.chunk(actor_tp, dim=1)[r].contiguous()

        for src_name, tensor, mapping in (
            (
                "module.language_model.embedding.word_embeddings.weight",
                embed_shard,
                env.ColumnParallelMapping("language_model.model.embed_tokens.weight", r, actor_tp, shard_dim=0),
            ),
            (
                "module.language_model.output_layer.weight",
                head_shard,
                env.ColumnParallelMapping("language_model.lm_head.weight", r, actor_tp, shard_dim=0),
            ),
            (
                "module.language_model.decoder.layers.0.self_attention.linear_qkv.weight",
                qkv_shard,
                env.QKVMapping(
                    {
                        "q": "language_model.model.layers.0.self_attn.q_proj.weight",
                        "k": "language_model.model.layers.0.self_attn.k_proj.weight",
                        "v": "language_model.model.layers.0.self_attn.v_proj.weight",
                    },
                    r,
                    actor_tp,
                ),
            ),
            (
                "module.language_model.decoder.layers.0.self_attention.linear_proj.weight",
                o_shard,
                env.ColumnParallelMapping(
                    "language_model.model.layers.0.self_attn.o_proj.weight", r, actor_tp, shard_dim=1
                ),
            ),
            (
                "module.language_model.decoder.layers.0.mlp.shared_experts.linear_fc1.weight",
                sh_fc1_shard,
                env.GatedMLPMapping(
                    "language_model.model.layers.0.block_sparse_moe.shared_experts.gate_proj.weight",
                    "language_model.model.layers.0.block_sparse_moe.shared_experts.up_proj.weight",
                    r,
                    actor_tp,
                ),
            ),
            (
                "module.language_model.decoder.layers.0.mlp.shared_experts.linear_fc2.weight",
                sh_fc2_shard,
                env.ColumnParallelMapping(
                    "language_model.model.layers.0.block_sparse_moe.shared_experts.down_proj.weight",
                    r,
                    actor_tp,
                    shard_dim=1,
                ),
            ),
        ):
            task = SimpleNamespace(
                mapping=mapping,
                global_param_name=src_name,
                megatron_module=SimpleNamespace(config=attn_cfg),
            )
            items = local_tp_regions(src_name, tensor, task, r, actor_tp)
            _add_items(r, src_name, tensor, items)

        # Actor EP=4 -> 2 experts per rank
        for exp_id in (2 * r, 2 * r + 1):
            fc1 = torch.cat([gold_exp_w1[exp_id], gold_exp_w3[exp_id]], dim=0).contiguous()
            fc2 = gold_exp_w2[exp_id].contiguous()
            m1 = SimpleNamespace(
                hf_param={
                    "gate": f"language_model.model.layers.0.block_sparse_moe.experts.{exp_id}.w1.weight",
                    "up": f"language_model.model.layers.0.block_sparse_moe.experts.{exp_id}.w3.weight",
                }
            )
            m2 = SimpleNamespace(hf_param=f"language_model.model.layers.0.block_sparse_moe.experts.{exp_id}.w2.weight")
            _add_items(
                r,
                f"module.language_model.decoder.layers.0.mlp.experts.linear_fc1.weight{exp_id}",
                fc1,
                extract_bf16_expert_regions(
                    f"module.language_model.decoder.layers.0.mlp.experts.linear_fc1.weight{exp_id}",
                    fc1,
                    m1,
                    etp_rank=0,
                    etp_size=1,
                    transposes_down=False,
                ),
            )
            _add_items(
                r,
                f"module.language_model.decoder.layers.0.mlp.experts.linear_fc2.weight{exp_id}",
                fc2,
                extract_bf16_expert_regions(
                    f"module.language_model.decoder.layers.0.mlp.experts.linear_fc2.weight{exp_id}",
                    fc2,
                    m2,
                    etp_rank=0,
                    etp_size=1,
                    transposes_down=False,
                ),
            )

    class _Mapper:
        def apply_list(self, names):
            return [n.replace(".block_sparse_moe.", ".mlp.") for n in names]

    class _TruncatedVLMReceiver(torch.nn.Module):
        hf_to_sglang_mapper = _Mapper()
        packed_modules_mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
            "index_qkv_proj": ["index_q_proj", "index_k_proj"],
            "gate_up_proj": ["gate_proj", "up_proj"],
        }

        def __init__(self, tp_rank: int):
            super().__init__()
            self.config = SimpleNamespace(
                text_config=SimpleNamespace(attention_k_eq_v=False, attention_output_gate=False)
            )
            self.model = torch.nn.Module()
            self.model.embed_tokens = env.VocabParallelEmbedding(
                vocab_unpadded, hidden, tp_rank=tp_rank, tp_size=rollout_tp
            )
            layer0 = torch.nn.Module()
            layer0.self_attn = torch.nn.Module()
            layer0.self_attn.qkv_proj = env.QKVParallelLinear(
                hidden, qk_dim, heads, groups, tp_rank=tp_rank, tp_size=rollout_tp
            )
            layer0.self_attn.o_proj = env.RowParallelLinear(
                hidden, heads * qk_dim, tp_rank=tp_rank, tp_size=rollout_tp
            )
            layer0.mlp = torch.nn.Module()
            layer0.mlp.shared_experts = torch.nn.Module()
            layer0.mlp.shared_experts.gate_up_proj = env.MergedColumnParallelLinear(
                hidden, [inter, inter], tp_rank=tp_rank, tp_size=rollout_tp
            )
            layer0.mlp.shared_experts.down_proj = env.RowParallelLinear(
                hidden, inter, tp_rank=tp_rank, tp_size=rollout_tp
            )
            layer0.mlp.experts = env.FusedMoE(
                num_experts, hidden, inter, ep_rank=tp_rank, ep_size=rollout_tp, layer_id=0
            )
            self.model.layers = torch.nn.ModuleList([layer0])
            self.lm_head = env.ParallelLMHead(vocab_unpadded, hidden, tp_rank=tp_rank, tp_size=rollout_tp)

    rollout_models = {r: _TruncatedVLMReceiver(r) for r in range(rollout_tp)}
    rollout_eps = [
        EndpointIdentity(rank=r, hostname="n1", boot_id="b1", local_rank=r, tp_rank=r) for r in range(rollout_tp)
    ]
    rollout_replies = [
        {
            "rollout_rank": r,
            "target_regions": loader_mod.describe_target_regions(rollout_models[r], r, candidate_specs),
        }
        for r in range(rollout_tp)
    ]
    target_regions = deserialize_target_regions(rollout_replies)
    schedule = build_slot_schedule(
        actor_eps,
        rollout_eps,
        source_regions,
        target_regions,
        slot_bytes=64 * 1024,
        all_logical_params=sorted(candidate_specs.keys()),
    )
    # 100% of candidate logical params (embed, lm_head, q/k/v, o, shared gate/up/down, 8x3 experts = 33) must go direct!
    assert schedule.fallback_logical_params == frozenset()
    assert len(schedule.direct_logical_params) == 33

    dst_tensors_by_rank = {r: {k: p.detach() for k, p in m.named_parameters()} for r, m in rollout_models.items()}
    execute_schedule_cpu_sim(schedule.slots_by_src, source_tensors_by_rank, dst_tensors_by_rank, slot_bytes=64 * 1024)

    # Bit-exact verification on every single Rollout TP/EP rank!
    for r, m in rollout_models.items():
        assert torch.equal(m.model.embed_tokens.weight.detach(), gold_embed.chunk(rollout_tp, dim=0)[r])
        assert torch.equal(m.lm_head.weight.detach(), gold_lm_head.chunk(rollout_tp, dim=0)[r])
        # Replicated KV: num_kv_head_replicas = 8 // 4 = 2 -> rank r gets KV group r // 2
        q_exp = gold_q.chunk(rollout_tp, dim=0)[r]
        k_exp = gold_k.chunk(groups, dim=0)[r // 2]
        v_exp = gold_v.chunk(groups, dim=0)[r // 2]
        assert torch.equal(
            m.model.layers[0].self_attn.qkv_proj.weight.detach(), torch.cat([q_exp, k_exp, v_exp], dim=0)
        )
        assert torch.equal(m.model.layers[0].self_attn.o_proj.weight.detach(), gold_o.chunk(rollout_tp, dim=1)[r])
        sh_exp = torch.cat([gold_sh_gate.chunk(rollout_tp, dim=0)[r], gold_sh_up.chunk(rollout_tp, dim=0)[r]], dim=0)
        assert torch.equal(m.model.layers[0].mlp.shared_experts.gate_up_proj.weight.detach(), sh_exp)
        assert torch.equal(
            m.model.layers[0].mlp.shared_experts.down_proj.weight.detach(), gold_sh_down.chunk(rollout_tp, dim=1)[r]
        )
        assert torch.equal(
            m.model.layers[0].mlp.experts.w13_weight.detach()[0], torch.cat([gold_exp_w1[r], gold_exp_w3[r]], dim=0)
        )
        assert torch.equal(m.model.layers[0].mlp.experts.w2_weight.detach()[0], gold_exp_w2[r])

    # Negative guards on target_parameter
    m0 = rollout_models[0]
    assert target_parameter(m0, "language_model.model.layers.0.self_attn.index_q_proj.weight") is None
    assert target_parameter(m0, "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight") is None
    m0.config.text_config.attention_k_eq_v = True
    assert target_parameter(m0, "language_model.model.layers.0.self_attn.q_proj.weight") is None
    m0.config.text_config.attention_k_eq_v = False
    m0.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj", "gate_proj"]}
    assert target_parameter(m0, "language_model.model.layers.0.self_attn.q_proj.weight") is None


def test_asymmetric_v_head_dim_qkv_end_to_end(monkeypatch) -> None:
    """Asymmetric v_head_dim != kv_channels QKVMapping subclass end-to-end bit-
    exact verification across both TP4 -> TP4 and TP4 -> TP2."""
    from relax.backends.megatron.weight_update.tp_shard_source import local_tp_regions
    from relax.backends.sglang import shard_p2p_loader as loader_mod

    env = _install_fake_sglang_and_bridge_modules(monkeypatch)

    class AsymmetricQKVMapping(env.QKVMapping):
        pass

    hidden, heads, groups, qk_dim, v_dim = 32, 16, 4, 12, 8  # mirrors 192 / 128 aspect ratio
    actor_tp = 4
    torch.manual_seed(13)
    gold_q = torch.randn((heads * qk_dim, hidden), dtype=torch.bfloat16)
    gold_k = torch.randn((groups * qk_dim, hidden), dtype=torch.bfloat16)
    gold_v = torch.randn((groups * v_dim, hidden), dtype=torch.bfloat16)
    packed_full = _pack_megatron_qkv(gold_q, gold_k, gold_v, heads=heads, groups=groups, qk_dim=qk_dim, v_dim=v_dim)

    cfg = SimpleNamespace(
        hidden_size=hidden,
        num_attention_heads=heads,
        num_query_groups=groups,
        kv_channels=qk_dim,
        v_head_dim=v_dim,
        attention_output_gate=False,
    )
    hf_names = {
        "q": "model.layers.0.self_attn.q_proj.weight",
        "k": "model.layers.0.self_attn.k_proj.weight",
        "v": "model.layers.0.self_attn.v_proj.weight",
    }

    actor_eps = [EndpointIdentity(rank=r, hostname="n0", boot_id="b0", local_rank=r) for r in range(actor_tp)]
    source_regions: list[SourceRegionSpec] = []
    source_tensors_by_rank: dict[int, dict[str, torch.Tensor]] = {}
    candidate_specs: dict[str, dict[str, object]] = {}
    src_name = "module.decoder.layers.0.self_attention.linear_qkv.weight"
    for r in range(actor_tp):
        shard = packed_full.chunk(actor_tp, dim=0)[r].contiguous()
        shard.partition_dim = 0
        shard.partition_stride = 1
        source_tensors_by_rank[r] = {src_name: shard}
        task = SimpleNamespace(
            mapping=AsymmetricQKVMapping(hf_names, r, actor_tp),
            global_param_name=src_name,
            megatron_module=SimpleNamespace(config=cfg),
        )
        items = local_tp_regions(src_name, shard, task, r, actor_tp)
        # Contiguous Q slice per KV group -> 3 slices (Q, K, V) per rank instead of 6!
        assert len(items) == 3
        for item in items:
            hf = item["hf"]
            candidate_specs.setdefault(hf, {"shape": list(item["global_shape"]), "dtype": item["dtype"]})
            source_regions.append(
                SourceRegionSpec(
                    source_rank=r,
                    source_param=src_name,
                    logical_param=hf,
                    region=TensorRegion.from_descriptor(item, itemsize=item["itemsize"]),
                    dtype=item["dtype"],
                )
            )

    class _AsymReceiver(torch.nn.Module):
        def __init__(self, tp_rank: int, tp_size: int):
            super().__init__()
            self.config = SimpleNamespace(attention_output_gate=False)
            self.model = torch.nn.Module()
            layer0 = torch.nn.Module()
            layer0.self_attn = torch.nn.Module()
            layer0.self_attn.qkv_proj = env.QKVParallelLinear(
                hidden, qk_dim, heads, groups, tp_rank=tp_rank, tp_size=tp_size, v_head_size=v_dim
            )
            self.model.layers = torch.nn.ModuleList([layer0])

    for rollout_tp in (4, 2):
        models = {r: _AsymReceiver(r, rollout_tp) for r in range(rollout_tp)}
        rollout_eps = [
            EndpointIdentity(rank=r, hostname="n1", boot_id="b1", local_rank=r, tp_rank=r) for r in range(rollout_tp)
        ]
        replies = [
            {"rollout_rank": r, "target_regions": loader_mod.describe_target_regions(models[r], r, candidate_specs)}
            for r in range(rollout_tp)
        ]
        schedule = build_slot_schedule(
            actor_eps,
            rollout_eps,
            source_regions,
            deserialize_target_regions(replies),
            slot_bytes=64 * 1024,
            all_logical_params=sorted(candidate_specs.keys()),
        )
        assert schedule.fallback_logical_params == frozenset()
        dst_tensors = {r: {k: p.detach() for k, p in m.named_parameters()} for r, m in models.items()}
        execute_schedule_cpu_sim(schedule.slots_by_src, source_tensors_by_rank, dst_tensors, slot_bytes=64 * 1024)
        for r, m in models.items():
            expected = torch.cat(
                [
                    gold_q.chunk(rollout_tp, dim=0)[r],
                    gold_k.chunk(rollout_tp, dim=0)[r],
                    gold_v.chunk(rollout_tp, dim=0)[r],
                ],
                dim=0,
            )
            assert torch.equal(m.model.layers[0].self_attn.qkv_proj.weight.detach(), expected)

    # Negative guards: symmetric or gated subclass of QKVMapping must stay fallback (not mis-qualified)
    bad_cfg_sym = SimpleNamespace(**{**cfg.__dict__, "v_head_dim": qk_dim})
    bad_task_sym = SimpleNamespace(
        mapping=AsymmetricQKVMapping(hf_names, 0, actor_tp),
        global_param_name=src_name,
        megatron_module=SimpleNamespace(config=bad_cfg_sym),
    )
    with pytest.raises(NotImplementedError):
        local_tp_regions(src_name, source_tensors_by_rank[0][src_name], bad_task_sym, 0, actor_tp)

    bad_cfg_gate = SimpleNamespace(**{**cfg.__dict__, "attention_output_gate": True})
    bad_task_gate = SimpleNamespace(
        mapping=AsymmetricQKVMapping(hf_names, 0, actor_tp),
        global_param_name=src_name,
        megatron_module=SimpleNamespace(config=bad_cfg_gate),
    )
    with pytest.raises(NotImplementedError):
        local_tp_regions(src_name, source_tensors_by_rank[0][src_name], bad_task_gate, 0, actor_tp)
    from relax.backends.sglang.tp_shard_adapters import _supports_packed_qkv

    assert (
        _supports_packed_qkv(SimpleNamespace(config=bad_cfg_gate), "model.layers.0.self_attn.qkv_proj.weight") is False
    )


def test_plan_and_bind_parallel_rpc_and_filtered_remote_peers() -> None:
    """Verify plan_and_bind launches init_endpoint and bind_schedule
    concurrently across engines when
    async_rpc_launcher/rpc_waiter/engine_gpu_counts are provided, and passes
    per-dst remote_srcs_by_dst so Rollout ranks connect only to their actual
    remote senders."""
    from relax.backends.sglang.shard_p2p_loader import _handle_bind_schedule, _ShardP2PReceiverState, decode_command
    from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import ColocateShardP2PDriver
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import StagingPool

    driver = ColocateShardP2PDriver(rank=0, local_rank=0, world_size=1, gloo_group=None, device=torch.device("cpu"))
    src_regions = [
        SourceRegionSpec(
            source_rank=0,
            source_param="w",
            logical_param="w",
            region=TensorRegion(MatrixShard((0, 0), (4, 4)), 4, 2, 0),
            dtype="torch.bfloat16",
        )
    ]
    events: list[str] = []
    bind_cmds: list[dict] = []

    def async_launcher(engine_idx: int, payload: list[tuple[str, torch.Tensor]]) -> tuple[int, dict]:
        cmd = decode_command(payload)
        events.append(f"launch:{cmd['op']}:{engine_idx}")
        if cmd["op"] == "bind_schedule":
            bind_cmds.append(cmd)
        return (engine_idx, cmd)

    def waiter(futures: list[tuple[int, dict]]) -> list[dict]:
        out = []
        for engine_idx, cmd in futures:
            events.append(f"wait:{cmd['op']}:{engine_idx}")
            if cmd["op"] == "init_endpoint":
                base = cmd["base_rollout_rank"]
                replies = [
                    {
                        "rollout_rank": base,
                        "replica_id": cmd["replica_id"],
                        "tp_rank": 0,
                        "pp_rank": 0,
                        "identity": {
                            "hostname": f"remote-host-{engine_idx}",
                            "boot_id": f"b{engine_idx}",
                            "device_index": 0,
                        },
                        "endpoint": {"agent_metadata": "", "rx_ptrs": [], "device_index": 0},
                        "target_regions": [
                            {
                                "target_rank": base,
                                "param": "w",
                                "hf": "w",
                                "offset": [0, 0],
                                "shape": [4, 4],
                                "stride": 4,
                                "itemsize": 2,
                                "storage_offset": 0,
                                "dtype": "torch.bfloat16",
                                "nbytes": 32,
                            }
                        ],
                    }
                ]
                out.append({"success": True, "message": json.dumps({"op": "init_endpoint", "replies": replies})})
            else:
                out.append({"success": True, "message": json.dumps({"op": "bind_schedule", "replies": []})})
        return out

    sched = driver.plan_and_bind(
        rollout_engines=[0, 1],
        source_regions=src_regions,
        all_logical_params=["w"],
        rpc_caller=lambda *_a: (_ for _ in ()).throw(AssertionError("should use async path")),
        candidate_specs={"w": {"shape": [4, 4], "dtype": "torch.bfloat16"}},
        async_rpc_launcher=async_launcher,
        rpc_waiter=waiter,
        engine_gpu_counts=[1, 1],
    )
    assert sched.direct_logical_params == frozenset({"w"})
    # Both engines must launch before either is awaited for BOTH init_endpoint and bind_schedule
    assert events[:4] == [
        "launch:init_endpoint:0",
        "launch:init_endpoint:1",
        "wait:init_endpoint:0",
        "wait:init_endpoint:1",
    ]
    assert events[4:8] == [
        "launch:bind_schedule:0",
        "launch:bind_schedule:1",
        "wait:bind_schedule:0",
        "wait:bind_schedule:1",
    ]
    assert len(bind_cmds) == 2
    assert bind_cmds[0]["remote_srcs_by_dst"] == {"0": [0]}
    assert bind_cmds[1]["remote_srcs_by_dst"] == {"1": [0]}

    # Receiver-side filtering: remote_srcs_by_dst limits connect_peer to needed actors only
    import base64

    class _FakeAgent:
        def __init__(self) -> None:
            self.added: list[bytes] = []

        def add_remote_agent(self, raw: bytes) -> str:
            self.added.append(raw)
            return raw.decode("utf-8")

        def remove_remote_agent(self, _name: str) -> None:
            pass

        def release_xfer_handle(self, _hdl) -> None:
            pass

        def deregister_memory(self, _reg) -> None:
            pass

    agent = _FakeAgent()
    pool = StagingPool(torch.device("cpu"), slot_bytes=1024)
    pool.agent = agent
    model = torch.nn.Linear(2, 2)
    model._relax_shard_p2p_state = _ShardP2PReceiverState(
        pool=pool, rollout_rank=5, tp_rank=0, pp_rank=0, replica_id=0, identity={}, needs_native_refresh=False
    )
    _handle_bind_schedule(
        model,
        {
            "actor_endpoints": {
                "0": {"agent_metadata": base64.b64encode(b"a0").decode(), "rx_ptrs": [], "device_index": 0},
                "1": {"agent_metadata": base64.b64encode(b"a1").decode(), "rx_ptrs": [], "device_index": 1},
            },
            "remote_srcs_by_dst": {"5": [1]},
            "slots_by_dst": {},
        },
        0,
    )
    assert agent.added == [b"a1"]
    pool.close()
    driver.close()


def test_plan_and_bind_drains_launched_futures_on_partial_launch_failure() -> None:
    """Partial launch failures in parallel init_endpoint / bind_schedule must
    drain already-launched engine futures before raising."""
    from relax.backends.sglang.shard_p2p_loader import decode_command
    from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import ColocateShardP2PDriver

    src_regions = [
        SourceRegionSpec(
            source_rank=0,
            source_param="m.w",
            logical_param="w",
            region=TensorRegion(MatrixShard((0, 0), (4, 4)), 4, 2, 0),
            dtype="torch.bfloat16",
        )
    ]

    # Case 1: init_endpoint fails while launching engine 1 -> engine 0 future must be drained.
    drained_init: list[int] = []
    driver1 = ColocateShardP2PDriver(
        rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=4096, device=torch.device("cpu")
    )

    def fail_second_init(engine_idx: int, _payload):
        if engine_idx == 1:
            raise RuntimeError("init launch boom")
        return engine_idx

    def wait_init(futures: list[int]) -> list[dict]:
        drained_init.extend(futures)
        return [{"success": True, "message": json.dumps({"op": "init_endpoint", "replies": []})} for _ in futures]

    with pytest.raises(RuntimeError, match="init launch boom"):
        driver1.plan_and_bind(
            rollout_engines=[0, 1],
            source_regions=src_regions,
            all_logical_params=["w"],
            rpc_caller=lambda *_a: (_ for _ in ()).throw(AssertionError("should use async path")),
            candidate_specs={"w": {"shape": [4, 4], "dtype": "torch.bfloat16"}},
            async_rpc_launcher=fail_second_init,
            rpc_waiter=wait_init,
            engine_gpu_counts=[1, 1],
        )
    assert drained_init == [0]
    driver1.close()

    # Case 2: bind_schedule fails while launching engine 1 -> engine 0 bind future must be drained.
    drained_bind: list[int] = []
    driver2 = ColocateShardP2PDriver(
        rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=4096, device=torch.device("cpu")
    )

    def fail_second_bind(engine_idx: int, payload):
        cmd = decode_command(payload)
        if cmd["op"] == "bind_schedule" and engine_idx == 1:
            raise RuntimeError("bind launch boom")
        return (engine_idx, cmd)

    def wait_bind(futures: list[tuple[int, dict]]) -> list[dict]:
        out = []
        for engine_idx, cmd in futures:
            if cmd["op"] == "init_endpoint":
                base = cmd["base_rollout_rank"]
                replies = [
                    {
                        "rollout_rank": base,
                        "replica_id": cmd["replica_id"],
                        "tp_rank": 0,
                        "pp_rank": 0,
                        "identity": {"hostname": f"h{engine_idx}", "boot_id": "b", "device_index": 0},
                        "endpoint": {"agent_metadata": "", "rx_ptrs": [], "device_index": 0},
                        "target_regions": [],
                    }
                ]
                out.append({"success": True, "message": json.dumps({"op": "init_endpoint", "replies": replies})})
            else:
                drained_bind.append(engine_idx)
                out.append({"success": True, "message": json.dumps({"op": "bind_schedule", "replies": []})})
        return out

    with pytest.raises(RuntimeError, match="bind launch boom"):
        driver2.plan_and_bind(
            rollout_engines=[0, 1],
            source_regions=src_regions,
            all_logical_params=["w"],
            rpc_caller=lambda *_a: (_ for _ in ()).throw(AssertionError("should use async path")),
            candidate_specs={"w": {"shape": [4, 4], "dtype": "torch.bfloat16"}},
            async_rpc_launcher=fail_second_bind,
            rpc_waiter=wait_bind,
            engine_gpu_counts=[1, 1],
        )
    assert drained_bind == [0]
    driver2.close()


@pytest.mark.parametrize("keep_train_pgs", [False, True])
def test_consistency_audit_releases_non_fallback_pgs_before_plan_and_bind(monkeypatch, keep_train_pgs: bool) -> None:
    """v=1 consistency audit runs native baseline and releases non-fallback PGs
    before plan_and_bind() allocates NIXL/staging buffers, while honoring
    keep_train_process_groups."""
    pytest.importorskip("megatron.core", reason="tensor weight updates require Megatron Core", exc_type=ImportError)
    pytest.importorskip(
        "sglang.srt.utils", reason="tensor weight updates require SGLang serialization", exc_type=ImportError
    )
    from relax.backends.megatron.weight_update import update_weight_from_tensor as uwt
    from relax.backends.sglang.shard_p2p_loader import decode_command
    from relax.distributed.checkpoint_service.backends.shard_p2p import colocate_driver as cd
    from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source as us

    events: list[str] = []

    class _FakeRef:
        def __init__(self, value):
            self.value = value

    class _FakeEngine:
        class _Remote:
            def __init__(self, fn):
                self._fn = fn

            def remote(self, *args, **kwargs):
                return _FakeRef(self._fn(*args, **kwargs))

        def __init__(self) -> None:
            self.pause_generation = self._Remote(lambda: {"success": True})
            self.flush_cache = self._Remote(lambda: {"success": True})
            self.begin_weight_update = self._Remote(lambda: {"success": True})
            self.end_weight_update = self._Remote(lambda: {"success": True})
            self.update_weight_version = self._Remote(lambda **_kw: {"success": True})
            self.continue_generation = self._Remote(lambda: {"success": True})
            self.update_weights_from_tensor = self._Remote(self._rpc)

        def _rpc(self, serialized_named_tensors, load_format=None, flush_cache=False):
            payload = uwt.MultiprocessingSerializer.deserialize(serialized_named_tensors[0])
            cmd = decode_command(payload)
            op = cmd["op"]
            events.append(f"rpc:{op}")
            if op == "fingerprints":
                replies = [{"tp_rank": 0, "fingerprints": {"w": [4, 1, 2, 3, 0]}}]
            else:
                replies = [{"tp_rank": 0, "zeroed": 1}]
            return {"success": True, "message": json.dumps({"op": op, "replies": replies})}

    class _FakeSource:
        def __init__(self, *_a, **_kw) -> None:
            pass

        @staticmethod
        def _parallel_coords(global_rank: int | None = None):
            events.append(f"capture_coords:r={global_rank}")
            return (0, 0, 0, 0, 1, 0, 1, 0)

        def collect_local_sources(self, _rank, _weights, *, parallel_coords=None):
            events.append(f"collect_sources:coords={parallel_coords is not None}")
            return [], {}, {"w": {"shape": [2, 2], "dtype": "torch.bfloat16"}}, {}

        def finalize_fallback_plan(self, **kw):
            events.append(f"finalize_fallback:coords={kw.get('parallel_coords') is not None}")
            return set(), 0

        def iter_fallback_hf_chunks(self, *_a, **_kw):
            events.append("fallback_iter")
            return iter([])

    class _FakeDriver:
        def __init__(self, **_kw) -> None:
            pass

        def plan_and_bind(self, **_kw):
            events.append("plan_and_bind")
            return SimpleNamespace(
                topology_fingerprint="0123456789ab",
                direct_logical_params=frozenset({"w"}),
                total_local_bytes=0,
                total_remote_bytes=0,
            )

        def sync_direct_weights(self, *, verify: bool = False, **_kw):
            events.append(f"sync_direct:verify={verify}")

        def close(self) -> None:
            pass

    monkeypatch.setattr(uwt.ray, "get", lambda ref: [r.value for r in ref] if isinstance(ref, list) else ref.value)
    monkeypatch.setattr(uwt, "get_gloo_group", lambda: None)
    monkeypatch.setattr(uwt, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(uwt.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(uwt.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(uwt.dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(uwt.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(
        uwt,
        "raise_if_any_rank_failed",
        lambda err, *_a, **_kw: (_ for _ in ()).throw(RuntimeError(err)) if err else None,
    )
    monkeypatch.setattr(
        uwt,
        "destroy_process_groups",
        lambda defer_delay=False: events.append(f"destroy_pgs:defer={defer_delay}"),
    )
    monkeypatch.setattr(uwt.mpu, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(cd, "ColocateShardP2PDriver", _FakeDriver)
    monkeypatch.setattr(us, "UnifiedMegatronSource", _FakeSource)

    updater = uwt.UpdateWeightFromTensor.__new__(uwt.UpdateWeightFromTensor)
    updater.args = SimpleNamespace(
        colocate=True,
        hybrid=False,
        inference_recovery=False,
        offload_train=True,
        keep_train_process_groups=keep_train_pgs,
        rollout_num_gpus_per_engine=1,
        update_weight_buffer_size=128 * 1024 * 1024,
        shard_p2p_staging_buffer_size=128,
        check_shard_p2p_weight_consistency=True,
    )
    updater.weight_version = 0
    updater.rollout_engines = [_FakeEngine()]
    updater._colocate_gpu_counts = (1,)
    updater._shard_p2p_driver = None
    updater._shard_p2p_source = None
    updater._shard_p2p_bound_engines = None
    updater._shard_p2p_sync_seq = 0
    updater._shard_p2p_parallel_coords = None
    updater._route_experts = False
    updater.weights_getter = lambda: {}
    updater._hf_weight_iterator = SimpleNamespace(
        param_filter=SimpleNamespace(begin=lambda *_a: None, complete=lambda *_a: None),
        get_hf_weight_chunks=lambda _w: events.append("native_chunks") or iter([]),
    )
    updater._send_hf_chunk_stream = lambda it: list(it)
    updater._retain_shard_p2p_fallback_groups = lambda: events.append("retain_fallback_pgs")

    updater._update_weights_shard_p2p()

    expected_pre = [
        "capture_coords:r=0",
        "rpc:zero_params",
        "native_chunks",
        "rpc:fingerprints",
        "retain_fallback_pgs",
    ]
    if not keep_train_pgs:
        expected_pre.append("destroy_pgs:defer=True")
    expected_post = [
        "collect_sources:coords=True",
        "plan_and_bind",
        "finalize_fallback:coords=True",
        "sync_direct:verify=True",
        "rpc:zero_params",
        "sync_direct:verify=False",
        "fallback_iter",
        "rpc:fingerprints",
    ]
    assert events == expected_pre + expected_post


def test_create_nixl_agent_uses_scoped_ucx_engine_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_nixl_agent configures UCX locally via engine_config (excluding
    rc_gda) without mutating process-wide UCX_* environment variables."""
    import os
    import sys
    import types

    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import (
        _UCX_ENGINE_CONFIG,
        create_nixl_agent,
    )

    for key in ("UCX_RCACHE_ENABLE", "UCX_CUDA_IPC_CACHE", "UCX_TLS"):
        monkeypatch.delenv(key, raising=False)

    created: list[dict[str, object]] = []
    available_plugins = ["UCX", "POSIX"]

    class _FakeSyncMode:
        NIXL_THREAD_SYNC_STRICT = "STRICT"

    class _FakeAgent:
        def __init__(self, name: str, cfg: dict[str, object]) -> None:
            self.name = name
            self.cfg = cfg
            self.backends: list[tuple[str, dict[str, str]]] = []
            created.append({"name": name, "cfg": cfg, "agent": self})

        def get_plugin_list(self) -> list[str]:
            return list(available_plugins)

        def create_backend(self, name: str, params: dict[str, str]) -> None:
            self.backends.append((name, dict(params)))

    fake_api = types.ModuleType("nixl._api")
    fake_api.nixl_agent = _FakeAgent
    fake_api.nixl_agent_config = lambda **kw: kw
    fake_api.nixl_thread_sync_t = _FakeSyncMode
    fake_pkg = types.ModuleType("nixl")
    fake_pkg._api = fake_api
    monkeypatch.setitem(sys.modules, "nixl", fake_pkg)
    monkeypatch.setitem(sys.modules, "nixl._api", fake_api)

    agent = create_nixl_agent("actor-sp2p-r0")
    assert len(created) == 1
    assert created[0]["name"].startswith("actor-sp2p-r0-")
    assert created[0]["cfg"] == {"backends": [], "sync_mode": "STRICT"}
    assert agent.backends == [("UCX", {"engine_config": _UCX_ENGINE_CONFIG})]
    assert dict(entry.split("=", 1) for entry in _UCX_ENGINE_CONFIG.split(",")) == {
        "RCACHE_ENABLE": "n",
        "CUDA_IPC_CACHE": "n",
        "TLS": "^rc_gda",
    }
    for key in ("UCX_RCACHE_ENABLE", "UCX_CUDA_IPC_CACHE", "UCX_TLS"):
        assert key not in os.environ

    # Missing UCX plugin raises before create_backend is called
    available_plugins[:] = ["POSIX"]
    with pytest.raises(RuntimeError, match="NIXL UCX backend is required"):
        create_nixl_agent("actor-sp2p-r1")
    assert created[1]["agent"].backends == []


def test_parallel_coords_survives_destroyed_reloadable_process_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    """_parallel_coords resolves topology coordinates from group_info['ranks']
    when ReloadableProcessGroup instances have already released their inner
    NCCL communicators (group is None)."""
    import sys
    import types

    from relax.distributed.checkpoint_service.backends.shard_p2p.unified_source import UnifiedMegatronSource

    class _DestroyedReloadablePG:
        def __init__(self, ranks: list[int]) -> None:
            self.group = None
            self.group_info = {"ranks": ranks}

        def rank(self) -> int:
            raise AttributeError("'NoneType' object has no attribute 'rank'")

        def size(self) -> int:
            raise AttributeError("'NoneType' object has no attribute 'size'")

    # Rank 39 in (PP=7, TP=8, CP=4, EP=32, ETP=1, EDP=1): pp=1, ep=7, dp_cp=0, tp=7, etp=0, edp=0
    pp_pg = _DestroyedReloadablePG([7, 39, 71, 103, 135, 167, 199])
    ep_pg = _DestroyedReloadablePG(list(range(32, 64)))
    dp_cp_pg = _DestroyedReloadablePG([39, 47, 55, 63])
    tp_pg = _DestroyedReloadablePG(list(range(32, 40)))
    etp_pg = _DestroyedReloadablePG([39])
    edp_pg = _DestroyedReloadablePG([39])

    fake_mpu = types.ModuleType("megatron.core.mpu")
    fake_mpu.get_pipeline_model_parallel_group = lambda: pp_pg
    fake_mpu.get_pipeline_model_parallel_rank = pp_pg.rank
    fake_mpu.get_expert_model_parallel_group = lambda: ep_pg
    fake_mpu.get_expert_model_parallel_rank = ep_pg.rank
    fake_mpu.get_data_parallel_group = lambda with_context_parallel=False: dp_cp_pg
    fake_mpu.get_data_parallel_rank = lambda with_context_parallel=False: dp_cp_pg.rank()
    fake_mpu.get_tensor_model_parallel_group = lambda: tp_pg
    fake_mpu.get_tensor_model_parallel_rank = tp_pg.rank
    fake_mpu.get_tensor_model_parallel_world_size = tp_pg.size
    fake_mpu.get_expert_tensor_parallel_group = lambda: etp_pg
    fake_mpu.get_expert_tensor_parallel_rank = etp_pg.rank
    fake_mpu.get_expert_tensor_parallel_world_size = etp_pg.size
    fake_mpu.get_expert_data_parallel_group = lambda: edp_pg
    fake_mpu.get_expert_data_parallel_rank = edp_pg.rank

    fake_megatron = types.ModuleType("megatron")
    fake_mcore = types.ModuleType("megatron.core")
    fake_mcore.mpu = fake_mpu
    fake_megatron.core = fake_mcore
    monkeypatch.setitem(sys.modules, "megatron", fake_megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_mcore)
    monkeypatch.setitem(sys.modules, "megatron.core.mpu", fake_mpu)

    coords = UnifiedMegatronSource._parallel_coords(global_rank=39)
    assert coords == (1, 7, 0, 7, 8, 0, 1, 0)
