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
