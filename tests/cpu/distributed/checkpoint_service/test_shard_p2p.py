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
    deserialize_target_regions,
    encode_command,
    install_reply_forwarder,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import (
    ColocateShardP2PDriver,
    ShardP2PDriver,
)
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
        encode_command(
            "bind_schedule", {"topology_fingerprint": "fp-abc", "slots_bin_by_dst": {"0": ""}, "param_table": []}
        )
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
    assert ColocateShardP2PDriver is ShardP2PDriver
    driver = ShardP2PDriver(
        rank=0,
        local_rank=0,
        world_size=1,
        gloo_group=None,
        slot_bytes=4096,
        device=torch.device("cpu"),
    )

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
    driver.close()


def test_tensor_backuper_packs_cpu_snapshots_contiguously(monkeypatch) -> None:
    from relax.utils.training import tensor_backuper

    monkeypatch.setattr(tensor_backuper, "_PIN_MEMORY", False)
    t1 = torch.arange(16, dtype=torch.bfloat16).view(4, 4)
    t2 = torch.arange(32, dtype=torch.bfloat16).view(4, 8)
    t3 = torch.arange(8, dtype=torch.float32)

    # 1. Default path (pack_host_snapshots=False) keeps per-tensor allocations unchanged.
    default_alloc = {
        name: snap for name, _, snap in _allocate_snapshots([("a", t1), ("b", t2), ("c", t3)], on_device=False)
    }
    assert default_alloc["a"].untyped_storage().data_ptr() != default_alloc["b"].untyped_storage().data_ptr()
    assert default_alloc["a"].untyped_storage().nbytes() == 16 * 2
    assert default_alloc["b"].untyped_storage().nbytes() == 32 * 2

    # 2. Opt-in packed host snapshots pack same-dtype tensors into bounded slabs.
    allocated = {
        name: snap
        for name, _, snap in _allocate_snapshots(
            [("a", t1), ("b", t2), ("c", t3)], on_device=False, pack_host_snapshots=True
        )
    }
    assert allocated["a"].device.type == "cpu"
    assert allocated["b"].device.type == "cpu"
    assert allocated["a"].shape == (4, 4)
    assert allocated["b"].shape == (4, 8)
    assert allocated["a"].untyped_storage().data_ptr() == allocated["b"].untyped_storage().data_ptr()
    assert allocated["a"].untyped_storage().nbytes() == (16 + 32) * 2
    assert allocated["c"].dtype == torch.float32
    assert allocated["c"].untyped_storage().nbytes() == 8 * 4

    # 3. Slab byte cap splits large snapshots and keeps oversized single tensors standalone.
    big = torch.arange(64, dtype=torch.bfloat16).view(8, 8)  # 128 B > 96 B cap
    slabbed = {
        name: snap
        for name, _, snap in _allocate_snapshots(
            [("a", t1), ("big", big), ("b", t2)],
            on_device=False,
            pack_host_snapshots=True,
            host_pack_slab_bytes=96,
        )
    }
    assert slabbed["big"].untyped_storage().nbytes() == 128
    assert slabbed["a"].untyped_storage().data_ptr() == slabbed["b"].untyped_storage().data_ptr()
    assert slabbed["a"].untyped_storage().nbytes() == 96
    assert slabbed["big"].untyped_storage().data_ptr() != slabbed["a"].untyped_storage().data_ptr()

    # 4. Two slabs are created when tensors exceed slab cap together.
    split = {
        name: snap
        for name, _, snap in _allocate_snapshots(
            [("a", t1), ("b", t2)],
            on_device=False,
            pack_host_snapshots=True,
            host_pack_slab_bytes=72,
        )
    }
    assert split["a"].untyped_storage().data_ptr() != split["b"].untyped_storage().data_ptr()
    assert split["a"].untyped_storage().nbytes() == 32
    assert split["b"].untyped_storage().nbytes() == 64

    # 5. TensorBackuper.create packs only tags in pack_host_tags (empty by default).
    import sys
    import types

    monkeypatch.setattr(tensor_backuper, "_NON_BLOCKING", False)
    monkeypatch.setattr(tensor_backuper, "device_module", torch.cpu)
    if "megatron.core.tensor_parallel" not in sys.modules:
        meg = types.ModuleType("megatron")
        meg_core = types.ModuleType("megatron.core")
        meg_tp = types.ModuleType("megatron.core.tensor_parallel")
        meg_tp.copy_tensor_model_parallel_attributes = lambda *_a, **_k: None
        meg_tp.set_defaults_if_not_set_tensor_model_parallel_attributes = lambda *_a, **_k: None
        monkeypatch.setitem(sys.modules, "megatron", meg)
        monkeypatch.setitem(sys.modules, "megatron.core", meg_core)
        monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel", meg_tp)

    src_fn = lambda: [("a", t1), ("b", t2)]
    unpacked_bk = tensor_backuper.TensorBackuper.create(src_fn, single_tag=None)
    unpacked_bk.backup("actor")
    assert unpacked_bk.get("actor")["a"].untyped_storage().data_ptr() != (
        unpacked_bk.get("actor")["b"].untyped_storage().data_ptr()
    )

    actor_packed_bk = tensor_backuper.TensorBackuper.create(src_fn, single_tag=None, pack_host_tags=("actor",))
    actor_packed_bk.backup("actor")
    actor_packed_bk.backup("ref")
    assert actor_packed_bk.get("actor")["a"].untyped_storage().data_ptr() == (
        actor_packed_bk.get("actor")["b"].untyped_storage().data_ptr()
    )
    assert actor_packed_bk.get("ref")["a"].untyped_storage().data_ptr() != (
        actor_packed_bk.get("ref")["b"].untyped_storage().data_ptr()
    )


def test_shard_p2p_admission_checks_cuda_device() -> None:
    from relax.distributed.checkpoint_service.backends.shard_p2p.common import shard_p2p_admission_reason
    from relax.utils.device import AcceleratorType

    base = SimpleNamespace(
        use_shard_p2p_weight_sync=True,
        train_backend="megatron",
        colocate=True,
        rollout_external=False,
        megatron_to_hf_mode="bridge",
        use_megatron_fsdp=False,
        sglang_speculative_algorithm=None,
        enable_mtp_training=False,
    )
    assert shard_p2p_admission_reason(base, accelerator_type=AcceleratorType.CUDA) is None
    for non_cuda in (AcceleratorType.NPU, AcceleratorType.ROCM, AcceleratorType.KLX, AcceleratorType.CPU):
        reason = shard_p2p_admission_reason(base, accelerator_type=non_cuda)
        assert reason is not None and "non-CUDA" in reason
    dp_attn = SimpleNamespace(**{**base.__dict__, "sglang_enable_dp_attention": True})
    assert shard_p2p_admission_reason(dp_attn, accelerator_type=AcceleratorType.CUDA) is None
    off = SimpleNamespace(**{**base.__dict__, "use_shard_p2p_weight_sync": False})
    assert shard_p2p_admission_reason(off, accelerator_type=AcceleratorType.CUDA) == "disabled"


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
            pack_host_snapshots=True,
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


@pytest.mark.parametrize("projection", ["gate_up_proj", "down_proj"])
def test_stacked_experts_shard_p2p_ep_to_tp(projection, monkeypatch):
    from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source as source

    monkeypatch.setattr(source, "_normalize_global_name", lambda name: name.removeprefix("module."))
    base = "model.layers.21.mlp.experts"
    hf = f"{base}.{projection}"
    name = f"module.stage.{hf}"
    mapping = SimpleNamespace(hf_param=hf, stacked_expert_shards=8)
    bridge = SimpleNamespace(init_tasks=lambda: None, _lookup_task=lambda key: (key, SimpleNamespace(mapping=mapping)))
    args = SimpleNamespace(num_experts=16, expert_model_parallel_size=8)
    gate_up = projection == "gate_up_proj"
    rows, cols = (32, 24) if gate_up else (24, 16)
    full = torch.randn(16, rows, cols, dtype=torch.bfloat16)

    def collect(rank, value, etp=1):
        return source.collect_direct_local_sources(
            rank,
            [(name, value)],
            args=args,
            bridge_converter=bridge,
            parallel_coords=(1, rank, 0, 0, 1, 0, etp, 0),
        )

    seen = set()
    for rank, shard in enumerate(full.chunk(8)):
        # Model a view in a larger pinned snapshot. Offsets start at the view.
        packed = torch.empty(shard.numel() + 32, dtype=shard.dtype)[32:].view_as(shard)
        packed.copy_(shard)
        regions, m2l, specs, tensors = collect(rank, packed)
        assert len(regions) == (4 if gate_up else 2)
        assert m2l[name] == set(specs)
        assert tensors[name].data_ptr() == packed.data_ptr()
        for item in regions:
            assert item.logical_param not in seen
            seen.add(item.logical_param)
            expert, key, _ = item.logical_param.removeprefix(base + ".").split(".")
            expected = full[int(expert)]
            if gate_up:
                expected = expected.chunk(2)[{"gate_proj": 0, "up_proj": 1}[key]]
            else:
                assert key == "down_proj"
            r = item.region
            view = packed.as_strided(r.shard.shape, (r.row_stride, 1), packed.storage_offset() + r.storage_offset)
            for a, b in zip(view.chunk(8, int(not gate_up)), expected.chunk(8, int(not gate_up)), strict=True):
                assert torch.equal(a, b)
    assert len(seen) == (32 if gate_up else 16)
    for invalid in [packed.float(), packed.transpose(1, 2), packed[:1]]:
        assert not collect(0, invalid)[0]
    assert not collect(0, packed, etp=2)[0]
    mapping.stacked_expert_shards = 4
    with pytest.raises(ValueError, match="expects 4 EP shards"):
        collect(0, packed)
    mapping.stacked_expert_shards = None
    assert not collect(0, packed)[0]


@pytest.mark.parametrize("backend", ["flashinfer_trtllm", "flashinfer_cutlass", "triton"])
def test_shard_p2p_bf16_expert_targets_match_native_loader(backend: str) -> None:
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.runtime_context import get_context, get_flags, get_parallel

    from relax.backends.sglang.shard_p2p_loader import describe_target_regions_with_rejections

    with (
        get_context().override_server_args(device="cpu"),
        get_parallel().override(moe_ep_rank=0, moe_tp_rank=0),
        get_flags().moe.override(runner_backend=MoeRunnerBackend(backend)),
    ):
        model = torch.nn.Module()
        model.mlp = torch.nn.Module()
        model.mlp.experts = FusedMoE(
            num_experts=2, hidden_size=128, intermediate_size=128, layer_id=0, top_k=1, params_dtype=torch.bfloat16
        )
        assert model.mlp.experts.runner_backend == MoeRunnerBackend(backend)
        weight = model.mlp.experts.w13_weight
        # Enter through weight_loader so TRT-LLM's shard remapping runs before the row copy.
        gate = torch.ones((128, 128), dtype=torch.bfloat16)
        up = -gate
        weight.weight_loader(weight, gate, "mlp.experts.w13_weight", "w1", 1)
        weight.weight_loader(weight, up, "mlp.experts.w13_weight", "w3", 1)
        sources = {"mlp.experts.1.gate_proj.weight": gate, "mlp.experts.1.up_proj.weight": up}
        specs = {key: {"shape": list(t.shape), "dtype": str(t.dtype)} for key, t in sources.items()}
        regions, rejected = describe_target_regions_with_rejections(model, 0, specs)
        assert not rejected
        assert {r["hf"] for r in regions} == sources.keys()
        for region in regions:
            target = weight.as_strided(region["shape"], (region["stride"], 1), region["storage_offset"])
            torch.testing.assert_close(target, sources[region["hf"]], atol=0, rtol=0)


@pytest.mark.parametrize("rank", [0, 5, 6, 7])
def test_trtllm_padded_bf16_targets_use_native_tp_stride(rank):
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.runtime_context import get_context, get_flags, get_parallel

    from relax.backends.sglang.shard_p2p_loader import describe_target_regions_with_rejections

    with (
        get_context().override_server_args(device="cpu"),
        get_parallel().override(moe_ep_rank=0, moe_tp_rank=0),
        get_flags().moe.override(runner_backend=MoeRunnerBackend("flashinfer_trtllm")),
    ):
        model = torch.nn.Module()
        model.mlp = torch.nn.Module()
        mod = model.mlp.experts = FusedMoE(
            num_experts=2, hidden_size=128, intermediate_size=256, layer_id=0, top_k=1, params_dtype=torch.bfloat16
        )
        mod.moe_tp_rank, mod.moe_tp_size = rank, 8
        gate = torch.randn((1536, 128), dtype=torch.bfloat16)
        sources = {}
        for shard, proj, value in [("w1", "gate", gate), ("w3", "up", -gate), ("w2", "down", gate.T.contiguous())]:
            key = "w2_weight" if shard == "w2" else "w13_weight"
            weight = getattr(mod, key)
            weight.weight_loader(weight, value, "mlp.experts." + key, shard, 1)
            sources[f"mlp.experts.1.{proj}_proj.weight"] = value
        specs = {key: {"shape": list(t.shape), "dtype": str(t.dtype)} for key, t in sources.items()}
        regions, rejected = describe_target_regions_with_rejections(model, rank, specs)
        assert not rejected
        assert len(regions) == (3 if rank < 6 else 0)
        if rank >= 6:
            assert not mod.w13_weight[1].count_nonzero() and not mod.w2_weight[1].count_nonzero()
        for r in regions:
            weight = model.get_parameter(r["param"])
            target = weight.as_strided(r["shape"], (r["stride"], 1), r["storage_offset"])
            row, col = r["offset"]
            assert torch.equal(target, sources[r["hf"]][row : row + target.size(0), col : col + target.size(1)])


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


def test_unified_source_tp_fallback_under_ep_gt_1_and_fail_loud(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: under TP=2, EP=8, DP=4, non-expert TP fallback params (e.g.
    A_log / conv1d / visual.qkv) share `(pp_r, dp_r)` even though `ep_r` differs
    across TP ranks — must elect exact 2-rank group `(0, 1)` (NOT all 8 ranks!)
    and fail loud if any TP shard is missing."""
    import torch.distributed as dist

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
    simulated_entries = [({}, (r, (0, r, r // 2, r % 2, 2, 0, 1, 0), [info_a_log.name])) for r in range(8)]
    coords_by_rank = {r: coords for _, (r, coords, _) in simulated_entries}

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
        parallel_coords=coords_by_rank[0],
    )
    assert fb_bytes == info_a_log.size * 2
    assert len(src._fallback_plan) == 1
    owners = src._fallback_plan[0].owner_ranks
    assert len(owners) == 2 and len(set(owners)) == 2
    # Elected owners must belong to one complete TP group (same (pp, dp), exact TP ranks [0, 1])
    assert len({(coords_by_rank[r][0], coords_by_rank[r][2]) for r in owners}) == 1
    assert [coords_by_rank[r][3] for r in owners] == [0, 1]

    # Missing tp=1 shard must raise RuntimeError (never silently concatenate partial/wrong shards)
    broken_entries = [({}, (0, (0, 0, 0, 0, 2, 0, 1, 0), [info_a_log.name]))]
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
            parallel_coords=coords_by_rank[0],
        )

    # Restore full 8-rank plan on the elected converter rank and execute the real
    # fallback iterator + production _restore_tp_weight with fixed global-rank -> shard data.
    pytest.importorskip("megatron.core", reason="TP fallback restoration requires Megatron Core", exc_type=ImportError)
    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather)
    exec_rank = owners[0]
    src.finalize_fallback_plan(
        rank=exec_rank,
        world_size=8,
        gloo_group=object(),
        local_megatron_to_logical={},
        direct_logical_params=frozenset(),
        parallel_coords=coords_by_rank[exec_rank],
    )
    assert src._fallback_plan[0].owner_ranks == owners

    from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source as us

    tp0_shard = torch.arange(16, dtype=torch.float32)
    tp1_shard = torch.arange(100, 116, dtype=torch.float32)
    shard_by_global_rank = {r: (tp0_shard if coords_by_rank[r][3] == 0 else tp1_shard) for r in range(8)}
    expected_full = torch.cat([tp0_shard, tp1_shard], dim=0)

    def _fake_gloo_gather(local_pairs, *, rank, world_size, gloo_group):
        if any("\x00" in k for k, _ in local_pairs):
            out = list(local_pairs)
            for peer in owners:
                if peer != rank:
                    out.append((f"{owners.index(peer)}\x00{info_a_log.name}", shard_by_global_rank[peer]))
            return out
        return list(local_pairs)

    monkeypatch.setattr(us, "_gloo_gather_named_tensors", _fake_gloo_gather)
    chunks = list(
        src.iter_fallback_hf_chunks({"v_alog": shard_by_global_rank[exec_rank]}, gloo_group=object(), chunk_bytes=4096)
    )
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
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op=None, group=None: None)

    driver = ColocateShardP2PDriver(
        rank=0, local_rank=0, world_size=2, gloo_group=object(), slot_bytes=1024, device=torch.device("cpu")
    )
    driver.ensure_pool(need_h2d=False, need_tx=False)
    driver.schedule = SimpleNamespace(slots_by_src={}, num_waves=1)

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
    # Sync stage saw the captured error via all_gather_object, and BOTH futures were drained individually.
    assert awaited_futs == ["fut-0", "fut-1"]
    assert len(collected) == 1 and collected[0] is not None and "receiver exploded" in collected[0]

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


def test_asymmetric_qkv_source_and_vlm_target_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end bit-exact QKV check: asymmetric v_head_dim != kv_channels
    source slices + VLM namespace target adapter + rollout TP > kv_groups KV
    replication, plus negative safety guards."""
    import sys
    import types

    from relax.backends.megatron.weight_update.tp_shard_source import local_tp_regions
    from relax.backends.sglang.shard_p2p_loader import describe_target_regions
    from relax.backends.sglang.tp_shard_adapters import target_parameter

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

    class _AsymQKVMapping(QKVMapping):
        pass

    fake_pm = types.ModuleType("megatron.bridge.models.conversion.param_mapping")
    fake_pm.QKVMapping = QKVMapping
    fake_pm._module_uses_fsdp = lambda _mod: False
    for name in ("megatron", "megatron.bridge", "megatron.bridge.models", "megatron.bridge.models.conversion"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.conversion.param_mapping", fake_pm)

    hidden, heads, groups, qk_dim, v_dim = 16, 16, 4, 12, 8
    actor_tp, rollout_tp = 4, 8  # rollout_tp > groups exercises KV replication (replicas = 2)
    torch.manual_seed(13)
    gold_q = torch.randn((heads * qk_dim, hidden), dtype=torch.bfloat16)
    gold_k = torch.randn((groups * qk_dim, hidden), dtype=torch.bfloat16)
    gold_v = torch.randn((groups * v_dim, hidden), dtype=torch.bfloat16)
    q_per_group = heads // groups
    packed_full = torch.cat(
        [
            torch.cat(
                [
                    gold_q[g * q_per_group * qk_dim : (g + 1) * q_per_group * qk_dim],
                    gold_k[g * qk_dim : (g + 1) * qk_dim],
                    gold_v[g * v_dim : (g + 1) * v_dim],
                ],
                dim=0,
            )
            for g in range(groups)
        ],
        dim=0,
    ).contiguous()

    hf_names = {
        "q": "language_model.model.layers.0.self_attn.q_proj.weight",
        "k": "language_model.model.layers.0.self_attn.k_proj.weight",
        "v": "language_model.model.layers.0.self_attn.v_proj.weight",
    }
    cfg = SimpleNamespace(
        hidden_size=hidden,
        num_attention_heads=heads,
        num_query_groups=groups,
        kv_channels=qk_dim,
        v_head_dim=v_dim,
        attention_output_gate=False,
    )
    src_name = "module.decoder.layers.0.self_attention.linear_qkv.weight"

    actor_eps = [EndpointIdentity(rank=r, hostname="n0", boot_id="b0", local_rank=r) for r in range(actor_tp)]
    source_regions: list[SourceRegionSpec] = []
    source_tensors_by_rank: dict[int, dict[str, torch.Tensor]] = {}
    candidate_specs: dict[str, dict[str, object]] = {}
    for r in range(actor_tp):
        shard = packed_full.chunk(actor_tp, dim=0)[r].contiguous()
        shard.partition_dim = 0
        shard.partition_stride = 1
        source_tensors_by_rank[r] = {src_name: shard}
        task = SimpleNamespace(
            mapping=_AsymQKVMapping(hf_names, r, actor_tp),
            global_param_name=src_name,
            megatron_module=SimpleNamespace(config=cfg),
        )
        items = local_tp_regions(src_name, shard, task, r, actor_tp)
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

    class UnquantizedLinearMethod:
        pass

    class QKVParallelLinear(torch.nn.Module):
        def __init__(self, tp_rank: int, tp_size: int) -> None:
            super().__init__()
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.use_presharded_weights = False
            self.quant_method = UnquantizedLinearMethod()
            self.total_num_heads = heads
            self.total_num_kv_heads = groups
            self.head_size = qk_dim
            self.v_head_size = v_dim
            self.num_kv_head_replicas = max(1, tp_size // groups)
            kv_heads_local = max(1, groups // tp_size)
            self.q_proj_shard_size = (heads // tp_size) * qk_dim
            self.kv_proj_shard_size = kv_heads_local * qk_dim
            self.v_proj_shard_size = kv_heads_local * v_dim
            total_rows = self.q_proj_shard_size + self.kv_proj_shard_size + self.v_proj_shard_size
            self.weight = torch.nn.Parameter(torch.zeros((total_rows, hidden), dtype=torch.bfloat16))
            self.weight.output_dim = 0
            self.weight.weight_loader = self.weight_loader

        def weight_loader(self, *_args, **_kwargs) -> None:
            pass

    QKVParallelLinear.__module__ = "sglang.srt.layers.linear"

    class _VLMModel(torch.nn.Module):
        hf_to_sglang_mapper = SimpleNamespace(
            apply_list=lambda names: [n.replace(".block_sparse_moe.", ".mlp.") for n in names]
        )
        packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}

        def __init__(self, tp_rank: int, tp_size: int) -> None:
            super().__init__()
            self.config = SimpleNamespace(text_config=SimpleNamespace(attention_k_eq_v=False))
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Linear(4, 4, bias=False)
            layer = torch.nn.Module()
            layer.self_attn = torch.nn.Module()
            layer.self_attn.qkv_proj = QKVParallelLinear(tp_rank, tp_size)
            layer.mlp = torch.nn.Module()
            layer.mlp.shared_experts = torch.nn.Module()
            layer.mlp.shared_experts.gate_up_proj = torch.nn.Linear(4, 4, bias=False)
            self.model.layers = torch.nn.ModuleList([layer])

    rollout_models = {r: _VLMModel(r, rollout_tp) for r in range(rollout_tp)}
    rollout_eps = [
        EndpointIdentity(rank=r, hostname="n1", boot_id="b1", local_rank=r, tp_rank=r) for r in range(rollout_tp)
    ]
    replies = [
        {"rollout_rank": r, "target_regions": describe_target_regions(rollout_models[r], r, candidate_specs)}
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
    dst_tensors = {r: {k: p.detach() for k, p in m.named_parameters()} for r, m in rollout_models.items()}
    execute_schedule_cpu_sim(schedule.slots_by_src, source_tensors_by_rank, dst_tensors, slot_bytes=64 * 1024)
    for r, m in rollout_models.items():
        # Replicated KV: num_kv_head_replicas = 8 // 4 = 2 -> rank r receives KV group r // 2
        expected = torch.cat(
            [
                gold_q.chunk(rollout_tp, dim=0)[r],
                gold_k.chunk(groups, dim=0)[r // 2],
                gold_v.chunk(groups, dim=0)[r // 2],
            ],
            dim=0,
        )
        assert torch.equal(m.model.layers[0].self_attn.qkv_proj.weight.detach(), expected)

    # Negative guards: symmetric/gated QKVMapping subclass stays fallback; VLM mapper & safety checks
    shard0 = source_tensors_by_rank[0][src_name]
    for bad_fields in ({"v_head_dim": qk_dim}, {"attention_output_gate": True}):
        bad_cfg = SimpleNamespace(**{**cfg.__dict__, **bad_fields})
        bad_task = SimpleNamespace(
            mapping=_AsymQKVMapping(hf_names, 0, actor_tp),
            global_param_name=src_name,
            megatron_module=SimpleNamespace(config=bad_cfg),
        )
        with pytest.raises(NotImplementedError):
            local_tp_regions(src_name, shard0, bad_task, 0, actor_tp)

    m0 = rollout_models[0]
    assert target_parameter(m0, "language_model.model.embed_tokens.weight") == ("model.embed_tokens.weight", None)
    assert target_parameter(m0, "language_model.model.layers.0.block_sparse_moe.shared_experts.gate_proj.weight") == (
        "model.layers.0.mlp.shared_experts.gate_up_proj.weight",
        0,
    )
    assert target_parameter(m0, "language_model.model.layers.0.self_attn.index_q_proj.weight") is None
    assert target_parameter(m0, "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight") is None
    m0.config.text_config.attention_k_eq_v = True
    assert target_parameter(m0, "language_model.model.layers.0.self_attn.q_proj.weight") is None
    m0.config.text_config.attention_k_eq_v = False
    m0.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj", "gate_proj"]}
    assert target_parameter(m0, "language_model.model.layers.0.self_attn.q_proj.weight") is None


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
    for k in (
        "NCCL_IB_GID_INDEX",
        "NCCL_IB_SL",
        "NCCL_IB_TC",
        "NCCL_IB_HCA",
        "UCX_IB_GID_INDEX",
        "UCX_IB_SL",
        "UCX_IB_TRAFFIC_CLASS",
        "UCX_NET_DEVICES",
    ):
        monkeypatch.delenv(k, raising=False)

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

    from relax.distributed.checkpoint_service.backends.shard_p2p import staging

    available_plugins[:] = ["UCX", "LIBFABRIC"]
    monkeypatch.setattr(staging, "_has_active_efa", lambda: True)
    assert create_nixl_agent("efa").backends == [
        ("LIBFABRIC", {}),
        ("UCX", {"engine_config": _UCX_ENGINE_CONFIG}),
    ]
    available_plugins[:] = ["LIBFABRIC"]
    assert create_nixl_agent("efa-only").backends == [("LIBFABRIC", {})]
    available_plugins[:] = ["UCX", "LIBFABRIC"]
    for key in ("UCX_NET_DEVICES", "NCCL_IB_HCA"):
        monkeypatch.setenv(key, "mlx5_0:1")
        assert create_nixl_agent("explicit").backends[0][0] == "UCX"
        monkeypatch.delenv(key)
    monkeypatch.setattr(staging, "_has_active_efa", lambda: False)
    assert create_nixl_agent("ib").backends[0][0] == "UCX"


def test_shard_p2p_requires_active_efa_port(tmp_path):
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import _has_active_efa

    root = tmp_path / "rdmap0"
    state = root / "ports" / "1" / "state"
    state.parent.mkdir(parents=True)
    state.write_text("4: ACTIVE")
    assert not _has_active_efa(str(tmp_path))
    (root / "device").mkdir()
    (root / "device" / "driver").symlink_to(tmp_path / "efa")
    assert _has_active_efa(str(tmp_path))
    state.write_text("1: DOWN")
    assert not _has_active_efa(str(tmp_path))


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


def test_shard_p2p_send_hf_chunk_stream_partial_colocate_mopd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression for MOPD (actor_gpus > rollout_gpus): _send_hf_chunk_stream
    must scope pack_error_group to _ipc_gather_group (not world gloo_group),
    keep empty chunks in lockstep, and propagate pack failures via
    _wait_for_ipc."""
    pytest.importorskip("megatron.core", reason="tensor weight updates require Megatron Core", exc_type=ImportError)
    pytest.importorskip(
        "sglang.srt.utils", reason="tensor weight updates require SGLang serialization", exc_type=ImportError
    )
    from relax.backends.megatron.weight_update.update_weight_from_tensor import UpdateWeightFromTensor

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

    # 1. Normal stream with empty chunk keeps all ranks in lockstep and scopes pack_error_group
    chunks = [[("w0", torch.zeros(2))], [], [("w1", torch.ones(2))]]
    updater._send_hf_chunk_stream(iter(chunks))
    assert seen_pack_groups == [gather_group, gather_group, gather_group]
    assert len(waited_calls) == 4
    assert all(all_ranks for _, _, all_ranks in waited_calls)

    # 2. Non-rollout rank (_ipc_engine=None) executes exact same all_ranks waits with pack_error_group=None
    seen_pack_groups.clear()
    waited_calls.clear()
    updater._ipc_engine = None
    updater._ipc_gather_group = None
    updater._send_hf_chunk_stream(iter(chunks))
    assert seen_pack_groups == [None, None, None]
    assert len(waited_calls) == 4

    # 3. Pack failure on rollout rank propagates to _wait_for_ipc(all_ranks=True)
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

    _handle_bind_schedule(
        model, {"actor_endpoints": {"0": meta_a_v1, "1": meta_b_v1}, "slots_bin_by_dst": {}, "param_table": []}, 0
    )
    assert agent.added == [b"actor-r0-v1", b"actor-r1-v1"]
    assert agent.removed == []

    # Unchanged metadata reuses existing peers with zero add/remove churn
    _handle_bind_schedule(
        model, {"actor_endpoints": {"0": meta_a_v1, "1": meta_b_v1}, "slots_bin_by_dst": {}, "param_table": []}, 0
    )
    assert agent.added == [b"actor-r0-v1", b"actor-r1-v1"]
    assert agent.removed == []

    # Recovery re-bind: peer 0 replaced, peer 1 removed -> both old agents unregistered
    _handle_bind_schedule(model, {"actor_endpoints": {"0": meta_a_v2}, "slots_bin_by_dst": {}, "param_table": []}, 0)
    assert agent.removed == ["actor-r1-v1", "actor-r0-v1"]
    assert agent.added == [b"actor-r0-v1", b"actor-r1-v1", b"actor-r0-v2"]
    assert set(pool._peer_names.keys()) == {0}
    pool.close()
    assert agent.removed == ["actor-r1-v1", "actor-r0-v1", "actor-r0-v2"]


def test_expert_fallback_uses_native_gpu_export_and_retains_expert_pgs_on_demand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `.experts.` parameters fall back, GPU fallback must export them via
    native Bridge collectives (never CPU Gloo) and retain only the exact NCCL
    group dimensions (`tp`/`pp`/`ep`/`etp`) required by the fallback plan."""
    import torch.distributed as dist

    exp_w = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    exp_bias = torch.arange(4, dtype=torch.bfloat16)
    norm_w = torch.arange(4, dtype=torch.bfloat16)
    info_exp = SimpleNamespace(
        name="module.decoder.layers.0.mlp.experts.linear_fc2.weight0",
        shape=exp_w.shape,
        dtype=exp_w.dtype,
        size=exp_w.numel() * exp_w.element_size(),
        attrs={"tensor_model_parallel": True, "partition_dim": 1, "partition_stride": 1, "parallel_mode": None},
        src_rank=0,
    )
    info_exp_bias = SimpleNamespace(
        name="module.decoder.layers.0.mlp.experts.linear_fc2.bias0",
        shape=exp_bias.shape,
        dtype=exp_bias.dtype,
        size=exp_bias.numel() * exp_bias.element_size(),
        attrs={"tensor_model_parallel": False, "partition_dim": -1, "partition_stride": 1, "parallel_mode": None},
        src_rank=0,
    )
    info_norm = SimpleNamespace(
        name="module.decoder.layers.0.input_layernorm.weight",
        shape=norm_w.shape,
        dtype=norm_w.dtype,
        size=norm_w.numel() * norm_w.element_size(),
        attrs={"tensor_model_parallel": False, "partition_dim": -1, "partition_stride": 1, "parallel_mode": None},
        src_rank=0,
    )

    class _Converter:
        def broadcast_and_apply_configs(self) -> None:
            pass

        def convert(self, name: str, tensor: torch.Tensor):
            return [(name.replace("module.decoder.", "model."), tensor)]

    fake_iter = SimpleNamespace(
        _bridge_converter=_Converter(),
        _non_expert_buckets=[[info_norm]],
        _expert_buckets=[[info_exp, info_exp_bias]],
        _vanilla_key_map={info_exp.name: "v_exp", info_exp_bias.name: "v_exp_bias", info_norm.name: "v_norm"},
        _gdn_split_sizes={},
        _hf_weight_fusion_groups=(),
        param_filter=SimpleNamespace(should_skip=lambda _name: False),
    )
    src = UnifiedMegatronSource(fake_iter, SimpleNamespace(vocab_size=None, use_megatron_fsdp=False))

    # 1. Per-dimension required_fallback_group_kinds (runs unconditionally on CPU and GPU):
    #    - Only replicated norm falls back -> {"pp"} (no tp, ep, or etp)
    src.finalize_fallback_plan(
        rank=0,
        world_size=1,
        gloo_group=None,
        local_megatron_to_logical={
            info_exp.name: {"exp.w"},
            info_exp_bias.name: {"exp.b"},
        },
        direct_logical_params=frozenset({"exp.w", "exp.b"}),
        parallel_coords=(0, 0, 0, 0, 1, 0, 1, 0),
    )
    assert src.required_fallback_group_kinds == frozenset({"pp"})

    #    - Unsharded expert bias falls back -> {"pp", "ep"} (still does NOT request etp or tp)
    src.finalize_fallback_plan(
        rank=0,
        world_size=1,
        gloo_group=None,
        local_megatron_to_logical={info_exp.name: {"exp.w"}},
        direct_logical_params=frozenset({"exp.w"}),
        parallel_coords=(0, 0, 0, 0, 1, 0, 1, 0),
    )
    assert src.required_fallback_group_kinds == frozenset({"pp", "ep"})

    #    - Sharded expert weight falls back -> {"pp", "ep", "etp"} (still no tp)
    src.finalize_fallback_plan(
        rank=0,
        world_size=1,
        gloo_group=None,
        local_megatron_to_logical={},
        direct_logical_params=frozenset(),
        parallel_coords=(0, 0, 0, 0, 1, 0, 1, 0),
    )
    assert src.required_fallback_group_kinds == frozenset({"pp", "ep", "etp"})

    # 2. On Megatron+SGLang environments, verify native GPU export runs without CPU Gloo
    #    and on-demand PG retention picks only the exact requested destroyed groups.
    pytest.importorskip("megatron.core", reason="native GPU fallback requires Megatron Core", exc_type=ImportError)
    pytest.importorskip(
        "sglang.srt.utils", reason="tensor weight updates require SGLang serialization", exc_type=ImportError
    )
    from megatron.core import mpu

    from relax.backends.megatron.weight_update import update_weight_from_tensor as uw

    class _DestroyedPG:
        def __init__(self, ranks: list[int]) -> None:
            self.group = None
            self.group_info = {"ranks": ranks}
            self._keep_alive_for_weight_sync = False

        def size(self) -> int:
            raise AttributeError("'NoneType' object has no attribute 'size'")

    tp_pg = _DestroyedPG([0, 1])
    pp_pg = _DestroyedPG([0, 2])
    ep_pg = _DestroyedPG([0, 1, 2, 3])
    etp_pg = _DestroyedPG([0, 4])

    # Use unsharded expert attrs for single-rank native GPU export check (no real NCCL needed),
    # while keeping tp_pg / etp_pg destroyed to prove bucket sizing handles released groups safely.
    info_exp.attrs["tensor_model_parallel"] = False
    monkeypatch.setattr(src, "iter_fallback_hf_chunks", lambda *_a, **_kw: pytest.fail("CPU Gloo must not run"))
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(mpu, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: tp_pg)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", tp_pg.size)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_expert_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_expert_tensor_parallel_group", lambda: etp_pg)
    monkeypatch.setattr(mpu, "get_expert_tensor_parallel_world_size", etp_pg.size)

    chunks = list(
        src.iter_fallback_hf_chunks_gpu(
            {"v_exp": exp_w, "v_exp_bias": exp_bias, "v_norm": norm_w},
            chunk_bytes=4096,
            device=torch.device("cpu"),
        )
    )
    exported = dict(pair for chunk in chunks for pair in chunk)
    assert torch.equal(exported["model.layers.0.mlp.experts.linear_fc2.weight0"], exp_w)
    assert torch.equal(exported["model.layers.0.mlp.experts.linear_fc2.bias0"], exp_bias)
    assert torch.equal(exported["model.layers.0.input_layernorm.weight"], norm_w)

    # 3. _retain_shard_p2p_fallback_groups retains only requested dimensions, even when destroyed
    monkeypatch.setattr(uw.mpu, "get_tensor_model_parallel_group", lambda: tp_pg)
    monkeypatch.setattr(uw.mpu, "get_tensor_model_parallel_world_size", tp_pg.size)
    monkeypatch.setattr(uw.mpu, "get_pipeline_model_parallel_group", lambda: pp_pg)
    monkeypatch.setattr(uw.mpu, "get_pipeline_model_parallel_world_size", pp_pg.size)
    monkeypatch.setattr(uw.mpu, "get_expert_model_parallel_group", lambda: ep_pg)
    monkeypatch.setattr(uw.mpu, "get_expert_model_parallel_world_size", ep_pg.size)
    monkeypatch.setattr(uw.mpu, "get_expert_tensor_parallel_group", lambda: etp_pg)
    monkeypatch.setattr(uw.mpu, "get_expert_tensor_parallel_world_size", etp_pg.size)
    monkeypatch.setattr(uw.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(uw.torch.version, "hip", None)
    monkeypatch.setattr(uw.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(uw.dist, "get_backend", lambda group=None: "nccl")
    monkeypatch.setattr(uw.dist, "all_reduce", lambda *_a, **_kw: None)
    monkeypatch.setattr(uw.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(uw, "get_gloo_group", lambda: object())

    retained_calls: list[list[object]] = []

    def _fake_retain(groups, *, metadata_group):
        retained_calls.append(list(groups))
        return tuple(groups)

    monkeypatch.setattr(uw, "retain_process_groups", _fake_retain)

    updater = object.__new__(uw.UpdateWeightFromTensor)
    updater.process_groups_for_update = ()
    updater._shard_p2p_fallback_group_kinds = frozenset()

    updater._retain_shard_p2p_fallback_groups(required_group_kinds=frozenset({"pp"}))
    assert retained_calls[-1] == [pp_pg]
    updater._retain_shard_p2p_fallback_groups(required_group_kinds=frozenset({"pp", "ep"}))
    assert retained_calls[-1] == [pp_pg, ep_pg]
    updater._retain_shard_p2p_fallback_groups(required_group_kinds=frozenset({"pp", "ep", "etp"}))
    assert retained_calls[-1] == [pp_pg, ep_pg, etp_pg]
    assert updater._shard_p2p_fallback_group_kinds == frozenset({"pp", "ep", "etp"})


def test_plan_and_bind_parallel_launch_and_partial_failure_drain() -> None:
    """Verify `plan_and_bind` launches `init_endpoint` and `bind_schedule`
    across all rollout engines before awaiting, passes filtered remote senders,
    and drains already-launched futures on partial launch failure."""
    from relax.backends.sglang.shard_p2p_loader import decode_command
    from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import ColocateShardP2PDriver

    src_regions = [
        SourceRegionSpec(
            source_rank=0,
            source_param="w",
            logical_param="w",
            region=TensorRegion(MatrixShard((0, 0), (4, 4)), 4, 2, 0),
            dtype="torch.bfloat16",
        )
    ]
    cand = {"w": {"shape": [4, 4], "dtype": "torch.bfloat16"}}

    def _init_reply(engine_idx: int, cmd: dict) -> dict:
        base = cmd["base_rollout_rank"]
        return {
            "success": True,
            "message": json.dumps(
                {
                    "op": "init_endpoint",
                    "replies": [
                        {
                            "rollout_rank": base,
                            "replica_id": cmd["replica_id"],
                            "tp_rank": 0,
                            "pp_rank": 0,
                            "identity": {"hostname": f"h{engine_idx}", "boot_id": f"b{engine_idx}", "device_index": 0},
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
                    ],
                }
            ),
        }

    # 1. Happy path: launch all engines before waiting for both init_endpoint and bind_schedule.
    events: list[str] = []
    bind_cmds: list[dict] = []
    driver = ColocateShardP2PDriver(rank=0, local_rank=0, world_size=1, gloo_group=None, device=torch.device("cpu"))

    def _launch_ok(engine_idx: int, payload: list[tuple[str, torch.Tensor]]) -> tuple[int, dict]:
        cmd = decode_command(payload)
        events.append(f"launch:{cmd['op']}:{engine_idx}")
        if cmd["op"] == "bind_schedule":
            bind_cmds.append(cmd)
        return (engine_idx, cmd)

    def _wait_ok(futures: list[tuple[int, dict]]) -> list[dict]:
        out = []
        for engine_idx, cmd in futures:
            events.append(f"wait:{cmd['op']}:{engine_idx}")
            if cmd["op"] == "init_endpoint":
                out.append(_init_reply(engine_idx, cmd))
            else:
                out.append({"success": True, "message": json.dumps({"op": "bind_schedule", "replies": []})})
        return out

    sched = driver.plan_and_bind(
        rollout_engines=[0, 1],
        source_regions=src_regions,
        all_logical_params=["w"],
        rpc_caller=lambda *_a: (_ for _ in ()).throw(AssertionError("should use async path")),
        candidate_specs=cand,
        async_rpc_launcher=_launch_ok,
        rpc_waiter=_wait_ok,
        engine_gpu_counts=[1, 1],
    )
    assert sched.direct_logical_params == frozenset({"w"})
    assert events == [
        "launch:init_endpoint:0",
        "launch:init_endpoint:1",
        "wait:init_endpoint:0",
        "wait:init_endpoint:1",
        "launch:prepare_rx_and_relay:0",
        "launch:prepare_rx_and_relay:1",
        "wait:prepare_rx_and_relay:0",
        "wait:prepare_rx_and_relay:1",
        "launch:bind_schedule:0",
        "launch:bind_schedule:1",
        "wait:bind_schedule:0",
        "wait:bind_schedule:1",
    ]
    assert [cmd["remote_srcs_by_dst"] for cmd in bind_cmds] == [{"0": [0]}, {"1": [0]}]
    driver.close()

    # 2. Partial launch failure during init_endpoint, prepare_rx_and_relay, and bind_schedule must drain launched futures.
    for fail_op in ("init_endpoint", "prepare_rx_and_relay", "bind_schedule"):
        drained: list[tuple[str, int]] = []
        d = ColocateShardP2PDriver(
            rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=4096, device=torch.device("cpu")
        )

        def _launch_fail(engine_idx: int, payload, _fail_op=fail_op):
            cmd = decode_command(payload)
            if cmd["op"] == _fail_op and engine_idx == 1:
                raise RuntimeError(f"{_fail_op} launch boom")
            return (engine_idx, cmd)

        def _wait_drain(futures: list[tuple[int, dict]], _drained=drained) -> list[dict]:
            out = []
            for engine_idx, cmd in futures:
                _drained.append((cmd["op"], engine_idx))
                if cmd["op"] == "init_endpoint":
                    out.append(_init_reply(engine_idx, cmd))
                else:
                    out.append({"success": True, "message": json.dumps({"op": cmd["op"], "replies": []})})
            return out

        with pytest.raises(RuntimeError, match=f"{fail_op} launch boom"):
            d.plan_and_bind(
                rollout_engines=[0, 1],
                source_regions=src_regions,
                all_logical_params=["w"],
                rpc_caller=lambda *_a: (_ for _ in ()).throw(AssertionError("should use async path")),
                candidate_specs=cand,
                async_rpc_launcher=_launch_fail,
                rpc_waiter=_wait_drain,
                engine_gpu_counts=[1, 1],
            )
        assert (fail_op, 0) in drained
        assert (fail_op, 1) not in drained
        d.close()


def _gloo_control_error_worker(rank: int, world_size: int, store_path: str, fail_rank: int | None, out_q) -> None:
    import os
    import sys
    import time
    from datetime import timedelta

    import torch.distributed as dist

    from relax.backends.sglang import shard_p2p_loader as loader

    if "GLOO_SOCKET_IFNAME" not in os.environ:
        os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=5),
    )
    model = torch.nn.Linear(2, 2, bias=False)
    orig_ctx = loader._get_worker_context
    orig_init = loader._handle_init_endpoint
    try:
        loader._get_worker_context = lambda: (rank, 0, rank, dist.group.WORLD)
        if fail_rank is not None and rank == fail_rank:

            def _boom(*_a, **_k):
                raise RuntimeError("injected staging alloc boom")

            loader._handle_init_endpoint = _boom
        cmd = loader.encode_command(
            "init_endpoint",
            {"slot_bytes": 4096, "base_rollout_rank": 0, "replica_id": 0, "candidate_specs": {}},
        )
        t0 = time.monotonic()
        err_msg: str | None = None
        reply_json: str | None = None
        try:
            loader.control(model, cmd)
            reply_json = getattr(model, "_relax_shard_p2p_reply", None)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - t0
        out_q.put((rank, elapsed, err_msg, reply_json))
    finally:
        loader._get_worker_context = orig_ctx
        loader._handle_init_endpoint = orig_init
        state = model.__dict__.pop("_relax_shard_p2p_state", None)
        if state is not None:
            state.pool.close()
        dist.destroy_process_group()


def test_receiver_control_propagates_rank_error_over_real_gloo(tmp_path) -> None:
    """When one TP rank raises inside `control()`, all ranks must still join
    the single Gloo `all_gather_object` and receive the original error instead
    of timing out."""
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")

    # 1. Rank 0 fails staging init; rank 1 succeeds locally -> both immediately get the original error.
    err_q = ctx.Queue()
    err_store = str(tmp_path / "gloo_err_store")
    procs = [ctx.Process(target=_gloo_control_error_worker, args=(r, 2, err_store, 0, err_q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f"worker exited with code {p.exitcode}"

    results = {r: (elapsed, err, rep) for r, elapsed, err, rep in (err_q.get(timeout=5) for _ in range(2))}
    for r in (0, 1):
        elapsed, err, rep = results[r]
        assert rep is None
        assert err is not None and "injected staging alloc boom" in err, f"rank {r} got unexpected error: {err}"
        assert "rank(local=0,tp=0,pp=0)" in err and "op=init_endpoint" in err
        assert elapsed < 4.0, f"rank {r} waited too long ({elapsed:.2f}s), likely hit Gloo timeout"

    # 2. Happy path over real 2-rank Gloo gathers both replies cleanly.
    ok_q = ctx.Queue()
    ok_store = str(tmp_path / "gloo_ok_store")
    procs = [ctx.Process(target=_gloo_control_error_worker, args=(r, 2, ok_store, None, ok_q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f"worker exited with code {p.exitcode}"

    ok_results = {r: (elapsed, err, rep) for r, elapsed, err, rep in (ok_q.get(timeout=5) for _ in range(2))}
    for r in (0, 1):
        _, err, rep = ok_results[r]
        assert err is None, f"rank {r} failed on happy path: {err}"
        decoded = json.loads(rep)
        assert decoded["op"] == "init_endpoint"
        assert [item["rollout_rank"] for item in decoded["replies"]] == [0, 1]


def _gloo_pp_control_worker(rank: int, rendezvous: str) -> None:
    from contextlib import nullcontext
    from datetime import timedelta
    from unittest.mock import Mock

    import torch.distributed as dist
    from sglang.srt.managers import scheduler, scheduler_pp_mixin, tp_worker
    from sglang.srt.managers.io_struct import (
        PostProcessWeightsReqInput,
        PostProcessWeightsReqOutput,
        UpdateWeightsFromTensorReqInput,
        UpdateWeightsFromTensorReqOutput,
    )
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils import MultiprocessingSerializer, point_to_point_pyobj

    from relax.backends.sglang import shard_p2p_loader as loader

    class StepComplete(Exception):
        pass

    publish(ServerArgs(model_path="dummy"), role="scheduler")
    # TP1 x PP2. Only the first stage receives the original control request.
    parallel = SimpleNamespace(
        pp_rank=rank,
        pp_size=2,
        tp_rank=0,
        tp_size=1,
        attn_tp_rank=0,
        attn_cp_rank=0,
        attn_dp_rank=0,
        attn_cp_size=1,
        attn_tp_size=1,
    )
    worker = SimpleNamespace(model_runner=parallel)
    model = torch.nn.Linear(2, 2, bias=False)

    def receive(*, local_reqs):
        if rank == 1:
            return point_to_point_pyobj([], rank, dist.group.WORLD, src=0, dst=1)
        command = loader.encode_command("init_endpoint", {"slot_bytes": 4096, "allocate_rx": False})
        request = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=[MultiprocessingSerializer.serialize(command)] * 2,
            load_format=loader.SHARD_P2P_LOADER,
        )
        # Native fallback buckets bypass the Shard P2P loader's own error aggregation.
        fallback = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=[MultiprocessingSerializer.serialize(i) for i in range(2)],
        )
        return [request, fallback, PostProcessWeightsReqInput(post_process_quantization=True)]

    def dispatch(req):
        if isinstance(req, PostProcessWeightsReqInput):
            return PostProcessWeightsReqOutput(
                success=rank == 0, message="Success" if rank == 0 else "injected repack failure"
            )
        payload = tp_worker.BaseTpWorker.deserialize_own_rank(worker, req.serialized_named_tensors)
        if req.load_format == loader.SHARD_P2P_LOADER:
            loader.control(model, payload)
            return UpdateWeightsFromTensorReqOutput(success=True, message=model._relax_shard_p2p_reply)
        assert payload == rank
        if rank == 1:
            return UpdateWeightsFromTensorReqOutput(success=False, message="injected load failure")
        return UpdateWeightsFromTensorReqOutput(success=True, message="Success")

    # A dispatch before the relay would leave stage 0 in all_gather_object
    # while stage 1 is still waiting in receive(). Bound that failure.
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        with pytest.MonkeyPatch.context() as patch:
            for module in (scheduler, scheduler_pp_mixin, tp_worker):
                patch.setattr(module, "get_parallel", lambda: parallel)
            patch.setattr(tp_worker, "monkey_patch_torch_reductions", lambda: None)
            patch.setattr(scheduler, "get_mm", lambda: SimpleNamespace(mm_feature_transport="cpu"))
            patch.setattr(scheduler, "get_disagg", lambda: SimpleNamespace(enable_pd_role_switch=False))
            patch.setattr(loader, "_get_worker_context", lambda: (0, rank, rank, dist.group.WORLD))

            stage = scheduler.Scheduler.__new__(scheduler.Scheduler)
            stage.init_pp_loop_state = Mock()
            stage.pp_loop_size = 1
            stage.mbs = [None]
            stage.pause_state = scheduler.PauseState()
            stage._pp_release_verdict_send_work = []
            stage.running_mbs = [None]
            stage.last_mbs = [None]
            stage.pp_group = SimpleNamespace(is_last_rank=rank == 1, cpu_group=dist.group.WORLD)
            stage.world_group = SimpleNamespace(cpu_group=dist.group.WORLD)
            stage.pp_comm_stream_ctx = nullcontext()
            stage.send_req_work = []
            stage._poll_timeout_aborts = lambda: []
            stage.scheduler_stage_metrics = None
            stage.request_receiver = SimpleNamespace(recv_requests=receive)
            stage.metrics_reporter = Mock()
            stage.session_controller = Mock()
            stage.flush_wrapper = Mock()
            stage.external_corpus_manager = None
            stage._request_dispatcher = dispatch
            stage.rust_server = None
            stage.ipc_channels = Mock()
            stage.get_next_batch_to_run = Mock(side_effect=StepComplete)

            with pytest.raises(StepComplete):
                stage.event_loop_pp()
            stage._pp_commit_comm_work(stage.send_req_work)
            send = stage.ipc_channels.send_to_tokenizer.send_output
            endpoint, failure, repack = [call.args[0] for call in send.call_args_list]
            assert endpoint.success and endpoint.message == model._relax_shard_p2p_reply
            assert [reply["pp_rank"] for reply in json.loads(endpoint.message)["replies"]] == [0, 1]
            assert not failure.success
            assert "rank 1: injected load failure" in failure.message
            assert not repack.success
            assert "rank 1: injected repack failure" in repack.message
    finally:
        if hasattr(model, "_relax_shard_p2p_state"):
            model._relax_shard_p2p_state.pool.close()
        dist.destroy_process_group()


def test_shard_p2p_forwards_request_before_pp_collective(tmp_path) -> None:
    from importlib.util import find_spec

    import torch.multiprocessing as mp

    if find_spec("sglang") is None:
        pytest.skip("SGLang is required for the PP scheduler")

    mp.spawn(_gloo_pp_control_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


def test_deserialize_own_rank_selects_pp_major_or_tp_only_payload(monkeypatch) -> None:
    pytest.importorskip("sglang")
    from sglang.srt.managers import tp_worker
    from sglang.srt.utils import MultiprocessingSerializer

    monkeypatch.setattr(tp_worker, "monkey_patch_torch_reductions", lambda: None)
    worker = SimpleNamespace(model_runner=SimpleNamespace(pp_size=2, pp_rank=1, tp_size=3, tp_rank=1))
    monkeypatch.setattr(tp_worker, "get_parallel", lambda: worker.model_runner)
    payloads = [MultiprocessingSerializer.serialize(i) for i in range(6)]
    assert tp_worker.BaseTpWorker.deserialize_own_rank(worker, payloads) == 4
    assert tp_worker.BaseTpWorker.deserialize_own_rank(worker, payloads[:3]) == 1


@pytest.mark.parametrize(
    "ple_name",
    [
        "module.embedding.per_layer_embedding.ple_embedding.ngram_embedding.weight",
        "module.decoder.layers.0.ple.ple_embedding.weight",
        "ple.ple_embedding.weight",
        "per_layer_embedding.ple_embedding.ngram_embedding.weight",
    ],
)
def test_gpu_fallback_exports_ple_via_iter_ple_shards_without_full_tp_gather(monkeypatch, ple_name) -> None:
    """PLE fallback parameters must preserve PP broadcast and stream via
    `converter.iter_ple_shards()` in original order without entering
    `all_gather_params_async()`."""
    import sys
    import types

    from relax.distributed.checkpoint_service.backends.shard_p2p.unified_source import (
        UnifiedMegatronSource,
        _FallbackPlanItem,
    )

    norm0_name = "module.decoder.layers.0.input_layernorm.weight"
    norm1_name = "module.decoder.final_layernorm.weight"

    # Stub megatron.core.mpu & hf_weight_iterator_bridge helpers so test runs on pure CPU CI.
    fake_mpu = types.ModuleType("megatron.core.mpu")
    fake_mpu.model_parallel_is_initialized = lambda: True
    fake_mpu.get_tensor_model_parallel_group = lambda: object()
    fake_mpu.get_tensor_model_parallel_world_size = lambda: 2
    if "megatron" not in sys.modules:
        fake_meg = types.ModuleType("megatron")
        monkeypatch.setitem(sys.modules, "megatron", fake_meg)
    if "megatron.core" not in sys.modules:
        fake_core = types.ModuleType("megatron.core")
        fake_core.mpu = fake_mpu
        monkeypatch.setitem(sys.modules, "megatron.core", fake_core)
        monkeypatch.setattr(sys.modules["megatron"], "core", fake_core, raising=False)
    else:
        monkeypatch.setattr(sys.modules["megatron.core"], "mpu", fake_mpu, raising=False)
    monkeypatch.setitem(sys.modules, "megatron.core.mpu", fake_mpu)

    pp_seen: list[str] = []
    gather_seen: list[str] = []
    ple_seen: list[tuple[str, tuple[int, ...]]] = []

    fake_common = types.ModuleType("relax.backends.megatron.weight_update.common")
    fake_common.all_gather_param = lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("unexpected all_gather_param")
    )

    def _fake_all_gather_async(pairs, *, gdn_split_sizes=None):
        gather_seen.extend(info.name for info, _ in pairs)
        return [param.clone() for _, param in pairs]

    fake_common.all_gather_params_async = _fake_all_gather_async
    monkeypatch.setitem(sys.modules, "relax.backends.megatron.weight_update.common", fake_common)

    fake_bridge = types.ModuleType("relax.backends.megatron.weight_update.hf_weight_iterator_bridge")
    fake_bridge._pp_broadcast = lambda infos, _params: pp_seen.extend(info.name for info in infos)
    fake_bridge._broadcast_converted_bucket = lambda *_a, **_k: []
    fake_bridge._load_to_gpu = lambda *_a, **_k: []
    fake_bridge._chunk_with_mla_pairing = lambda it, _chunk_bytes, extra_fused_groups=(): iter([list(it)])
    monkeypatch.setitem(sys.modules, "relax.backends.megatron.weight_update.hf_weight_iterator_bridge", fake_bridge)

    class _FakeConverter:
        def broadcast_and_apply_configs(self) -> None:
            pass

        def convert(self, name: str, gathered: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
            return [(f"hf.{name}", gathered)]

        def iter_ple_shards(self, name: str, local_param: torch.Tensor):
            ple_seen.append((name, tuple(local_param.shape)))
            yield (f"hf.{name}.shard0", local_param[:2])
            yield (f"hf.{name}.shard1", local_param[2:])

    t_norm0 = torch.ones(4, dtype=torch.bfloat16)
    t_ple = torch.arange(16, dtype=torch.bfloat16).view(4, 4)
    t_norm1 = torch.full((4,), 2.0, dtype=torch.bfloat16)

    def _mk_info(name: str, tensor: torch.Tensor):
        return SimpleNamespace(
            name=name,
            shape=tuple(tensor.shape),
            dtype=tensor.dtype,
            size=tensor.numel() * tensor.element_size(),
            src_rank=0,
            attrs={},
        )

    fake_iter = SimpleNamespace(
        _bridge_converter=_FakeConverter(),
        _gdn_split_sizes={},
        param_filter=None,
        _vanilla_key_map={norm0_name: "k0", ple_name: "k_ple", norm1_name: "k1"},
        _hf_weight_fusion_groups=(),
    )
    src = UnifiedMegatronSource(fake_iter, SimpleNamespace())
    src._rank = 0
    src._fallback_plan = [
        _FallbackPlanItem(info=_mk_info(norm0_name, t_norm0), owner_ranks=(0,), is_tp_sharded=False),
        _FallbackPlanItem(info=_mk_info(ple_name, t_ple), owner_ranks=(0,), is_tp_sharded=True),
        _FallbackPlanItem(info=_mk_info(norm1_name, t_norm1), owner_ranks=(0,), is_tp_sharded=False),
    ]
    row_group = "tp" if "per_layer_embedding" in ple_name else "ep"
    assert src.required_fallback_group_kinds == {"pp", row_group}

    chunks = list(
        src.iter_fallback_hf_chunks_gpu(
            {"k0": t_norm0, "k_ple": t_ple, "k1": t_norm1},
            chunk_bytes=1024 * 1024,
            device=torch.device("cpu"),
        )
    )
    exported_names = [name for chunk in chunks for name, _ in chunk]
    assert pp_seen == [norm0_name, ple_name, norm1_name]
    assert gather_seen == [norm0_name, norm1_name]
    assert ple_seen == [(ple_name, (4, 4))]
    assert exported_names == [
        f"hf.{norm0_name}",
        f"hf.{ple_name}.shard0",
        f"hf.{ple_name}.shard1",
        f"hf.{norm1_name}",
    ]


def _make_connect_rollout_engines_harness(monkeypatch, uw, *, offload_train: bool = False, num_experts: int = 0):
    """Build a minimal `UpdateWeightFromTensor` instance + patched Ray/dist
    hooks for exercising `connect_rollout_engines` in CPU tests."""
    monkeypatch.setattr(uw, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(uw.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(uw.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(uw.dist, "all_gather_object", lambda out, obj, group=None: out.__setitem__(0, obj))
    monkeypatch.setattr(uw.dist, "all_reduce", lambda *_a, **_k: None)
    monkeypatch.setattr(uw.dist, "new_group", lambda ranks, backend=None: object())
    monkeypatch.setattr(uw.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "node-0"))
    monkeypatch.setattr(uw.ray, "get", lambda refs: [{"node_id": "node-0"} for _ in refs])
    monkeypatch.setattr(uw, "agree_actor_weight_retention", lambda *_a, **_k: False)

    updater = object.__new__(uw.UpdateWeightFromTensor)
    updater.args = SimpleNamespace(
        colocate=True,
        offload_train=offload_train,
        rollout_external=False,
        megatron_to_hf_mode="bridge",
        num_experts=num_experts,
        rollout_num_gpus_per_engine=1,
        use_direct_gpu_weight_sync=False,
        distributed_timeout_minutes=30,
        check_shard_p2p_weight_consistency=False,
        shard_p2p_staging_buffer_size=128,
    )
    updater.quantization_config = None
    updater.use_distribute = False
    updater.lora_enabled = False
    updater.lora_adapter_mode = False
    updater.actor_weight_retention_requested = False
    updater.actor_weight_retention_enabled = False
    updater.actor_weight_retention_fallback_reason = None
    updater._use_shard_p2p = True
    updater._shard_p2p_driver = None
    updater._shard_p2p_bound_engines = ()
    updater._shard_p2p_bound_gpu_counts = ()
    updater._shard_p2p_fallback_group_kinds = frozenset()
    updater._route_experts = False
    updater._auto_expert_routing = False
    updater._auto_route_candidate = False
    updater._ipc_placement = None
    updater._ipc_gather_group = None
    updater._ipc_gather_src = None
    updater._ipc_engine = None
    updater.process_groups_for_update = None
    updater._sync_groups_configured = False
    updater._hf_weight_iterator = SimpleNamespace(param_filter=SimpleNamespace(reset=lambda: None))
    updater.rollout_engines = []
    monkeypatch.setattr(updater, "_configure_direct_experts", lambda *_a, **_k: None)
    fake_engine = SimpleNamespace(get_pid_and_node_id=SimpleNamespace(remote=lambda: "ref"))
    return updater, fake_engine


def test_connect_rollout_engines_admits_dp_attention_and_rejects_spec_layout(monkeypatch) -> None:
    """`connect_rollout_engines` keeps Shard P2P enabled when a receiver
    reports `enable_dp_attention=True`, and disables it when speculative
    decoding is active."""
    pytest.importorskip("megatron.core", reason="tensor weight updates require Megatron Core", exc_type=ImportError)
    pytest.importorskip(
        "sglang.srt.utils", reason="tensor weight updates require SGLang serialization", exc_type=ImportError
    )
    from relax.backends.megatron.weight_update import update_weight_from_tensor as uw

    for layout, expected_enabled in (
        ({"enable_dp_attention": False, "device": "cuda"}, True),
        ({"enable_dp_attention": True, "device": "cuda"}, True),
        ({"enable_dp_attention": False, "speculative_algorithm": "EAGLE", "device": "cuda"}, False),
    ):
        updater, fake_engine = _make_connect_rollout_engines_harness(monkeypatch, uw)
        monkeypatch.setattr(uw, "_query_receiver_layouts", lambda _engines, _group, cfg=layout: ([cfg], None))
        monkeypatch.setattr(updater, "_configure_sync_process_groups", lambda: None)

        updater.connect_rollout_engines([fake_engine], object(), engine_gpu_counts=[1], engine_gpu_offsets=[0])
        assert updater._use_shard_p2p is expected_enabled


def test_init_shard_p2p_admission_consensus_aligns_derived_flags(monkeypatch) -> None:
    """When any Actor rank rejects Shard P2P locally during `__init__`, all
    ranks must agree before deriving retention and expert-routing flags."""
    pytest.importorskip("megatron.core", reason="tensor weight updates require Megatron Core", exc_type=ImportError)
    pytest.importorskip(
        "sglang.srt.utils", reason="tensor weight updates require SGLang serialization", exc_type=ImportError
    )
    from relax.backends.megatron.weight_update import update_weight_from_tensor as uw
    from relax.distributed.checkpoint_service.backends.shard_p2p import common as sp2p_common

    monkeypatch.setattr(sp2p_common, "shard_p2p_admission_reason", lambda *_a, **_k: None)
    monkeypatch.setattr(uw, "is_lora_enabled", lambda _a: False)
    monkeypatch.setattr(uw.mpu, "model_parallel_is_initialized", lambda: False)
    monkeypatch.setattr(uw.HfWeightIteratorBase, "create", lambda **_k: SimpleNamespace())
    monkeypatch.setattr(uw, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(uw.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(uw.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(uw.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        uw.dist,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj, "unsupported quantization_config"]),
    )

    args = SimpleNamespace(
        use_shard_p2p_weight_sync=True,
        use_direct_gpu_weight_sync=True,
        colocate_expert_weight_routing=False,
        colocate=True,
        megatron_to_hf_mode="bridge",
        rollout_external=False,
        num_experts=8,
    )
    updater = uw.UpdateWeightFromTensor(
        args, model=[], weights_getter=None, model_name="qwen35", quantization_config=None
    )
    assert updater._use_shard_p2p is False
    assert updater.actor_weight_retention_requested is True
    assert updater._auto_route_candidate is True


def test_connect_rollout_engines_restores_native_sync_groups_on_reconnect_fallback(monkeypatch) -> None:
    """When Shard P2P succeeds on initial connect (retaining only TP/PP) and a
    later reconnect fails layout query, `connect_rollout_engines` must release
    the Shard P2P group restriction, reload destroyed Megatron PGs, and install
    native Bridge's full PP/EP/TP communicator closure."""
    pytest.importorskip("megatron.core", reason="tensor weight updates require Megatron Core", exc_type=ImportError)
    pytest.importorskip(
        "sglang.srt.utils", reason="tensor weight updates require SGLang serialization", exc_type=ImportError
    )
    from relax.backends.megatron.weight_update import update_weight_from_tensor as uw

    class _FakePG:
        def __init__(self, name: str, world_size: int) -> None:
            self.name = name
            self._world_size = world_size
            self.group: object | None = object()
            self.group_info = {"ranks": list(range(world_size))}
            self._keep_alive_for_weight_sync = False

        def size(self) -> int:
            if self.group is None:
                raise AttributeError("'NoneType' object has no attribute 'size'")
            return self._world_size

    tp_pg, pp_pg, ep_pg, etp_pg = _FakePG("tp", 2), _FakePG("pp", 2), _FakePG("ep", 4), _FakePG("etp", 1)
    monkeypatch.setattr(uw.mpu, "get_tensor_model_parallel_group", lambda: tp_pg)
    monkeypatch.setattr(uw.mpu, "get_tensor_model_parallel_world_size", tp_pg.size)
    monkeypatch.setattr(uw.mpu, "get_pipeline_model_parallel_group", lambda: pp_pg)
    monkeypatch.setattr(uw.mpu, "get_pipeline_model_parallel_world_size", pp_pg.size)
    monkeypatch.setattr(uw.mpu, "get_expert_model_parallel_group", lambda: ep_pg)
    monkeypatch.setattr(uw.mpu, "get_expert_model_parallel_world_size", ep_pg.size)
    monkeypatch.setattr(uw.mpu, "get_expert_tensor_parallel_group", lambda: etp_pg)
    monkeypatch.setattr(uw.mpu, "get_expert_tensor_parallel_world_size", etp_pg.size)
    monkeypatch.setattr(uw.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(uw.device_utils, "get_accelerator_type", lambda: uw.device_utils.AcceleratorType.CUDA)
    monkeypatch.setattr(uw.torch.version, "hip", None)
    monkeypatch.setattr(uw.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(uw.dist, "get_backend", lambda group=None: "nccl")
    monkeypatch.setattr(uw.dist, "all_reduce", lambda *_a, **_k: None)

    def _fake_retain(groups, *, metadata_group):
        for g in groups:
            g._keep_alive_for_weight_sync = True
        return tuple(groups)

    monkeypatch.setattr(uw, "retain_process_groups", _fake_retain)

    reloaded_calls: list[object] = []

    def _fake_reload(*, timeout_minutes=30, process_groups=None):
        reloaded_calls.append(process_groups)
        for g in (tp_pg, pp_pg, ep_pg, etp_pg):
            if g.group is None:
                g.group = object()

    monkeypatch.setattr(uw, "reload_process_groups", _fake_reload)

    updater, fake_engine = _make_connect_rollout_engines_harness(monkeypatch, uw, offload_train=True, num_experts=8)
    updater._hf_weight_iterator = SimpleNamespace(
        param_filter=SimpleNamespace(reset=lambda: None),
        weight_sync_process_groups=lambda: [g for g in (pp_pg, ep_pg, tp_pg, etp_pg) if g.size() > 1],
    )

    # Initial connect: Shard P2P active -> retains only TP/PP (not EP), leaves native flag False.
    monkeypatch.setattr(
        uw,
        "_query_receiver_layouts",
        lambda _engines, _group: ([{"enable_dp_attention": False, "device": "cuda"}], None),
    )
    updater.connect_rollout_engines([fake_engine], object(), engine_gpu_counts=[1], engine_gpu_offsets=[0])
    assert updater._use_shard_p2p is True
    assert updater.process_groups_for_update == (tp_pg, pp_pg)
    assert updater._sync_groups_configured is False
    assert ep_pg._keep_alive_for_weight_sync is False
    assert reloaded_calls == []

    # Simulate end-of-step destroy_process_groups tearing down non-retained EP PG.
    ep_pg.group = None

    # Reconnect with layout query failure -> disables Shard P2P, reloads destroyed EP PG,
    # and computes native Bridge's full (PP, EP, TP) communicator closure.
    monkeypatch.setattr(uw, "_query_receiver_layouts", lambda _engines, _group: (None, "rpc timeout"))
    updater.connect_rollout_engines([fake_engine], object(), engine_gpu_counts=[1], engine_gpu_offsets=[0])
    assert updater._use_shard_p2p is False
    assert reloaded_calls == [None]
    assert ep_pg.group is not None
    assert updater.process_groups_for_update == (pp_pg, ep_pg, tp_pg)
    assert updater._sync_groups_configured is True
    assert all(g._keep_alive_for_weight_sync for g in (pp_pg, ep_pg, tp_pg))


def _ep(rank: int, host: str, local: int = 0, rep: int = 0, tp: int = 0) -> EndpointIdentity:
    return EndpointIdentity(
        rank=rank, hostname=host, boot_id=f"b-{host}", local_rank=local, replica_id=rep, tp_rank=tp
    )


def _src_spec(rank: int, p: str, lp: str, sh: tuple[int, int], off: tuple[int, int] = (0, 0)) -> SourceRegionSpec:
    return SourceRegionSpec(rank, p, lp, TensorRegion(MatrixShard(off, sh), sh[1], 2, 0), "torch.bfloat16")


def _tgt_spec(rank: int, p: str, lp: str, sh: tuple[int, int], off=(0, 0), soff: int = 0, nb: int = 0):
    reg = TensorRegion(MatrixShard(off, sh), sh[1], 2, soff)
    return TargetRegionSpec(rank, p, lp, reg, "torch.bfloat16", nbytes=nb or sh[0] * sh[1] * 2)


def test_lane_aware_packing_binary_codec_and_lazy_rx(monkeypatch) -> None:
    """Verify lane-aware packing, `<11q` binary scatter codec with relay, bit-
    exact CPU sim, and lazy `rx_buf` allocation."""
    import base64
    import zlib

    from relax.backends.sglang import shard_p2p_loader as ldr
    from relax.distributed.checkpoint_service.backends.shard_p2p import schedule as sc

    actors, roll_1h = [_ep(r, "n0", r) for r in range(4)], [_ep(r, "n1", r, r // 2, r % 2) for r in range(4)]
    torch.manual_seed(17)
    full_w2 = torch.randint(0, 65000, (4, 32, 64), dtype=torch.int32).to(torch.uint16)
    srcs = [_src_spec(e, f"m.w2.{e}", f"l0.e.{e}.w2", (32, 64)) for e in range(4)]
    tgts = [
        _tgt_spec(r, "s.w2", f"l0.e.{e}.w2", (32, 32), (0, (r % 2) * 32), e * 1024, 8192)
        for r in range(4)
        for e in range(4)
    ]

    gp = sc.plan_global_writes(actors, roll_1h, srcs, tgts, slot_bytes=8192, enable_host_ipc_relay=True)
    didx = {n: i for i, n in enumerate(gp.dst_param_table)}
    s_by_src, c_by_dst = {}, {r: [] for r in range(4)}
    pkeys = ("src_param_table", "writes_data", "peer_rx_lane", "dst_to_relay", "relay_wave", "peer_order")
    for r in range(4):
        pkw = dict(zip(pkeys, gp.encode_src_payload(r), strict=True))
        sl, lb, rb = sc.pack_source_slots(
            r, slot_bytes=8192, dst_param_table=gp.dst_param_table, quant_table=gp.quant_table, **pkw
        )
        assert lb == 0 and rb == 4096 and len(sl) == 1 and sl[0].source_chunk.total_bytes == 4096
        s_by_src[r] = sl
        packed = ldr.pack_rank_dst_chunks(ldr.encode_src_dst_scatters_binary(sl, didx))
        for dr, raw in ldr.unpack_rank_dst_chunks(packed):
            c_by_dst[dr].append(raw)
    ref = build_slot_schedule(actors, roll_1h, srcs, tgts, slot_bytes=8192, enable_host_ipc_relay=True)
    dec_by_dst: dict[int, list[sc.TransferSlot]] = {}
    for dr in range(4):
        b64 = base64.b64encode(zlib.compress(b"".join(c_by_dst[dr]), 1)).decode()
        dec = ldr.decode_dst_scatters_binary(b64, dr, gp.dst_param_table)
        dec_by_dst[dr] = dec
        f = lambda s: (
            s.src_rank,
            s.slot_id,
            s.remote_scatters.get(dr, ()),
            s.relay_followers.get(dr, ()),
            s.relay_sources.get(dr),
        )
        assert [f(s) for s in dec] == [f(s) for s in ref.slots_by_dst[dr]]
    # Independently verify per-slot relay fanout invariants across all 4 sources and 4 receivers
    # (including rank 0 as a follower) without pinning leader election order.
    for sr in range(4):
        remote_dsts = sorted({pw.dst_rank for s in s_by_src[sr] for pw in s.remote_writes})
        assert len(remote_dsts) == 1
        leader = remote_dsts[0]
        expected_followers = tuple(r for r in range(4) if r != leader)
        leader_slots = [s for s in dec_by_dst[leader] if s.src_rank == sr]
        assert len(leader_slots) == 1
        assert tuple(sorted(leader_slots[0].relay_followers.get(leader, ()))) == expected_followers
        assert leader_slots[0].relay_sources == {}
        for flw in expected_followers:
            flw_slots = [s for s in dec_by_dst[flw] if s.src_rank == sr]
            assert len(flw_slots) == 1
            assert flw_slots[0].relay_sources == {flw: leader}
            assert flw_slots[0].relay_followers == {}
    assert any(0 not in {pw.dst_rank for s in s_by_src[sr] for pw in s.remote_writes} for sr in range(4))
    rw = {r: {"s.w2": torch.zeros((4, 32, 32), dtype=torch.uint16)} for r in range(4)}
    execute_schedule_cpu_sim(s_by_src, {e: {f"m.w2.{e}": full_w2[e].contiguous()} for e in range(4)}, rw, 8192)
    assert all(torch.equal(rw[r]["s.w2"], full_w2[:, :, (r % 2) * 32 : ((r % 2) + 1) * 32]) for r in range(4))

    ro = sc.RectOp("rx_buf", "p0", 0, 0, 2, 8, 8, 8, 2)
    lo = sc.TransferSlot(7, 3, sc.SourceChunkSpec(7, (), 0), {}, (), (), {5: (ro,)}, {2: (5,)}, {5: 2})
    raw_lo = ldr.encode_src_dst_scatters_binary([lo], {"p0": 0})[2]
    dec_l = ldr.decode_dst_scatters_binary(base64.b64encode(zlib.compress(raw_lo, 1)).decode(), 2, ["p0"])
    assert len(dec_l) == 1 and dec_l[0].remote_scatters == {} and dec_l[0].relay_followers == {2: (5,)}

    monkeypatch.setattr(ldr, "_get_worker_context", lambda: (0, 0, 0, None))
    tr_base = {"param": "w", "hf": "w", "offset": [0, 0], "shape": [8, 8], "stride": 8, "itemsize": 2}
    tr_base.update({"storage_offset": 0, "dtype": "torch.bfloat16", "nbytes": 128})

    def _run_lazy(ab: str, rbs: list[str]):
        ms, ops = [], []
        for _ in rbs:
            m = torch.nn.Module()
            m.w = torch.nn.Parameter(torch.zeros((8, 8), dtype=torch.bfloat16))
            m.n = torch.nn.Parameter(torch.zeros((8,), dtype=torch.bfloat16))
            ms.append(m)

        def _rpc(idx: int, pl):
            cmd = ldr.decode_command(pl)
            ops.append(cmd["op"])
            b, rr = rbs[idx], int(cmd.get("base_rollout_rank", 0))
            id_d = {"hostname": f"h-{b}", "boot_id": b, "device_index": idx, "gpu_uuid": f"g-{b}-{idx}"}
            monkeypatch.setattr(ldr, "endpoint_identity_dict", lambda _d, _x=id_d: _x)
            monkeypatch.setattr(
                ldr,
                "describe_target_regions_with_rejections",
                lambda _m, _tp, _cs, _r=rr: ([{**tr_base, "target_rank": _r}], []),
            )
            ldr.control(ms[idx], pl)
            return {"success": True, "message": ms[idx].__dict__.pop("_relax_shard_p2p_reply", "")}

        drv = ColocateShardP2PDriver(
            rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=4096, device=torch.device("cpu")
        )
        drv._actor_identity = {"hostname": f"h-{ab}", "boot_id": ab, "device_index": 0, "gpu_uuid": "g-a0"}
        cand = {"w": {"shape": [8, 8], "dtype": "torch.bfloat16"}}
        pkw = dict(
            source_regions=[_src_spec(0, "w", "w", (8, 8))], all_logical_params=["w", "n"], candidate_specs=cand
        )
        out = drv.plan_and_bind(
            rollout_engines=list(range(len(ms))), rpc_caller=_rpc, enable_host_ipc_relay=True, **pkw
        )
        drv.close()
        return ms, ops, out

    sm, sops, ssc = _run_lazy("same", ["same", "same"])
    assert "prepare_rx_and_relay" not in sops and ssc.direct_replica_bytes == 128 and ssc.total_replica_bytes == 144
    for m in sm:
        assert m._relax_shard_p2p_state.pool.rx_bufs == [] and m._relax_shard_p2p_state.pool.agent is None
        m._relax_shard_p2p_state.pool.close()
    mm, mops, _ = _run_lazy("actor", ["remote", "remote"])
    p0, p1 = mm[0]._relax_shard_p2p_state.pool, mm[1]._relax_shard_p2p_state.pool
    assert "prepare_rx_and_relay" in mops and len(p0.rx_bufs) == 2 and p1.rx_bufs == []
    p0.close(), p1.close()


def test_adaptive_rx_lanes_grouped_waves_and_h2d_coalescing() -> None:
    """Verify adaptive RX lanes, Latin-square multi-wave Incast rotation,
    Colocate `sender_grouped` H2D coalescing, and per-replica coverage."""
    from relax.distributed.checkpoint_service.backends.shard_p2p import schedule as sc

    dem = {0: 400 << 20, 1: 400 << 20, **{r: 4 << 20 for r in range(2, 8)}}
    lanes = sc._allocate_adaptive_rx_lanes(list(range(8)), dem, {r: 4096 for r in range(8)}, 128 << 20)
    assert sum(c for _, c in lanes.values()) <= (128 << 20) and lanes[0][1] >= (60 << 20)
    assert all(o % 16 == 0 and c % 16 == 0 for o, c in lanes.values())

    actors, rollouts = [_ep(r, f"a{r // 2}", r % 2) for r in range(8)], [_ep(r, f"r{r}", 0, r) for r in range(4)]
    torch.manual_seed(29)
    fw = torch.randint(0, 65000, (8, 32, 64), dtype=torch.int32).to(torch.uint16)
    srcs = [_src_spec(e, f"p.{e}", f"l0.e.{e}", (32, 64)) for e in range(8)]
    tgts = [_tgt_spec(r, "wa", f"l0.e.{e}", (32, 64), soff=e * 2048, nb=32768) for r in range(4) for e in range(8)]
    gp = sc.plan_global_writes(actors, rollouts, srcs, tgts, slot_bytes=16384, min_lane_bytes=4096)
    assert gp.num_waves == 2 and len({gp.peer_order_by_src[r][0] for r in range(8)}) == 4
    sched = build_slot_schedule(actors, rollouts, srcs, tgts, slot_bytes=16384, min_lane_bytes=4096)
    rw = {r: {"wa": torch.zeros((8, 32, 64), dtype=torch.uint16)} for r in range(4)}
    execute_schedule_cpu_sim(sched.slots_by_src, {e: {f"p.{e}": fw[e].contiguous()} for e in range(8)}, rw, 16384)
    assert all(torch.equal(rw[r]["wa"], fw) for r in range(4))

    a4, r2 = [_ep(r, f"h{r // 2}", r % 2) for r in range(4)], [_ep(0, "h2", 0, 0), _ep(1, "h3", 0, 1)]
    s4 = [_src_spec(r, f"p.{r}", f"lp.{r}", (32, 64)) for r in range(4)]
    t4 = [_tgt_spec(d, f"p.{r}", f"lp.{r}", (32, 64)) for d in range(2) for r in range(4)]
    sg = build_slot_schedule(
        a4,
        r2,
        s4,
        t4,
        slot_bytes=8192,
        enable_host_ipc_relay=False,
        min_lane_bytes=4096,
        wave_strategy="sender_grouped",
    )
    assert sg.num_waves == 2 and all(len({s.wave_id for s in sg.slots_by_src[r]}) == 1 for r in range(4))
    assert all(sum(s.source_chunk.total_bytes for s in sg.slots_by_src[r]) == 4096 for r in range(4))
    aw4 = {r: {f"p.{r}": torch.randn((32, 64), dtype=torch.bfloat16)} for r in range(4)}
    rw4 = {d: {f"p.{r}": torch.zeros((32, 64), dtype=torch.bfloat16) for r in range(4)} for d in range(2)}
    execute_schedule_cpu_sim(sg.slots_by_src, aw4, rw4, 8192)
    assert all(torch.equal(rw4[d][f"p.{r}"], aw4[r][f"p.{r}"]) for d in range(2) for r in range(4))

    hs = [_src_spec(0, "ok", "ok", (4, 8)), _src_spec(0, "miss", "miss", (4, 8))]
    ht = [_tgt_spec(0, "ok", "ok", (4, 8)), _tgt_spec(1, "ok", "ok", (4, 8)), _tgt_spec(0, "miss", "miss", (4, 8))]
    het = sc.plan_global_writes([_ep(0, "a0")], [_ep(0, "r0", 0, 0), _ep(1, "r1", 0, 1)], hs, ht, slot_bytes=4096)
    assert "ok" in het.direct_logical_params and "miss" in het.fallback_logical_params


def test_multiplexed_shm_ring_and_control_sync(monkeypatch) -> None:
    """Verify `MultiplexedIpcSignalChannel` >4x ring wrap + unlink,
    `enable_replica_allgather=True` guard, and `control()` TP error sync."""
    from multiprocessing import shared_memory

    import torch.distributed as dist

    from relax.backends.sglang import shard_p2p_loader as ldr
    from relax.distributed.checkpoint_service.backends.shard_p2p import staging as st

    srcs, name = list(range(0, 16, 2)), f"rmux_{uuid.uuid4().hex[:8]}"
    leader = st.MultiplexedIpcSignalChannel(name, create=True, src_ranks=srcs)
    follower = st.MultiplexedIpcSignalChannel(name, create=False, src_ranks=srcs)
    try:
        for v in range(1, (leader._cap * 4) // len(srcs) + 2):
            for i, s in enumerate(srcs):
                leader.signal_ready(s, v, i)
            assert follower.poll_ready() == [(s, v, i) for i, s in enumerate(srcs)] and follower.poll_ready() == []
            for i, s in enumerate(reversed(srcs)):
                follower.signal_ack(s, v, i)
            assert leader.poll_ack() == [(s, v, i) for i, s in enumerate(reversed(srcs))]
    finally:
        follower.close(), leader.close()
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=name, create=False)

    drv = ColocateShardP2PDriver(
        rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=1024, device=torch.device("cpu")
    )
    with pytest.raises(NotImplementedError):
        drv.plan_and_bind(
            rollout_engines=[],
            source_regions=[],
            all_logical_params=[],
            rpc_caller=lambda *_: {},
            enable_replica_allgather=True,
        )
    drv.close()
    monkeypatch.setattr(ldr, "_get_worker_context", lambda: (0, 2, 0, object()))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    peer_err = {"ok": False, "op": "retire", "tp_rank": 1, "pp_rank": 0, "local_rank": 1, "error": "boom"}
    monkeypatch.setattr(
        dist, "all_gather_object", lambda out, local, group=None: out.__setitem__(slice(None), [local, peer_err])
    )
    with pytest.raises(RuntimeError, match="boom"):
        ldr.control(torch.nn.Linear(2, 2, bias=False), ldr.encode_command("retire"))


def test_perf_nic_affinity_routing_multicast_and_relay(monkeypatch, tmp_path) -> None:
    """Verify RoCEv2 QoS, PIX-local NIC affinity (`:port`/`=`),
    `target_regions_blob`, host-affine/DP2xPP2 routing, multicast TX dedup
    (with asymmetric mixed-dtype alignment), quant grouping, and demand
    relay."""
    from relax.backends.sglang import shard_p2p_loader as ldr
    from relax.distributed.checkpoint_service.backends.shard_p2p import schedule as sc
    from relax.distributed.checkpoint_service.backends.shard_p2p import staging as st

    env = {"NCCL_IB_GID_INDEX": "3", "NCCL_IB_SL": "5", "NCCL_IB_TC": "136", "NCCL_IB_TIMEOUT": "22"}
    cfg = st.build_ucx_engine_config(torch.device("cpu"), env=env)
    assert all(k in cfg for k in ("IB_GID_INDEX=3", "IB_SL=5", "IB_TRAFFIC_CLASS=136"))
    assert "IB_TIMEOUT=" not in cfg
    ovr = st.build_ucx_engine_config(torch.device("cpu"), env={**env, "UCX_IB_SL": "2", "UCX_IB_TRAFFIC_CLASS": "64"})
    assert "IB_SL=" not in ovr and "IB_TRAFFIC_CLASS=" not in ovr and "IB_GID_INDEX=3" in ovr

    pci, bus, ib = tmp_path / "sys/devices", tmp_path / "pci_bus", tmp_path / "ib"
    g0 = pci / "pci0000:09/0000:09:01.0/0000:0a:00.0/0000:0b:00.0/0000:0c:00.0"
    n0 = pci / "pci0000:09/0000:09:01.0/0000:0a:00.0/0000:0b:01.0/0000:0d:00.0"
    n1 = pci / "pci0000:0f/0000:0f:01.0/0000:10:00.0/0000:11:00.0/0000:12:00.0"
    for d in (g0, n0, n1, bus):
        d.mkdir(parents=True)
    (bus / "0000:0c:00.0").symlink_to(g0)
    for name, tgt in (("mlx5_bond_0", n0), ("mlx5_bond_1", n1), ("mlx5_bond_10", n1)):
        for p in ("1", "2"):
            (ib / name / "ports" / p).mkdir(parents=True)
            (ib / name / "ports" / p / "state").write_text("4: ACTIVE\n")
        (ib / name / "device").symlink_to(tgt)
    props = SimpleNamespace(pci_domain_id=0, pci_bus_id=0xC, pci_device_id=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: props)
    ib_s, bus_s = str(ib), str(bus)
    sel = lambda e, dev=0: st._select_gpu_affine_rdma_devices(
        torch.device("cuda", dev), env=e, ib_root=ib_s, pci_root=bus_s
    )
    assert sel({"NCCL_IB_HCA": "mlx5_bond"}) == "mlx5_bond_0:1"
    assert sel({"NCCL_IB_HCA": "=mlx5_bond_0:2,mlx5_bond_1:2"}) == "mlx5_bond_0:2"
    assert not st._matches_nccl_ib_hca("mlx5_bond_10", "=mlx5_bond_0:2,mlx5_bond_1:2", port="2")
    assert not st._matches_nccl_ib_hca("mlx5_bond_0", "=mlx5_bond_0:2,mlx5_bond_1:2", port="1")
    assert sel({"NCCL_IB_HCA": "^mlx5_bond_0"}) is None and sel({"UCX_NET_DEVICES": "mlx5_bond_1:1"}) is None
    # Equal-distance sibling HCAs must pick one single HCA per GPU index (no comma in NET_DEVICES)
    (ib / "mlx5_bond_0b" / "ports" / "1").mkdir(parents=True)
    (ib / "mlx5_bond_0b" / "ports" / "1" / "state").write_text("4: ACTIVE\n")
    (ib / "mlx5_bond_0b" / "device").symlink_to(n0)
    assert sel({"NCCL_IB_HCA": "mlx5_bond"}, dev=0) == "mlx5_bond_0:1"
    assert sel({"NCCL_IB_HCA": "mlx5_bond"}, dev=1) == "mlx5_bond_0b:1"

    ks = ("hf", "param", "global_shape", "offset", "shape", "storage_offset", "stride", "dtype", "itemsize", "nbytes")
    v0 = ([16, 32], [0, 0], [16, 32], 0, 32, "torch.bfloat16", 2, 1024)
    raw = [dict(zip(ks, (f"m.{i}", f"l.{i}", *v0), strict=True)) for i in range(4)]
    blob = ldr._encode_target_regions_blob(raw)
    r_b = ldr.deserialize_target_regions([{"rollout_rank": r, "target_regions_blob": blob} for r in (0, 1)])
    assert r_b == ldr.deserialize_target_regions([{"rollout_rank": r, "target_regions": raw} for r in (0, 1)])

    actors, rollouts = [_ep(r, f"a{r}", 0) for r in range(4)], [_ep(r, f"r{r}", 0, r) for r in range(4)]
    srcs = [_src_spec(a, f"l{l}", f"l{l}", (8, 8)) for a in range(4) for l in range(12)]
    tgts = [_tgt_spec(r, f"l{l}", f"l{l}", (8, 8)) for r in range(4) for l in range(12)]
    gp = sc.plan_global_writes(actors, rollouts, srcs, tgts, slot_bytes=4096)
    per_dst = {r: [s for s, lanes in gp.peer_rx_lanes_by_src.items() if r in lanes] for r in range(4)}
    assert all(len(v) == 1 for v in per_dst.values()) and {v[0] for v in per_dst.values()} == {0, 1, 2, 3}
    pp_r = [EndpointIdentity(r, f"r{r}", f"br{r}", 0, replica_id=r // 2, tp_rank=0, pp_rank=r % 2) for r in range(4)]
    ps = [_src_spec(a, f"p{a // 2}.l{l}", f"p{a // 2}.l{l}", (8, 8)) for a in range(4) for l in range(8)]
    pt = [_tgt_spec(r, f"p{r % 2}.l{l}", f"p{r % 2}.l{l}", (8, 8)) for r in range(4) for l in range(8)]
    gp_pp = sc.plan_global_writes(actors, pp_r, ps, pt, slot_bytes=4096)
    assert all(len(gp_pp.src_write_arrays[a]) > 0 for a in range(4))

    _reg = lambda sh, sz: TensorRegion(MatrixShard((0, 0), sh), sh[1], sz, 0)
    _rs = lambda p, lp, sh, dt, sz, q=None: SourceRegionSpec(0, p, lp, _reg(sh, sz), dt, q)
    _rt = lambda r, p, lp, sh, dt, sz: TargetRegionSpec(r, p, lp, _reg(sh, sz), dt, sh[0] * sh[1] * sz)
    actor, ar = [actors[0]], [_ep(r, f"r{r}", 0, 0) for r in range(3)]
    e0, e1 = "layers.0.mlp.experts.0.x", "layers.0.mlp.experts.1.y"
    a_s = [_rs("x", e0, (1, 3), "torch.uint8", 1), _rs("y", e1, (1, 4), "torch.float32", 4)]
    a_t = [_rt(r, "x", e0, (1, 3), "torch.uint8", 1) for r in range(3)]
    a_t += [_rt(r, "y", e1, (1, 4), "torch.float32", 4) for r in (1, 2)]
    s24 = build_slot_schedule(actor, ar, a_s, a_t, slot_bytes=24, min_lane_bytes=24)
    assert len(s24.slots_by_src[0]) == 1 and tuple(pw.tx_offset for pw in s24.slots_by_src[0][0].remote_writes) == (
        0,
        4,
        4,
    )
    assert all(op.dst_offset % op.itemsize == 0 for op in s24.slots_by_src[0][0].remote_packs)
    aw0 = {"x": torch.tensor([[1, 2, 3]], dtype=torch.uint8), "y": torch.tensor([[1.5, -2.0, 3.25, 4.0]])}
    rw = {r: {k: torch.zeros_like(aw0[k]) for k in (("x", "y") if r else ("x",))} for r in range(3)}
    execute_schedule_cpu_sim(s24.slots_by_src, {0: aw0}, rw, 24)
    assert all(torch.equal(rw[r][k], aw0[k]) for r in range(3) for k in rw[r])
    assert len(build_slot_schedule(actor, ar, a_s, a_t, slot_bytes=23, min_lane_bytes=23).slots_by_src[0]) == 2

    q_s = [_rs(f"l{i}", f"l{i}", (16, 32), "torch.bfloat16", 2, "fp8" if i % 2 else None) for i in range(4)]
    q_t = [_tgt_spec(0, f"l{i}", f"l{i}", (16, 32)) for i in range(4)]
    qs = build_slot_schedule(actor, [ar[0]], q_s, q_t, slot_bytes=16384).slots_by_src[0]
    assert len(qs) == 2 and {s.source_chunk.quant_mode for s in qs} == {None, "fp8"}
    ds = [_src_spec(0, "a", "a", (16, 32)), _src_spec(0, "e", "layers.0.mlp.experts.3.weight", (256, 128))]
    dt = [_tgt_spec(r, "a", "a", (16, 32)) for r in range(4)]
    dt.append(_tgt_spec(3, "e", "layers.0.mlp.experts.3.weight", (256, 128)))
    r4 = [_ep(r, "r0", r, 0) for r in range(4)]
    gp_d = sc.plan_global_writes(actor, r4, ds, dt, slot_bytes=131072, enable_host_ipc_relay=True)
    assert set(gp_d.dst_to_relay_by_src[0].values()) == {3}


def test_hy4_shard_p2p_audit_preserves_only_base_assets_and_refreshes_graph_buffers():
    from torch import nn

    from relax.backends.sglang.shard_p2p_loader import _handle_fingerprints, _handle_zero_params
    from relax.models.hy_v4_flash.sglang.model import FlashEngram, FlashIndexPool, HYV4FlashForConditionalGeneration

    def bare(cls):
        module = cls.__new__(cls)
        nn.Module.__init__(module)
        return module

    model = bare(HYV4FlashForConditionalGeneration)
    model.visual = nn.Linear(4, 4)
    model.model = nn.Module()
    model.model.start_layer = model.model.end_layer = 0
    index = model.model.indexer = bare(FlashIndexPool)
    index.key_value_projection = nn.Linear(2, 3, bias=False)
    index.key_gating = nn.Linear(2, 3, bias=False)
    index.token_key_projection = nn.Linear(2, 3, bias=False)
    index.head_weight_projection = nn.Linear(2, 1, bias=False)
    index._weights_t = None
    index._key_head_weight = None
    engram = model.model.engram_layer = bare(FlashEngram)
    table = engram.multi_head_embedding = nn.Embedding(4, 2)
    table.weight_scale_inv = nn.Parameter(torch.ones(4))
    engram.key_projs = nn.ModuleList([nn.Linear(2, 3)])
    engram.value_proj = nn.Linear(2, 3)
    engram._fused_kv = None
    model.begin_weight_update()
    model.end_weight_update()
    assert index._weights_t is None and engram._fused_kv is None
    with torch.inference_mode():
        buffers = [*index._transposed_weights(), torch.zeros(4, 2), torch.zeros(6, 2), torch.zeros(6)]
        index._key_head_weight = buffers[2]
        engram._fused_kv = tuple(buffers[3:])
        ptrs = [b.data_ptr() for b in buffers]
        baseline = _handle_fingerprints(model, 0)["fingerprints"]
        model.begin_weight_update()
        _handle_zero_params(model, 0)
        after = _handle_fingerprints(model, 0)["fingerprints"]
        assert len(baseline) == len(after) == len(list(model.parameters()))
        for name, param in model.named_parameters():
            if name.startswith("visual.") or ".multi_head_embedding." in name:
                assert baseline[name] == after[name]
            else:
                assert not param.count_nonzero()
                param.fill_(len(name))
        model.end_weight_update()
        assert ptrs == [b.data_ptr() for b in (*index._weights_t, index._key_head_weight, *engram._fused_kv)]
        expected = [
            index.key_value_projection.weight.T,
            index.key_gating.weight.T,
            torch.cat([index.token_key_projection.weight, index.head_weight_projection.weight]),
            torch.cat([engram.key_projs[0].weight, engram.value_proj.weight]),
            torch.cat([engram.key_projs[0].bias, engram.value_proj.bias]),
        ]
        for got, want in zip(buffers, expected, strict=True):
            assert torch.equal(got, want)


def test_stacked_expert_export_and_fallback_keep_all_ep_shards(monkeypatch):
    from relax.backends.megatron.weight_update import hf_weight_iterator_bridge as bridge
    from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source as source

    name = "module.module.stage.model.layers.7.mlp.experts.down_proj"
    full = torch.arange(48, dtype=torch.bfloat16).reshape(8, 3, 2)
    shards = full.chunk(2)
    info = SimpleNamespace(
        name=name,
        dtype=full.dtype,
        src_rank=0,
        shape=shards[0].shape,
        size=shards[0].nbytes,
        attrs={"stacked_expert_shards": 2},
    )
    group = object()
    monkeypatch.setattr(bridge.mpu, "get_expert_model_parallel_group", lambda: group)
    monkeypatch.setattr(bridge.dist, "get_world_size", lambda g: 2 if g is group else 1)
    seen = []

    def gather(out, local, group):
        seen.append(local)
        out.copy_(full)

    monkeypatch.setattr(bridge.dist, "all_gather_into_tensor", gather)
    for rank in (0, 1):
        (value,) = bridge._load_to_gpu([info], {"v": shards[rank]}, {name: "v"}, torch.device("cpu"), rank)
        if not rank:
            assert torch.equal(value, full)
    bridge._load_to_gpu([info], {}, {}, torch.device("cpu"), 2)
    assert len(seen) == 2 and all(torch.equal(t, shards[i]) for i, t in enumerate(seen))

    iterator = SimpleNamespace(
        _bridge_converter=SimpleNamespace(convert=lambda k, t: [(k, t)]),
        _vanilla_key_map={name: "v"},
        _expert_buckets=[[info]],
        _non_expert_buckets=[],
    )
    src = UnifiedMegatronSource(iterator, SimpleNamespace(vocab_size=None))
    coords = (0, 0, 0, 0, 1, 0, 1)
    owners = [(1, (0, 1, 1, 0, 1, 0, 1), [name]), (0, coords, [name])]
    monkeypatch.setattr(source, "_gather_global_direct_megatron", lambda **kw: (frozenset(), owners))
    _, size = src.finalize_fallback_plan(
        rank=0,
        world_size=2,
        gloo_group=None,
        local_megatron_to_logical={},
        direct_logical_params=frozenset(),
        parallel_coords=coords,
    )
    assert size == src.logical_model_bytes(parallel_coords=coords) == full.nbytes

    def gather_named(pairs, **kwargs):
        if pairs[0][0].startswith("0\x00"):
            return [("1\x00" + name, shards[1]), *pairs]
        return pairs

    monkeypatch.setattr(source, "_gloo_gather_named_tensors", gather_named)
    chunks = list(src.iter_fallback_hf_chunks({"v": shards[0]}, gloo_group=None, chunk_bytes=1024))
    assert torch.equal(chunks[0][0][1], full)


def test_async_bridge_experts_merge_only_stacked_ep_shards(monkeypatch):
    from types import SimpleNamespace

    from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source as src

    monkeypatch.setattr(src, "_normalize_global_name", lambda name: name)
    converter = SimpleNamespace(
        _lookup_task=lambda name: (
            name,
            SimpleNamespace(mapping=SimpleNamespace(stacked_expert_shards=8 if name == "stack" else None)),
        )
    )
    buckets = [[("stack", torch.full((64, 2, 3), rank)), (f"expert{rank}", torch.tensor(rank))] for rank in range(8)]
    merged = list(src.iter_bridge_experts(buckets, converter, frozenset()))
    assert [key for key, _ in merged] == ["stack"] + [f"expert{i}" for i in range(8)]
    assert torch.equal(merged[0][1][:, 0, 0], torch.arange(8).repeat_interleave(64))
    assert len(list(src.iter_bridge_experts(buckets, converter, frozenset({"stack"})))) == 8
    buckets[1][0] = ("wrong", buckets[1][0][1])
    with pytest.raises(ValueError, match="Inconsistent stacked EP"):
        list(src.iter_bridge_experts(buckets, converter, frozenset()))


def test_shard_control_retire_does_not_block_explicit_reconnect(monkeypatch):
    from unittest.mock import Mock

    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager

    from relax.distributed.checkpoint_service.backends.shard_p2p.common import SHARD_P2P_LOADER
    from relax.distributed.checkpoint_service.backends.shard_p2p.protocol import encode_command

    monkeypatch.setattr("sglang.srt.managers.scheduler_components.weight_updater.get_parallel", Mock())
    manager = SchedulerWeightUpdaterManager(
        tp_worker=Mock(),
        draft_worker=None,
        memory_saver_adapter=None,
        flush_cache=Mock(),
        is_fully_idle=Mock(),
        scheduler=Mock(),
    )
    manager.tp_worker.deserialize_own_rank.side_effect = lambda value: value
    model = torch.nn.Module()
    model.begin_weight_update = Mock()
    runner = SimpleNamespace(model=model, weight_updater=Mock())
    runner.weight_updater.get_model.return_value = model
    runner.weight_updater.update_weights_from_tensor.return_value = (True, "ok")
    manager.tp_worker.weight_update_runners.return_value = [("target", runner)]
    monkeypatch.setattr(torch.distributed, "barrier", lambda **_: None)

    def control(op):
        req = SimpleNamespace(
            selector="target",
            load_format=SHARD_P2P_LOADER,
            weight_version=None,
            serialized_named_tensors=encode_command(op),
            flush_cache=False,
        )
        assert manager.update_weights_from_tensor(req).success

    control("execute_sync")
    runner.weight_updater.begin_weight_update.assert_called_once()
    manager.finalize_pending_bf16_weights()
    runner.weight_updater.end_weight_update.assert_called_once()
    control("retire")
    assert not manager._legacy_weight_update_runners
    assert manager.begin_weight_update(SimpleNamespace(selector="target")).success


def test_hy4_prefill_refresh_retains_graph_address(monkeypatch):
    from relax.models.hy_v4_flash.sglang import hy4_ihc

    monkeypatch.setattr(hy4_ihc, "_fn3_cache", {})
    weight = torch.randn(8, 64)
    hy4_ihc.refresh_hc_fn(weight)
    assert not hy4_ihc._fn3_cache
    split = hy4_ihc._split_hc_fn(weight)
    weight.copy_(torch.randn_like(weight))
    hy4_ihc.refresh_hc_fn(weight)
    assert split is hy4_ihc._split_hc_fn(weight)
    torch.testing.assert_close(split.float().sum(0)[:, :8].t(), weight)


@pytest.mark.parametrize("receiver_ep", [1, 2, 4])
@pytest.mark.parametrize("actor_fwd_only", [True, False])
def test_raw_stacked_expert_broadcast_reshards_for_actor_fwd_ref(monkeypatch, receiver_ep, actor_fwd_only):
    from unittest.mock import Mock

    from relax.distributed.checkpoint_service import utils
    from relax.distributed.checkpoint_service.backends import device_direct

    name = "module.stage.model.layers.1.mlp.experts.gate_up_proj"
    full = torch.arange(24, dtype=torch.float32).view(4, 3, 2)
    backend = object.__new__(device_direct.DeviceDirectBackend)
    backend.device = "cpu"
    backend._use_bridge = True
    backend._bridge_converter = Mock()
    backend._bridge_converter._lookup_task.return_value = (
        name,
        SimpleNamespace(mapping=SimpleNamespace(stacked_expert_shards=2)),
    )
    backend._megatron = Mock()
    backend._megatron.mpu.get_expert_model_parallel_world_size.return_value = 2
    backend._sync_pp_src_action = lambda send, **kwargs: send()
    backend._update_bucket_weights_from_distributed_for_actor_fwd_ref = Mock()
    backend._update_bucket_weights_from_distributed = Mock()

    def gather_names(output, names, **kwargs):
        output[:] = [names, names]

    def gather(output, local, **kwargs):
        output[0].copy_(local)
        output[1].copy_(full[2:])
        return Mock()

    monkeypatch.setattr(device_direct.dist, "all_gather_object", gather_names)
    monkeypatch.setattr(device_direct.dist, "all_gather", gather)
    backend._update_expert_bucket_weights_from_distributed(
        [(name, full[:2])], actor_fwd_only=actor_fwd_only, skip_rollout_names=frozenset({name})
    )
    backend._bridge_converter.convert.assert_not_called()
    (weights,) = backend._update_bucket_weights_from_distributed_for_actor_fwd_ref.call_args.args
    assert [key for key, _ in weights] == [name]
    args = SimpleNamespace(num_experts=4, expert_model_parallel_size=receiver_ep)
    target = torch.nn.Parameter(torch.empty(4 // receiver_ep, 3, 2))
    target.stacked_expert_shards = receiver_ep
    model = SimpleNamespace(
        named_parameters=lambda: [(name.removeprefix("module."), target)], named_buffers=lambda: []
    )
    for rank, expected in enumerate(full.chunk(receiver_ep)):
        monkeypatch.setattr(utils.mpu, "get_expert_model_parallel_rank", lambda rank=rank: rank)
        utils.load_weight(args, [model], weights)
        torch.testing.assert_close(target, expected)
