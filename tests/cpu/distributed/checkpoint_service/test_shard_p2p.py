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

    src_fn = lambda: [("a", t1), ("b", t2)]  # noqa: E731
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
    simulated_entries = [(r, (0, r, r // 2, r % 2, 2, 0, 1, 0), [info_a_log.name], {}) for r in range(8)]
    coords_by_rank = {r: coords for r, coords, _, _ in simulated_entries}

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

    _handle_bind_schedule(model, {"actor_endpoints": {"0": meta_a_v1, "1": meta_b_v1}, "slots_by_dst": {}}, 0)
    assert agent.added == [b"actor-r0-v1", b"actor-r1-v1"]
    assert agent.removed == []

    # Unchanged metadata reuses existing peers with zero add/remove churn
    _handle_bind_schedule(model, {"actor_endpoints": {"0": meta_a_v1, "1": meta_b_v1}, "slots_by_dst": {}}, 0)
    assert agent.added == [b"actor-r0-v1", b"actor-r1-v1"]
    assert agent.removed == []

    # Recovery re-bind: peer 0 replaced, peer 1 removed -> both old agents unregistered
    _handle_bind_schedule(model, {"actor_endpoints": {"0": meta_a_v2}, "slots_by_dst": {}}, 0)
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


def test_gpu_fallback_exports_ple_via_iter_ple_shards_without_full_tp_gather(monkeypatch) -> None:
    """PLE fallback parameters must preserve PP broadcast and stream via
    `converter.iter_ple_shards()` in original order without entering
    `all_gather_params_async()`."""
    import sys
    import types

    from relax.distributed.checkpoint_service.backends.shard_p2p.unified_source import (
        UnifiedMegatronSource,
        _FallbackPlanItem,
    )

    ple_suffix = ".per_layer_embedding.ple_embedding.ngram_embedding.weight"
    ple_name = f"module.embedding{ple_suffix}"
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
    fake_bridge._QWEN4EXP_PLE_TABLE_SUFFIX = ple_suffix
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


def _ep(rank: int, host: str, local: int = 0, *, rep: int = 0, tp: int = 0) -> EndpointIdentity:
    return EndpointIdentity(
        rank=rank, hostname=host, boot_id=f"b-{host}", local_rank=local, replica_id=rep, tp_rank=tp
    )


def _src_spec(
    rank: int, param: str, logical: str, shape: tuple[int, int], off: tuple[int, int] = (0, 0)
) -> SourceRegionSpec:
    return SourceRegionSpec(
        rank, param, logical, TensorRegion(MatrixShard(off, shape), shape[1], 2, 0), "torch.bfloat16"
    )


def _tgt_spec(
    rank: int,
    param: str,
    logical: str,
    shape: tuple[int, int],
    off: tuple[int, int] = (0, 0),
    *,
    storage_off: int = 0,
    nbytes: int | None = None,
) -> TargetRegionSpec:
    return TargetRegionSpec(
        rank,
        param,
        logical,
        TensorRegion(MatrixShard(off, shape), shape[1], 2, storage_off),
        "torch.bfloat16",
        nbytes=nbytes if nbytes is not None else shape[0] * shape[1] * 2,
    )


def _make_retire_engine(ops: list[str], *, fail_retire: bool = False, method: str = "make_request"):
    from relax.backends.sglang.shard_p2p_loader import decode_command

    def _remote(*args, **kwargs):
        body = args[1] if len(args) > 1 else kwargs
        ops.append(str(decode_command(body["serialized_named_tensors"][0])["op"]))

        def _resolve():
            if fail_retire:
                raise RuntimeError("engine crashed during retire")
            return {"success": True, "message": '{"op":"retire","replies":[]}'}

        return _resolve

    return SimpleNamespace(**{method: SimpleNamespace(remote=_remote)})


def test_lane_aware_strided_packing_and_binary_scatter_codec_with_relay() -> None:
    """Lane-aware coalescing shares one H2D across multi-replica chunks, and
    `<11q` binary scatter codecs round-trip local, remote, relay leader
    (including leader-only slots), and relay follower metadata identically."""
    import base64
    import zlib

    from relax.backends.sglang.shard_p2p_loader import (
        decode_dst_scatters_binary,
        encode_src_dst_scatters_binary,
        pack_rank_dst_chunks,
        unpack_rank_dst_chunks,
    )
    from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import (
        RectOp,
        SourceChunkSpec,
        TransferSlot,
        pack_source_slots,
        plan_global_writes,
    )

    actors = [_ep(r, "n0", r) for r in range(4)]
    rollouts_2h = [_ep(r, f"n{1 + r // 2}", r % 2, rep=r // 2, tp=r % 2) for r in range(4)]
    rollouts_1h = [_ep(r, "n1", r, rep=r // 2, tp=r % 2) for r in range(4)]
    torch.manual_seed(17)
    full_w2 = torch.randint(0, 65000, (4, 32, 64), dtype=torch.int32).to(torch.uint16)
    srcs = [_src_spec(e, f"meg.w2.{e}", f"layers.0.experts.{e}.w2", (32, 64)) for e in range(4)]
    tgts = [
        _tgt_spec(
            r, "sgl.w2", f"layers.0.experts.{e}.w2", (32, 32), (0, (r % 2) * 32), storage_off=e * 1024, nbytes=4 * 2048
        )
        for r in range(4)
        for e in range(4)
    ]

    slot_bytes = 8192
    for use_relay in (False, True):
        cur_rollouts = rollouts_1h if use_relay else rollouts_2h
        gplan = plan_global_writes(
            actors, cur_rollouts, srcs, tgts, slot_bytes=slot_bytes, enable_host_ipc_relay=use_relay
        )
        dst_index = {n: i for i, n in enumerate(gplan.dst_param_table)}
        slots_by_src, chunks_by_dst = {}, {r: [] for r in range(4)}
        for r in range(4):
            src_ptab, writes_z, rx_lanes, d2r, rwave, porder = gplan.encode_src_payload(r)
            slots, loc_b, rem_b = pack_source_slots(
                r,
                slot_bytes=slot_bytes,
                src_param_table=src_ptab,
                dst_param_table=gplan.dst_param_table,
                quant_table=gplan.quant_table,
                writes_data=writes_z,
                peer_rx_lane=rx_lanes,
                dst_to_relay=d2r,
                relay_wave=rwave,
                peer_order=porder,
            )
            assert loc_b == 0 and rem_b == (4096 if use_relay else 8192)
            assert len(slots) == 1 and slots[0].source_chunk.total_bytes == 4096
            slots_by_src[r] = slots
            for dst_r, raw in unpack_rank_dst_chunks(
                pack_rank_dst_chunks(encode_src_dst_scatters_binary(slots, dst_index))
            ):
                chunks_by_dst[dst_r].append(raw)

        ref = build_slot_schedule(
            actors, cur_rollouts, srcs, tgts, slot_bytes=slot_bytes, enable_host_ipc_relay=use_relay
        )
        for dst_r in range(4):
            b64 = base64.b64encode(zlib.compress(b"".join(chunks_by_dst[dst_r]), level=1)).decode("ascii")
            decoded = decode_dst_scatters_binary(b64, dst_r, gplan.dst_param_table)
            key = lambda ss: [
                (
                    s.src_rank,
                    s.slot_id,
                    s.remote_scatters.get(dst_r, ()),
                    s.relay_followers.get(dst_r, ()),
                    s.relay_sources.get(dst_r),
                )
                for s in ss
            ]
            assert key(decoded) == key(ref.slots_by_dst[dst_r])

        actor_w = {e: {f"meg.w2.{e}": full_w2[e].contiguous()} for e in range(4)}
        rollout_w = {r: {"sgl.w2": torch.zeros((4, 32, 32), dtype=torch.uint16)} for r in range(4)}
        execute_schedule_cpu_sim(slots_by_src, actor_w, rollout_w, slot_bytes)
        for r in range(4):
            assert torch.equal(rollout_w[r]["sgl.w2"], full_w2[:, :, (r % 2) * 32 : ((r % 2) + 1) * 32])

    # Leader-only relay slot (0 own remote_scatters, only relay_followers) must round-trip
    leader_only = TransferSlot(
        7,
        3,
        SourceChunkSpec(7, (), 0),
        {},
        (),
        (),
        {5: (RectOp("rx_buf", "p0", 0, 0, 2, 8, 8, 8, 2),)},
        {2: (5,)},
        {5: 2},
    )
    blobs = encode_src_dst_scatters_binary([leader_only], {"p0": 0})
    dec_l = decode_dst_scatters_binary(base64.b64encode(zlib.compress(blobs[2], level=1)).decode("ascii"), 2, ["p0"])
    dec_f = decode_dst_scatters_binary(base64.b64encode(zlib.compress(blobs[5], level=1)).decode("ascii"), 5, ["p0"])
    assert (
        len(dec_l) == 1
        and dec_l[0].slot_id == 7
        and dec_l[0].remote_scatters == {}
        and dec_l[0].relay_followers == {2: (5,)}
    )
    assert len(dec_f) == 1 and dec_f[0].relay_sources == {5: 2} and len(dec_f[0].remote_scatters[5]) == 1


def test_lazy_rx_allocation_skips_single_node_and_relay_followers(monkeypatch) -> None:
    """Single-node Rollout ranks and multi-node relay followers must NOT
    allocate `rx_buf` or NIXL agents while reporting exact `direct_pct`."""
    from relax.backends.sglang import shard_p2p_loader as loader
    from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import ColocateShardP2PDriver

    class _ToyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_direct = torch.nn.Parameter(torch.zeros((8, 8), dtype=torch.bfloat16))
            self.norm_fb = torch.nn.Parameter(torch.zeros((8,), dtype=torch.bfloat16))

    def _run_case(actor_boot: str, rollout_boots: list[str]):
        models, ops_seen = [_ToyModel() for _ in rollout_boots], []
        monkeypatch.setattr(loader, "_get_worker_context", lambda: (0, 0, 0, None))

        def _rpc(idx: int, payload):
            cmd = loader.decode_command(payload)
            ops_seen.append(cmd["op"])
            b = rollout_boots[idx]
            monkeypatch.setattr(
                loader,
                "endpoint_identity_dict",
                lambda _d, _b=b, _i=idx: {
                    "hostname": f"host-{_b}",
                    "boot_id": _b,
                    "device_index": _i,
                    "gpu_uuid": f"g-{_b}-{_i}",
                },
            )
            rr = int(cmd.get("base_rollout_rank", 0))
            monkeypatch.setattr(
                loader,
                "describe_target_regions_with_rejections",
                lambda _m, _tp, _cs, _rr=rr: (
                    [
                        {
                            "target_rank": _rr,
                            "param": "w_direct",
                            "hf": "w_direct",
                            "offset": [0, 0],
                            "shape": [8, 8],
                            "stride": 8,
                            "itemsize": 2,
                            "storage_offset": 0,
                            "dtype": "torch.bfloat16",
                            "nbytes": 128,
                        }
                    ],
                    [],
                ),
            )
            loader.control(models[idx], payload)
            return {"success": True, "message": models[idx].__dict__.pop("_relax_shard_p2p_reply", "")}

        driver = ColocateShardP2PDriver(
            rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=4096, device=torch.device("cpu")
        )
        driver._actor_identity = {
            "hostname": f"host-{actor_boot}",
            "boot_id": actor_boot,
            "device_index": 0,
            "gpu_uuid": "g-a0",
        }
        sched = driver.plan_and_bind(
            rollout_engines=list(range(len(models))),
            source_regions=[_src_spec(0, "w_direct", "w_direct", (8, 8))],
            all_logical_params=["w_direct", "norm_fb"],
            rpc_caller=_rpc,
            candidate_specs={"w_direct": {"shape": [8, 8], "dtype": "torch.bfloat16"}},
            enable_host_ipc_relay=True,
        )
        driver.close()
        return models, ops_seen, sched

    # Single-node: 0 prepare_rx_and_relay RPCs, 0 rx_bufs, exact direct/total replica bytes
    s_models, s_ops, s_sched = _run_case("same", ["same", "same"])
    assert (
        "prepare_rx_and_relay" not in s_ops
        and s_sched.direct_replica_bytes == 128
        and s_sched.total_replica_bytes == 144
    )
    for m in s_models:
        assert m._relax_shard_p2p_state.pool.rx_bufs == [] and m._relax_shard_p2p_state.pool.agent is None
        m._relax_shard_p2p_state.pool.close()

    # Multi-node relay: ONLY elected Relay Leader allocates rx_bufs; Follower allocates 0
    m_models, m_ops, _ = _run_case("actor", ["remote", "remote"])
    assert "prepare_rx_and_relay" in m_ops
    st0, st1 = m_models[0]._relax_shard_p2p_state, m_models[1]._relax_shard_p2p_state
    assert len(st0.pool.rx_bufs) == 2 and st1.pool.rx_bufs == []
    assert st0.slots[0].relay_followers == {0: (1,)} and st1.slots[0].relay_sources == {1: 0}
    st0.pool.close()
    st1.pool.close()


def test_adaptive_demand_weighted_rx_lanes_and_grouped_waves_incast_rotation() -> None:
    """Verify demand-weighted RX water-filling, Latin-square multi-wave
    scheduling, rotated peer order, and strided TP-parity wave coloring."""
    from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import (
        _allocate_adaptive_rx_lanes,
        plan_global_writes,
    )

    slot_128m = 128 * 1024 * 1024
    lanes = _allocate_adaptive_rx_lanes(
        list(range(8)),
        {0: 400 << 20, 1: 400 << 20, **{r: 4 << 20 for r in range(2, 8)}},
        {r: 4096 for r in range(8)},
        slot_128m,
    )
    assert (
        sum(c for _, c in lanes.values()) <= slot_128m
        and lanes[0][1] >= 60 << 20
        and lanes[1][1] >= 60 << 20
        and all(lanes[r][1] <= 4 << 20 for r in range(2, 8))
    )
    spans = sorted((o, o + c) for o, c in lanes.values())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))

    lanes_fit = _allocate_adaptive_rx_lanes(
        list(range(6)),
        {0: 60 << 20, 1: 60 << 20, **{r: 2 << 20 for r in range(2, 6)}},
        {r: 4096 for r in range(6)},
        slot_128m,
    )
    assert lanes_fit[0][1] == 60 << 20 and all(lanes_fit[r][1] == 2 << 20 for r in range(2, 6))

    # Multi-wave Latin square + rotated peer order + bit-exact CPU sim
    actors = [_ep(r, f"a{r // 2}", r % 2) for r in range(8)]
    rollouts = [_ep(r, f"r{r}", 0, rep=r) for r in range(4)]
    torch.manual_seed(29)
    full_w = torch.randint(0, 65000, (8, 32, 64), dtype=torch.int32).to(torch.uint16)
    srcs = [_src_spec(e, f"p.{e}", f"layers.0.exp.{e}", (32, 64)) for e in range(8)]
    tgts = [
        _tgt_spec(r, "w_all", f"layers.0.exp.{e}", (32, 64), storage_off=e * 2048, nbytes=8 * 4096)
        for r in range(4)
        for e in range(8)
    ]

    gplan = plan_global_writes(actors, rollouts, srcs, tgts, slot_bytes=16384, min_lane_bytes=4096)
    assert gplan.num_waves == 2 and len({gplan.peer_order_by_src[r][0] for r in range(8)}) == 4
    assert all(cap == 4096 for lanes_r in gplan.peer_rx_lanes_by_src.values() for _, cap in lanes_r.values())

    sched = build_slot_schedule(actors, rollouts, srcs, tgts, slot_bytes=16384, min_lane_bytes=4096)
    assert sched.num_waves == 2
    for slots in sched.slots_by_src.values():
        assert [s.slot_id for s in slots] == list(range(len(slots))) and {s.wave_id for s in slots} == {0, 1}
    actor_w = {e: {f"p.{e}": full_w[e].contiguous()} for e in range(8)}
    rollout_w = {r: {"w_all": torch.zeros((8, 32, 64), dtype=torch.uint16)} for r in range(4)}
    execute_schedule_cpu_sim(sched.slots_by_src, actor_w, rollout_w, 16384)
    assert all(torch.equal(rollout_w[r]["w_all"], full_w) for r in range(4))

    # Strided TP-parity regression: {0,4}->dst 0 ... must split into 2 waves without collision
    strided = plan_global_writes(
        [_ep(r, "a0", r) for r in range(8)],
        [_ep(r, "r0", r, tp=r) for r in range(4)],
        [_src_spec(r, f"sp.{r}", f"lp.{r}", (64, 64)) for r in range(8)],
        [_tgt_spec(r % 4, f"tp.{r}", f"lp.{r}", (64, 64)) for r in range(8)],
        slot_bytes=8192,
        enable_host_ipc_relay=False,
        min_lane_bytes=6144,
    )
    assert strided.num_waves == 2
    for r in range(4):
        assert strided.relay_wave_by_src[r][r] != strided.relay_wave_by_src[r + 4][r]
        assert strided.peer_rx_lanes_by_src[r][r] == strided.peer_rx_lanes_by_src[r + 4][r] == (0, 8192)


def test_resolve_max_inflight_writes_and_ensure_rx_idempotent(monkeypatch) -> None:
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import (
        DEFAULT_MAX_INFLIGHT_RDMA_WRITES,
        StagingPool,
        _resolve_max_inflight_writes,
    )

    monkeypatch.delenv("RELAX_SHARD_P2P_MAX_INFLIGHT_WRITES", raising=False)
    assert (
        _resolve_max_inflight_writes(None) == DEFAULT_MAX_INFLIGHT_RDMA_WRITES and _resolve_max_inflight_writes(2) == 2
    )
    monkeypatch.setenv("RELAX_SHARD_P2P_MAX_INFLIGHT_WRITES", "0")
    assert _resolve_max_inflight_writes(None) == 0
    monkeypatch.setenv("RELAX_SHARD_P2P_MAX_INFLIGHT_WRITES", "6")
    assert _resolve_max_inflight_writes(None) == 6

    pool = StagingPool(torch.device("cpu"), slot_bytes=1024, allocate_rx=False, allocate_static_meta=True)
    assert pool.rx_bufs == []
    pool.ensure_rx_allocated()
    ptr0 = pool.rx_bufs[0].data_ptr()
    pool.ensure_rx_allocated()
    assert len(pool.rx_bufs) == 2 and pool.rx_bufs[0].data_ptr() == ptr0
    pool.close()


def _mux_shm_stress_follower(name: str, src_ranks: list[int], rounds: int) -> None:
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import MultiplexedIpcSignalChannel

    ch = MultiplexedIpcSignalChannel(name, create=False, src_ranks=src_ranks)
    try:
        for idx in range(rounds):
            src = src_ranks[idx % len(src_ranks)]
            while True:
                evts = ch.poll_ready()
                if evts:
                    assert evts == [(src, 1, idx)], f"torn read: {evts}"
                    ch.signal_ack(src, 1, idx)
                    break
    finally:
        ch.close()


def test_multiplexed_relay_shm_ring_wrap_and_abort_sentinel() -> None:
    """`MultiplexedIpcSignalChannel` wraps cleanly across >4x capacity,
    survives concurrent 2-process polling without tearing, propagates
    `ABORT_SLOT_ID`, and unlinks cleanly."""
    import multiprocessing as mp
    import time
    import uuid
    from multiprocessing import shared_memory

    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import (
        ABORT_SLOT_ID,
        MultiplexedIpcSignalChannel,
    )

    src_ranks, name = list(range(0, 32, 2)), f"rmux_{uuid.uuid4().hex[:8]}"
    leader = MultiplexedIpcSignalChannel(name, create=True, src_ranks=src_ranks)
    follower = MultiplexedIpcSignalChannel(name, create=False, src_ranks=src_ranks)
    try:
        assert follower.poll_ready() == [] and leader.poll_ack() == []
        for v in range(1, (leader._cap * 4) // len(src_ranks) + 3):
            for idx, s in enumerate(src_ranks):
                leader.signal_ready(s, v, idx)
            assert (
                follower.poll_ready() == [(s, v, idx) for idx, s in enumerate(src_ranks)]
                and follower.poll_ready() == []
            )
            for idx, s in enumerate(reversed(src_ranks)):
                follower.signal_ack(s, v, idx)
            assert (
                leader.poll_ack() == [(s, v, idx) for idx, s in enumerate(reversed(src_ranks))]
                and leader.poll_ack() == []
            )
        leader.signal_ready(src_ranks[0], 99, ABORT_SLOT_ID)
        assert follower.poll_ready() == [(src_ranks[0], 99, ABORT_SLOT_ID)]
        follower.signal_ack(src_ranks[-1], 99, ABORT_SLOT_ID)
        assert leader.poll_ack() == [(src_ranks[-1], 99, ABORT_SLOT_ID)]
    finally:
        follower.close()
        leader.close()
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=name, create=False)

    # Concurrent 2-process stress (>150 wraps) catching torn stores
    s_name, s_srcs, s_rounds = f"rmuxs_{uuid.uuid4().hex[:8]}", [0, 3], 5000
    s_leader = MultiplexedIpcSignalChannel(s_name, create=True, src_ranks=s_srcs)
    proc = mp.get_context("spawn").Process(target=_mux_shm_stress_follower, args=(s_name, s_srcs, s_rounds))
    proc.start()
    try:
        deadline = time.monotonic() + 15.0
        for idx in range(s_rounds):
            s = s_srcs[idx % len(s_srcs)]
            s_leader.signal_ready(s, 1, idx)
            while not (acks := s_leader.poll_ack()):
                if not proc.is_alive() and proc.exitcode not in (None, 0):
                    raise AssertionError(f"follower exited early with code={proc.exitcode}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"timed out waiting for follower ack at idx={idx}")
            assert acks == [(s, 1, idx)]
        proc.join(timeout=15.0)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join()
        s_leader.close()


def test_logical_direct_pct_invariant_across_rollout_tp_and_modes() -> None:
    """`direct_pct` measures single-replica logical bytes independently of
    Rollout TP."""
    from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import plan_global_writes
    from relax.distributed.checkpoint_service.backends.shard_p2p.unified_source import compute_logical_model_bytes

    w_direct, w_norm = torch.zeros((16, 8), dtype=torch.bfloat16), torch.zeros((16,), dtype=torch.bfloat16)
    w_direct.tensor_model_parallel = w_norm.tensor_model_parallel = False
    logical_total = compute_logical_model_bytes(
        [("layer.weight", w_direct), ("layer.norm", w_norm)], parallel_coords=(0, 0, 0, 0, 1, 0, 1, 0), gloo_group=None
    )
    assert logical_total == 288

    pcts = []
    for rtp in (2, 4):
        rows = 16 // rtp
        plan = plan_global_writes(
            [_ep(0, "n0")],
            [_ep(r, "n0", r, tp=r) for r in range(rtp)],
            [_src_spec(0, "layer.weight", "layer.weight", (16, 8))],
            [_tgt_spec(r, "layer.weight", "layer.weight", (rows, 8), (r * rows, 0)) for r in range(rtp)],
            slot_bytes=4096,
            all_logical_params=["layer.weight", "layer.norm"],
            replica_total_bytes=logical_total,
        )
        assert plan.direct_replica_bytes == 256 and plan.total_replica_bytes == 288
        pcts.append(100.0 * plan.direct_replica_bytes / plan.total_replica_bytes)
    assert pcts[0] == pcts[1] == pytest.approx(100.0 * 256 / 288)


def test_multi_wave_colocate_h2d_coalescing_and_sender_grouped_strategy() -> None:
    """Verify multi-wave Colocate co-locates local IPC with remote wave (1.0x
    H2D) and `wave_strategy='sender_grouped'` eliminates cross-wave H2D
    duplication across remote hosts."""
    # 1. Local IPC co-location into remote wave
    sched_loc = build_slot_schedule(
        [_ep(0, "ha", 0), _ep(1, "ha", 1)],
        [_ep(0, "ha", 0, rep=0), _ep(1, "hb", 0, rep=1)],
        [_src_spec(r, f"p.{r}", f"lp.{r}", (32, 64)) for r in range(2)],
        [_tgt_spec(d, f"p.{r}", f"lp.{r}", (32, 64)) for d in range(2) for r in range(2)],
        slot_bytes=4096,
        enable_host_ipc_relay=False,
        min_lane_bytes=3072,
    )
    assert sched_loc.num_waves == 2
    assert {sched_loc.slots_by_src[r][0].wave_id for r in range(2)} == {0, 1}
    for r in range(2):
        slots = sched_loc.slots_by_src[r]
        assert (
            len(slots) == 1
            and slots[0].source_chunk.total_bytes == 4096
            and 0 in slots[0].local_ipc_scatters
            and len(slots[0].remote_writes) == 1
        )
    aw = {r: {f"p.{r}": torch.randn((32, 64), dtype=torch.bfloat16)} for r in range(2)}
    rw = {d: {f"p.{r}": torch.zeros((32, 64), dtype=torch.bfloat16) for r in range(2)} for d in range(2)}
    execute_schedule_cpu_sim(sched_loc.slots_by_src, aw, rw, slot_bytes=4096)
    assert all(torch.equal(rw[d][f"p.{r}"], aw[r][f"p.{r}"]) for d in range(2) for r in range(2))

    # 2. Multi-host Colocate: latin splits across 2 waves (2x H2D) vs sender_grouped keeps 1 wave (1.0x H2D)
    actors = [_ep(r, f"h{r // 2}", r % 2) for r in range(4)]
    rollouts = [_ep(0, "h2", 0, rep=0), _ep(1, "h3", 0, rep=1)]
    srcs = [_src_spec(r, f"p.{r}", f"lp.{r}", (32, 64)) for r in range(4)]
    tgts = [_tgt_spec(d, f"p.{r}", f"lp.{r}", (32, 64)) for d in range(2) for r in range(4)]

    sched_latin = build_slot_schedule(
        actors,
        rollouts,
        srcs,
        tgts,
        slot_bytes=8192,
        enable_host_ipc_relay=False,
        min_lane_bytes=4096,
        wave_strategy="latin",
    )
    assert (
        sched_latin.num_waves == 2
        and max(len({s.wave_id for s in sched_latin.slots_by_src[r]}) for r in range(4)) == 2
    )

    sched_sg = build_slot_schedule(
        actors,
        rollouts,
        srcs,
        tgts,
        slot_bytes=8192,
        enable_host_ipc_relay=False,
        min_lane_bytes=4096,
        wave_strategy="sender_grouped",
    )
    assert sched_sg.num_waves == 2
    for r in range(4):
        assert len({s.wave_id for s in sched_sg.slots_by_src[r]}) == 1
        assert sum(s.source_chunk.total_bytes for s in sched_sg.slots_by_src[r]) == 4096
    aw4 = {r: {f"p.{r}": torch.randn((32, 64), dtype=torch.bfloat16)} for r in range(4)}
    rw4 = {d: {f"p.{r}": torch.zeros((32, 64), dtype=torch.bfloat16) for r in range(4)} for d in range(2)}
    execute_schedule_cpu_sim(sched_sg.slots_by_src, aw4, rw4, slot_bytes=8192)
    assert all(torch.equal(rw4[d][f"p.{r}"], aw4[r][f"p.{r}"]) for d in range(2) for r in range(4))


def test_mid_sync_abort_cascade_exits_receiver_immediately_without_timeout(monkeypatch) -> None:
    """`ABORT_SLOT_ID` immediately aborts receiver, cascades to relay follower,
    and wakes sender in <2s instead of waiting `timeout_s=60.0`."""
    import time
    import uuid
    from contextlib import nullcontext

    from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import SourceChunkSpec, TransferSlot
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import (
        ABORT_SLOT_ID,
        MultiplexedIpcSignalChannel,
        StagingPool,
        pack_notif,
        run_receiver_slots_gpu,
        run_sender_slots_gpu,
    )

    fake_stream = SimpleNamespace(wait_event=lambda _e: None, synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: fake_stream)
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda _s=None: None, query=lambda: True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: fake_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s=None: nullcontext())

    def _mk_pool(**kw) -> StagingPool:
        p = StagingPool(torch.device("cpu"), slot_bytes=1024, **kw)
        p.static_meta = torch.empty((2, 16, 7), dtype=torch.int64)
        return p

    slot_rx = TransferSlot(0, 0, SourceChunkSpec(0, (), 0), {}, (), (), {1: ()})
    pool = _mk_pool(allocate_rx=False)
    pool._peer_names[0] = "actor-0"
    incoming = {"actor-0": [pack_notif(7, ABORT_SLOT_ID)]}
    pool.agent = SimpleNamespace(
        get_new_notifs=lambda: (dict(incoming), incoming.clear())[0],
        send_notif=lambda *_a: None,
        remove_remote_agent=lambda _p: None,
    )

    shm = f"rabort_{uuid.uuid4().hex[:8]}"
    l_ch, f_ch = (
        MultiplexedIpcSignalChannel(shm, create=True, src_ranks=[0]),
        MultiplexedIpcSignalChannel(shm, create=False, src_ranks=[0]),
    )
    aborted: list[int] = []

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="aborted at v=7 by sender rank=0"):
        run_receiver_slots_gpu(
            pool,
            [slot_rx],
            1,
            {},
            version=7,
            abort_send=lambda v: (aborted.append(v), l_ch.signal_ready(0, v, ABORT_SLOT_ID)),
            timeout_s=60.0,
        )
    assert time.monotonic() - t0 < 2.0 and aborted == [7]

    f_pool = _mk_pool(allocate_rx=False)
    t1 = time.monotonic()
    with pytest.raises(RuntimeError, match="aborted at v=7 by relay leader rank=1"):
        run_receiver_slots_gpu(
            f_pool,
            [slot_rx],
            2,
            {},
            version=7,
            relay_in_signal_poll=lambda: [(s, 1, v, sid) for s, v, sid in f_ch.poll_ready()],
            timeout_s=60.0,
        )
    assert time.monotonic() - t1 < 2.0

    s_pool = _mk_pool(allocate_h2d=True)
    t2 = time.monotonic()
    with pytest.raises(RuntimeError, match="aborted at v=7 by local peer dst_rank=1"):
        run_sender_slots_gpu(
            s_pool,
            [TransferSlot(0, 0, SourceChunkSpec(0, (), 0), {1: ()}, (), (), {})],
            {},
            version=7,
            local_ack_poll=lambda: [(1, 7, ABORT_SLOT_ID)],
            timeout_s=60.0,
        )
    assert time.monotonic() - t2 < 2.0

    for obj in (f_ch, l_ch, pool, f_pool, s_pool):
        obj.close()


def test_shm_channel_gc_no_buffer_error_and_dead_pid_reaper(tmp_path) -> None:
    import gc
    import os
    import uuid
    from multiprocessing import shared_memory

    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import (
        LocalIpcSignalChannel,
        MultiplexedIpcSignalChannel,
        reap_dead_pid_shm_files,
    )

    n1, n2 = f"rsp_{uuid.uuid4().hex[:6]}_p{os.getpid()}_0_1", f"rm{uuid.uuid4().hex[:6]}_p{os.getpid()}_0_1"
    ch1, ch2 = LocalIpcSignalChannel(n1, create=True), MultiplexedIpcSignalChannel(n2, create=True, src_ranks=[0, 1])
    del ch1, ch2
    gc.collect()
    for n in (n1, n2):
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=n, create=False)

    dead_rm, dead_rly, dead_rsp, live_rm, other = (
        tmp_path / "rmab12cd_p99999999_0_1",
        tmp_path / "rmrly_p99999999_0_2",
        tmp_path / "rsp_ab12cd_p99999999_0_1",
        tmp_path / f"rmab12cd_p{os.getpid()}_0_1",
        tmp_path / "unrelated_file",
    )
    for p in (dead_rm, dead_rly, dead_rsp, live_rm, other):
        p.write_bytes(b"x")
    assert reap_dead_pid_shm_files(str(tmp_path)) == 3
    assert (
        not dead_rm.exists()
        and not dead_rly.exists()
        and not dead_rsp.exists()
        and live_rm.exists()
        and other.exists()
    )


def test_staging_pool_ipc_rebind_dedup_and_failover_sync_peers(monkeypatch) -> None:
    import base64

    from relax.distributed.checkpoint_service.backends.shard_p2p import staging as staging_mod
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import StagingPool

    imports: list[tuple[int, int, bool]] = []
    pool = StagingPool(torch.device("cpu"), slot_bytes=1024)
    pool.device = torch.device("cuda", 0)

    def _fake_import(payload, dev_idx):
        # Prior tensor must still be alive in bufs during rebind so PyTorch's
        # shared_cache hits AND calls _release_ipc_counter on the new ref handle.
        had_prev = (0 in pool.imported_ipc_bufs) or (3 in pool.imported_relay_ipc_bufs)
        imports.append((int(payload["source_ptr"]), dev_idx, had_prev))
        return torch.zeros(4)

    monkeypatch.setattr(staging_mod, "import_ipc_buffer", _fake_import)
    p1 = {"source_pid": 123, "source_device": 0, "source_ptr": 0x1000, "storage_size": 2048, "storage_offset": 0}
    p2 = {**p1, "source_ptr": 0x2000}
    pool.import_source_ipc(0, p1)
    pool.import_source_ipc(0, p1)
    pool.import_source_ipc(0, p2)
    pool.import_relay_ipc(3, p1)
    pool.import_relay_ipc(3, p1)
    assert len(imports) == 5 and imports[1][2] is True and imports[4][2] is True

    events, active = [], set()

    class _StrictAgent:
        def add_remote_agent(self, raw: bytes) -> str:
            name = raw.decode()
            assert name not in active, f"duplicate NIXL agent {name}"
            active.add(name)
            events.append(("add", name))
            return name

        def remove_remote_agent(self, name: str) -> None:
            active.remove(name)
            events.append(("remove", name))

    meta = lambda tag, ptr: {
        "agent_metadata": base64.b64encode(tag.encode()).decode(),
        "rx_ptrs": [ptr, ptr + 1024],
        "device_index": 0,
    }
    pool.agent = _StrictAgent()
    pool.sync_peers({0: meta("A", 100), 2: meta("B", 200)})
    events.clear()
    pool.sync_peers({0: meta("B", 200), 2: meta("C", 300)})
    assert active == {"B", "C"} and events.index(("remove", "B")) < events.index(("add", "B"))
    pool.close()


def test_device_direct_plan_and_bind_failure_gracefully_falls_back_to_native(monkeypatch) -> None:
    """`DeviceDirectBackend` retires Rollout and falls back to native when
    `plan_and_bind` fails."""
    import torch.distributed as dist

    from relax.distributed.checkpoint_service.backends import device_direct as dd_mod
    from relax.distributed.checkpoint_service.backends.shard_p2p import colocate_driver as cd_mod
    from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source as us_mod

    monkeypatch.setattr(dd_mod, "get_gloo_group", lambda: None)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(dist, "all_reduce", lambda *_a, **_k: None)
    monkeypatch.setattr(us_mod, "collect_direct_local_sources", lambda *_a, **_k: ([], {}, {}, {}))
    monkeypatch.setattr(us_mod, "compute_logical_model_bytes", lambda *_a, **_k: 0)
    monkeypatch.setattr(dd_mod, "_serialize_shard_p2p_payload", lambda payload: payload)
    monkeypatch.setattr(dd_mod.ray, "get", lambda refs: [r() for r in refs])
    monkeypatch.setattr(
        cd_mod.ColocateShardP2PDriver,
        "plan_and_bind",
        lambda self, **_k: (_ for _ in ()).throw(RuntimeError("UCX init failed")),
    )

    retire_ops, native_calls = [], []
    backend = object.__new__(dd_mod.DeviceDirectBackend)
    backend.args = SimpleNamespace(
        shard_p2p_staging_buffer_size=128, check_shard_p2p_weight_consistency=False, rollout_num_gpus_per_engine=1
    )
    backend.device, backend.weight_version, backend._use_shard_p2p = torch.device("cpu"), 1, True
    backend._shard_p2p_driver = backend._shard_p2p_bound_signature = None
    backend._shard_p2p_active_topology_signature = frozenset({"sig1"})
    backend._shard_p2p_parallel_coords, backend._shard_p2p_sync_seq = (0, 0, 0, 0, 1, 0, 1, 0), 0
    backend._megatron = SimpleNamespace(mpu=SimpleNamespace(model_parallel_is_initialized=lambda: False))
    backend._bridge_converter, backend.rollout_topology = SimpleNamespace(), {}
    backend.rollout_engines = {
        0: _make_retire_engine(retire_ops),
        1: _make_retire_engine(retire_ops, fail_retire=True),
    }
    backend._iter_shard_p2p_local_weights = lambda: iter(())
    backend._run_distributed_weight_passes = lambda **kw: native_calls.append(kw)

    backend._update_weights_via_shard_p2p(rollout_only=True, pbar=None)
    assert retire_ops == ["retire", "retire"] and backend._use_shard_p2p is False and backend._shard_p2p_driver is None
    assert (
        len(native_calls) == 1
        and native_calls[0]["rollout_only"] is True
        and native_calls[0]["actor_fwd_only"] is False
    )


def test_colocate_driver_reuse_on_rebind_and_plan_and_bind_fallback(monkeypatch) -> None:
    """Colocate `_update_weights_shard_p2p` reuses the existing driver across
    rollout engine replacement when `slot_bytes` is unchanged, and retires
    Rollout + reloads PGs + falls back to native if `plan_and_bind` fails."""
    pytest.importorskip("megatron.core", reason="tensor weight updates require Megatron Core", exc_type=ImportError)
    pytest.importorskip(
        "sglang.srt.utils", reason="tensor weight updates require SGLang serialization", exc_type=ImportError
    )
    import torch.distributed as dist

    from relax.backends.megatron.weight_update import update_weight_from_tensor as uw
    from relax.distributed.checkpoint_service.backends.shard_p2p import colocate_driver as cd_mod
    from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source as us_mod
    from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import SlotSchedule

    monkeypatch.setattr(uw, "get_gloo_group", lambda: None)
    monkeypatch.setattr(uw, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(uw.MultiprocessingSerializer, "serialize", staticmethod(lambda p, output_str=True: p))
    monkeypatch.setattr(uw, "drain_ipc_refs", lambda refs: [r() for r in refs])
    monkeypatch.setattr(
        us_mod.UnifiedMegatronSource, "collect_local_sources", lambda self, *_a, **_k: ([], {}, {}, {})
    )
    monkeypatch.setattr(us_mod.UnifiedMegatronSource, "logical_model_bytes", lambda self, *_a, **_k: 0)
    monkeypatch.setattr(
        us_mod.UnifiedMegatronSource, "finalize_fallback_plan", lambda self, *_a, **_k: (frozenset(), 0)
    )
    monkeypatch.setattr(us_mod.UnifiedMegatronSource, "iter_fallback_hf_chunks", lambda self, *_a, **_k: iter(()))

    reloaded_pgs, driver_closes = [], []
    monkeypatch.setattr(uw, "reload_process_groups", lambda **kw: reloaded_pgs.append(kw))
    orig_close = cd_mod.ColocateShardP2PDriver.close
    monkeypatch.setattr(
        cd_mod.ColocateShardP2PDriver, "close", lambda self: (driver_closes.append(id(self)), orig_close(self))[1]
    )

    dummy_sched = SlotSchedule("fp-rebind", 128 << 20, {}, {}, frozenset(), frozenset(), (), {}, 0, 0)
    plan_calls = [0]
    monkeypatch.setattr(
        cd_mod.ColocateShardP2PDriver,
        "plan_and_bind",
        lambda self, **_k: (
            plan_calls.__setitem__(0, plan_calls[0] + 1),
            setattr(self, "schedule", dummy_sched),
            dummy_sched,
        )[2],
    )
    monkeypatch.setattr(cd_mod.ColocateShardP2PDriver, "sync_direct_weights", lambda self, **_k: None)

    retire_ops, engine_calls, sent_streams, completed, cfg_pgs = [], [], [], [], [0]
    fake_pg = SimpleNamespace(_keep_alive_for_weight_sync=True)
    updater = object.__new__(uw.UpdateWeightFromTensor)
    updater.args = SimpleNamespace(
        shard_p2p_staging_buffer_size=128,
        check_shard_p2p_weight_consistency=False,
        rollout_num_gpus_per_engine=1,
        update_weight_buffer_size=128 << 20,
        offload_train=True,
        colocate=True,
        hybrid=False,
        inference_recovery=False,
        distributed_timeout_minutes=30,
    )
    updater.weight_version, updater._use_shard_p2p, updater._colocate_gpu_counts = 0, True, (1, 1)
    updater.rollout_engines = [
        _make_retire_engine(retire_ops, method="update_weights_from_tensor"),
        _make_retire_engine(retire_ops, method="update_weights_from_tensor"),
    ]
    updater.weights_getter = lambda: {}
    updater._shard_p2p_driver = updater._shard_p2p_source = None
    updater._shard_p2p_bound_engines, updater._shard_p2p_parallel_coords, updater._shard_p2p_sync_seq = (
        (),
        (0, 0, 0, 0, 1, 0, 1, 0),
        0,
    )
    updater._shard_p2p_fallback_group_kinds, updater.process_groups_for_update, updater._sync_groups_configured = (
        frozenset(),
        (fake_pg,),
        False,
    )
    updater._hf_weight_iterator = SimpleNamespace(
        _vanilla_key_map={},
        param_filter=SimpleNamespace(begin=lambda *_a, **_k: None, complete=lambda c: completed.append(tuple(c))),
        get_hf_weight_chunks=lambda _w: iter([[("fallback.w", torch.ones(2))]]),
    )
    updater._call_engines_and_wait = lambda _e, m, **_kw: engine_calls.append(m)
    updater._send_hf_chunk_stream = lambda it: sent_streams.append(list(it))
    updater._retain_shard_p2p_fallback_groups = lambda **_kw: None
    updater._configure_sync_process_groups = lambda: cfg_pgs.__setitem__(0, cfg_pgs[0] + 1)

    updater._update_weights_shard_p2p()
    first_driver = updater._shard_p2p_driver
    assert first_driver is not None and plan_calls[0] == 1 and driver_closes == []

    # Rollout replacement -> rebinds while REUSING the same driver
    updater.rollout_engines = [
        updater.rollout_engines[0],
        _make_retire_engine(retire_ops, fail_retire=True, method="update_weights_from_tensor"),
    ]
    updater._update_weights_shard_p2p()
    assert updater._shard_p2p_driver is first_driver and plan_calls[0] == 2 and driver_closes == []

    # plan_and_bind fails -> retires Rollout, reloads PGs, falls back to native
    monkeypatch.setattr(
        cd_mod.ColocateShardP2PDriver,
        "plan_and_bind",
        lambda self, **_k: (_ for _ in ()).throw(RuntimeError("UCX init failed")),
    )
    updater._shard_p2p_bound_engines = ()
    engine_calls.clear()
    sent_streams.clear()
    completed.clear()
    updater._update_weights_shard_p2p()
    assert (
        retire_ops == ["retire", "retire"]
        and updater._use_shard_p2p is False
        and updater._shard_p2p_driver is None
        and updater._shard_p2p_source is None
    )
    assert id(first_driver) in driver_closes and fake_pg._keep_alive_for_weight_sync is False
    assert (
        len(reloaded_pgs) == 1
        and reloaded_pgs[0]["process_groups"] is None
        and cfg_pgs[0] == 1
        and len(sent_streams[0]) == 1
    )
    assert engine_calls == [
        "pause_generation",
        "flush_cache",
        "begin_weight_update",
        "end_weight_update",
        "update_weight_version",
        "continue_generation",
    ]
    assert completed == [("rollout",)]


def test_adaptive_rx_lanes_alignment_and_group_rects_validation() -> None:
    """Adaptive RX lanes never produce unaligned odd byte offsets under small
    `slot_bytes`, and `group_rects_cpu` rejects misaligned descriptors."""
    from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import (
        RectOp,
        _allocate_adaptive_rx_lanes,
    )
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import group_rects_cpu

    for n_senders in (24, 127):
        lanes = _allocate_adaptive_rx_lanes(
            list(range(n_senders)),
            {s: 65536 for s in range(n_senders)},
            {s: 4096 for s in range(n_senders)},
            1 << 20,
        )
        for base, cap in lanes.values():
            assert base % 16 == 0 and cap % 16 == 0 and cap >= 16
        ops = [RectOp("rx_buf", "w", base, 0, 1, 16, 16, 16, 2) for base, _ in lanes.values()]
        groups = group_rects_cpu(ops, {"rx_buf": 0x1000}, {"w": 0x2000})
        row_offs = groups[(8, 8, 2)][:, 2].tolist()
        assert [o * 2 for o in row_offs] == [base for base, _ in lanes.values()]

    with pytest.raises(ValueError, match="Misaligned RectOp"):
        group_rects_cpu([RectOp("rx_buf", "w", 8257, 0, 1, 16, 16, 16, 2)], {"rx_buf": 0}, {"w": 0})


def test_review_fixes_replica_coverage_auto_wave_incast_abort_and_worker_ctx(monkeypatch) -> None:
    """Verify per-replica coverage completeness, `auto` wave selection with few
    dst hosts, cross-slot Incast rotation, fingerprint validation, abort NIXL
    drain + pool tainting, partial launch ABORT, and `_get_worker_context`."""
    import sys
    import types
    from contextlib import nullcontext

    import torch.distributed as dist

    from relax.backends.sglang import shard_p2p_loader as loader_mod
    from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import (
        plan_global_writes,
    )
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import (
        ABORT_SLOT_ID,
        StagingPool,
        run_sender_slots_gpu,
    )

    # 1. Heterogeneous replica missing a target forces global fallback for that logical param
    het_plan = plan_global_writes(
        [_ep(0, "a0")],
        [_ep(0, "r0", rep=0), _ep(1, "r1", rep=1)],
        [_src_spec(0, "p.ok", "lp.ok", (4, 8)), _src_spec(0, "p.miss", "lp.miss", (4, 8))],
        [
            _tgt_spec(0, "p.ok", "lp.ok", (4, 8)),
            _tgt_spec(1, "p.ok", "lp.ok", (4, 8)),
            _tgt_spec(0, "p.miss", "lp.miss", (4, 8)),
        ],
        slot_bytes=4096,
    )
    assert "lp.ok" in het_plan.direct_logical_params and "lp.miss" in het_plan.fallback_logical_params

    # 2. `auto` wave strategy picks sender_grouped for CPU sources even when dst_hosts < num_waves
    auto_sched = build_slot_schedule(
        [_ep(r, "ha", r) for r in range(4)],
        [_ep(0, "ha", 0, rep=0), _ep(1, "hb", 0, rep=1)],
        [_src_spec(r, f"p.{r}", f"lp.{r}", (32, 64)) for r in range(4)],
        [_tgt_spec(d, f"p.{r}", f"lp.{r}", (32, 64)) for d in range(2) for r in range(4)],
        slot_bytes=8192,
        enable_host_ipc_relay=False,
        min_lane_bytes=4096,
        source_is_live_gpu=False,
        wave_strategy="auto",
    )
    assert auto_sched.num_waves == 2
    assert all(len({s.wave_id for s in auto_sched.slots_by_src[r]}) == 1 for r in range(4))

    # 3. Cross-slot Incast rotation: when each remote relay fills its own slot, senders start on distinct hosts
    rot_sched = build_slot_schedule(
        [_ep(r, f"a{r}", 0) for r in range(3)],
        [_ep(d, f"r{d}", 0, rep=d) for d in range(3)],
        [_src_spec(r, f"p.{r}", f"lp.{r}", (32, 64)) for r in range(3)],
        [_tgt_spec(d, f"p.{r}", f"lp.{r}", (32, 64)) for d in range(3) for r in range(3)],
        slot_bytes=4096,
        enable_host_ipc_relay=False,
        min_lane_bytes=128,
    )
    first_dsts = {rot_sched.slots_by_src[r][0].remote_writes[0].dst_rank for r in range(3)}
    assert len(first_dsts) == 3

    # 4. compare_weight_fingerprints rejects empty replies and reports MISSING/EXTRA keys
    with pytest.raises(ValueError):
        loader_mod.compare_weight_fingerprints([[]], [[]])
    fp_a = [[{"tp_rank": 0, "fingerprints": {"w0": [8, 1, 2, 3, 0]}}]]
    fp_b = [[{"tp_rank": 0, "fingerprints": {"w1": [8, 1, 2, 3, 0]}}]]
    checked, mm = loader_mod.compare_weight_fingerprints(fp_a, fp_b)
    assert checked == 2 and any("MISSING" in m for m in mm) and any("EXTRA" in m for m in mm)

    # 5. _get_worker_context prefers sglang.srt.runtime_context.get_parallel and raises in multi-rank failure
    fake_tp = SimpleNamespace(rank_in_group=1, world_size=2, cpu_group="tp_cpu")
    fake_pp = SimpleNamespace(rank_in_group=1, world_size=2)
    fake_world = SimpleNamespace(rank_in_group=3, cpu_group="world_cpu")
    fake_rc = types.ModuleType("sglang.srt.runtime_context")
    fake_rc.get_parallel = lambda: SimpleNamespace(tp_group=fake_tp, pp_group=fake_pp, world_group=fake_world)
    fake_ps = types.ModuleType("sglang.srt.distributed.parallel_state")
    fake_ps.get_tp_group = lambda: (_ for _ in ()).throw(AssertionError("should not fall back to get_tp_group"))
    fake_dist_mod = types.ModuleType("sglang.srt.distributed")
    fake_dist_mod.parallel_state = fake_ps
    for mod_name, mod_obj in (
        ("sglang", types.ModuleType("sglang")),
        ("sglang.srt", types.ModuleType("sglang.srt")),
        ("sglang.srt.distributed", fake_dist_mod),
        ("sglang.srt.distributed.parallel_state", fake_ps),
        ("sglang.srt.runtime_context", fake_rc),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)
    assert loader_mod._get_worker_context() == (1, 1, 3, "world_cpu")

    fake_rc.get_parallel = lambda: (_ for _ in ()).throw(RuntimeError("broken ctx"))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *_a, **_k: 4)
    with pytest.raises(RuntimeError, match="Failed to resolve SGLang parallel context"):
        loader_mod._get_worker_context()
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    # 6. Sender abort drains/releases completed NIXL handles, syncs streams, and taints pool if a handle stays PROC
    class _FakeStream:
        def __init__(self, device=None):
            self.synced = 0

        def wait_event(self, _ev):
            pass

        def synchronize(self):
            self.synced += 1

    class _FakeEvent:
        def record(self, _st=None):
            pass

        def query(self):
            return True

    class _StuckAgent:
        def __init__(self):
            self.released: list[str] = []
            self.notifs = 0

        def get_new_notifs(self):
            self.notifs += 1
            return {"peer1": [pack_notif(1, ABORT_SLOT_ID)]} if self.notifs >= 3 else {}

        def check_xfer_state(self, hdl):
            return "PROC" if hdl == "stuck" else "DONE"

        def release_xfer_handle(self, hdl):
            self.released.append(hdl)

    from relax.distributed.checkpoint_service.backends.shard_p2p import staging as staging_mod

    streams: list[_FakeStream] = []
    monkeypatch.setattr(
        torch.cuda, "Stream", lambda device=None: (streams.append(_FakeStream(device)), streams[-1])[1]
    )
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: _FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(staging_mod, "launch_static_rects", lambda *_a, **_k: [])
    pool = StagingPool(torch.device("cpu"), slot_bytes=1024, allocate_h2d=True, allocate_tx=True)
    pool.static_meta = torch.zeros((2, 4, 7), dtype=torch.int64)
    pool.agent = _StuckAgent()
    pool._peer_names = {1: "peer1", 2: "peer2"}
    post_iter = iter([("done_h", True), ("stuck", True)])
    pool.post_rdma_write = lambda *_a, **_k: next(post_iter)
    aborted: list[int] = []
    sched_one = build_slot_schedule(
        [_ep(0, "a0")],
        [_ep(1, "r1", rep=0), _ep(2, "r2", rep=1)],
        [_src_spec(0, "p0", "lp0", (2, 4))],
        [_tgt_spec(1, "p0", "lp0", (2, 4)), _tgt_spec(2, "p0", "lp0", (2, 4))],
        slot_bytes=1024,
        enable_host_ipc_relay=False,
    )
    with pytest.raises(RuntimeError, match="aborted"):
        run_sender_slots_gpu(
            pool,
            sched_one.slots_by_src[0],
            {"p0": torch.zeros((2, 4), dtype=torch.bfloat16)},
            version=1,
            abort_send=aborted.append,
            timeout_s=0.05,
        )
    assert aborted == [1] and "done_h" in pool.agent.released and pool.tainted is True
    assert all(s.synced >= 1 for s in streams)

    drv = ColocateShardP2PDriver(
        rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=1024, device=torch.device("cpu")
    )
    drv.pool = pool
    fresh = drv.ensure_pool(need_h2d=False, need_tx=False)
    assert fresh is not pool and fresh.tainted is False
    drv.close()

    # 7. Partial execute_sync launch failure broadcasts ABORT before draining already-launched futures
    events_ord: list[str] = []
    drv2 = ColocateShardP2PDriver(
        rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=1024, device=torch.device("cpu")
    )
    drv2.pool = StagingPool(torch.device("cpu"), slot_bytes=1024)
    drv2.pool.agent = SimpleNamespace(send_notif=lambda *_a: events_ord.append("abort"))
    drv2.pool._peer_names = {0: "p0"}
    drv2.schedule = sched_one
    calls = [0]

    def _flaky_launch(_eng, _cmd):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("engine 2 dead")
        return "fut1"

    with pytest.raises(RuntimeError, match="execute_sync launch failed"):
        drv2.sync_direct_weights(
            version=7,
            source_tensors={},
            rollout_engines=[object(), object()],
            async_rpc_launcher=_flaky_launch,
            rpc_waiter=lambda _refs: (events_ord.append("wait"), [{"success": True}])[1],
        )
    assert events_ord == ["abort", "wait"]
    drv2.close()
