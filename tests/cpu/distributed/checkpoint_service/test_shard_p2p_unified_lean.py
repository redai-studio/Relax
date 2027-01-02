# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Core CPU unit tests for Unified Shard P2P (HIXL + NIXL, FSDPTurbo DTensor
source, Stage-2 cross-replica collective, staging/IPC/cast-cache,
ColocateDriver NPU gates, FSDPTurbo weight_update, and layer-level adapters)."""

from __future__ import annotations

import base64
import importlib
import json
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from relax.backends.sglang import shard_p2p_loader as ldr
from relax.backends.sglang.tp_shard_adapters import target_parameter
from relax.backends.sglang.tp_shard_layout import is_npu_fractal_nz
from relax.distributed.checkpoint_service.backends.shard_p2p import colocate_driver as cd
from relax.distributed.checkpoint_service.backends.shard_p2p import common
from relax.distributed.checkpoint_service.backends.shard_p2p import fsdp_turbo_source as fsrc
from relax.distributed.checkpoint_service.backends.shard_p2p import protocol as proto
from relax.distributed.checkpoint_service.backends.shard_p2p import schedule as sc
from relax.distributed.checkpoint_service.backends.shard_p2p import staging as st
from relax.distributed.checkpoint_service.backends.shard_p2p import topology as topo
from relax.distributed.checkpoint_service.backends.shard_p2p import transport as tr
from relax.distributed.checkpoint_service.backends.shard_p2p.layout import MatrixShard, TensorRegion


# Helpers & fakes


class _FakeHixlEngine:
    def __init__(self, mod: _FakeHixlMod) -> None:
        self.mod = mod
        self.name = ""
        self.init_opts: dict[str, str] = {}
        self.registered: dict[int, tuple[int, int]] = {}
        self.connected: set[str] = set()
        self.xfers: dict[int, tuple[str, list[Any]]] = {}
        self.notifies_sent: list[tuple[str, str, str, int]] = []
        self.notifies_inbox: list[Any] = []
        self.finalized = False

    def initialize(self, name: str, opts: dict[str, str]) -> int:
        self.name, self.init_opts = name, dict(opts)
        self.mod.engines.append(self)
        return self.mod.SUCCESS

    def register_mem(self, desc: Any, mem_type: int) -> tuple[int, int]:
        assert mem_type == self.mod.MEM_DEVICE
        h = self.mod.next_id()
        self.registered[h] = (desc.addr, desc.size)
        return self.mod.SUCCESS, h

    def deregister_mem(self, h: int) -> int:
        self.registered.pop(h, None)
        return self.mod.SUCCESS

    def connect(self, peer_name: str, _timeout_ms: int) -> int:
        self.connected.add(peer_name)
        return self.mod.SUCCESS

    def disconnect(self, peer_name: str, _timeout_ms: int) -> int:
        self.connected.discard(peer_name)
        return self.mod.SUCCESS

    def transfer_async(self, peer_name: str, op: int, descs: list[Any]) -> tuple[int, int]:
        assert op == self.mod.WRITE
        req_id = self.mod.next_id()
        self.xfers[req_id] = (peer_name, descs)
        return self.mod.SUCCESS, req_id

    def get_transfer_status(self, req_id: int) -> tuple[int, int]:
        seq = self.mod.status_script.get(req_id)
        return self.mod.SUCCESS, (seq.pop(0) if seq else self.mod.TransferStatus.COMPLETED)

    def send_notify(self, peer_name: str, desc: Any, timeout_ms: int) -> int:
        self.notifies_sent.append((peer_name, desc.name, desc.notify_msg, timeout_ms))
        return self.mod.SUCCESS

    def get_notifies(self) -> tuple[int, list[Any]]:
        out = list(self.notifies_inbox)
        self.notifies_inbox.clear()
        return self.mod.SUCCESS, out

    def finalize(self) -> int:
        self.finalized = True
        return self.mod.SUCCESS


class _FakeHixlMod:
    SUCCESS, FAILED, TIMEOUT, MEM_DEVICE, WRITE = 0, 1, 2, 10, 20
    OPTION_ENABLE_USE_FABRIC_MEM = "EnableUseFabricMem"
    TransferStatus = SimpleNamespace(WAITING=0, COMPLETED=1, FAILED=2, TIMEOUT=3)
    MemDesc = staticmethod(lambda addr, size: SimpleNamespace(addr=addr, size=size))
    TransferOpDesc = staticmethod(lambda src, dst, size: SimpleNamespace(src=src, dst=dst, size=size))
    NotifyDesc = staticmethod(lambda name, msg: SimpleNamespace(name=name, notify_msg=msg))

    def __init__(self) -> None:
        self._seq = 0
        self.engines: list[_FakeHixlEngine] = []
        self.status_script: dict[int, list[int]] = {}

    def next_id(self) -> int:
        self._seq += 1
        return self._seq

    def Hixl(self) -> _FakeHixlEngine:
        return _FakeHixlEngine(self)


def _ep(rank: int, host: str, local_rank: int, replica_id: int = 0, tp_rank: int = 0) -> topo.EndpointIdentity:
    return topo.EndpointIdentity(
        rank, host, f"boot-{host}", local_rank, f"dev-{host}-{local_rank}", replica_id, tp_rank, 0
    )


def _load_weight_update():
    stubs = [
        "sglang",
        "sglang.srt",
        "sglang.srt.utils",
        "sglang.srt.utils.patch_torch",
        "sglang.srt.weight_sync",
        "sglang.srt.weight_sync.tensor_bucket",
    ]
    saved = {k: sys.modules.get(k) for k in stubs}
    for k in stubs:
        sys.modules[k] = MagicMock()
    loaded = ["relax.backends.fsdp_turbo.weight_update", "relax.backends.megatron.sglang"]
    saved_loaded = {k: sys.modules.get(k) for k in loaded}
    try:
        return importlib.import_module("relax.backends.fsdp_turbo.weight_update")
    finally:
        for k, v in {**saved, **saved_loaded}.items():
            sys.modules.pop(k, None) if v is None else sys.modules.__setitem__(k, v)


# 1. Transport (HIXL FabricMem + NIXL)


def test_worker_identity_matches_remapped_npu_with_zero_uuid(monkeypatch: pytest.MonkeyPatch) -> None:
    boot = "a2e87921-6bec-42da-8422-aa3b14f042c6"
    monkeypatch.setattr(common, "Path", lambda _: SimpleNamespace(read_text=lambda: boot))
    device = SimpleNamespace(type="npu", index=0)
    props = SimpleNamespace(uuid="00000000-0000-0000-0000-000000000000")
    npu = SimpleNamespace(current_device=lambda: device.index, get_device_properties=lambda _: props)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    rt = SimpleNamespace(get_phy_dev_id_by_logic_dev_id=lambda i: (i + 4, 0))
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=rt))
    remapped = common.worker_identity("actor", device)
    rt.get_phy_dev_id_by_logic_dev_id = lambda i: (i, 0)
    other = common.worker_identity("rollout", device)
    device.index = 4
    same = common.worker_identity("rollout", device)
    assert remapped["gpu_uuid"] == same["gpu_uuid"] != other["gpu_uuid"]

    rt.get_phy_dev_id_by_logic_dev_id = lambda _: (0, 107001)
    with pytest.raises(RuntimeError, match="107001"):
        common.worker_identity("rollout", device)


def test_transport_hixl_fabric_mem_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    # The runtime exposes FabricMem even on drivers where importing a device handle will fail.
    device = SimpleNamespace(type="npu", index=0)
    mod = _FakeHixlMod()
    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    key = "RELAX_SHARD_P2P_HIXL_FABRIC_MEM"
    monkeypatch.delenv(key, raising=False)
    assert tr.resolve_hixl_fabric_mem(device, hixl_mod=mod)

    monkeypatch.setenv(key, "0")
    monkeypatch.setenv("RELAX_SHARD_P2P_HIXL_LISTEN_PORT", "26666")
    monkeypatch.setenv("RELAX_SHARD_P2P_HIXL_MAX_ACTIVE_CHANNELS", "1")
    assert not tr.resolve_hixl_fabric_mem(device, hixl_mod=mod)
    tx = tr.HixlTransport(device, hixl_mod=mod, host_ip="127.0.0.1")
    try:
        assert not tx.use_fabric_mem
        assert "EnableUseFabricMem" not in mod.engines[0].init_opts
        assert json.loads(mod.engines[0].init_opts["GlobalResourceConfig"]) == {
            "comm_resource_config.max_active_channels": 1,
            "comm_resource_config.listen_port": 26666,
        }
    finally:
        tx.close()


def test_transport_hixl_and_nixl_lifecycle() -> None:
    assert tr.resolve_transport_kind(torch.device("cuda"), "auto") == "nixl"
    assert tr.resolve_transport_kind(SimpleNamespace(type="npu", index=0), "auto") == "hixl"
    assert tr.resolve_hixl_fabric_mem(torch.device("cpu"), True) is True
    assert tr.resolve_hixl_fabric_mem(torch.device("cpu"), False) is False

    mod = _FakeHixlMod()
    tx = tr.HixlTransport(torch.device("cpu"), hixl_mod=mod, host_ip="127.0.0.1", use_fabric_mem=True)
    eng = mod.engines[0]
    assert eng.init_opts == {"EnableUseFabricMem": "1"} and tx.use_fabric_mem is True
    assert base64.b64decode(tx.local_metadata_b64()).decode("ascii") == tx.agent_name

    buf = torch.zeros(128, dtype=torch.uint8)
    assert tx.register_buffer(buf) in eng.registered

    ep0 = {"agent_name": "192.0.2.2:15000", "rx_ptrs": [0x1000, 0x2000]}
    ep1 = {"agent_metadata": base64.b64encode(b"192.0.2.3:15001").decode("ascii"), "rx_ptrs": [0x3000, 0x4000]}
    tx.sync_peers({0: ep0, 1: ep1}, peer_order=[1, 0])
    assert tx.peer_name_lookup()["192.0.2.2:15000"] == 0
    assert tx.peer_name_lookup()[b"192.0.2.3:15001"] == 1

    hdl, owned = tx.post_write(0, 1, buf.data_ptr(), 16, 32, 64, b"\xde\xad")
    assert owned is True
    mod.status_script[hdl.req_id] = [mod.TransferStatus.WAITING, mod.TransferStatus.COMPLETED]
    assert tx.check_xfer_state(hdl, remaining_ms=500) == "PROC"
    assert tx.check_xfer_state(hdl, remaining_ms=500) == "DONE"
    tx.send_notif(1, b"ack", remaining_ms=85_000)
    assert eng.notifies_sent == [
        ("192.0.2.2:15000", tx.agent_name, "dead", 500),
        ("192.0.2.3:15001", tx.agent_name, "61636b", 85_000),
    ]

    eng.notifies_inbox.append(mod.NotifyDesc("192.0.2.2:15000", "beef"))
    assert tx.get_new_notifs() == {"192.0.2.2:15000": [b"\xbe\xef"]}

    hdl2, _ = tx.post_write(1, 0, buf.data_ptr(), 0, 0, 32, b"\x01")
    tx.abort_inflight([(hdl2, True)], quarantine_buffers=(buf,))
    assert not tx.poisoned and "192.0.2.3:15001" not in eng.connected
    tx.close()
    assert eng.finalized and not eng.registered

    released: list[Any] = []
    fa = SimpleNamespace(
        get_agent_metadata=lambda: b"meta",
        add_remote_agent=lambda _raw: "p0",
        remove_remote_agent=lambda _p: None,
        get_xfer_descs=lambda items, _k: items,
        initialize_xfer=lambda *_a, **_k: "h1",
        transfer=lambda _h: "PROC",
        release_xfer_handle=released.append,
    )
    nx = tr.NixlUcxTransport(torch.device("cpu"), agent=fa)
    nx.connect_peer(0, {"agent_metadata": base64.b64encode(b"x").decode(), "rx_ptrs": [10, 20], "device_index": 0})
    nh, owned_n = nx.post_write(0, 0, 0, 0, 0, 8, b"n")
    assert owned_n and nh == "h1"
    nx.abort_inflight([(nh, True)])
    assert released == ["h1"] and nx.disconnect_peer(0, quarantine_buffers=(buf,)) is True


# ---------------------------------------------------------------------------
# 2. UnifiedFSDPTurboSource (generic MoE/MLA + custom export/FP32 hooks)
# ---------------------------------------------------------------------------


def test_fsdp_turbo_source_export_cast_and_refresh() -> None:
    exp_spec = fsrc.default_fsdp_turbo_export_spec("model.layers.1.mlp.experts.gate_up_proj", (2, 8, 4))
    assert [p.hf_name for p in exp_spec.parts] == [
        "model.layers.1.mlp.experts.0.gate_proj.weight",
        "model.layers.1.mlp.experts.0.up_proj.weight",
        "model.layers.1.mlp.experts.1.gate_proj.weight",
        "model.layers.1.mlp.experts.1.up_proj.weight",
    ]
    qa_spec = fsrc.default_fsdp_turbo_export_spec("model.layers.1.self_attn.q_a_proj.weight", (8, 8))
    kva_spec = fsrc.default_fsdp_turbo_export_spec("model.layers.1.self_attn.kv_a_proj_with_mqa.weight", (8, 8))
    assert qa_spec.atomic_pair_key is not None and qa_spec.atomic_pair_key == kva_spec.atomic_pair_key

    def _custom_export(name: str, shape: tuple[int, ...]) -> fsrc.FSDPTurboExportSpec:
        if name.endswith("self_attn.qkv_proj.weight"):
            prefix = name[: -len("qkv_proj.weight")]
            return fsrc.FSDPTurboExportSpec(
                name,
                (
                    fsrc.FSDPTurboExportPart(
                        f"{prefix}q_proj.weight", (4, shape[1]), (slice(0, 4), slice(0, shape[1]))
                    ),
                    fsrc.FSDPTurboExportPart(
                        f"{prefix}k_proj.weight", (4, shape[1]), (slice(4, 8), slice(0, shape[1]))
                    ),
                    fsrc.FSDPTurboExportPart(
                        f"{prefix}v_proj.weight", (8, shape[1]), (slice(8, 16), slice(0, shape[1]))
                    ),
                ),
            )
        return fsrc.default_fsdp_turbo_export_spec(name, shape)

    live_params = {
        "model.layers.0.self_attn.qkv_proj.weight": torch.nn.Parameter(torch.randn(16, 8)),
        "model.layers.0.self_attn.A_log": torch.nn.Parameter(torch.randn(4)),
        "model.layers.1.self_attn.q_a_proj.weight": torch.nn.Parameter(torch.randn(8, 8)),
        "model.layers.1.self_attn.kv_a_proj_with_mqa.weight": torch.nn.Parameter(torch.randn(8, 8)),
        "model.layers.1.mlp.experts.gate_up_proj": torch.nn.Parameter(torch.randn(2, 8, 4)),
    }
    src = fsrc.UnifiedFSDPTurboSource(
        torch.nn.Module(),
        rank=0,
        world_size=1,
        target_dtype=torch.bfloat16,
        export_descriptor=_custom_export,
        preserve_fp32_predicate=lambda hf_name: hf_name.endswith(".A_log"),
        named_params_fn=lambda: list(live_params.items()),
    )
    res = src.build()

    assert res.cast_specs["model.layers.0.self_attn.qkv_proj.weight"] == (torch.float32, torch.bfloat16)
    assert "model.layers.0.self_attn.A_log" not in res.cast_specs
    assert res.candidate_specs["model.layers.0.self_attn.A_log"]["dtype"] == "torch.float32"
    assert len(res.atomic_source_groups[qa_spec.atomic_pair_key]) == 2
    assert "model.layers.1.mlp.experts.0.gate_proj.weight" in res.candidate_specs

    direct_raw = src.bind_direct_schedule(SimpleNamespace(direct_logical_params=frozenset(res.candidate_specs)))
    assert "model.layers.0.self_attn.qkv_proj.weight" in direct_raw
    assert set(src.refresh_source_tensors()) == set(direct_raw)


# ---------------------------------------------------------------------------
# 3. SGLang NPU format guard + native post_load_weights refresh
# ---------------------------------------------------------------------------


def test_sglang_npu_format_guard_and_post_load_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    p_ok = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    p_nz = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    p_nz._sglang_npu_fractal_nz = True
    assert not is_npu_fractal_nz(p_ok) and is_npu_fractal_nz(p_nz)

    calls: list[str] = []
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(get_npu_format=lambda t: 29 if getattr(t, "_fake_nz", False) else 2),
    )

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = type("_FakeFusedMoE", (torch.nn.Module,), {})()

        def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
            del prefix, recurse, remove_duplicate
            yield "experts.w13_weight", SimpleNamespace(device=SimpleNamespace(type="npu"), _fake_nz=False)
            yield "experts.w2_weight", SimpleNamespace(device=SimpleNamespace(type="npu"), _fake_nz=True)

        def post_load_weights(self, **_kw) -> None:
            calls.append("post_load_weights")

    dm = _DummyModel()
    assert ldr.inspect_unsafe_npu_format_params(dm) == ["experts.w2_weight"]

    # Patched SGLang Turbo image: BF16, gated, non-padded, moe_tp_size=1 NZ experts
    # marked with `_sglang_npu_fractal_nz` safely fall back to native NZ reload, while
    # unsupported layouts (moe_tp_size > 1, padded) remain rejected.
    UnquantMethod = type("UnquantizedFusedMoEMethod", (), {})

    class _PatchedNzModel(torch.nn.Module):
        def __init__(self, *, moe_tp_size: int = 1, padded: bool = False) -> None:
            super().__init__()
            exp = type("_FakeFusedMoE", (torch.nn.Module,), {})()
            exp.quant_method = UnquantMethod()
            exp.moe_runner_config = SimpleNamespace(is_gated=True)
            exp.use_padded_loading = padded
            exp.use_presharded_weights = False
            exp.moe_tp_size = moe_tp_size
            self.experts = exp

        def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
            del prefix, recurse, remove_duplicate
            nz_bf16 = SimpleNamespace(
                device=SimpleNamespace(type="npu"),
                dtype=torch.bfloat16,
                ndim=3,
                _sglang_npu_fractal_nz=True,
                _fake_nz=True,
            )
            yield "experts.w13_weight", nz_bf16
            yield "experts.w2_weight", nz_bf16

    assert ldr.inspect_unsafe_npu_format_params(_PatchedNzModel(moe_tp_size=1, padded=False)) == []
    assert ldr.inspect_unsafe_npu_format_params(_PatchedNzModel(moe_tp_size=2, padded=False)) == [
        "experts.w13_weight",
        "experts.w2_weight",
    ]
    assert ldr.inspect_unsafe_npu_format_params(_PatchedNzModel(moe_tp_size=1, padded=True)) == [
        "experts.w13_weight",
        "experts.w2_weight",
    ]

    ldr._run_native_post_load_refresh(dm)
    assert calls == ["post_load_weights"]


# ---------------------------------------------------------------------------
# 4. Stage-2 cross-replica collective schedule + binary codec + CPU sim
# ---------------------------------------------------------------------------


def test_replica_collective_schedule_codec_and_cpu_sim() -> None:
    actors = [_ep(r, "a0", r) for r in range(4)]
    rollouts = [_ep(rep * 2 + tp, f"r{rep}", tp, replica_id=rep, tp_rank=tp) for rep in range(4) for tp in range(2)]
    n_layers = 8
    srcs = [
        sc.SourceRegionSpec(
            lay % 4, f"a.l{lay}", f"l{lay}.w", TensorRegion(MatrixShard((0, 0), (16, 16)), 16, 2, 0), "torch.bfloat16"
        )
        for lay in range(n_layers)
    ]
    tgts = [
        sc.TargetRegionSpec(
            ep.rank,
            f"s.l{lay}",
            f"l{lay}.w",
            TensorRegion(MatrixShard((ep.tp_rank * 8, 0), (8, 16)), 16, 2, 0),
            "torch.bfloat16",
            8 * 16 * 2,
        )
        for ep in rollouts
        for lay in range(n_layers)
    ]

    sched_no = sc.build_slot_schedule(
        actors, rollouts, srcs, tgts, slot_bytes=4096, enable_host_ipc_relay=False, enable_replica_collective=False
    )
    sched_yes = sc.build_slot_schedule(
        actors,
        rollouts,
        srcs,
        tgts,
        slot_bytes=4096,
        enable_host_ipc_relay=False,
        enable_replica_collective=True,
        collective_bucket_bytes=1024,
    )
    assert len(sched_yes.replica_collective_groups) == 2
    assert sched_yes.total_remote_bytes * 4 == sched_no.total_remote_bytes
    for cg in sched_yes.replica_collective_groups:
        assert {step.owner_group_rank for step in cg.steps} == {0, 1, 2, 3}

    dst_idx = {f"s.l{lay}": lay for lay in range(n_layers)}
    dst_table = [f"s.l{lay}" for lay in range(n_layers)]
    cg0 = sched_yes.replica_collective_groups[0]
    b64 = proto.encode_collective_steps_binary(cg0.steps, dst_idx)
    assert proto.decode_collective_steps_binary(b64, dst_table) == cg0.steps
    body_d = proto.collective_steps_body_digest(cg0.steps)
    assert proto.collective_steps_digest(
        "g0", 0, 4, cg0.bucket_bytes, cg0.steps, steps_body_digest=body_d
    ) == proto.collective_steps_digest("g0", 0, 4, cg0.bucket_bytes, cg0.steps)

    torch.manual_seed(42)
    full_w = [torch.randint(0, 65000, (16, 16), dtype=torch.int32).to(torch.uint16) for _ in range(n_layers)]
    actor_w = {r: {f"a.l{lay}": full_w[lay].clone() for lay in range(n_layers) if lay % 4 == r} for r in range(4)}
    rollout_w = {
        ep.rank: {f"s.l{lay}": torch.zeros((8, 16), dtype=torch.uint16) for lay in range(n_layers)} for ep in rollouts
    }
    st.execute_schedule_cpu_sim(
        sched_yes.slots_by_src,
        actor_w,
        rollout_w,
        slot_bytes=4096,
        replica_collective_groups=sched_yes.replica_collective_groups,
    )
    for ep in rollouts:
        for lay in range(n_layers):
            assert torch.equal(rollout_w[ep.rank][f"s.l{lay}"], full_w[lay][ep.tp_rank * 8 : (ep.tp_rank + 1) * 8])


def test_replica_collective_delivers_sharded_and_replicated_weights_without_device_ipc() -> None:
    # Two colocated hosts each hold a unique row and a copy of the bias. Neither
    # can open the local actor's IPC buffer. Each rollout must get both weights.
    actors = [_ep(i, f"host{i}", 0) for i in range(2)]
    rollouts = [_ep(i, f"host{i}", 0, replica_id=i) for i in range(2)]
    bias = TensorRegion(MatrixShard((0, 0), (1, 4)), 4, 4, 0)
    full = TensorRegion(MatrixShard((0, 0), (2, 4)), 4, 4, 0)
    sources, targets = [], []
    weights = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    biases = torch.tensor([[9.0, 8.0, 7.0, 6.0]])
    actor, rollout = {}, {}
    for i in range(2):
        row = TensorRegion(MatrixShard((i, 0), (1, 4)), 4, 4, 0)
        sources.append(sc.SourceRegionSpec(i, "w", "w", row, "torch.float32"))
        sources.append(sc.SourceRegionSpec(i, "b", "b", bias, "torch.float32"))
        targets.append(sc.TargetRegionSpec(i, "w", "w", full, "torch.float32", 32))
        targets.append(sc.TargetRegionSpec(i, "b", "b", bias, "torch.float32", 16))
        actor[i] = {"w": weights[i : i + 1].clone(), "b": biases.clone()}
        rollout[i] = {"w": torch.full_like(weights, -1), "b": torch.full_like(biases, -1)}
    schedule = sc.build_slot_schedule(
        actors,
        rollouts,
        sources,
        targets,
        slot_bytes=4096,
        enable_host_ipc_relay=False,
        enable_replica_collective=True,
        prefer_remote_replica=True,
    )
    assert schedule.total_local_bytes == 0
    assert schedule.total_remote_bytes == 48
    st.execute_schedule_cpu_sim(
        schedule.slots_by_src,
        actor,
        rollout,
        slot_bytes=4096,
        replica_collective_groups=schedule.replica_collective_groups,
    )
    for replica in rollout.values():
        assert torch.equal(replica["w"], weights)
        assert torch.equal(replica["b"], biases)


# ---------------------------------------------------------------------------
# 5. Staging (PinnedH2D cast, CpuCastCache, IPC release, Stage-2 GPU scatter)
# ---------------------------------------------------------------------------


def test_staging_h2d_cast_cache_ipc_and_collective_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    ring = st._PinnedH2DRing(chunk_bytes=1024 * 1024, slots=2, device=torch.device("cpu"))
    src_fp32 = torch.randn(16, 8, dtype=torch.float32)
    expected_u8 = src_fp32.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(-1)
    dst_u8 = torch.zeros_like(expected_u8)
    batch = st._PinnedH2DBatch(ring, dst_u8, stream=None)
    batch.stage_cast(0, src_fp32.contiguous().reshape(-1), torch.bfloat16)
    batch.flush()
    assert torch.equal(dst_u8, expected_u8)

    cache = st._BoundedCpuCastCache(max_bytes=64)
    t_a, t_b = torch.arange(32, dtype=torch.uint8), torch.arange(64, dtype=torch.uint8)
    cache.put("a", t_a)
    cache.put("b", t_b)
    assert cache.get("a") is t_a and cache.get("b") is None
    cache.clear()
    assert cache.get("a") is None

    released: list[tuple[str, bytes, int]] = []
    for attr, tag in (("_release_ipc_counter", "cuda"), ("_release_ipc_counter_npu", "npu")):
        monkeypatch.setattr(
            torch.storage.TypedStorage,
            attr,
            staticmethod(lambda h, off, _t=tag, **_k: released.append((_t, h, off))),
            raising=False,
        )
    ref_b64 = base64.b64encode(b"ref1").decode("ascii")
    st.release_unconsumed_ipc_buffer(
        {"ref_handle": ref_b64, "ref_offset": 7, "device_type": "cuda", "storage_device": 0}
    )
    st.release_unconsumed_ipc_buffer(
        {"ref_handle": ref_b64, "ref_offset": 9, "device_type": "npu", "storage_device": 1}
    )
    assert released == [("cuda", b"ref1", 7), ("npu", b"ref1", 9)]

    p0_owner = torch.arange(32, dtype=torch.int16).view(4, 8)
    steps = (
        sc.ReplicaCollectiveStep(
            0,
            0,
            64,
            (
                sc.RectOp("coll_buf", "p0", 0, 0, 2, 16, 16, 16, 2),
                sc.RectOp("coll_buf", "p0", 32, 32, 2, 16, 16, 16, 2),
            ),
        ),
    )
    wire: list[torch.Tensor] = []
    pool = st.StagingPool(
        torch.device("cpu"), slot_bytes=128, allocate_h2d=False, allocate_tx=False, allocate_rx=False
    )
    monkeypatch.setattr(
        st.dist,
        "broadcast",
        lambda t, src, group, async_op=False: (wire.append(t.clone()), SimpleNamespace(wait=lambda: None))[1],
    )
    bufs = lambda: [torch.zeros(128, dtype=torch.uint8) for _ in range(2)]
    st.run_replica_collective_gpu(
        pool,
        steps,
        group_rank=0,
        coll_group="g",
        coll_bufs=bufs(),
        target_params={"p0": p0_owner},
        scatter_backend="torch_view",
    )
    p0_dst = torch.zeros_like(p0_owner)
    monkeypatch.setattr(
        st.dist,
        "broadcast",
        lambda t, src, group, async_op=False: (t.copy_(wire.pop(0)), SimpleNamespace(wait=lambda: None))[1],
    )
    st.run_replica_collective_gpu(
        pool,
        steps,
        group_rank=1,
        coll_group="g",
        coll_bufs=bufs(),
        target_params={"p0": p0_dst},
        scatter_backend="torch_view",
    )
    assert torch.equal(p0_dst, p0_owner)

    src_t, dst_t = torch.tensor([10, 20, 30, 40], dtype=torch.int16), torch.zeros(4, dtype=torch.int16)
    bad = st.apply_rects_device_views(
        (sc.RectOp("s", "d", 0, 0, 1, 8, 8, 8, 2),), {"s": src_t}, {"d": dst_t}, verify=True
    )
    assert len(bad) == 1 and torch.equal(dst_t, src_t)


# 6. ColocateDriver NPU validation, FRACTAL_NZ gate, and retire


def test_colocate_driver_npu_gates_and_retire() -> None:
    good_cuda = {"device": "cuda", "custom_weight_loader": [ldr.SHARD_P2P_LOADER]}
    good_npu = {"device": "npu", "custom_weight_loader": [ldr.SHARD_P2P_LOADER]}
    assert cd.validate_shard_p2p_server_infos([good_cuda, good_npu]) is None
    assert "unsupported receiver device" in (cd.validate_shard_p2p_server_infos([{"device": "cpu"}]) or "")
    assert (
        cd._resolve_replica_collective(
            enable_replica_collective=None,
            can_parallel_bind=True,
            num_replicas=2,
            rollout_collective_supported=True,
            device_type="cuda",
        )
        is False
    )
    assert (
        cd._resolve_replica_collective(
            enable_replica_collective=None,
            can_parallel_bind=True,
            num_replicas=2,
            rollout_collective_supported=True,
            device_type="npu",
        )
        is True
    )
    assert (
        cd._resolve_replica_collective(
            enable_replica_collective=True,
            can_parallel_bind=True,
            num_replicas=2,
            rollout_collective_supported=True,
            device_type="cuda",
        )
        is True
    )

    src_regions = [
        sc.SourceRegionSpec(0, "w", "w", TensorRegion(MatrixShard((0, 0), (4, 4)), 4, 2, 0), "torch.bfloat16")
    ]
    init_reply = {
        "op": "init_endpoint",
        "replies": [
            {
                "rollout_rank": 0,
                "replica_id": 0,
                "tp_rank": 0,
                "pp_rank": 0,
                "identity": {"hostname": "h0", "boot_id": "b0", "device_index": 0},
                "endpoint": {"agent_metadata": "", "rx_ptrs": [], "device_index": 0},
                "unsafe_npu_format_params": ["model.layers.0.w"],
                "target_regions": [],
            }
        ],
    }
    drv = cd.ShardP2PDriver(rank=0, local_rank=0, world_size=1, gloo_group=None, device=torch.device("cpu"))
    with pytest.raises(RuntimeError, match="FRACTAL_NZ"):
        drv.plan_and_bind(
            rollout_engines=[0],
            source_regions=src_regions,
            all_logical_params=["w"],
            rpc_caller=lambda _e, _c: {"success": True, "message": json.dumps(init_reply)},
            candidate_specs={"w": {"shape": [4, 4], "dtype": "torch.bfloat16"}},
        )

    drv2 = cd.ShardP2PDriver(rank=0, local_rank=0, world_size=1, gloo_group=None, device=torch.device("cpu"))
    drv2._bound_engines, drv2._bound_engine_gpu_counts = ("eng0",), (1,)
    ok_retire = lambda _e, _c: {
        "success": True,
        "message": json.dumps({"replies": [{"rollout_rank": 0, "retired": True}]}),
    }
    drv2.close(retire_engines=True, rpc_launcher=ok_retire, rpc_waiter=list)
    assert not drv2.poisoned and drv2._bound_engines == ()


# ---------------------------------------------------------------------------
# 7. FSDPTurbo weight_update mode/skip + ParamCap validation
# ---------------------------------------------------------------------------


def test_weight_update_mode_skip_and_param_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    wu = _load_weight_update()

    # Regression: skipping a direct-synced param shifts chunk boundaries, yet fallback
    # MLA q_a_proj + kv_a_proj_with_mqa halves must still land in the same RPC chunk.
    params = [
        ("model.model.layers.0.mlp.a", torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))),
        ("model.model.layers.0.mlp.b_direct", torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))),
        ("model.model.layers.0.self_attn.q_a_proj.weight", torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))),
        (
            "model.model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
            torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16)),
        ),
    ]
    chunks = list(
        wu._iter_weight_chunks(
            lambda: iter(params),
            buffer_size_bytes=64,
            device=torch.device("cpu"),
            skip_raw_params=frozenset({"model.model.layers.0.mlp.b_direct"}),
        )
    )
    assert [[n for n, _ in c] for c in chunks] == [
        ["model.layers.0.mlp.a"],
        [
            "model.layers.0.self_attn.q_a_proj.weight",
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        ],
    ]
    # Unpaired MLA projection (e.g. no q_lora_rank or frozen partner) streams immediately in order
    unpaired_params = [
        (
            "model.model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
            torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16)),
        ),
        ("model.model.layers.0.mlp.tail", torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))),
    ]
    unpaired_chunks = list(
        wu._iter_weight_chunks(lambda: iter(unpaired_params), buffer_size_bytes=32, device=torch.device("cpu"))
    )
    assert [[n for n, _ in c] for c in unpaired_chunks] == [
        ["model.layers.0.self_attn.kv_a_proj_with_mqa.weight"],
        ["model.layers.0.mlp.tail"],
    ]

    args = SimpleNamespace(
        use_shard_p2p_weight_sync=True,
        offload_rollout=False,
        update_weight_buffer_size=1 << 20,
        sglang_dtype="bf16",
        sglang_pp_size=1,
        sglang_enable_dp_attention=False,
        rollout_load_frozen_ple_from_hf=False,
        train_backend="fsdp_turbo",
        qwen_ple_skip_frozen_sync=False,
        sglang_enable_weights_cpu_backup=True,
    )
    upd = wu.FSDPTurboUpdateWeight(args, torch.nn.Linear(2, 2))
    upd.rollout_engines = [object()]
    upd._engine_server_infos = [{"custom_weight_loader": [ldr.SHARD_P2P_LOADER]}]
    monkeypatch.setattr(upd, "_ensure_engine_server_infos", lambda: None)
    monkeypatch.setattr(wu, "get_gloo_group", lambda: None)
    monkeypatch.setattr(wu.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(wu.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(wu.dist, "all_gather_object", lambda out, obj, group=None: out.__setitem__(0, obj))
    monkeypatch.setattr(wu.dist, "is_initialized", lambda: False)

    assert upd._select_shard_p2p_mode() == "unified"
    upd._shard_p2p_mode_decision, upd._engine_server_infos = None, [{}]
    assert upd._select_shard_p2p_mode() == "native"

    # Regression: retire only surviving old engines and propagate surviving retire failure
    close_calls: list[dict[str, Any]] = []
    dead_e, live_e, fresh_e = object(), object(), object()
    upd.rollout_engines, upd._engine_gpu_counts = [dead_e, live_e], [8, 8]
    upd._shard_p2p_unified_driver = SimpleNamespace(close=lambda **kw: close_calls.append(kw))
    upd._shard_p2p_unified_source, upd._shard_p2p_unified_rpc_launcher = object(), lambda _e, _c: None
    upd._close_unified_shard_p2p(retire_engines=True, new_rollout_engines=[fresh_e, live_e])
    assert close_calls[-1]["rollout_engines"] == [live_e] and close_calls[-1]["expected_gpu_counts"] == [8]
    assert upd._shard_p2p_unified_driver is None and upd._shard_p2p_unified_source is None
    upd._shard_p2p_unified_driver = SimpleNamespace(
        close=lambda **_kw: (_ for _ in ()).throw(RuntimeError("poisoned"))
    )
    upd._shard_p2p_unified_rpc_launcher = lambda _e, _c: None
    with pytest.raises(RuntimeError, match="poisoned"):
        upd._close_unified_shard_p2p(retire_engines=True, new_rollout_engines=[live_e])

    # Atomic TCPStore collective gate: timeout aborts latecomer; commit requires all healthy peers
    cstore, _ = cd._create_collective_tcp_store("127.0.0.1", timeout_s=5.0)
    assert "aborted" in (ldr._sync_collective_peer_status(cstore, "g:t", 1, 2, None, timeout_s=0.05) or "")
    assert "aborted" in (ldr._sync_collective_peer_status(cstore, "g:t", 0, 2, None, timeout_s=0.05) or "")
    assert "boom" in (ldr._sync_collective_peer_status(cstore, "g:e", 0, 2, "boom", timeout_s=0.5) or "")
    assert "boom" in (ldr._sync_collective_peer_status(cstore, "g:e", 1, 2, None, timeout_s=0.5) or "")
    cstore.add("g:ok:ready", 1)
    assert ldr._sync_collective_peer_status(cstore, "g:ok", 1, 2, None, timeout_s=0.5) is None
    monkeypatch.setenv("SLIME_HOST_IP", "192.0.2.99")
    assert cd._resolve_collective_store_host_ip() != "192.0.2.99"

    p_w = torch.arange(12, dtype=torch.bfloat16).view(4, 3)
    step = sc.ReplicaCollectiveStep(0, 0, 24, (sc.RectOp("coll_buf", "w", 0, 0, 4, 6, 6, 6, 2),))
    caps: dict[str, st.ParamCap] = {}
    ptrs, bptrs = st.validate_collective_rects_against_params(
        (step,),
        {"w": p_w},
        bucket_bytes=64,
        coll_bufs=(torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8)),
        param_caps_out=caps,
    )
    assert caps == {"w": (torch.bfloat16, (4, 3), (3, 1), torch.device("cpu"), 2, 24)}
    assert ptrs["w"] == p_w.data_ptr() and len(bptrs) == 2
    st.validate_collective_param_caps(caps, {"w": torch.zeros(4, 3, dtype=torch.bfloat16)}, bucket_bytes=64)
    with pytest.raises(ValueError, match="layout changed"):
        st.validate_collective_param_caps(caps, {"w": torch.zeros(4, 3, dtype=torch.float16)}, bucket_bytes=64)


# 8. Model-agnostic layer-level KDA / GDN / MLA / Vision adapters


def test_layer_level_kda_gdn_mla_adapters() -> None:
    def _mod(cls: type[torch.nn.Module] = torch.nn.Module, **attrs: Any) -> torch.nn.Module:
        mod = cls()
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    def _lin(rows: int = 8, cols: int = 8, n_parts: int | None = None) -> torch.nn.Module:
        kw: dict[str, Any] = {"weight": torch.nn.Parameter(torch.zeros(rows, cols, dtype=torch.bfloat16))}
        if n_parts is not None:
            kw["output_sizes"] = [rows // n_parts] * n_parts
        return _mod(**kw)

    batched_cls = type("ColumnParallelBatchedLinear", (torch.nn.Module,), {})
    model_cls = type("UnseenHybridModelForCausalLM", (torch.nn.Module,), {"__module__": "custom.my_model"})
    l0 = _mod(
        self_attn=_mod(
            fused_qkvbfg_a_proj=_lin(24, 8, n_parts=6),
            fused_fg_b_proj=_mod(batched_cls, weight=torch.nn.Parameter(torch.zeros(2, 4, 8, dtype=torch.bfloat16))),
            q_conv1d=_lin(),
        )
    )
    l1 = _mod(
        self_attn=_mod(
            q_lora_rank=8,
            kv_lora_rank=8,
            qk_rope_head_dim=0,
            fused_qkv_a_proj_with_mqa=_lin(16),
            kv_b_proj=_lin(16),
        )
    )
    l2 = _mod(linear_attn=_mod(in_proj_qkvz=_lin(16, 8, n_parts=4), in_proj_ba=_lin(8, 8, n_parts=2)))
    m = _mod(
        model_cls,
        fuse_qkv_a_proj=True,
        model=_mod(layers=torch.nn.ModuleList([l0, l1, l2])),
        visual=_mod(blocks=torch.nn.ModuleList([_mod(attn=_mod(proj=_lin()))]), merger=_mod(proj=_lin())),
    )

    assert target_parameter(m, "model.layers.0.self_attn.b_proj.weight") == (
        "model.layers.0.self_attn.fused_qkvbfg_a_proj.weight",
        3,
    )
    assert target_parameter(m, "model.layers.0.self_attn.g_b_proj.weight") == (
        "model.layers.0.self_attn.fused_fg_b_proj.weight",
        1,
    )
    assert target_parameter(m, "model.layers.0.self_attn.q_conv1d.weight") is None
    assert target_parameter(m, "visual.blocks.0.attn.proj.weight") == ("visual.blocks.0.attn.proj.weight", None)
    assert target_parameter(m, "visual.merger.proj.weight") == ("visual.merger.proj.weight", None)

    assert target_parameter(m, "model.layers.1.self_attn.q_a_proj.weight") == (
        "model.layers.1.self_attn.fused_qkv_a_proj_with_mqa.weight",
        slice(0, 8),
    )
    assert target_parameter(m, "model.layers.1.self_attn.kv_a_proj_with_mqa.weight") == (
        "model.layers.1.self_attn.fused_qkv_a_proj_with_mqa.weight",
        slice(8, 16),
    )
    assert target_parameter(m, "model.layers.1.self_attn.kv_b_proj.weight") is None
    m.post_load_weights = lambda: None
    m._relax_post_load_refresh_verified = True
    assert target_parameter(m, "model.layers.1.self_attn.kv_b_proj.weight") == (
        "model.layers.1.self_attn.kv_b_proj.weight",
        None,
    )

    m.packed_modules_mapping = {"in_proj_ba": ["in_proj_b", "in_proj_a"], "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"]}
    assert target_parameter(m, "model.layers.2.linear_attn.in_proj_b.weight") == (
        "model.layers.2.linear_attn.in_proj_ba.weight",
        0,
    )
    assert target_parameter(m, "model.layers.2.linear_attn.in_proj_z.weight") == (
        "model.layers.2.linear_attn.in_proj_qkvz.weight",
        3,
    )
