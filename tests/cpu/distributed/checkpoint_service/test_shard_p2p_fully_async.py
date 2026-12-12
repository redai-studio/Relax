# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU unit tests for Shard P2P `fully_async` / `hybrid` integration, host-IPC
relay, and VLM / Gemma-4 QKV direct sync."""

from __future__ import annotations

import json
import sys
import types
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.backends.megatron.weight_update.tp_shard_source import local_tp_regions
from relax.backends.sglang import shard_p2p_loader
from relax.backends.sglang.shard_p2p_loader import (
    SHARD_P2P_LOADER,
    control,
    decode_command,
    describe_target_regions_with_rejections,
    deserialize_compact_slot,
    deserialize_target_regions,
    encode_command,
    serialize_slot_for_dst,
)
from relax.backends.sglang.tp_shard_adapters import target_parameter
from relax.distributed.checkpoint_service.backends import device_direct
from relax.distributed.checkpoint_service.backends.device_direct import DeviceDirectBackend
from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import ColocateShardP2PDriver
from relax.distributed.checkpoint_service.backends.shard_p2p.common import shard_p2p_admission_reason
from relax.distributed.checkpoint_service.backends.shard_p2p.layout import MatrixShard, TensorRegion
from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import (
    RectOp,
    SourceChunkSpec,
    SourceRegionSpec,
    TargetRegionSpec,
    TransferSlot,
    build_slot_schedule,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.staging import (
    StagingPool,
    execute_schedule_cpu_sim,
    remap_remote_packs_to_live_params,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.topology import EndpointIdentity
from relax.utils.device import AcceleratorType


def _src(rank: int, param: str, logical: str, off: tuple[int, int], shape: tuple[int, int]) -> SourceRegionSpec:
    return SourceRegionSpec(
        source_rank=rank,
        source_param=param,
        logical_param=logical,
        region=TensorRegion(MatrixShard(off, shape), shape[1], 2, 0),
        dtype="torch.bfloat16",
    )


def _tgt(
    rank: int,
    param: str,
    logical: str,
    off: tuple[int, int],
    shape: tuple[int, int],
    *,
    storage_offset: int = 0,
    nbytes: int | None = None,
) -> TargetRegionSpec:
    return TargetRegionSpec(
        target_rank=rank,
        target_param=param,
        logical_param=logical,
        region=TensorRegion(MatrixShard(off, shape), shape[1], 2, storage_offset),
        dtype="torch.bfloat16",
        nbytes=nbytes if nbytes is not None else shape[0] * shape[1] * 2,
    )


def _init_reply(
    rank: int,
    hostname: str,
    boot_id: str,
    *,
    hf: str,
    param: str,
    slot_bytes: int = 4096,
    replica_id: int = 0,
) -> dict:
    return {
        "success": True,
        "message": json.dumps(
            {
                "op": "init_endpoint",
                "replies": [
                    {
                        "rollout_rank": rank,
                        "tp_rank": 0,
                        "pp_rank": 0,
                        "replica_id": replica_id,
                        "identity": {
                            "hostname": hostname,
                            "boot_id": boot_id,
                            "device_index": 0,
                            "gpu_uuid": f"g-{rank}",
                        },
                        "endpoint": {"slot_bytes": slot_bytes, "device_index": 0, "rx_ptrs": [], "agent_metadata": ""},
                        "target_regions": [
                            {
                                "hf": hf,
                                "param": param,
                                "global_shape": [8, 8],
                                "offset": [0, 0],
                                "shape": [8, 8],
                                "storage_offset": 0,
                                "stride": 8,
                                "dtype": "torch.bfloat16",
                                "itemsize": 2,
                                "nbytes": 128,
                            }
                        ],
                        "rejected_logical_params": [],
                    }
                ],
            }
        ),
    }


def _make_fake_remote_engine(server_info: dict, *, boot_id: str = "remote-boot", hostname: str = "remote-node"):
    requests_log: list[tuple[str, dict]] = []

    class _Method:
        def __init__(self, fn):
            self._fn = fn

        def remote(self, *args, **kwargs):
            return self._fn(*args, **kwargs)

    class _FakeEngine:
        def __init__(self):
            self.requests_log = requests_log
            self.get_server_info = _Method(lambda timeout=10.0: dict(server_info))
            self.flush_cache = _Method(lambda **kwargs: None)
            self.make_request = _Method(self._handle_make_request)

        def _handle_make_request(self, endpoint: str, payload=None):
            requests_log.append((endpoint, payload or {}))
            if endpoint != "/update_weights_from_tensor":
                return {"success": True}
            cmd = json.loads(payload["serialized_named_tensors"][0])
            if cmd["op"] == "init_endpoint":
                return _init_reply(
                    cmd["base_rollout_rank"],
                    hostname,
                    boot_id,
                    hf="model.layers.0.o_proj.weight",
                    param="model.layers.0.o_proj.weight",
                    slot_bytes=cmd["slot_bytes"],
                    replica_id=cmd["replica_id"],
                )
            return {"success": True, "message": json.dumps({"op": cmd["op"], "replies": []})}

    return _FakeEngine()


def _install_fake_param_mapping(monkeypatch: pytest.MonkeyPatch, **classes: type) -> None:
    fake_pm = types.ModuleType("megatron.bridge.models.conversion.param_mapping")
    fake_pm._module_uses_fsdp = lambda _mod: False
    for name, cls in classes.items():
        setattr(fake_pm, name, cls)
    for mod in ("megatron", "megatron.bridge", "megatron.bridge.models", "megatron.bridge.models.conversion"):
        monkeypatch.setitem(sys.modules, mod, types.ModuleType(mod))
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.conversion.param_mapping", fake_pm)


def _make_qkv_linear(
    tp_rank: int, tp_size: int, heads: int, groups: int, head_dim: int, hidden: int
) -> torch.nn.Module:
    class UnquantizedLinearMethod:
        pass

    class QKVParallelLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tp_rank = self.kv_tp_rank = tp_rank
            self.tp_size = self.kv_tp_size = tp_size
            self.use_presharded_weights = False
            self.quant_method = UnquantizedLinearMethod()
            self.total_num_heads, self.total_num_kv_heads = heads, groups
            self.head_size = self.v_head_size = head_dim
            self.num_kv_head_replicas = max(1, tp_size // groups)
            kv_local = max(1, groups // tp_size)
            self.q_proj_shard_size = (heads // tp_size) * head_dim
            self.kv_proj_shard_size = self.v_proj_shard_size = kv_local * head_dim
            rows = self.q_proj_shard_size + self.kv_proj_shard_size + self.v_proj_shard_size
            self.weight = torch.nn.Parameter(torch.zeros((rows, hidden), dtype=torch.bfloat16))
            self.weight.output_dim = 0
            self.weight.weight_loader = self.weight_loader

        def weight_loader(self, *_a, **_k) -> None:
            pass

    QKVParallelLinear.__module__ = "sglang.srt.layers.linear"
    return QKVParallelLinear()


def _pack_interleaved_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, groups: int, head_dim: int
) -> torch.Tensor:
    pg = heads // groups
    return torch.cat(
        [
            torch.cat(
                [
                    q[g * pg * head_dim : (g + 1) * pg * head_dim],
                    k[g * head_dim : (g + 1) * head_dim],
                    v[g * head_dim : (g + 1) * head_dim],
                ],
                dim=0,
            )
            for g in range(groups)
        ],
        dim=0,
    ).contiguous()


def test_shard_p2p_admission_fully_async_hybrid_and_dp_attention() -> None:
    base = dict(
        use_shard_p2p_weight_sync=True,
        colocate=False,
        fully_async=True,
        hybrid=False,
        rollout_external=False,
        megatron_to_hf_mode="bridge",
        use_megatron_fsdp=False,
        sglang_speculative_algorithm=None,
        sglang_enable_dp_attention=False,
        enable_mtp_training=False,
    )
    assert shard_p2p_admission_reason(SimpleNamespace(**base), accelerator_type=AcceleratorType.CUDA) is None
    assert (
        shard_p2p_admission_reason(
            SimpleNamespace(**{**base, "fully_async": False, "hybrid": True}), accelerator_type=AcceleratorType.CUDA
        )
        is None
    )
    assert (
        shard_p2p_admission_reason(
            SimpleNamespace(**{**base, "fully_async": False}), accelerator_type=AcceleratorType.CUDA
        )
        is not None
    )
    assert (
        shard_p2p_admission_reason(
            SimpleNamespace(**{**base, "sglang_enable_dp_attention": True}), accelerator_type=AcceleratorType.CUDA
        )
        is None
    )


def test_rejected_logical_param_drops_entire_fused_component() -> None:
    """If any rank rejects one logical param of a fused target, the whole
    connected component drops atomically to `fallback_logical_params`."""
    actors = [EndpointIdentity(rank=0, hostname="n0", boot_id="b0", local_rank=0)]
    rollouts = [EndpointIdentity(rank=0, hostname="n1", boot_id="b1", local_rank=0, replica_id=0, tp_rank=0)]
    srcs = [
        _src(0, f"meg.{n}", f"layers.0.{n}", (0, 0), (r, 8))
        for n, r in (("q_proj", 16), ("k_proj", 8), ("v_proj", 8), ("o_proj", 8))
    ]
    qkv_nbytes = 32 * 8 * 2
    tgts = [
        _tgt(0, "layers.0.qkv_proj.weight", "layers.0.q_proj", (0, 0), (16, 8), storage_offset=0, nbytes=qkv_nbytes),
        _tgt(
            0, "layers.0.qkv_proj.weight", "layers.0.k_proj", (0, 0), (8, 8), storage_offset=16 * 8, nbytes=qkv_nbytes
        ),
        _tgt(
            0, "layers.0.qkv_proj.weight", "layers.0.v_proj", (0, 0), (8, 8), storage_offset=24 * 8, nbytes=qkv_nbytes
        ),
        _tgt(0, "layers.0.o_proj.weight", "layers.0.o_proj", (0, 0), (8, 8)),
    ]
    assert build_slot_schedule(actors, rollouts, srcs, tgts, slot_bytes=4096).direct_logical_params == frozenset(
        {"layers.0.q_proj", "layers.0.k_proj", "layers.0.v_proj", "layers.0.o_proj"}
    )
    sched_rej = build_slot_schedule(
        actors, rollouts, srcs, tgts, slot_bytes=4096, rejected_logical_params=frozenset({"layers.0.v_proj"})
    )
    assert sched_rej.direct_logical_params == frozenset({"layers.0.o_proj"})
    assert sched_rej.fallback_logical_params == frozenset({"layers.0.q_proj", "layers.0.k_proj", "layers.0.v_proj"})


def test_control_error_synchronizes_all_ranks_before_raising(monkeypatch) -> None:
    """An exception on one rank inside `control()` must still enter
    `all_gather_object` so sibling ranks fail fast instead of hanging."""
    model = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
    gathered: list[dict] = []
    monkeypatch.setattr(shard_p2p_loader, "_get_worker_context", lambda: (0, 0, 0, object()))
    monkeypatch.setattr(shard_p2p_loader.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(shard_p2p_loader.dist, "get_world_size", lambda group=None: 2)

    def _fake_ag(out, obj, group=None):
        gathered.append(obj)
        out[0] = obj
        out[1] = {"ok": False, "op": "zero_params", "local_rank": 1, "tp_rank": 1, "pp_rank": 0, "error": "peer boom"}

    monkeypatch.setattr(shard_p2p_loader.dist, "all_gather_object", _fake_ag)
    with pytest.raises(RuntimeError, match="peer boom"):
        control(model, encode_command("zero_params"))
    assert gathered[0]["ok"] is True and gathered[0]["reply"]["zeroed"] == 1
    with pytest.raises(RuntimeError, match="Unsupported Shard P2P control op"):
        control(model, encode_command("bad_op"))
    assert gathered[1]["ok"] is False and "Unsupported Shard P2P control op" in gathered[1]["error"]


def test_remap_remote_packs_to_live_params_bisect_and_bounds() -> None:
    slot = TransferSlot(
        slot_id=0,
        src_rank=0,
        source_chunk=SourceChunkSpec(0, (("p_a", 128, 0, 256), ("p_b", 64, 256, 512)), 768),
        local_ipc_scatters={},
        remote_packs=(
            RectOp("h2d_buf", "tx_buf", 32, 0, 4, 16, 32, 16, 2),
            RectOp("h2d_buf", "tx_buf", 300, 64, 2, 64, 64, 64, 2),
        ),
        remote_writes=(),
        remote_scatters={},
    )
    remapped = remap_remote_packs_to_live_params(slot)
    assert [(r.src_key, r.src_offset) for r in remapped] == [("p_a", 160), ("p_b", 108)]

    pool = StagingPool(torch.device("cpu"), slot_bytes=4096)
    assert pool.get_live_remote_packs(slot) is pool.get_live_remote_packs(slot)
    pool.close()

    bad = TransferSlot(
        1,
        0,
        SourceChunkSpec(1, (("p_a", 0, 0, 64),), 64),
        {},
        (RectOp("h2d_buf", "tx_buf", 48, 0, 2, 32, 32, 32, 2),),
        (),
        {},
    )
    with pytest.raises(RuntimeError, match="exceeds source slice bounds"):
        remap_remote_packs_to_live_params(bad)


def test_live_gpu_driver_skips_h2d_when_disjoint_and_upgrades_for_local_ipc() -> None:
    driver = ColocateShardP2PDriver(
        rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=4096, device=torch.device("cpu")
    )
    src_regions = [_src(0, "meg.w", "w", (0, 0), (8, 8))]
    cand = {"w": {"shape": [8, 8], "dtype": "torch.bfloat16"}}

    def _rpc(boot: str, host: str):
        def _call(_eng, payload):
            cmd = decode_command(payload)
            if cmd["op"] == "init_endpoint":
                return _init_reply(0, host, boot, hf="w", param="sgl.w")
            return {"success": True, "message": json.dumps({"op": cmd["op"], "replies": []})}

        return _call

    driver.plan_and_bind(
        rollout_engines=["eng-remote"],
        source_regions=src_regions,
        all_logical_params=["w"],
        rpc_caller=_rpc("remote-boot", "remote-host"),
        candidate_specs=cand,
        source_is_live_gpu=True,
    )
    assert driver.pool is not None and driver.pool.h2d_buf is None and len(driver.pool.tx_bufs) == 2

    driver.plan_and_bind(
        rollout_engines=["eng-local"],
        source_regions=src_regions,
        all_logical_params=["w"],
        rpc_caller=_rpc(driver._actor_identity["boot_id"], driver._actor_identity["hostname"]),
        candidate_specs=cand,
        source_is_live_gpu=True,
    )
    assert driver.pool.h2d_buf is not None and len(driver.pool.tx_bufs) == 2
    driver.close()


def test_device_direct_shard_p2p_rollout_only_and_actor_fwd_decoupling(monkeypatch) -> None:
    """Verify `DeviceDirectBackend` binds once, skips `all_gather`/NCCL for
    direct params on `rollout_only=True`, reuses cached schedule across steps,
    and decouples `actor_fwd` raw broadcast from rollout fallback."""
    direct_t, fallback_t = torch.ones((8, 8), dtype=torch.bfloat16), torch.ones((8,), dtype=torch.bfloat16)
    all_gather_calls, rollout_bcast, actor_fwd_bcast = [], [], []

    backend = object.__new__(DeviceDirectBackend)
    backend.args = SimpleNamespace(
        rollout_num_gpus_per_engine=1,
        update_weight_buffer_size=1024 * 1024,
        shard_p2p_staging_buffer_size=1,
        check_shard_p2p_weight_consistency=False,
        num_experts=0,
    )
    backend.model, backend.model_name, backend.quantization_config, backend.weight_version = (
        [object()],
        "qwen3_5",
        None,
        0,
    )
    backend.param_filter = WeightSyncFilter(SimpleNamespace(), [])
    backend._raw_sync_world_size = backend._raw_target_world_size = 1
    backend._skip_empty_actor_fwd_ref_sync = False
    backend._weights_getter, backend.device, backend._use_bridge, backend._rollout_bucket_splitter = (
        None,
        torch.device("cpu"),
        True,
        None,
    )
    backend._bridge_converter = SimpleNamespace(
        init_tasks=lambda: None,
        broadcast_and_apply_configs=lambda: None,
        can_convert=lambda _n: True,
        convert=lambda n, p: [(f"hf.{n}", p)],
    )
    backend._lora_enabled = backend._lora_merge_mode = backend._lora_adapter_mode = backend._lora_skip_rollout_base = (
        False
    )
    backend._lora_sync = backend._lora_adapter_full = backend._managed_lora_publisher = None
    backend._is_pp_src_rank, backend._group_name = True, "slime-pp_0"
    backend._model_update_groups = backend._model_update_groups_for_actor_fwd_ref = object()
    backend.coordinator_url = "http://coord.test"
    backend.http_client = SimpleNamespace(post=lambda *_a, **_k: SimpleNamespace(raise_for_status=lambda: None))
    backend._megatron = SimpleNamespace(
        named_params_and_buffers=lambda *_a, **_k: [
            ("decoder.layers.0.self_attention.linear_proj.weight", direct_t),
            ("decoder.layers.0.input_layernorm.weight", fallback_t),
        ],
        all_gather_param=lambda _a, n, p: (all_gather_calls.append(n), p)[1],
        mpu=SimpleNamespace(model_parallel_is_initialized=lambda: False),
    )
    eng = _make_fake_remote_engine(
        {
            "speculative_algorithm": None,
            "enable_dp_attention": False,
            "device": "cuda",
            "custom_weight_loader": [SHARD_P2P_LOADER],
        }
    )
    backend.rollout_engines = {0: eng}
    backend.rollout_topology = {"0": {"ip": "192.0.2.2", "port": 30000, "metadata": {"num_gpus_per_engine": 1}}}
    sig = DeviceDirectBackend._rollout_topology_signature_of(backend.rollout_topology)
    backend._rollout_topology_signature = backend._shard_p2p_active_topology_signature = sig
    backend._use_shard_p2p, backend._shard_p2p_driver, backend._shard_p2p_bound_signature = True, None, None
    backend._shard_p2p_direct_megatron_params = backend._shard_p2p_fallback_logical_params = frozenset()
    backend._shard_p2p_has_fallback_non_experts = backend._shard_p2p_has_fallback_experts = False
    backend._shard_p2p_sync_seq, backend._shard_p2p_parallel_coords = 0, (0, 0, 0, 0, 1, 0, 1, 0)

    monkeypatch.setattr(device_direct, "get_gloo_group", lambda: None)
    monkeypatch.setattr(device_direct.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(device_direct.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(device_direct.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(device_direct.dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(device_direct.dist, "broadcast_object_list", lambda *_a, **_k: None)
    monkeypatch.setattr(device_direct.dist, "all_reduce", lambda *_a, **_k: None)
    monkeypatch.setattr(device_direct.ray, "get", lambda x: x)
    monkeypatch.setattr(device_direct.device_module, "empty_cache", lambda: None)
    monkeypatch.setattr(device_direct, "_serialize_shard_p2p_payload", lambda p: json.dumps(decode_command(p)))

    from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source

    monkeypatch.setattr(
        unified_source,
        "collect_direct_local_sources",
        lambda _r, nw, **_k: (
            [
                _src(
                    0,
                    "decoder.layers.0.self_attention.linear_proj.weight",
                    "model.layers.0.o_proj.weight",
                    (0, 0),
                    (8, 8),
                )
            ],
            {"decoder.layers.0.self_attention.linear_proj.weight": {"model.layers.0.o_proj.weight"}},
            {"model.layers.0.o_proj.weight": {"shape": [8, 8], "dtype": "torch.bfloat16"}},
            {
                "decoder.layers.0.self_attention.linear_proj.weight": dict(nw)[
                    "decoder.layers.0.self_attention.linear_proj.weight"
                ].detach()
            },
        ),
    )
    monkeypatch.setattr(
        backend,
        "_update_bucket_weights_from_distributed",
        lambda items, pbar=None: rollout_bcast.append([n for n, _ in items]),
    )
    monkeypatch.setattr(
        backend,
        "_update_bucket_weights_from_distributed_for_actor_fwd_ref",
        lambda items: actor_fwd_bcast.append([n for n, _ in items]),
    )

    def _init_count() -> int:
        return sum(
            1
            for ep, pl in eng.requests_log
            if ep == "/update_weights_from_tensor"
            and json.loads(pl["serialized_named_tensors"][0])["op"] == "init_endpoint"
        )

    backend.update_weights_for_rollout(rollout_only=True, actor_fwd_only=False)
    assert all_gather_calls == ["decoder.layers.0.input_layernorm.weight"]
    assert rollout_bcast == [["hf.decoder.layers.0.input_layernorm.weight"]] and actor_fwd_bcast == []
    assert _init_count() == 1
    assert any(ep == "/update_weight_version" for ep, _ in eng.requests_log)
    assert any(ep == "/continue_generation" for ep, _ in eng.requests_log)

    all_gather_calls.clear()
    rollout_bcast.clear()
    backend.update_weights_for_rollout(rollout_only=True, actor_fwd_only=False)
    assert (
        _init_count() == 1
        and all_gather_calls == ["decoder.layers.0.input_layernorm.weight"]
        and rollout_bcast == [["hf.decoder.layers.0.input_layernorm.weight"]]
    )

    all_gather_calls.clear()
    rollout_bcast.clear()
    actor_fwd_bcast.clear()
    backend.update_weights_for_rollout(rollout_only=False, actor_fwd_only=False)
    assert actor_fwd_bcast == [
        ["decoder.layers.0.self_attention.linear_proj.weight", "decoder.layers.0.input_layernorm.weight"]
    ]
    assert rollout_bcast == [["hf.decoder.layers.0.input_layernorm.weight"]]
    backend.close()


def test_device_direct_shard_p2p_receiver_admission_and_reset(monkeypatch) -> None:
    backend = object.__new__(DeviceDirectBackend)
    backend.args = SimpleNamespace(rollout_num_gpus_per_engine=2)
    backend.param_filter = WeightSyncFilter(SimpleNamespace(), [])
    backend.role_info = SimpleNamespace(role_name="actor")
    backend._lora_adapter_mode = False
    backend._model_update_groups = backend._model_update_groups_for_actor_fwd_ref = None
    backend._use_shard_p2p = True
    fake_driver = Mock()
    backend._shard_p2p_driver = fake_driver
    backend._shard_p2p_bound_signature = backend._shard_p2p_active_topology_signature = frozenset({"sig"})
    backend.rollout_engines = {
        0: _make_fake_remote_engine(
            {"enable_dp_attention": True, "device": "cuda", "custom_weight_loader": [SHARD_P2P_LOADER]}
        )
    }
    backend.rollout_topology = {"0": {"ip": "192.0.2.2", "port": 30000, "metadata": {"num_gpus_per_engine": 2}}}

    monkeypatch.setattr(device_direct.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(device_direct.dist, "broadcast_object_list", lambda *_a, **_k: None)
    monkeypatch.setattr(device_direct.ray, "get", lambda x: x)

    backend._validate_shard_p2p_receivers(group=None, health_source=0)
    assert backend._use_shard_p2p is True and backend._shard_p2p_driver is fake_driver

    backend.rollout_engines = {
        0: _make_fake_remote_engine(
            {
                "enable_dp_attention": True,
                "speculative_algorithm": "EAGLE",
                "device": "cuda",
                "custom_weight_loader": [SHARD_P2P_LOADER],
            }
        )
    }
    backend._validate_shard_p2p_receivers(group=None, health_source=0)
    assert (
        backend._use_shard_p2p is False
        and backend._shard_p2p_driver is None
        and backend._shard_p2p_bound_signature is None
    )
    fake_driver.close.assert_called_once()

    driver2 = Mock()
    backend._shard_p2p_driver, backend._shard_p2p_bound_signature = driver2, frozenset({"sig2"})
    monkeypatch.setattr(device_direct.ray, "kill", Mock())
    backend.reset_inference_transport("rollout")
    driver2.close.assert_called_once()
    assert backend._shard_p2p_driver is None and backend._shard_p2p_bound_signature is None


def test_host_ipc_relay_4x_rdma_dedup_and_bit_exact_sim() -> None:
    """2-node 8+8 (`Actor TP4·DP2·EP8` -> `Rollout 4×TP2`): exact 4.0× RDMA
    dedup, 1-to-1 relay bijection, compact codec round-trip, and bit-exact CPU
    sim across all 8 Rollout GPUs."""
    torch.manual_seed(1234)
    actor_eps = [EndpointIdentity(rank=r, hostname="actor-node", boot_id="boot-actor", local_rank=r) for r in range(8)]
    rollout_eps = [
        EndpointIdentity(
            rank=e * 2 + tp,
            hostname="rollout-node",
            boot_id="boot-rollout",
            local_rank=e * 2 + tp,
            replica_id=e,
            tp_rank=tp,
        )
        for e in range(4)
        for tp in range(2)
    ]
    dense_full = torch.randn((64, 32), dtype=torch.bfloat16)
    exp_w1 = [torch.randn((32, 16), dtype=torch.bfloat16) for _ in range(8)]
    exp_w2 = [torch.randn((16, 32), dtype=torch.bfloat16) for _ in range(8)]

    source_regions: list[SourceRegionSpec] = []
    actor_weights: dict[int, dict[str, torch.Tensor]] = {}
    for r in range(8):
        tp = r % 4
        actor_weights[r] = {
            "dense.w": dense_full[tp * 16 : (tp + 1) * 16].contiguous(),
            f"exp.{r}.w1": exp_w1[r],
            f"exp.{r}.w2": exp_w2[r],
        }
        source_regions.extend(
            [
                _src(r, "dense.w", "model.dense.weight", (tp * 16, 0), (16, 32)),
                _src(r, f"exp.{r}.w1", f"model.experts.{r}.w1.weight", (0, 0), (32, 16)),
                _src(r, f"exp.{r}.w2", f"model.experts.{r}.w2.weight", (0, 0), (16, 32)),
            ]
        )

    target_regions: list[TargetRegionSpec] = []
    rollout_weights: dict[int, dict[str, torch.Tensor]] = {}
    for ep in rollout_eps:
        tp = ep.tp_rank
        rollout_weights[ep.rank] = {
            "dense.w": torch.zeros((32, 32), dtype=torch.bfloat16),
            "moe.w1": torch.zeros((8, 16, 16), dtype=torch.bfloat16),
            "moe.w2": torch.zeros((8, 16, 16), dtype=torch.bfloat16),
        }
        target_regions.append(_tgt(ep.rank, "dense.w", "model.dense.weight", (tp * 32, 0), (32, 32)))
        for e in range(8):
            target_regions.append(
                _tgt(
                    ep.rank,
                    "moe.w1",
                    f"model.experts.{e}.w1.weight",
                    (tp * 16, 0),
                    (16, 16),
                    storage_offset=e * 256,
                    nbytes=8 * 512,
                )
            )
            target_regions.append(
                _tgt(
                    ep.rank,
                    "moe.w2",
                    f"model.experts.{e}.w2.weight",
                    (0, tp * 16),
                    (16, 16),
                    storage_offset=e * 256,
                    nbytes=8 * 512,
                )
            )

    sched_no = build_slot_schedule(
        actor_eps, rollout_eps, source_regions, target_regions, slot_bytes=64 * 1024, enable_host_ipc_relay=False
    )
    sched_yes = build_slot_schedule(
        actor_eps, rollout_eps, source_regions, target_regions, slot_bytes=64 * 1024, enable_host_ipc_relay=True
    )
    one_copy = (64 * 32 + 8 * 32 * 16 + 8 * 16 * 32) * 2
    assert sched_no.total_remote_bytes == 4 * one_copy and sched_yes.total_remote_bytes == one_copy

    assert {pw.dst_rank for slots in sched_yes.slots_by_src.values() for s in slots for pw in s.remote_writes} == set(
        range(8)
    )
    for src_r, slots in sched_yes.slots_by_src.items():
        assert len({pw.dst_rank for s in slots for pw in s.remote_writes}) == 1, f"src {src_r}"

    for dst_r, dst_slots in sched_yes.slots_by_dst.items():
        pidx, ptab = {}, []
        for s in dst_slots:
            unpacked = deserialize_compact_slot(serialize_slot_for_dst(s, dst_r, pidx, ptab), dst_r, ptab)
            assert unpacked.relay_followers == (
                {dst_r: s.relay_followers[dst_r]} if dst_r in s.relay_followers else {}
            )
            assert unpacked.relay_sources == ({dst_r: s.relay_sources[dst_r]} if dst_r in s.relay_sources else {})

    execute_schedule_cpu_sim(sched_yes.slots_by_src, actor_weights, rollout_weights, slot_bytes=64 * 1024)
    for ep in rollout_eps:
        tp = ep.tp_rank
        assert torch.equal(rollout_weights[ep.rank]["dense.w"], dense_full[tp * 32 : (tp + 1) * 32])
        for e in range(8):
            assert torch.equal(rollout_weights[ep.rank]["moe.w1"][e], exp_w1[e][tp * 16 : (tp + 1) * 16])
            assert torch.equal(rollout_weights[ep.rank]["moe.w2"][e], exp_w2[e][:, tp * 16 : (tp + 1) * 16])


def test_host_ipc_relay_export_bind_and_retire_channels() -> None:
    """Verify `prepare_rx_and_relay`, `bind_schedule`, multiplexed SHM
    ready/ack handshake, partial-engine leader retirement, and clean SHM
    unlink."""
    leader, follower = (
        torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16),
        torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16),
    )
    control(
        leader, encode_command("init_endpoint", {"slot_bytes": 4096, "allocate_rx": False, "base_rollout_rank": 0})
    )
    control(
        follower, encode_command("init_endpoint", {"slot_bytes": 4096, "allocate_rx": False, "base_rollout_rank": 1})
    )

    shm_name = f"rtst_{uuid.uuid4().hex[:8]}_0_1"
    control(
        leader,
        encode_command(
            "prepare_rx_and_relay",
            {"relay_requests_by_rank": {"0": [{"follower": 1, "src_ranks": [0, 7], "shm_name": shm_name}]}},
        ),
    )
    control(
        follower,
        encode_command(
            "bind_schedule",
            {
                "topology_fingerprint": "fp-relay",
                "actor_endpoints": {},
                "remote_srcs_by_dst": {"1": []},
                "relay_in_signals_by_dst": {"1": [{"relay_rank": 0, "src_ranks": [0, 7], "shm_name": shm_name}]},
                "active_relay_leaders": [],
                "param_table": [],
                "slots_by_dst": {"1": []},
            },
        ),
    )

    l_ch, f_ch = (
        leader._relax_shard_p2p_state.relay_out_channels[1],
        follower._relax_shard_p2p_state.relay_in_channels[0],
    )
    l_ch.signal_ready(0, 3, 2)
    l_ch.signal_ready(7, 3, 5)
    assert f_ch.poll_ready() == [(0, 3, 2), (7, 3, 5)]
    f_ch.signal_ack(7, 3, 5)
    f_ch.signal_ack(0, 3, 2)
    assert l_ch.poll_ack() == [(7, 3, 5), (0, 3, 2)]

    # Partial-engine rebind: leader dropped from active_relay_leaders even when clear_relay_out=False
    control(
        leader,
        encode_command(
            "bind_schedule",
            {
                "topology_fingerprint": "fp-rebind-no-leader",
                "actor_endpoints": {},
                "remote_srcs_by_dst": {"0": []},
                "clear_relay_out": False,
                "active_relay_leaders": [],
                "param_table": [],
                "slots_by_dst": {"0": []},
            },
        ),
    )
    assert leader._relax_shard_p2p_state.relay_out_channels == {}

    control(follower, encode_command("retire"))
    control(leader, encode_command("retire"))
    assert not hasattr(leader, "_relax_shard_p2p_state") and not hasattr(follower, "_relax_shard_p2p_state")


def test_vision_concat_qkv_direct_regions_and_bit_exact_sim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Qwen3.5 Vision Attention QKV transfers bit-exactly across mismatched TP
    (`actor_tp=4 -> rollout 2xTP2`) with 2x relay dedup and rejects 1D bias /
    dummy-head layouts."""

    class ConcatenatedQKVMapping:
        def __init__(self, hf_param: str, tp_rank: int, tp_size: int) -> None:
            self.hf_param, self.tp_rank, self.tp_size, self.is_expert, self.is_adapter = (
                hf_param,
                tp_rank,
                tp_size,
                False,
                False,
            )

        def _get_config(self, module):
            return module.config

        def local_hf_params(self, *_a, **_k):
            return []

    _install_fake_param_mapping(monkeypatch, ConcatenatedQKVMapping=ConcatenatedQKVMapping)
    hidden, heads, head_dim, actor_tp, rollout_tp, num_replicas = 16, 8, 2, 4, 2, 2
    torch.manual_seed(17)
    gold_q, gold_k, gold_v = (torch.randn((heads * head_dim, hidden), dtype=torch.bfloat16) for _ in range(3))
    packed_full = _pack_interleaved_qkv(gold_q, gold_k, gold_v, heads, heads, head_dim)
    hf_name = "model.visual.blocks.0.attn.qkv.weight"
    src_name = "module.vision_model.decoder.layers.0.self_attention.linear_qkv.weight"
    cfg = SimpleNamespace(
        hidden_size=hidden,
        num_attention_heads=heads,
        num_query_groups=heads,
        kv_channels=head_dim,
        attention_output_gate=False,
    )

    actor_eps = [
        EndpointIdentity(rank=r, hostname="n0", boot_id="b0", local_rank=r, tp_rank=r) for r in range(actor_tp)
    ]
    source_regions, actor_weights, candidate_specs = [], {}, {}
    for r in range(actor_tp):
        shard = packed_full.chunk(actor_tp, dim=0)[r].contiguous()
        shard.partition_dim, shard.partition_stride = 0, 1
        actor_weights[r] = {src_name: shard}
        task = SimpleNamespace(
            mapping=ConcatenatedQKVMapping(hf_name, r, actor_tp),
            global_param_name=src_name,
            megatron_module=SimpleNamespace(config=cfg),
        )
        items = local_tp_regions(src_name, shard, task, r, actor_tp)
        assert items
        for it in items:
            candidate_specs.setdefault(it["hf"], {"shape": list(it["global_shape"]), "dtype": it["dtype"]})
            source_regions.append(
                SourceRegionSpec(
                    r, src_name, it["hf"], TensorRegion.from_descriptor(it, itemsize=it["itemsize"]), it["dtype"]
                )
            )

    bias = torch.zeros(packed_full.shape[0] // actor_tp, dtype=torch.bfloat16)
    bias.partition_dim = 0
    with pytest.raises(NotImplementedError):
        local_tp_regions(
            "module.vision_model.decoder.layers.0.self_attention.linear_qkv.bias",
            bias,
            SimpleNamespace(
                mapping=ConcatenatedQKVMapping("model.visual.blocks.0.attn.qkv.bias", 0, actor_tp),
                global_param_name="bias",
                megatron_module=SimpleNamespace(config=cfg),
            ),
            0,
            actor_tp,
        )

    class Qwen3_5ForConditionalGeneration(torch.nn.Module):
        def __init__(self, tp_rank: int, tp_size: int, total_heads: int = heads) -> None:
            super().__init__()
            self.visual = torch.nn.Module()
            blk = torch.nn.Module()
            blk.attn = torch.nn.Module()
            blk.attn.qkv_proj = _make_qkv_linear(tp_rank, tp_size, total_heads, total_heads, head_dim, hidden)
            self.visual.blocks = torch.nn.ModuleList([blk])

    Qwen3_5ForConditionalGeneration.__module__ = "sglang.srt.models.qwen3_5"
    rollout_models, rollout_eps, replies = {}, [], []
    for rep in range(num_replicas):
        for tp in range(rollout_tp):
            rank = rep * rollout_tp + tp
            rollout_models[rank] = Qwen3_5ForConditionalGeneration(tp, rollout_tp)
            rollout_eps.append(
                EndpointIdentity(rank=rank, hostname="n1", boot_id="b1", local_rank=rank, tp_rank=tp, replica_id=rep)
            )
            regs, rej = describe_target_regions_with_rejections(rollout_models[rank], tp, candidate_specs)
            assert not rej and len(regs) == 3
            replies.append({"rollout_rank": rank, "target_regions": regs})

    bad_regs, bad_rej = describe_target_regions_with_rejections(
        Qwen3_5ForConditionalGeneration(0, rollout_tp, total_heads=heads + 2), 0, candidate_specs
    )
    assert not bad_regs and bad_rej == [hf_name]

    sched = build_slot_schedule(
        actor_eps,
        rollout_eps,
        source_regions,
        deserialize_target_regions(replies),
        slot_bytes=64 * 1024,
        all_logical_params=sorted(candidate_specs),
        enable_host_ipc_relay=True,
    )
    assert sched.direct_logical_params == frozenset({hf_name}) and not sched.fallback_logical_params
    assert sched.total_remote_bytes == packed_full.numel() * 2

    rollout_weights = {
        r: {"visual.blocks.0.attn.qkv_proj.weight": m.visual.blocks[0].attn.qkv_proj.weight.data}
        for r, m in rollout_models.items()
    }
    execute_schedule_cpu_sim(sched.slots_by_src, actor_weights, rollout_weights, slot_bytes=64 * 1024)
    q_s = (heads // rollout_tp) * head_dim
    for ep in rollout_eps:
        tp = ep.tp_rank
        expected = torch.cat(
            [gold_q[tp * q_s : (tp + 1) * q_s], gold_k[tp * q_s : (tp + 1) * q_s], gold_v[tp * q_s : (tp + 1) * q_s]],
            dim=0,
        )
        assert torch.equal(rollout_weights[ep.rank]["visual.blocks.0.attn.qkv_proj.weight"], expected)


def test_gemma4_qkv_sliding_and_k_eq_v_direct_bit_exact_sim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemma-4 sliding + full-attention (`groups=4 < TP=8, attention_k_eq_v`)
    duplicates updated `k_proj` into both K and V shards and keeps `kv_shared`
    layers on fallback."""

    class QKVMapping:
        def __init__(self, hf_param: dict[str, str], tp_rank: int, tp_size: int) -> None:
            self.hf_param, self.tp_rank, self.tp_size, self.is_expert, self.is_adapter = (
                hf_param,
                tp_rank,
                tp_size,
                False,
                False,
            )

        def _get_config(self, module):
            return module.config

        def local_hf_params(self, *_a, **_k):
            return []

    class _Gemma4DenseQKVMapping(QKVMapping):
        pass

    _install_fake_param_mapping(monkeypatch, QKVMapping=QKVMapping)
    hidden, heads, tp_size = 16, 16, 8
    layer_types = ["sliding_attention", "full_attention"]
    layer_specs = [(0, 16, 4, False), (1, 4, 8, True)]

    torch.manual_seed(29)
    gold, packed_by_layer = {}, {}
    for idx, groups, hd, k_eq_v in layer_specs:
        q, k = (
            torch.randn((heads * hd, hidden), dtype=torch.bfloat16),
            torch.randn((groups * hd, hidden), dtype=torch.bfloat16),
        )
        v_meg = (
            torch.full((groups * hd, hidden), -999.0, dtype=torch.bfloat16)
            if k_eq_v
            else torch.randn((groups * hd, hidden), dtype=torch.bfloat16)
        )
        gold[idx] = (q, k, k if k_eq_v else v_meg)
        packed_by_layer[idx] = _pack_interleaved_qkv(q, k, v_meg, heads, groups, hd)

    actor_eps = [
        EndpointIdentity(rank=r, hostname="n0", boot_id="b0", local_rank=r, tp_rank=r) for r in range(tp_size)
    ]
    source_regions, actor_weights, candidate_specs = [], {r: {} for r in range(tp_size)}, {}
    for idx, groups, hd, k_eq_v in layer_specs:
        src_name = f"module.decoder.layers.{idx}.self_attention.linear_qkv.weight"
        hf_names = {p: f"model.language_model.layers.{idx}.self_attn.{p}_proj.weight" for p in ("q", "k", "v")}
        cfg = SimpleNamespace(
            hidden_size=hidden,
            num_attention_heads=heads,
            num_query_groups=groups,
            kv_channels=hd,
            attention_output_gate=False,
            attention_k_eq_v=True,
            window_size=(512, 0),
            window_attn_skip_freq=layer_types,
            num_layers=2,
            num_kv_shared_layers=0,
        )
        for r in range(tp_size):
            shard = packed_by_layer[idx].chunk(tp_size, dim=0)[r].contiguous()
            shard.partition_dim, shard.partition_stride = 0, 1
            actor_weights[r][src_name] = shard
            task = SimpleNamespace(
                mapping=_Gemma4DenseQKVMapping(hf_names, r, tp_size),
                global_param_name=src_name,
                megatron_module=SimpleNamespace(config=cfg),
            )
            items = local_tp_regions(src_name, shard, task, r, tp_size)
            assert items and (not k_eq_v or hf_names["v"] not in {it["hf"] for it in items})
            for it in items:
                candidate_specs.setdefault(it["hf"], {"shape": list(it["global_shape"]), "dtype": it["dtype"]})
                source_regions.append(
                    SourceRegionSpec(
                        r, src_name, it["hf"], TensorRegion.from_descriptor(it, itemsize=it["itemsize"]), it["dtype"]
                    )
                )

    kv_shared_cfg = SimpleNamespace(
        hidden_size=hidden,
        num_attention_heads=heads,
        num_query_groups=4,
        kv_channels=8,
        attention_output_gate=False,
        attention_k_eq_v=True,
        window_size=(512, 0),
        window_attn_skip_freq=["sliding_attention", "full_attention", "full_attention"],
        num_layers=3,
        num_kv_shared_layers=1,
    )
    kv_task = SimpleNamespace(
        mapping=_Gemma4DenseQKVMapping(
            {p: f"model.language_model.layers.2.self_attn.{p}_proj.weight" for p in ("q", "k", "v")}, 0, tp_size
        ),
        global_param_name="module.decoder.layers.2.self_attention.linear_qkv.weight",
        megatron_module=SimpleNamespace(config=kv_shared_cfg),
    )
    with pytest.raises(NotImplementedError):
        local_tp_regions(
            "module.decoder.layers.2.self_attention.linear_qkv.weight",
            actor_weights[0]["module.decoder.layers.1.self_attention.linear_qkv.weight"],
            kv_task,
            0,
            tp_size,
        )

    class Gemma4ForCausalLM(torch.nn.Module):
        packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

        def __init__(self, tp_rank: int) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                attention_k_eq_v=True, layer_types=layer_types, num_hidden_layers=2, num_kv_shared_layers=0
            )
            self.model = torch.nn.Module()
            layers = []
            for _idx, groups_a, hd_a, _ in layer_specs:
                layer = torch.nn.Module()
                layer.self_attn = torch.nn.Module()
                layer.self_attn.qkv_proj = _make_qkv_linear(tp_rank, tp_size, heads, groups_a, hd_a, hidden)
                layers.append(layer)
            self.model.layers = torch.nn.ModuleList(layers)

        def _get_k_eq_v_layers(self) -> set[int]:
            return {i for i, lt in enumerate(self.config.layer_types) if lt == "full_attention"}

    rollout_models = {r: Gemma4ForCausalLM(r) for r in range(tp_size)}
    rollout_eps = [
        EndpointIdentity(rank=r, hostname="n1", boot_id="b1", local_rank=r, tp_rank=r) for r in range(tp_size)
    ]
    assert target_parameter(rollout_models[0], "model.language_model.layers.1.self_attn.k_proj.weight") == (
        "model.layers.1.self_attn.qkv_proj.weight",
        ("k", "v"),
    )
    assert target_parameter(rollout_models[0], "model.language_model.layers.1.self_attn.v_proj.weight") is None

    replies = []
    for r in range(tp_size):
        regs, rej = describe_target_regions_with_rejections(rollout_models[r], r, candidate_specs)
        assert not rej
        replies.append({"rollout_rank": r, "target_regions": regs})

    sched = build_slot_schedule(
        actor_eps,
        rollout_eps,
        source_regions,
        deserialize_target_regions(replies),
        slot_bytes=64 * 1024,
        all_logical_params=sorted(candidate_specs),
        enable_host_ipc_relay=True,
    )
    assert (
        sched.direct_logical_params
        == frozenset(
            {f"model.language_model.layers.0.self_attn.{p}_proj.weight" for p in ("q", "k", "v")}
            | {f"model.language_model.layers.1.self_attn.{p}_proj.weight" for p in ("q", "k")}
        )
        and not sched.fallback_logical_params
    )
    assert (
        sched.total_remote_bytes
        == (sum(gold[0][i].numel() for i in range(3)) + gold[1][0].numel() + gold[1][1].numel()) * 2
    )

    rollout_weights = {
        r: {
            f"model.layers.{i}.self_attn.qkv_proj.weight": rollout_models[r]
            .model.layers[i]
            .self_attn.qkv_proj.weight.data
            for i, _, _, _ in layer_specs
        }
        for r in range(tp_size)
    }
    execute_schedule_cpu_sim(sched.slots_by_src, actor_weights, rollout_weights, slot_bytes=64 * 1024)
    for idx, groups, hd, _ in layer_specs:
        q, k, v_exp = gold[idx]
        q_r, kv_r, reps = (heads // tp_size) * hd, max(1, groups // tp_size) * hd, max(1, tp_size // groups)
        for r in range(tp_size):
            ki = r // reps
            expected = torch.cat(
                [q[r * q_r : (r + 1) * q_r], k[ki * kv_r : (ki + 1) * kv_r], v_exp[ki * kv_r : (ki + 1) * kv_r]], dim=0
            )
            assert torch.equal(rollout_weights[r][f"model.layers.{idx}.self_attn.qkv_proj.weight"], expected)


def test_dp_attention_qwen4_exp_disjoint_fused_storage_and_host_dedup() -> None:
    """DP Attention (`tp=8, dp=2 -> attn_tp=4`) + `Qwen4Exp` adapter + disjoint
    fused GDN storage (`in_proj_qkvz` + `in_proj_ba` slicing one storage) must
    emit direct targets, reject mismatched `tp_rank`, and let Host-Dedup Relay
    halve cross-host Attention RDMA across the two intra-host DP replicas."""
    from relax.backends.sglang.tp_shard_adapters import needs_native_refresh, target_parameter

    tp_size, dp_size = 8, 2
    attn_tp_size = tp_size // dp_size
    hidden, heads, kv_heads, hd = 16, 8, 4, 4
    q_total, kv_total = heads * hd, kv_heads * hd
    gdn_qkvz_sizes = (8, 4, 4, 8)
    gdn_ba_sizes = (4, 4)
    vocab = 32

    class UnquantizedLinearMethod:
        pass

    class UnquantizedEmbeddingMethod:
        pass

    class _FakeRow(torch.nn.Module):
        def __init__(self, r: int, sz: int, rows: int, cols: int) -> None:
            super().__init__()
            self.tp_rank, self.tp_size = r, sz
            self.quant_method = UnquantizedLinearMethod()
            self.weight = torch.nn.Parameter(torch.zeros((rows, cols // sz), dtype=torch.bfloat16))
            self.weight.input_dim = 1
            self.weight.weight_loader = self.weight_loader

        def weight_loader(self, *_a, **_k) -> None:
            pass

    _FakeRow.__name__ = "RowParallelLinear"
    _FakeRow.__module__ = "sglang.srt.layers.linear"

    class _FakeMerged(torch.nn.Module):
        def __init__(self, r: int, sz: int, out_sizes: tuple[int, ...], cols: int) -> None:
            super().__init__()
            self.tp_rank, self.tp_size = r, sz
            self.output_sizes = list(out_sizes)
            self.output_partition_sizes = [s // sz for s in out_sizes]
            self.quant_method = UnquantizedLinearMethod()
            self.weight = torch.nn.Parameter(
                torch.zeros((sum(self.output_partition_sizes), cols), dtype=torch.bfloat16)
            )
            self.weight.output_dim = 0
            self.weight.weight_loader = self.weight_loader

        def weight_loader(self, *_a, **_k) -> None:
            pass

    _FakeMerged.__name__ = "MergedColumnParallelLinear"
    _FakeMerged.__module__ = "sglang.srt.layers.linear"

    class _FakeEmbed(torch.nn.Module):
        def __init__(self, r: int, sz: int, cls_name: str) -> None:
            super().__init__()
            self.tp_rank, self.tp_size = r, sz
            self.org_vocab_size = self.num_embeddings = vocab
            part = vocab // sz
            self.shard_indices = SimpleNamespace(org_vocab_start_index=r * part, org_vocab_end_index=(r + 1) * part)
            self.quant_method = UnquantizedEmbeddingMethod()
            self.weight = torch.nn.Parameter(torch.zeros((part, hidden), dtype=torch.bfloat16))
            self.weight.output_dim = 0
            self.weight.weight_loader = self.weight_loader

        def weight_loader(self, *_a, **_k) -> None:
            pass

    _FakeEmbed.__module__ = "sglang.srt.layers.vocab_parallel_embedding"

    class _FakeVocabEmbed(_FakeEmbed):
        pass

    _FakeVocabEmbed.__name__ = "VocabParallelEmbedding"
    _FakeVocabEmbed.__module__ = "sglang.srt.layers.vocab_parallel_embedding"

    class _FakeLMHead(_FakeEmbed):
        pass

    _FakeLMHead.__name__ = "ParallelLMHead"
    _FakeLMHead.__module__ = "sglang.srt.layers.vocab_parallel_embedding"

    class Qwen4ExpForConditionalGeneration(torch.nn.Module):
        def __init__(self, r: int) -> None:
            super().__init__()
            attn_r = r % attn_tp_size
            self._routed_experts_weights_of_layer = {}
            qkv = _make_qkv_linear(attn_r, attn_tp_size, heads, kv_heads, hd, hidden)
            o_proj = _FakeRow(attn_r, attn_tp_size, hidden, q_total)
            in_qkvz = _FakeMerged(attn_r, attn_tp_size, gdn_qkvz_sizes, hidden)
            in_ba = _FakeMerged(attn_r, attn_tp_size, gdn_ba_sizes, hidden)
            # Simulate Qwen3_5GatedDeltaNet.finalize_fused_in_proj(): disjoint slices of 1 storage.
            fused = torch.zeros((in_qkvz.weight.shape[0] + in_ba.weight.shape[0], hidden), dtype=torch.bfloat16)
            w_qkvz = in_qkvz.weight.shape[0]
            in_qkvz.weight.data = fused[:w_qkvz]
            in_ba.weight.data = fused[w_qkvz:]
            self._fused_in_proj_weight = fused
            lin_attn = torch.nn.Module()
            lin_attn.in_proj_qkvz = in_qkvz
            lin_attn.in_proj_ba = in_ba
            layer0 = torch.nn.Module()
            layer0.qkv_proj = qkv
            layer0.o_proj = o_proj
            layer0.linear_attn = lin_attn
            # Include a mismatched-rank layer to prove fail-closed rejection.
            layer0.bad_proj = _FakeRow((attn_r + 1) % attn_tp_size, attn_tp_size, hidden, q_total)
            self.model = torch.nn.Module()
            self.model.embed_tokens = _FakeVocabEmbed(attn_r, attn_tp_size, "VocabParallelEmbedding")
            self.model.layers = torch.nn.ModuleList([layer0])
            self.lm_head = _FakeLMHead(r, tp_size, "ParallelLMHead")

    Qwen4ExpForConditionalGeneration.__module__ = "sglang.srt.models.qwen4_exp"

    models = {r: Qwen4ExpForConditionalGeneration(r) for r in range(tp_size)}
    assert needs_native_refresh(models[0]) is True
    assert target_parameter(models[0], "model.language_model.layers.0.self_attn.q_proj.weight") == (
        "model.layers.0.qkv_proj.weight",
        "q",
    )
    assert target_parameter(models[0], "model.language_model.layers.0.linear_attn.in_proj_z.weight") == (
        "model.layers.0.linear_attn.in_proj_qkvz.weight",
        3,
    )

    torch.manual_seed(42)
    gold = {
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn((q_total, hidden), dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.k_proj.weight": torch.randn((kv_total, hidden), dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.v_proj.weight": torch.randn((kv_total, hidden), dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.o_proj.weight": torch.randn((hidden, q_total), dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.randn(
            (sum(gdn_qkvz_sizes[:3]), hidden), dtype=torch.bfloat16
        ),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": torch.randn(
            (gdn_qkvz_sizes[3], hidden), dtype=torch.bfloat16
        ),
        "model.language_model.layers.0.linear_attn.in_proj_b.weight": torch.randn(
            (gdn_ba_sizes[0], hidden), dtype=torch.bfloat16
        ),
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": torch.randn(
            (gdn_ba_sizes[1], hidden), dtype=torch.bfloat16
        ),
        "model.language_model.embed_tokens.weight": torch.randn((vocab, hidden), dtype=torch.bfloat16),
        "lm_head.weight": torch.randn((vocab, hidden), dtype=torch.bfloat16),
    }
    candidate_specs = {k: {"shape": list(v.shape), "dtype": str(torch.bfloat16)} for k, v in gold.items()}
    candidate_specs["model.language_model.layers.0.self_attn.bad_proj.weight"] = {
        "shape": [hidden, q_total],
        "dtype": str(torch.bfloat16),
    }

    replies = []
    for r in range(tp_size):
        valid_pairs = {(r, tp_size), (r % attn_tp_size, attn_tp_size), (0, 1)}
        regs, rej = describe_target_regions_with_rejections(models[r], r, candidate_specs, valid_tp_pairs=valid_pairs)
        assert rej == ["model.language_model.layers.0.self_attn.bad_proj.weight"]
        replies.append({"rollout_rank": r, "target_regions": regs})

    actor_eps = [EndpointIdentity(rank=0, hostname="actor-0", boot_id="ba", local_rank=0)]
    rollout_eps = [
        EndpointIdentity(rank=r, hostname="roll-0", boot_id="br", local_rank=r, replica_id=0, tp_rank=r)
        for r in range(tp_size)
    ]
    source_regions = [_src(0, f"meg.{k}", k, (0, 0), tuple(v.shape)) for k, v in gold.items()]
    sched = build_slot_schedule(
        actor_eps,
        rollout_eps,
        source_regions,
        deserialize_target_regions(replies),
        slot_bytes=64 * 1024,
        all_logical_params=sorted(gold),
        enable_host_ipc_relay=True,
    )
    assert sched.direct_logical_params == frozenset(gold) and not sched.fallback_logical_params
    # Every weight is sent across hosts ONCE (1x full logical size) even though DP2 duplicates Attention/GDN/Embed!
    expected_1x_bytes = sum(v.numel() * 2 for v in gold.values())
    assert sched.total_remote_bytes == expected_1x_bytes
    relay_followers = {
        f for slot in sched.slots_by_src[0] for followers in slot.relay_followers.values() for f in followers
    }
    assert relay_followers == {1, 2, 3, 4, 5, 6, 7}

    actor_weights = {0: {f"meg.{k}": v for k, v in gold.items()}}
    rollout_weights = {r: {k: p.data for k, p in models[r].named_parameters()} for r in range(tp_size)}
    execute_schedule_cpu_sim(sched.slots_by_src, actor_weights, rollout_weights, slot_bytes=64 * 1024)

    for r in range(tp_size):
        attn_r = r % attn_tp_size
        q_r, kv_r = q_total // attn_tp_size, kv_total // attn_tp_size
        exp_qkv = torch.cat(
            [
                gold["model.language_model.layers.0.self_attn.q_proj.weight"][attn_r * q_r : (attn_r + 1) * q_r],
                gold["model.language_model.layers.0.self_attn.k_proj.weight"][attn_r * kv_r : (attn_r + 1) * kv_r],
                gold["model.language_model.layers.0.self_attn.v_proj.weight"][attn_r * kv_r : (attn_r + 1) * kv_r],
            ],
            dim=0,
        )
        assert torch.equal(models[r].model.layers[0].qkv_proj.weight.data, exp_qkv)
        # Verify disjoint fused storage was updated in-place for both in_proj_qkvz and in_proj_ba!
        qkvz_parts = torch.split(
            gold["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"], gdn_qkvz_sizes[:3], dim=0
        )
        z_full = gold["model.language_model.layers.0.linear_attn.in_proj_z.weight"]
        exp_qkvz = torch.cat(
            [
                part[attn_r * (s // attn_tp_size) : (attn_r + 1) * (s // attn_tp_size)]
                for part, s in zip((*qkvz_parts, z_full), gdn_qkvz_sizes, strict=True)
            ],
            dim=0,
        )
        exp_ba = torch.cat(
            [
                gold[f"model.language_model.layers.0.linear_attn.in_proj_{p}.weight"][
                    attn_r * (s // attn_tp_size) : (attn_r + 1) * (s // attn_tp_size)
                ]
                for p, s in zip(("b", "a"), gdn_ba_sizes, strict=True)
            ],
            dim=0,
        )
        assert torch.equal(models[r]._fused_in_proj_weight, torch.cat([exp_qkvz, exp_ba], dim=0))
        lm_part = vocab // tp_size
        assert torch.equal(models[r].lm_head.weight.data, gold["lm_head.weight"][r * lm_part : (r + 1) * lm_part])


def _write_minimal_safetensors(path, tensors: dict[str, torch.Tensor]) -> None:
    import json as _json
    import struct as _struct

    dtype_name = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}
    header = {}
    blobs = []
    offset = 0
    for key, tensor in tensors.items():
        raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        header[key] = {
            "dtype": dtype_name[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = _json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(_struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for blob in blobs:
            f.write(blob)


def test_frozen_ple_hf_direct_preload_bit_exact_and_mismatch_fallback(tmp_path) -> None:
    """Verified direct HF safetensors preload for frozen PLE: bit-exact across
    TP4->TP8 (including multimodal prefix, multi-file shards, and trailing pad
    zeroing) + instant preflight mismatch fallback without corrupting
    weights."""
    import json as _json
    import re as _re

    from relax.backends.megatron.weight_update.qwen_ple_filter import (
        QWEN_PLE_TABLE_PATTERN,
        try_preload_frozen_ple_on_rollout,
    )
    from relax.backends.sglang.shard_p2p_loader import _handle_load_frozen_ple_from_hf, decode_command

    torch.manual_seed(2026)
    total_rows, dim, num_shards = 104, 16, 8  # 13 rows/shard; TP8 => 13 rows/rank
    full_table = torch.randn((total_rows, dim), dtype=torch.bfloat16)
    shard_size = (total_rows + num_shards - 1) // num_shards

    # Write 8 shards across 2 safetensors files with model.language_model. prefix.
    weight_map = {}
    for file_idx in range(2):
        fname = f"model-0000{file_idx + 1}-of-00002.safetensors"
        part = {}
        for s_idx in range(file_idx * 4, (file_idx + 1) * 4):
            key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            part[key] = full_table[s_idx * shard_size : min(total_rows, (s_idx + 1) * shard_size)]
            weight_map[key] = fname
        _write_minimal_safetensors(tmp_path / fname, part)
    (tmp_path / "model.safetensors.index.json").write_text(_json.dumps({"weight_map": weight_map}))

    class _FakePleEmb(torch.nn.Module):
        def __init__(self, tp_start: int, tp_end: int, pad_extra: int = 0):
            super().__init__()
            self.org_vocab_size = total_rows
            self.shard_indices = SimpleNamespace(org_vocab_start_index=tp_start, org_vocab_end_index=tp_end)
            self.weight = torch.nn.Parameter(
                torch.full((tp_end - tp_start + pad_extra, dim), -99.0, dtype=torch.bfloat16),
                requires_grad=False,
            )

    class _FakePleWrap(torch.nn.Module):
        def __init__(self, tp_start: int, tp_end: int, pad_extra: int = 0):
            super().__init__()
            self.ngram_embedding = _FakePleEmb(tp_start, tp_end, pad_extra=pad_extra)

    class _FakeModel(torch.nn.Module):
        def __init__(self, tp_start: int, tp_end: int, pad_extra: int = 0):
            super().__init__()
            self.config = SimpleNamespace(text_config=SimpleNamespace(split_ngram_parts=num_shards))
            self.model = torch.nn.Module()
            layer0, layer1 = torch.nn.Module(), torch.nn.Module()
            layer1.ple = torch.nn.Module()
            layer1.ple.ple_embedding = _FakePleWrap(tp_start, tp_end, pad_extra=pad_extra)
            self.model.layers = torch.nn.ModuleList([layer0, layer1])

    rollout_tp = 8
    rows_per_r = total_rows // rollout_tp
    rollout_models = [
        _FakeModel(r * rows_per_r, (r + 1) * rows_per_r, pad_extra=(3 if r == rollout_tp - 1 else 0))
        for r in range(rollout_tp)
    ]

    def _dispatch(cmd, _ctx):
        decoded = decode_command(cmd)
        return [[_handle_load_frozen_ple_from_hf(m, decoded, tp_rank=r) for r, m in enumerate(rollout_models)]]

    meg_name = "language_model.decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight"

    # 1. Mismatched Actor PLE (e.g. finetuned Megatron ckpt) must be rejected in preflight without touching weights.
    pf_bad = WeightSyncFilter(SimpleNamespace(), [])
    pf_bad.patterns.append(_re.compile(QWEN_PLE_TABLE_PATTERN))
    modified_table = full_table.clone()
    modified_table[0] += 1.0
    ok_bad = try_preload_frozen_ple_on_rollout(
        param_filter=pf_bad,
        consumers=("rollout",),
        hf_checkpoint=str(tmp_path),
        local_weights=[(meg_name, modified_table)],
        tp_rank=0,
        tp_size=1,
        rank=0,
        gloo_group=None,
        dispatch_control=_dispatch,
    )
    assert ok_bad is False
    assert pf_bad.active is False and "rollout" not in pf_bad.completed
    # Rank 0 failed preflight before any write, so its sentinel weight is untouched.
    assert torch.all(rollout_models[0].model.layers[1].ple.ple_embedding.ngram_embedding.weight == -99.0)

    # 2. Matching Actor PLE succeeds bit-exact across all 8 TP ranks, zeroes trailing padding, and activates filter.
    pf_ok = WeightSyncFilter(SimpleNamespace(), [])
    pf_ok.patterns.append(_re.compile(QWEN_PLE_TABLE_PATTERN))
    ok = try_preload_frozen_ple_on_rollout(
        param_filter=pf_ok,
        consumers=("rollout",),
        hf_checkpoint=str(tmp_path),
        local_weights=[(meg_name, full_table)],
        tp_rank=0,
        tp_size=1,
        rank=0,
        gloo_group=None,
        dispatch_control=_dispatch,
    )
    assert ok is True
    assert pf_ok.active is True and "rollout" in pf_ok.completed
    for r, m in enumerate(rollout_models):
        w = m.model.layers[1].ple.ple_embedding.ngram_embedding.weight.data
        assert torch.equal(w[:rows_per_r], full_table[r * rows_per_r : (r + 1) * rows_per_r])
        if r == rollout_tp - 1:
            assert torch.all(w[rows_per_r:] == 0)

    # 3. S3 URI or missing local path skips cleanly and falls back.
    pf_s3 = WeightSyncFilter(SimpleNamespace(), [])
    pf_s3.patterns.append(_re.compile(QWEN_PLE_TABLE_PATTERN))
    assert (
        try_preload_frozen_ple_on_rollout(
            param_filter=pf_s3,
            consumers=("rollout",),
            hf_checkpoint="s3://bucket/model",
            local_weights=[(meg_name, full_table)],
            tp_rank=0,
            tp_size=1,
            rank=0,
            gloo_group=None,
            dispatch_control=_dispatch,
        )
        is False
    )
    assert pf_s3.active is False
