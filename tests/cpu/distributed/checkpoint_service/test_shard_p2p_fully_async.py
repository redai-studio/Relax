# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU unit tests for Shard P2P Phase 0 hardening and `fully_async` / `hybrid`
`DeviceDirectBackend` integration."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.backends.sglang import shard_p2p_loader
from relax.backends.sglang.shard_p2p_loader import SHARD_P2P_LOADER, control, decode_command, encode_command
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
    remap_remote_packs_to_live_params,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.topology import EndpointIdentity
from relax.utils.device import AcceleratorType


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
            SimpleNamespace(**{**base, "fully_async": False, "hybrid": True}),
            accelerator_type=AcceleratorType.CUDA,
        )
        is None
    )
    none_mode = SimpleNamespace(**{**base, "fully_async": False, "colocate": False, "hybrid": False})
    assert shard_p2p_admission_reason(none_mode, accelerator_type=AcceleratorType.CUDA) is not None
    dp_attn = SimpleNamespace(**{**base, "sglang_enable_dp_attention": True})
    reason = shard_p2p_admission_reason(dp_attn, accelerator_type=AcceleratorType.CUDA)
    assert reason is not None and "DP attention" in reason


def test_rejected_logical_param_drops_entire_fused_component() -> None:
    """P0-1: if any rank rejects one logical param of a fused target, the whole
    connected component drops atomically to `fallback_logical_params`."""
    actors = [EndpointIdentity(rank=0, hostname="n0", boot_id="b0", local_rank=0)]
    rollouts = [EndpointIdentity(rank=0, hostname="n1", boot_id="b1", local_rank=0, replica_id=0, tp_rank=0)]

    def _mk_src(name: str, rows: int) -> SourceRegionSpec:
        return SourceRegionSpec(
            source_rank=0,
            source_param=f"meg.{name}",
            logical_param=f"layers.0.{name}",
            region=TensorRegion(MatrixShard((0, 0), (rows, 8)), 8, 2, 0),
            dtype="torch.bfloat16",
        )

    srcs = [_mk_src("q_proj", 16), _mk_src("k_proj", 8), _mk_src("v_proj", 8), _mk_src("o_proj", 8)]
    qkv_nbytes = 32 * 8 * 2
    tgts = [
        TargetRegionSpec(
            target_rank=0,
            target_param="layers.0.qkv_proj.weight",
            logical_param="layers.0.q_proj",
            region=TensorRegion(MatrixShard((0, 0), (16, 8)), 8, 2, 0),
            dtype="torch.bfloat16",
            nbytes=qkv_nbytes,
        ),
        TargetRegionSpec(
            target_rank=0,
            target_param="layers.0.qkv_proj.weight",
            logical_param="layers.0.k_proj",
            region=TensorRegion(MatrixShard((0, 0), (8, 8)), 8, 2, 16 * 8),
            dtype="torch.bfloat16",
            nbytes=qkv_nbytes,
        ),
        TargetRegionSpec(
            target_rank=0,
            target_param="layers.0.qkv_proj.weight",
            logical_param="layers.0.v_proj",
            region=TensorRegion(MatrixShard((0, 0), (8, 8)), 8, 2, 24 * 8),
            dtype="torch.bfloat16",
            nbytes=qkv_nbytes,
        ),
        TargetRegionSpec(
            target_rank=0,
            target_param="layers.0.o_proj.weight",
            logical_param="layers.0.o_proj",
            region=TensorRegion(MatrixShard((0, 0), (8, 8)), 8, 2, 0),
            dtype="torch.bfloat16",
            nbytes=8 * 8 * 2,
        ),
    ]

    sched_ok = build_slot_schedule(actors, rollouts, srcs, tgts, slot_bytes=4096)
    assert sched_ok.direct_logical_params == frozenset(
        {"layers.0.q_proj", "layers.0.k_proj", "layers.0.v_proj", "layers.0.o_proj"}
    )

    sched_rej = build_slot_schedule(
        actors,
        rollouts,
        srcs,
        tgts,
        slot_bytes=4096,
        rejected_logical_params=frozenset({"layers.0.v_proj"}),
    )
    assert sched_rej.direct_logical_params == frozenset({"layers.0.o_proj"})
    assert sched_rej.fallback_logical_params == frozenset({"layers.0.q_proj", "layers.0.k_proj", "layers.0.v_proj"})


def test_control_error_synchronizes_all_ranks_before_raising(monkeypatch) -> None:
    """P0-3: an exception on one rank inside `control()` must still enter
    `all_gather_object` so sibling ranks fail fast instead of hanging."""
    model = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
    fake_group = object()
    gathered_payloads: list[dict] = []

    monkeypatch.setattr(shard_p2p_loader, "_get_worker_context", lambda: (0, 0, 0, fake_group))
    monkeypatch.setattr(shard_p2p_loader.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(shard_p2p_loader.dist, "get_world_size", lambda group=None: 2)

    def _fake_all_gather(out, obj, group=None):
        gathered_payloads.append(obj)
        out[0] = obj
        out[1] = {
            "ok": False,
            "op": "zero_params",
            "local_rank": 1,
            "tp_rank": 1,
            "pp_rank": 0,
            "error": "peer boom",
        }

    monkeypatch.setattr(shard_p2p_loader.dist, "all_gather_object", _fake_all_gather)

    # Case 1: local rank succeeds, peer rank fails -> local rank still raises with peer error.
    with pytest.raises(RuntimeError, match="peer boom"):
        control(model, encode_command("zero_params"))
    assert len(gathered_payloads) == 1
    assert gathered_payloads[0]["ok"] is True
    assert gathered_payloads[0]["reply"]["zeroed"] == 1

    # Case 2: local rank fails -> still enters all_gather_object and reports both errors.
    with pytest.raises(RuntimeError, match="Unsupported Shard P2P control op"):
        control(model, encode_command("bad_op"))
    assert len(gathered_payloads) == 2
    assert gathered_payloads[1]["ok"] is False
    assert "Unsupported Shard P2P control op" in gathered_payloads[1]["error"]


def test_remap_remote_packs_to_live_params_bisect_and_bounds() -> None:
    slot = TransferSlot(
        slot_id=0,
        src_rank=0,
        source_chunk=SourceChunkSpec(
            chunk_id=0,
            param_slices=(
                ("p_a", 128, 0, 256),
                ("p_b", 64, 256, 512),
            ),
            total_bytes=768,
        ),
        local_ipc_scatters={},
        remote_packs=(
            RectOp("h2d_buf", "tx_buf", 32, 0, rows=4, row_bytes=16, src_stride=32, dst_stride=16, itemsize=2),
            RectOp("h2d_buf", "tx_buf", 300, 64, rows=2, row_bytes=64, src_stride=64, dst_stride=64, itemsize=2),
        ),
        remote_writes=(),
        remote_scatters={},
    )
    remapped = remap_remote_packs_to_live_params(slot)
    assert len(remapped) == 2
    assert remapped[0].src_key == "p_a"
    assert remapped[0].src_offset == 128 + 32
    assert remapped[1].src_key == "p_b"
    assert remapped[1].src_offset == 64 + (300 - 256)

    pool = StagingPool(torch.device("cpu"), slot_bytes=4096)
    cached_first = pool.get_live_remote_packs(slot)
    cached_second = pool.get_live_remote_packs(slot)
    assert cached_first is cached_second
    pool.close()

    # Out-of-bounds rect spanning past slice end must raise loudly.
    bad_slot = TransferSlot(
        slot_id=1,
        src_rank=0,
        source_chunk=SourceChunkSpec(chunk_id=1, param_slices=(("p_a", 0, 0, 64),), total_bytes=64),
        local_ipc_scatters={},
        remote_packs=(
            RectOp("h2d_buf", "tx_buf", 48, 0, rows=2, row_bytes=32, src_stride=32, dst_stride=32, itemsize=2),
        ),
        remote_writes=(),
        remote_scatters={},
    )
    with pytest.raises(RuntimeError, match="exceeds source slice bounds"):
        remap_remote_packs_to_live_params(bad_slot)


def test_live_gpu_driver_skips_h2d_when_disjoint_and_upgrades_for_local_ipc() -> None:
    driver = ColocateShardP2PDriver(
        rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=4096, device=torch.device("cpu")
    )
    src_regions = [
        SourceRegionSpec(
            source_rank=0,
            source_param="meg.w",
            logical_param="w",
            region=TensorRegion(MatrixShard((0, 0), (8, 8)), 8, 2, 0),
            dtype="torch.bfloat16",
        )
    ]
    cand = {"w": {"shape": [8, 8], "dtype": "torch.bfloat16"}}

    def _make_rpc(boot_id: str, hostname: str):
        def _rpc(_engine, payload):
            cmd = decode_command(payload)
            if cmd["op"] == "init_endpoint":
                return {
                    "success": True,
                    "message": json.dumps(
                        {
                            "op": "init_endpoint",
                            "replies": [
                                {
                                    "rollout_rank": 0,
                                    "tp_rank": 0,
                                    "pp_rank": 0,
                                    "replica_id": 0,
                                    "identity": {
                                        "hostname": hostname,
                                        "boot_id": boot_id,
                                        "device_index": 0,
                                        "gpu_uuid": "gpu-r0",
                                    },
                                    "endpoint": {
                                        "slot_bytes": 4096,
                                        "device_index": 0,
                                        "rx_ptrs": [],
                                        "agent_metadata": "",
                                    },
                                    "target_regions": [
                                        {
                                            "hf": "w",
                                            "param": "sgl.w",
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
            return {"success": True, "message": json.dumps({"op": cmd["op"], "replies": []})}

        return _rpc

    # 1. Cross-host live GPU: h2d_buf must NOT be allocated, tx_bufs MUST be allocated.
    driver.plan_and_bind(
        rollout_engines=["eng-remote"],
        source_regions=src_regions,
        all_logical_params=["w"],
        rpc_caller=_make_rpc("remote-boot-id", "remote-host"),
        candidate_specs=cand,
        source_is_live_gpu=True,
    )
    assert driver.pool is not None
    assert driver.pool.h2d_buf is None
    assert len(driver.pool.tx_bufs) == 2

    # 2. Same-host rollout joins: ensure_pool upgrades to allocate h2d_buf as well.
    driver.plan_and_bind(
        rollout_engines=["eng-local"],
        source_regions=src_regions,
        all_logical_params=["w"],
        rpc_caller=_make_rpc(driver._actor_identity["boot_id"], driver._actor_identity["hostname"]),
        candidate_specs=cand,
        source_is_live_gpu=True,
    )
    assert driver.pool is not None
    assert driver.pool.h2d_buf is not None
    assert len(driver.pool.tx_bufs) == 2
    driver.close()


def _make_fake_remote_engine(server_info: dict, *, boot_id: str = "remote-boot", hostname: str = "remote-node"):
    """Fake Ray RolloutEngine proxy supporting `.get_server_info.remote()` and
    `.make_request.remote(...)`."""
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
            if endpoint == "/update_weights_from_tensor":
                raw = payload["serialized_named_tensors"][0]
                cmd = json.loads(raw)
                op = cmd["op"]
                if op == "init_endpoint":
                    return {
                        "success": True,
                        "message": json.dumps(
                            {
                                "op": "init_endpoint",
                                "replies": [
                                    {
                                        "rollout_rank": cmd["base_rollout_rank"],
                                        "tp_rank": 0,
                                        "pp_rank": 0,
                                        "replica_id": cmd["replica_id"],
                                        "identity": {
                                            "hostname": hostname,
                                            "boot_id": boot_id,
                                            "device_index": 0,
                                            "gpu_uuid": "gpu-rollout-0",
                                        },
                                        "endpoint": {
                                            "slot_bytes": cmd["slot_bytes"],
                                            "device_index": 0,
                                            "rx_ptrs": [],
                                            "agent_metadata": "",
                                        },
                                        "target_regions": [
                                            {
                                                "hf": "model.layers.0.o_proj.weight",
                                                "param": "model.layers.0.o_proj.weight",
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
                return {"success": True, "message": json.dumps({"op": op, "replies": []})}
            return {"success": True}

    return _FakeEngine()


def test_device_direct_shard_p2p_rollout_only_and_actor_fwd_decoupling(monkeypatch) -> None:
    """Verify `DeviceDirectBackend` Shard P2P:

    - Step 1 binds once, skips `all_gather_param` + Bridge convert + NCCL broadcast
      for direct params on `rollout_only=True`, streams only `<1%` fallback, and
      updates `weight_version`.
    - Step 2 reuses the cached schedule with zero re-planning (`init_endpoint` called once).
    - Step 3 (`rollout_only=False` with `actor_fwd`) sends ALL raw params to `actor_fwd`
      while sending ONLY fallback params to `rollout` via `slime-pp`.
    """
    direct_tensor = torch.ones((8, 8), dtype=torch.bfloat16)
    fallback_norm = torch.ones((8,), dtype=torch.bfloat16)
    all_gather_calls: list[str] = []
    rollout_broadcast_calls: list[list[str]] = []
    actor_fwd_broadcast_calls: list[list[str]] = []

    def _fake_named_params(_args, _model, include_persistent_buffers=True):
        return [
            ("decoder.layers.0.self_attention.linear_proj.weight", direct_tensor),
            ("decoder.layers.0.input_layernorm.weight", fallback_norm),
        ]

    def _fake_all_gather(_args, name, param):
        all_gather_calls.append(name)
        return param

    backend = object.__new__(DeviceDirectBackend)
    backend.args = SimpleNamespace(
        rollout_num_gpus_per_engine=1,
        update_weight_buffer_size=1024 * 1024,
        shard_p2p_staging_buffer_size=1,
        check_shard_p2p_weight_consistency=False,
        num_experts=0,
    )
    backend.model = [object()]
    backend.model_name = "qwen3_5"
    backend.quantization_config = None
    backend.weight_version = 0
    backend.param_filter = WeightSyncFilter(SimpleNamespace(), [])
    backend._raw_sync_world_size = 1
    backend._raw_target_world_size = 1
    backend._skip_empty_actor_fwd_ref_sync = False
    backend._weights_getter = None
    backend.device = torch.device("cpu")
    backend._use_bridge = True
    backend._rollout_bucket_splitter = None
    backend._bridge_converter = SimpleNamespace(
        init_tasks=lambda: None,
        broadcast_and_apply_configs=lambda: None,
        can_convert=lambda name: True,
        convert=lambda name, param: [(f"hf.{name}", param)],
    )
    backend._lora_enabled = False
    backend._lora_merge_mode = False
    backend._lora_adapter_mode = False
    backend._lora_sync = None
    backend._lora_adapter_full = None
    backend._lora_skip_rollout_base = False
    backend._managed_lora_publisher = None
    backend._is_pp_src_rank = True
    backend._group_name = "slime-pp_0"
    backend._model_update_groups = object()
    backend._model_update_groups_for_actor_fwd_ref = object()
    backend.coordinator_url = "http://coord.test"
    backend.http_client = SimpleNamespace(post=lambda *_a, **_k: SimpleNamespace(raise_for_status=lambda: None))
    backend._megatron = SimpleNamespace(
        named_params_and_buffers=_fake_named_params,
        all_gather_param=_fake_all_gather,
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
    backend._rollout_topology_signature = sig
    backend._use_shard_p2p = True
    backend._shard_p2p_driver = None
    backend._shard_p2p_bound_signature = None
    backend._shard_p2p_active_topology_signature = sig
    backend._shard_p2p_direct_megatron_params = frozenset()
    backend._shard_p2p_fallback_logical_params = frozenset()
    backend._shard_p2p_has_fallback_non_experts = False
    backend._shard_p2p_has_fallback_experts = False
    backend._shard_p2p_sync_seq = 0
    backend._shard_p2p_parallel_coords = (0, 0, 0, 0, 1, 0, 1, 0)

    monkeypatch.setattr(device_direct, "get_gloo_group", lambda: None)
    monkeypatch.setattr(device_direct.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(device_direct.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(device_direct.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(device_direct.dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(device_direct.dist, "broadcast_object_list", lambda *_a, **_k: None)
    monkeypatch.setattr(device_direct.dist, "all_reduce", lambda *_a, **_k: None)
    monkeypatch.setattr(device_direct.ray, "get", lambda x: x)
    monkeypatch.setattr(device_direct.device_module, "empty_cache", lambda: None)
    monkeypatch.setattr(
        device_direct,
        "_serialize_shard_p2p_payload",
        lambda payload: json.dumps(decode_command(payload)),
    )

    from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source

    def _fake_collect(rank, named_weights, *, bridge_converter, args, parallel_coords=None):
        weights_dict = dict(named_weights)
        w = weights_dict["decoder.layers.0.self_attention.linear_proj.weight"]
        return (
            [
                SourceRegionSpec(
                    source_rank=0,
                    source_param="decoder.layers.0.self_attention.linear_proj.weight",
                    logical_param="model.layers.0.o_proj.weight",
                    region=TensorRegion(MatrixShard((0, 0), (8, 8)), 8, 2, 0),
                    dtype="torch.bfloat16",
                )
            ],
            {"decoder.layers.0.self_attention.linear_proj.weight": {"model.layers.0.o_proj.weight"}},
            {"model.layers.0.o_proj.weight": {"shape": [8, 8], "dtype": "torch.bfloat16"}},
            {"decoder.layers.0.self_attention.linear_proj.weight": w.detach()},
        )

    monkeypatch.setattr(unified_source, "collect_direct_local_sources", _fake_collect)
    monkeypatch.setattr(
        backend,
        "_update_bucket_weights_from_distributed",
        lambda items, pbar=None: rollout_broadcast_calls.append([n for n, _ in items]),
    )
    monkeypatch.setattr(
        backend,
        "_update_bucket_weights_from_distributed_for_actor_fwd_ref",
        lambda items: actor_fwd_broadcast_calls.append([n for n, _ in items]),
    )

    # Step 1: rollout_only=True -> binds once, direct param skipped from all_gather & NCCL broadcast!
    backend.update_weights_for_rollout(rollout_only=True, actor_fwd_only=False)
    assert all_gather_calls == ["decoder.layers.0.input_layernorm.weight"]
    assert rollout_broadcast_calls == [["hf.decoder.layers.0.input_layernorm.weight"]]
    assert actor_fwd_broadcast_calls == []
    assert any(ep == "/update_weight_version" for ep, _ in eng.requests_log)
    assert any(ep == "/continue_generation" for ep, _ in eng.requests_log)
    init_calls_after_v1 = sum(
        1
        for ep, pl in eng.requests_log
        if ep == "/update_weights_from_tensor"
        and json.loads(pl["serialized_named_tensors"][0])["op"] == "init_endpoint"
    )
    assert init_calls_after_v1 == 1

    # Step 2: steady-state rollout_only=True -> zero re-plan (`init_endpoint` stays 1)!
    all_gather_calls.clear()
    rollout_broadcast_calls.clear()
    backend.update_weights_for_rollout(rollout_only=True, actor_fwd_only=False)
    init_calls_after_v2 = sum(
        1
        for ep, pl in eng.requests_log
        if ep == "/update_weights_from_tensor"
        and json.loads(pl["serialized_named_tensors"][0])["op"] == "init_endpoint"
    )
    assert init_calls_after_v2 == 1
    assert all_gather_calls == ["decoder.layers.0.input_layernorm.weight"]
    assert rollout_broadcast_calls == [["hf.decoder.layers.0.input_layernorm.weight"]]

    # Step 3: rollout_only=False (actor_fwd active) -> actor_fwd gets BOTH raw params, rollout gets ONLY fallback!
    all_gather_calls.clear()
    rollout_broadcast_calls.clear()
    actor_fwd_broadcast_calls.clear()
    backend.update_weights_for_rollout(rollout_only=False, actor_fwd_only=False)
    assert actor_fwd_broadcast_calls == [
        ["decoder.layers.0.self_attention.linear_proj.weight", "decoder.layers.0.input_layernorm.weight"]
    ]
    assert rollout_broadcast_calls == [["hf.decoder.layers.0.input_layernorm.weight"]]
    backend.close()


def test_device_direct_shard_p2p_receiver_admission_and_reset(monkeypatch) -> None:
    """Verify receiver server_info admission disables Shard P2P cleanly and
    `reset_inference_transport('rollout')` closes the Shard P2P driver."""
    backend = object.__new__(DeviceDirectBackend)
    backend.args = SimpleNamespace(rollout_num_gpus_per_engine=2)
    backend.param_filter = WeightSyncFilter(SimpleNamespace(), [])
    backend.role_info = SimpleNamespace(role_name="actor")
    backend._lora_adapter_mode = False
    backend._model_update_groups = None
    backend._model_update_groups_for_actor_fwd_ref = None
    backend._use_shard_p2p = True
    fake_driver = Mock()
    backend._shard_p2p_driver = fake_driver
    backend._shard_p2p_bound_signature = frozenset({"sig"})
    backend._shard_p2p_active_topology_signature = frozenset({"sig"})

    eng = _make_fake_remote_engine(
        {"enable_dp_attention": True, "device": "cuda", "custom_weight_loader": [SHARD_P2P_LOADER]}
    )
    backend.rollout_engines = {0: eng}
    backend.rollout_topology = {"0": {"ip": "192.0.2.2", "port": 30000, "metadata": {"num_gpus_per_engine": 2}}}

    monkeypatch.setattr(device_direct.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(device_direct.dist, "broadcast_object_list", lambda *_a, **_k: None)
    monkeypatch.setattr(device_direct.ray, "get", lambda x: x)

    backend._validate_shard_p2p_receivers(group=None, health_source=0)
    assert backend._use_shard_p2p is False
    fake_driver.close.assert_called_once()
    assert backend._shard_p2p_driver is None
    assert backend._shard_p2p_bound_signature is None

    # Also verify reset_inference_transport("rollout") closes driver cleanly
    driver2 = Mock()
    backend._shard_p2p_driver = driver2
    backend._shard_p2p_bound_signature = frozenset({"sig2"})
    monkeypatch.setattr(device_direct.ray, "kill", Mock())
    backend.reset_inference_transport("rollout")
    driver2.close.assert_called_once()
    assert backend._shard_p2p_driver is None
    assert backend._shard_p2p_bound_signature is None


def test_host_ipc_relay_4x_rdma_dedup_and_bit_exact_sim() -> None:
    """Verify host-level RDMA deduplication + same-host rx_buf relay on a
    2-node 8+8 disaggregated topology (`Actor TP4·DP2·EP8` -> `Rollout 4×TP2`).

    Covers both dense (TP4·DP2 -> 4×TP2) and MoE (EP8·ETP1 -> 4×TP2 row + col
    sharded) weights, proving:
    1. Exact 4.0× reduction in cross-host RDMA bytes vs non-relay schedule.
    2. 1-to-1 bijection across all 8 Rollout GPUs (no single-GPU bottleneck).
    3. 100% bit-exact reconstruction across all 8 Rollout GPUs via CPU sim.
    4. Compact slot serialization round-trips relay_followers / relay_sources.
    """
    from relax.backends.sglang.shard_p2p_loader import deserialize_compact_slot, serialize_slot_for_dst
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import execute_schedule_cpu_sim

    torch.manual_seed(1234)
    actor_eps = [EndpointIdentity(rank=r, hostname="actor-node", boot_id="boot-actor", local_rank=r) for r in range(8)]
    rollout_eps = [
        EndpointIdentity(
            rank=eng * 2 + tp,
            hostname="rollout-node",
            boot_id="boot-rollout",
            local_rank=eng * 2 + tp,
            replica_id=eng,
            tp_rank=tp,
            pp_rank=0,
        )
        for eng in range(4)
        for tp in range(2)
    ]

    # 1. Dense weight [64, 32]: Actor TP4·DP2 (rows sharded /4, 2 DP copies) -> Rollout 4×TP2 (rows /2)
    dense_full = torch.randn((64, 32), dtype=torch.bfloat16)
    # 2. MoE 8 experts (EP8, 1 expert per Actor rank): w1 [32, 16] (row TP2) + w2 [16, 32] (col TP2)
    exp_w1 = [torch.randn((32, 16), dtype=torch.bfloat16) for _ in range(8)]
    exp_w2 = [torch.randn((16, 32), dtype=torch.bfloat16) for _ in range(8)]

    source_regions: list[SourceRegionSpec] = []
    actor_weights: dict[int, dict[str, torch.Tensor]] = {r: {} for r in range(8)}
    for r in range(8):
        tp = r % 4
        dense_slice = dense_full[tp * 16 : (tp + 1) * 16, :].contiguous()
        actor_weights[r]["dense.w"] = dense_slice
        source_regions.append(
            SourceRegionSpec(
                source_rank=r,
                source_param="dense.w",
                logical_param="model.dense.weight",
                region=TensorRegion(
                    shard=MatrixShard(offset=(tp * 16, 0), shape=(16, 32)),
                    storage_offset=0,
                    row_stride=32,
                    itemsize=2,
                ),
                dtype="torch.bfloat16",
            )
        )
        # Expert r owned uniquely by Actor rank r
        actor_weights[r][f"exp.{r}.w1"] = exp_w1[r]
        actor_weights[r][f"exp.{r}.w2"] = exp_w2[r]
        source_regions.append(
            SourceRegionSpec(
                source_rank=r,
                source_param=f"exp.{r}.w1",
                logical_param=f"model.experts.{r}.w1.weight",
                region=TensorRegion(
                    shard=MatrixShard(offset=(0, 0), shape=(32, 16)),
                    storage_offset=0,
                    row_stride=16,
                    itemsize=2,
                ),
                dtype="torch.bfloat16",
            )
        )
        source_regions.append(
            SourceRegionSpec(
                source_rank=r,
                source_param=f"exp.{r}.w2",
                logical_param=f"model.experts.{r}.w2.weight",
                region=TensorRegion(
                    shard=MatrixShard(offset=(0, 0), shape=(16, 32)),
                    storage_offset=0,
                    row_stride=32,
                    itemsize=2,
                ),
                dtype="torch.bfloat16",
            )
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
        target_regions.append(
            TargetRegionSpec(
                target_rank=ep.rank,
                target_param="dense.w",
                logical_param="model.dense.weight",
                region=TensorRegion(
                    shard=MatrixShard(offset=(tp * 32, 0), shape=(32, 32)),
                    storage_offset=0,
                    row_stride=32,
                    itemsize=2,
                ),
                dtype="torch.bfloat16",
                nbytes=32 * 32 * 2,
            )
        )
        for e in range(8):
            target_regions.append(
                TargetRegionSpec(
                    target_rank=ep.rank,
                    target_param="moe.w1",
                    logical_param=f"model.experts.{e}.w1.weight",
                    region=TensorRegion(
                        shard=MatrixShard(offset=(tp * 16, 0), shape=(16, 16)),
                        storage_offset=e * 16 * 16,
                        row_stride=16,
                        itemsize=2,
                    ),
                    dtype="torch.bfloat16",
                    nbytes=8 * 16 * 16 * 2,
                )
            )
            target_regions.append(
                TargetRegionSpec(
                    target_rank=ep.rank,
                    target_param="moe.w2",
                    logical_param=f"model.experts.{e}.w2.weight",
                    region=TensorRegion(
                        shard=MatrixShard(offset=(0, tp * 16), shape=(16, 16)),
                        storage_offset=e * 16 * 16,
                        row_stride=16,
                        itemsize=2,
                    ),
                    dtype="torch.bfloat16",
                    nbytes=8 * 16 * 16 * 2,
                )
            )

    sched_no_relay = build_slot_schedule(
        actor_eps, rollout_eps, source_regions, target_regions, slot_bytes=64 * 1024, enable_host_ipc_relay=False
    )
    sched_relay = build_slot_schedule(
        actor_eps, rollout_eps, source_regions, target_regions, slot_bytes=64 * 1024, enable_host_ipc_relay=True
    )

    one_copy_bytes = (64 * 32 + 8 * 32 * 16 + 8 * 16 * 32) * 2
    assert sched_no_relay.total_remote_bytes == 4 * one_copy_bytes
    assert sched_relay.total_remote_bytes == one_copy_bytes  # Exact 4.0× RDMA reduction!

    # Verify balanced 1-to-1 bijection: every Actor rank writes to 1 unique Rollout relay GPU
    relays_used = {pw.dst_rank for slots in sched_relay.slots_by_src.values() for s in slots for pw in s.remote_writes}
    assert relays_used == set(range(8))
    for src_r, slots in sched_relay.slots_by_src.items():
        dsts = {pw.dst_rank for s in slots for pw in s.remote_writes}
        assert len(dsts) == 1, f"Actor rank {src_r} expected 1 relay dst, got {dsts}"

    # Verify compact serialization round-trip preserves relay metadata
    for dst_r, dst_slots in sched_relay.slots_by_dst.items():
        pidx: dict[str, int] = {}
        ptab: list[str] = []
        for s in dst_slots:
            packed = serialize_slot_for_dst(s, dst_r, pidx, ptab)
            unpacked = deserialize_compact_slot(packed, dst_r, ptab)
            assert unpacked.relay_followers == (
                {dst_r: s.relay_followers[dst_r]} if dst_r in s.relay_followers else {}
            )
            assert unpacked.relay_sources == ({dst_r: s.relay_sources[dst_r]} if dst_r in s.relay_sources else {})

    # Verify 100% bit-exact weight reconstruction across all 8 Rollout GPUs
    execute_schedule_cpu_sim(sched_relay.slots_by_src, actor_weights, rollout_weights, slot_bytes=64 * 1024)
    for ep in rollout_eps:
        tp = ep.tp_rank
        assert torch.equal(rollout_weights[ep.rank]["dense.w"], dense_full[tp * 32 : (tp + 1) * 32, :])
        for e in range(8):
            assert torch.equal(rollout_weights[ep.rank]["moe.w1"][e], exp_w1[e][tp * 16 : (tp + 1) * 16, :])
            assert torch.equal(rollout_weights[ep.rank]["moe.w2"][e], exp_w2[e][:, tp * 16 : (tp + 1) * 16])


def test_host_ipc_relay_export_bind_and_retire_channels() -> None:
    """Verify `export_relay_ipc`, `bind_schedule`, SHM ready/ack handshake, and
    clean SHM unlink on `retire`."""
    import uuid

    leader_model = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
    follower_model = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)

    control(
        leader_model,
        encode_command("init_endpoint", {"slot_bytes": 4096, "allocate_rx": False, "base_rollout_rank": 0}),
    )
    control(
        follower_model,
        encode_command("init_endpoint", {"slot_bytes": 4096, "allocate_rx": False, "base_rollout_rank": 1}),
    )

    shm_name = f"rtst_{uuid.uuid4().hex[:8]}_0_1"
    control(
        leader_model,
        encode_command(
            "export_relay_ipc",
            {"relay_requests_by_rank": {"0": [{"follower": 1, "src_ranks": [0, 7], "shm_name": shm_name}]}},
        ),
    )
    control(
        follower_model,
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

    # Verify live multiplexed SHM ready -> poll -> ack -> poll handshake across multiple src_ranks
    leader_ch = leader_model._relax_shard_p2p_state.relay_out_channels[1]
    follower_ch = follower_model._relax_shard_p2p_state.relay_in_channels[0]
    leader_ch.signal_ready(src_rank=0, version=3, slot_id=2)
    leader_ch.signal_ready(src_rank=7, version=3, slot_id=5)
    assert follower_ch.poll_ready() == [(0, 3, 2), (7, 3, 5)]
    follower_ch.signal_ack(src_rank=7, version=3, slot_id=5)
    follower_ch.signal_ack(src_rank=0, version=3, slot_id=2)
    assert leader_ch.poll_ack() == [(7, 3, 5), (0, 3, 2)]

    # Partial-engine rebind: leader_model is no longer in active_relay_leaders even when
    # global clear_relay_out=False (other engines still relay) -> stale relay_out_channels MUST close & unlink!
    control(
        leader_model,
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
    assert leader_model._relax_shard_p2p_state.relay_out_channels == {}

    # Retire cleanly closes and unlinks SHM
    control(follower_model, encode_command("retire"))
    control(leader_model, encode_command("retire"))
    assert not hasattr(leader_model, "_relax_shard_p2p_state")
    assert not hasattr(follower_model, "_relax_shard_p2p_state")


def test_vision_concat_qkv_direct_regions_and_bit_exact_sim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Qwen3.5 Vision Attention QKV (`ConcatenatedQKVMapping` -> SGLang
    `QKVParallelLinear` fused `shard=None`) transfers bit-exactly across
    mismatched TP (`actor_tp=4 -> rollout 2xTP2`) with 2x host-IPC relay RDMA
    deduplication and rejects 1D bias / dummy-head layouts."""
    import sys
    import types

    from relax.backends.megatron.weight_update.tp_shard_source import local_tp_regions
    from relax.backends.sglang.shard_p2p_loader import (
        describe_target_regions_with_rejections,
        deserialize_target_regions,
    )
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import execute_schedule_cpu_sim

    class ConcatenatedQKVMapping:
        def __init__(self, hf_param: str, tp_rank: int, tp_size: int) -> None:
            self.hf_param = hf_param
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.is_expert = False
            self.is_adapter = False

        def _get_config(self, module):
            return module.config

        def local_hf_params(self, *args, **kwargs):
            return []

    fake_pm = types.ModuleType("megatron.bridge.models.conversion.param_mapping")
    fake_pm.ConcatenatedQKVMapping = ConcatenatedQKVMapping
    fake_pm._module_uses_fsdp = lambda _mod: False
    for name in ("megatron", "megatron.bridge", "megatron.bridge.models", "megatron.bridge.models.conversion"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.conversion.param_mapping", fake_pm)

    hidden, heads, head_dim = 16, 8, 2
    actor_tp, rollout_tp, num_replicas = 4, 2, 2
    torch.manual_seed(17)
    gold_q = torch.randn((heads * head_dim, hidden), dtype=torch.bfloat16)
    gold_k = torch.randn((heads * head_dim, hidden), dtype=torch.bfloat16)
    gold_v = torch.randn((heads * head_dim, hidden), dtype=torch.bfloat16)
    # Megatron interleaved order: [q0, k0, v0, q1, k1, v1, ...]
    packed_full = torch.cat(
        [
            torch.cat(
                [
                    gold_q[h * head_dim : (h + 1) * head_dim],
                    gold_k[h * head_dim : (h + 1) * head_dim],
                    gold_v[h * head_dim : (h + 1) * head_dim],
                ],
                dim=0,
            )
            for h in range(heads)
        ],
        dim=0,
    ).contiguous()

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
    source_regions: list[SourceRegionSpec] = []
    actor_weights: dict[int, dict[str, torch.Tensor]] = {}
    candidate_specs: dict[str, dict[str, object]] = {}
    for r in range(actor_tp):
        shard = packed_full.chunk(actor_tp, dim=0)[r].contiguous()
        shard.partition_dim = 0
        shard.partition_stride = 1
        actor_weights[r] = {src_name: shard}
        task = SimpleNamespace(
            mapping=ConcatenatedQKVMapping(hf_name, r, actor_tp),
            global_param_name=src_name,
            megatron_module=SimpleNamespace(config=cfg),
        )
        items = local_tp_regions(src_name, shard, task, r, actor_tp)
        assert items
        for item in items:
            candidate_specs.setdefault(item["hf"], {"shape": list(item["global_shape"]), "dtype": item["dtype"]})
            source_regions.append(
                SourceRegionSpec(
                    source_rank=r,
                    source_param=src_name,
                    logical_param=item["hf"],
                    region=TensorRegion.from_descriptor(item, itemsize=item["itemsize"]),
                    dtype=item["dtype"],
                )
            )

    # 1D bias must remain on native fallback (local_tp_regions raises NotImplementedError)
    bias_1d = torch.zeros(packed_full.shape[0] // actor_tp, dtype=torch.bfloat16)
    bias_1d.partition_dim = 0
    bias_task = SimpleNamespace(
        mapping=ConcatenatedQKVMapping("model.visual.blocks.0.attn.qkv.bias", 0, actor_tp),
        global_param_name="module.vision_model.decoder.layers.0.self_attention.linear_qkv.bias",
        megatron_module=SimpleNamespace(config=cfg),
    )
    with pytest.raises(NotImplementedError):
        local_tp_regions(
            "module.vision_model.decoder.layers.0.self_attention.linear_qkv.bias", bias_1d, bias_task, 0, actor_tp
        )

    class UnquantizedLinearMethod:
        pass

    class QKVParallelLinear(torch.nn.Module):
        def __init__(self, tp_rank: int, tp_size: int, total_heads: int = heads) -> None:
            super().__init__()
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.kv_tp_rank = tp_rank
            self.kv_tp_size = tp_size
            self.use_presharded_weights = False
            self.quant_method = UnquantizedLinearMethod()
            self.total_num_heads = total_heads
            self.total_num_kv_heads = total_heads
            self.head_size = head_dim
            self.v_head_size = head_dim
            self.num_kv_head_replicas = 1
            self.q_proj_shard_size = (total_heads // tp_size) * head_dim
            self.kv_proj_shard_size = (total_heads // tp_size) * head_dim
            self.v_proj_shard_size = (total_heads // tp_size) * head_dim
            rows = self.q_proj_shard_size + self.kv_proj_shard_size + self.v_proj_shard_size
            self.weight = torch.nn.Parameter(torch.zeros((rows, hidden), dtype=torch.bfloat16))
            self.weight.output_dim = 0
            self.weight.weight_loader = self.weight_loader

        def weight_loader(self, *_args, **_kwargs) -> None:
            pass

    QKVParallelLinear.__module__ = "sglang.srt.layers.linear"

    class Qwen3_5ForConditionalGeneration(torch.nn.Module):
        def __init__(self, tp_rank: int, tp_size: int, total_heads: int = heads) -> None:
            super().__init__()
            self.visual = torch.nn.Module()
            blk = torch.nn.Module()
            blk.attn = torch.nn.Module()
            blk.attn.qkv_proj = QKVParallelLinear(tp_rank, tp_size, total_heads=total_heads)
            self.visual.blocks = torch.nn.ModuleList([blk])

    Qwen3_5ForConditionalGeneration.__module__ = "sglang.srt.models.qwen3_5"

    rollout_models: dict[int, Qwen3_5ForConditionalGeneration] = {}
    rollout_eps: list[EndpointIdentity] = []
    replies: list[dict[str, object]] = []
    for rep in range(num_replicas):
        for tp in range(rollout_tp):
            rank = rep * rollout_tp + tp
            rollout_models[rank] = Qwen3_5ForConditionalGeneration(tp, rollout_tp)
            rollout_eps.append(
                EndpointIdentity(rank=rank, hostname="n1", boot_id="b1", local_rank=rank, tp_rank=tp, replica_id=rep)
            )
            regs, rej = describe_target_regions_with_rejections(rollout_models[rank], tp, candidate_specs)
            assert not rej
            assert len(regs) == 3
            replies.append({"rollout_rank": rank, "target_regions": regs})

    # Dummy-head padding mismatch must be rejected cleanly
    bad_model = Qwen3_5ForConditionalGeneration(0, rollout_tp, total_heads=heads + 2)
    bad_regs, bad_rej = describe_target_regions_with_rejections(bad_model, 0, candidate_specs)
    assert not bad_regs
    assert bad_rej == [hf_name]

    sched = build_slot_schedule(
        actor_eps,
        rollout_eps,
        source_regions,
        deserialize_target_regions(replies),
        slot_bytes=64 * 1024,
        all_logical_params=sorted(candidate_specs.keys()),
        enable_host_ipc_relay=True,
    )
    assert sched.direct_logical_params == frozenset({hf_name})
    assert not sched.fallback_logical_params
    # Exact 1x RDMA (deduplicated across 2 Rollout replicas on the same host)
    assert sched.total_remote_bytes == packed_full.numel() * 2

    rollout_weights = {
        r: {"visual.blocks.0.attn.qkv_proj.weight": m.visual.blocks[0].attn.qkv_proj.weight.data}
        for r, m in rollout_models.items()
    }
    execute_schedule_cpu_sim(sched.slots_by_src, actor_weights, rollout_weights, slot_bytes=64 * 1024)

    q_shard = (heads // rollout_tp) * head_dim
    for ep in rollout_eps:
        tp = ep.tp_rank
        expected = torch.cat(
            [
                gold_q[tp * q_shard : (tp + 1) * q_shard],
                gold_k[tp * q_shard : (tp + 1) * q_shard],
                gold_v[tp * q_shard : (tp + 1) * q_shard],
            ],
            dim=0,
        )
        assert torch.equal(rollout_weights[ep.rank]["visual.blocks.0.attn.qkv_proj.weight"], expected)


def test_gemma4_qkv_sliding_and_k_eq_v_direct_bit_exact_sim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemma-4 heterogeneous sliding (`head_dim=4, kv=16`) + full-attention
    (`head_dim=8, kv=4 < TP=8, attention_k_eq_v=True`) QKV direct sync:

    - Full-attention layers duplicate updated `k_proj` into BOTH `k` and `v`
      shards of `qkv_proj` (never copying Megatron's stale `_value` slice).
    - `num_kv_shared_layers` layers and models lacking `_get_k_eq_v_layers`
      cleanly stay on native fallback.
    """
    import sys
    import types

    from relax.backends.megatron.weight_update.tp_shard_source import local_tp_regions
    from relax.backends.sglang.shard_p2p_loader import (
        describe_target_regions_with_rejections,
        deserialize_target_regions,
    )
    from relax.backends.sglang.tp_shard_adapters import target_parameter
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import execute_schedule_cpu_sim

    class QKVMapping:
        def __init__(self, hf_param: dict[str, str], tp_rank: int, tp_size: int) -> None:
            self.hf_param = hf_param
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.is_expert = False
            self.is_adapter = False

        def _get_config(self, module):
            return module.config

        def local_hf_params(self, *args, **kwargs):
            return []

    class _Gemma4DenseQKVMapping(QKVMapping):
        pass

    fake_pm = types.ModuleType("megatron.bridge.models.conversion.param_mapping")
    fake_pm.QKVMapping = QKVMapping
    fake_pm._module_uses_fsdp = lambda _mod: False
    for name in ("megatron", "megatron.bridge", "megatron.bridge.models", "megatron.bridge.models.conversion"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.conversion.param_mapping", fake_pm)

    hidden, heads, tp_size = 16, 16, 8
    layer_types = ["sliding_attention", "full_attention"]
    layer_specs = [
        # (layer_idx, groups, head_dim, is_k_eq_v)
        (0, 16, 4, False),
        (1, 4, 8, True),  # groups=4 < tp_size=8 AND attention_k_eq_v=True
    ]

    torch.manual_seed(29)
    gold: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    packed_by_layer: dict[int, torch.Tensor] = {}
    for layer_idx, groups, head_dim, is_k_eq_v in layer_specs:
        q = torch.randn((heads * head_dim, hidden), dtype=torch.bfloat16)
        k = torch.randn((groups * head_dim, hidden), dtype=torch.bfloat16)
        # On k_eq_v layer, poison Megatron's unused `_value` slice with sentinel garbage
        # to prove Rollout's V shard receives updated `k`, NEVER Megatron's stale `_value`.
        v_megatron = (
            torch.full((groups * head_dim, hidden), -999.0, dtype=torch.bfloat16)
            if is_k_eq_v
            else torch.randn((groups * head_dim, hidden), dtype=torch.bfloat16)
        )
        v_expected = k if is_k_eq_v else v_megatron
        gold[layer_idx] = (q, k, v_expected)
        per_group = heads // groups
        packed_by_layer[layer_idx] = torch.cat(
            [
                torch.cat(
                    [
                        q[g * per_group * head_dim : (g + 1) * per_group * head_dim],
                        k[g * head_dim : (g + 1) * head_dim],
                        v_megatron[g * head_dim : (g + 1) * head_dim],
                    ],
                    dim=0,
                )
                for g in range(groups)
            ],
            dim=0,
        ).contiguous()

    actor_eps = [
        EndpointIdentity(rank=r, hostname="n0", boot_id="b0", local_rank=r, tp_rank=r) for r in range(tp_size)
    ]
    source_regions: list[SourceRegionSpec] = []
    actor_weights: dict[int, dict[str, torch.Tensor]] = {r: {} for r in range(tp_size)}
    candidate_specs: dict[str, dict[str, object]] = {}

    for layer_idx, groups, head_dim, is_k_eq_v in layer_specs:
        src_name = f"module.decoder.layers.{layer_idx}.self_attention.linear_qkv.weight"
        hf_names = {
            "q": f"model.language_model.layers.{layer_idx}.self_attn.q_proj.weight",
            "k": f"model.language_model.layers.{layer_idx}.self_attn.k_proj.weight",
            "v": f"model.language_model.layers.{layer_idx}.self_attn.v_proj.weight",
        }
        cfg = SimpleNamespace(
            hidden_size=hidden,
            num_attention_heads=heads,
            num_query_groups=groups,
            kv_channels=head_dim,
            attention_output_gate=False,
            attention_k_eq_v=True,
            window_size=(512, 0),
            window_attn_skip_freq=layer_types,
            num_layers=2,
            num_kv_shared_layers=0,
        )
        for r in range(tp_size):
            shard = packed_by_layer[layer_idx].chunk(tp_size, dim=0)[r].contiguous()
            shard.partition_dim = 0
            shard.partition_stride = 1
            actor_weights[r][src_name] = shard
            task = SimpleNamespace(
                mapping=_Gemma4DenseQKVMapping(hf_names, r, tp_size),
                global_param_name=src_name,
                megatron_module=SimpleNamespace(config=cfg),
            )
            items = local_tp_regions(src_name, shard, task, r, tp_size)
            assert items
            emitted_hfs = {item["hf"] for item in items}
            if is_k_eq_v:
                assert hf_names["v"] not in emitted_hfs
            for item in items:
                candidate_specs.setdefault(item["hf"], {"shape": list(item["global_shape"]), "dtype": item["dtype"]})
                source_regions.append(
                    SourceRegionSpec(
                        source_rank=r,
                        source_param=src_name,
                        logical_param=item["hf"],
                        region=TensorRegion.from_descriptor(item, itemsize=item["itemsize"]),
                        dtype=item["dtype"],
                    )
                )

    # Verify kv_shared layer cleanly stays on fallback on source side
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
    kv_shared_task = SimpleNamespace(
        mapping=_Gemma4DenseQKVMapping(
            {
                "q": "model.language_model.layers.2.self_attn.q_proj.weight",
                "k": "model.language_model.layers.2.self_attn.k_proj.weight",
                "v": "model.language_model.layers.2.self_attn.v_proj.weight",
            },
            0,
            tp_size,
        ),
        global_param_name="module.decoder.layers.2.self_attention.linear_qkv.weight",
        megatron_module=SimpleNamespace(config=kv_shared_cfg),
    )
    with pytest.raises(NotImplementedError):
        local_tp_regions(
            "module.decoder.layers.2.self_attention.linear_qkv.weight",
            actor_weights[0]["module.decoder.layers.1.self_attention.linear_qkv.weight"],
            kv_shared_task,
            0,
            tp_size,
        )

    class UnquantizedLinearMethod:
        pass

    class QKVParallelLinear(torch.nn.Module):
        def __init__(self, tp_rank: int, tp_size_arg: int, groups_arg: int, head_dim_arg: int) -> None:
            super().__init__()
            self.tp_rank = tp_rank
            self.tp_size = tp_size_arg
            self.kv_tp_rank = tp_rank
            self.kv_tp_size = tp_size_arg
            self.use_presharded_weights = False
            self.quant_method = UnquantizedLinearMethod()
            self.total_num_heads = heads
            self.total_num_kv_heads = groups_arg
            self.head_size = head_dim_arg
            self.v_head_size = head_dim_arg
            self.num_kv_head_replicas = max(1, tp_size_arg // groups_arg)
            kv_heads_local = max(1, groups_arg // tp_size_arg)
            self.q_proj_shard_size = (heads // tp_size_arg) * head_dim_arg
            self.kv_proj_shard_size = kv_heads_local * head_dim_arg
            self.v_proj_shard_size = kv_heads_local * head_dim_arg
            rows = self.q_proj_shard_size + self.kv_proj_shard_size + self.v_proj_shard_size
            self.weight = torch.nn.Parameter(torch.zeros((rows, hidden), dtype=torch.bfloat16))
            self.weight.output_dim = 0
            self.weight.weight_loader = self.weight_loader

        def weight_loader(self, *_args, **_kwargs) -> None:
            pass

    QKVParallelLinear.__module__ = "sglang.srt.layers.linear"

    class Gemma4ForCausalLM(torch.nn.Module):
        packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

        def __init__(self, tp_rank: int, tp_size_arg: int) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                attention_k_eq_v=True,
                layer_types=layer_types,
                num_hidden_layers=2,
                num_kv_shared_layers=0,
            )
            self.model = torch.nn.Module()
            layers = []
            for _idx, groups_arg, head_dim_arg, _is_k_eq_v in layer_specs:
                layer = torch.nn.Module()
                layer.self_attn = torch.nn.Module()
                layer.self_attn.qkv_proj = QKVParallelLinear(tp_rank, tp_size_arg, groups_arg, head_dim_arg)
                layers.append(layer)
            self.model.layers = torch.nn.ModuleList(layers)

        def _get_k_eq_v_layers(self) -> set[int]:
            return {i for i, lt in enumerate(self.config.layer_types) if lt == "full_attention"}

    rollout_models = {r: Gemma4ForCausalLM(r, tp_size) for r in range(tp_size)}
    rollout_eps = [
        EndpointIdentity(rank=r, hostname="n1", boot_id="b1", local_rank=r, tp_rank=r) for r in range(tp_size)
    ]

    # Verify target_parameter emits ("k", "v") for k_eq_v layer 1 and rejects stale v_proj on layer 1
    assert target_parameter(rollout_models[0], "model.language_model.layers.1.self_attn.k_proj.weight") == (
        "model.layers.1.self_attn.qkv_proj.weight",
        ("k", "v"),
    )
    assert target_parameter(rollout_models[0], "model.language_model.layers.1.self_attn.v_proj.weight") is None

    replies: list[dict[str, object]] = []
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
        all_logical_params=sorted(candidate_specs.keys()),
        enable_host_ipc_relay=True,
    )
    expected_direct = {
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.k_proj.weight",
        "model.language_model.layers.0.self_attn.v_proj.weight",
        "model.language_model.layers.1.self_attn.q_proj.weight",
        "model.language_model.layers.1.self_attn.k_proj.weight",
    }
    assert sched.direct_logical_params == frozenset(expected_direct)
    assert not sched.fallback_logical_params
    # With host-dedup IPC relay, replicated K on layer 1 is sent ONCE across RDMA (not 2x for replicas or 2x for K/V!)
    expected_unique_bytes = (
        sum((gold[0][i].numel() for i in range(3))) * 2 + (gold[1][0].numel() + gold[1][1].numel()) * 2
    )
    assert sched.total_remote_bytes == expected_unique_bytes

    rollout_weights = {
        r: {
            f"model.layers.{layer_idx}.self_attn.qkv_proj.weight": rollout_models[r]
            .model.layers[layer_idx]
            .self_attn.qkv_proj.weight.data
            for layer_idx, _, _, _ in layer_specs
        }
        for r in range(tp_size)
    }
    execute_schedule_cpu_sim(sched.slots_by_src, actor_weights, rollout_weights, slot_bytes=64 * 1024)

    for layer_idx, groups, head_dim, _is_k_eq_v in layer_specs:
        q, k, v_exp = gold[layer_idx]
        q_rows = (heads // tp_size) * head_dim
        kv_rows = max(1, groups // tp_size) * head_dim
        replicas = max(1, tp_size // groups)
        for r in range(tp_size):
            kv_idx = r // replicas
            expected = torch.cat(
                [
                    q[r * q_rows : (r + 1) * q_rows],
                    k[kv_idx * kv_rows : (kv_idx + 1) * kv_rows],
                    v_exp[kv_idx * kv_rows : (kv_idx + 1) * kv_rows],
                ],
                dim=0,
            )
            assert torch.equal(rollout_weights[r][f"model.layers.{layer_idx}.self_attn.qkv_proj.weight"], expected)
