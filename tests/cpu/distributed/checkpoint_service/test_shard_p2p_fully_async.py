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
        out[1] = {"_error": "rank 1: RuntimeError: peer boom"}

    monkeypatch.setattr(shard_p2p_loader.dist, "all_gather_object", _fake_all_gather)

    # Case 1: local rank succeeds, peer rank fails -> local rank still raises with peer error.
    with pytest.raises(RuntimeError, match="rank 1: RuntimeError: peer boom"):
        control(model, encode_command("zero_params"))
    assert len(gathered_payloads) == 1
    assert gathered_payloads[0]["zeroed"] == 1

    # Case 2: local rank fails -> still enters all_gather_object and reports both errors.
    with pytest.raises(RuntimeError, match="Unsupported Shard P2P control op"):
        control(model, encode_command("bad_op"))
    assert len(gathered_payloads) == 2
    assert "_error" in gathered_payloads[1]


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

    shm_name = f"rtst_{uuid.uuid4().hex[:8]}_0_0_1"
    control(
        leader_model,
        encode_command(
            "export_relay_ipc",
            {"relay_requests_by_rank": {"0": [{"src_rank": 0, "follower": 1, "shm_name": shm_name}]}},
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
                "relay_in_signals_by_dst": {"1": [{"src_rank": 0, "relay_rank": 0, "shm_name": shm_name}]},
                "param_table": [],
                "slots_by_dst": {"1": []},
            },
        ),
    )

    # Verify live SHM ready -> poll -> ack -> poll handshake between leader and follower
    leader_ch = leader_model._relax_shard_p2p_state.relay_out_channels[(0, 1)]
    follower_ch = follower_model._relax_shard_p2p_state.relay_in_channels[(0, 0)]
    leader_ch.signal_ready(version=3, slot_id=2)
    assert follower_ch.poll_ready() == [(3, 2)]
    follower_ch.signal_ack(version=3, slot_id=2)
    assert leader_ch.poll_ack() == [(3, 2)]

    # Retire cleanly closes and unlinks SHM
    control(follower_model, encode_command("retire"))
    control(leader_model, encode_command("retire"))
    assert not hasattr(leader_model, "_relax_shard_p2p_state")
    assert not hasattr(follower_model, "_relax_shard_p2p_state")
