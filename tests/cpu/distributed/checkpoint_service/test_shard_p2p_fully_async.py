# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU unit tests for Shard P2P `fully_async` / `hybrid`, host-IPC relay, VLM /
Gemma-4 / DP-Attention adapters, and frozen PLE HF preload."""

from __future__ import annotations

import json
import re
import struct
import sys
import types
import uuid
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.backends.megatron.weight_update.qwen_ple_filter import (
    QWEN_PLE_TABLE_PATTERN,
    try_preload_frozen_ple_on_rollout,
)
from relax.backends.megatron.weight_update.tp_shard_source import local_tp_regions
from relax.backends.sglang import shard_p2p_loader as ldr
from relax.backends.sglang.tp_shard_adapters import needs_native_refresh, target_parameter
from relax.distributed.checkpoint_service.backends import device_direct
from relax.distributed.checkpoint_service.backends.device_direct import DeviceDirectBackend
from relax.distributed.checkpoint_service.backends.shard_p2p import colocate_driver as cd
from relax.distributed.checkpoint_service.backends.shard_p2p import layout as lay
from relax.distributed.checkpoint_service.backends.shard_p2p import schedule as sc
from relax.distributed.checkpoint_service.backends.shard_p2p import staging as st
from relax.distributed.checkpoint_service.backends.shard_p2p import topology as topo
from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source as us
from relax.utils.device import AcceleratorType


def _ep(rank: int, host: str, boot: str, local: int = 0, rep: int = 0, tp: int = 0) -> topo.EndpointIdentity:
    return topo.EndpointIdentity(rank=rank, hostname=host, boot_id=boot, local_rank=local, replica_id=rep, tp_rank=tp)


def _src(rank: int, p: str, lp: str, off: tuple[int, int], sh: tuple[int, int]) -> sc.SourceRegionSpec:
    return sc.SourceRegionSpec(rank, p, lp, lay.TensorRegion(lay.MatrixShard(off, sh), sh[1], 2, 0), "torch.bfloat16")


def _tgt(rank: int, p: str, lp: str, off: tuple[int, int], sh: tuple[int, int], soff: int = 0, nb: int = 0):
    reg = lay.TensorRegion(lay.MatrixShard(off, sh), sh[1], 2, soff)
    return sc.TargetRegionSpec(rank, p, lp, reg, "torch.bfloat16", nbytes=nb or sh[0] * sh[1] * 2)


def _init_reply(rank: int, host: str, boot: str, hf: str, param: str, slot_bytes: int = 4096, rep: int = 0) -> dict:
    tr = {"hf": hf, "param": param, "global_shape": [8, 8], "offset": [0, 0], "shape": [8, 8]}
    tr.update({"storage_offset": 0, "stride": 8, "dtype": "torch.bfloat16", "itemsize": 2, "nbytes": 128})
    ident = {"hostname": host, "boot_id": boot, "device_index": 0, "gpu_uuid": f"g-{rank}"}
    ep = {"slot_bytes": slot_bytes, "device_index": 0, "rx_ptrs": [], "agent_metadata": ""}
    r = {"rollout_rank": rank, "tp_rank": 0, "pp_rank": 0, "replica_id": rep, "identity": ident, "endpoint": ep}
    r.update({"target_regions": [tr], "rejected_logical_params": []})
    return {"success": True, "message": json.dumps({"op": "init_endpoint", "replies": [r]})}


def _make_engine(
    info: dict, *, boot: str = "rb", host: str = "rn", fail_retire: bool = False, empty_retire: bool = False
):
    log: list[tuple[str, dict]] = []

    def _req(ep: str, pl=None, timeout=None):
        log.append((ep, pl or {}))
        if ep != "/update_weights_from_tensor":
            return {"success": True}
        cmd = json.loads(pl["serialized_named_tensors"][0])
        if cmd["op"] == "retire":
            if fail_retire:
                raise RuntimeError("retire failed")
            replies = [] if empty_retire else [{"rollout_rank": 0, "retired": True}]
            return {"success": True, "message": json.dumps({"op": "retire", "replies": replies})}
        if cmd["op"] == "init_endpoint":
            w = "model.layers.0.o_proj.weight"
            return _init_reply(cmd["base_rollout_rank"], host, boot, w, w, cmd["slot_bytes"], cmd["replica_id"])
        return {"success": True, "message": json.dumps({"op": cmd["op"], "replies": []})}

    return NS(
        requests_log=log,
        get_server_info=NS(remote=lambda timeout=10.0: dict(info)),
        flush_cache=NS(remote=lambda **kw: None),
        make_request=NS(remote=_req),
    )


def _make_sgl(cls_name: str, r: int, sz: int, **kw) -> torch.nn.Module:
    class UnquantizedLinearMethod:
        pass

    class UnquantizedEmbeddingMethod:
        pass

    mp = "sglang.srt.layers.vocab_parallel_embedding" if "vocab" in kw else "sglang.srt.layers.linear"
    m = type(cls_name, (torch.nn.Module,), {"__module__": mp, "weight_loader": lambda self, *_a, **_k: None})()
    torch.nn.Module.__init__(m)
    m.tp_rank, m.tp_size = r, sz
    if cls_name == "QKVParallelLinear":
        h, g, hd, c = kw["heads"], kw["groups"], kw["hd"], kw["cols"]
        m.kv_tp_rank, m.kv_tp_size, m.use_presharded_weights = r, sz, False
        m.quant_method, m.total_num_heads, m.total_num_kv_heads = UnquantizedLinearMethod(), h, g
        m.head_size, m.v_head_size, m.num_kv_head_replicas = hd, hd, max(1, sz // g)
        m.q_proj_shard_size = (h // sz) * hd
        m.kv_proj_shard_size = m.v_proj_shard_size = max(1, g // sz) * hd
        shape, da = (m.q_proj_shard_size + 2 * m.kv_proj_shard_size, c), ("output_dim", 0)
    elif cls_name == "RowParallelLinear":
        m.quant_method, shape, da = UnquantizedLinearMethod(), (kw["rows"], kw["cols"] // sz), ("input_dim", 1)
    elif cls_name == "MergedColumnParallelLinear":
        os_ = kw["out_sizes"]
        m.quant_method, m.output_sizes, m.output_partition_sizes = (
            UnquantizedLinearMethod(),
            list(os_),
            [s // sz for s in os_],
        )
        shape, da = (sum(m.output_partition_sizes), kw["cols"]), ("output_dim", 0)
    else:
        part = kw["vocab"] // sz
        m.org_vocab_size = m.num_embeddings = kw["vocab"]
        m.shard_indices = NS(org_vocab_start_index=r * part, org_vocab_end_index=(r + 1) * part)
        m.quant_method, shape, da = UnquantizedEmbeddingMethod(), (part, kw["cols"]), ("output_dim", 0)
    m.weight = torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))
    setattr(m.weight, da[0], da[1])
    m.weight.weight_loader = m.weight_loader
    return m


def _pack_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, h: int, g: int, hd: int) -> torch.Tensor:
    pg = h // g
    parts = [
        torch.cat([q[i * pg * hd : (i + 1) * pg * hd], k[i * hd : (i + 1) * hd], v[i * hd : (i + 1) * hd]], 0)
        for i in range(g)
    ]
    return torch.cat(parts, dim=0).contiguous()


def test_admission_fused_rejection_and_live_gpu_h2d_skip() -> None:
    """Verify Fully Async / Hybrid / DP-Attention admission, atomic fused
    rejection, live-GPU pack remapping, and H2D skip."""
    from relax.distributed.checkpoint_service.backends.shard_p2p.common import shard_p2p_admission_reason

    f_keys = (
        "colocate hybrid rollout_external use_megatron_fsdp sglang_enable_dp_attention enable_mtp_training".split()
    )
    base = {**dict.fromkeys(f_keys, False), "use_shard_p2p_weight_sync": True, "fully_async": True}
    base.update({"megatron_to_hf_mode": "bridge", "sglang_speculative_algorithm": None})
    adm = lambda **ov: shard_p2p_admission_reason(NS(**{**base, **ov}), accelerator_type=AcceleratorType.CUDA)
    assert (
        adm() is None and adm(fully_async=False, hybrid=True) is None and adm(sglang_enable_dp_attention=True) is None
    )
    assert adm(fully_async=False) is not None

    srcs = [_src(0, f"m.{n}", f"l0.{n}", (0, 0), (r, 8)) for n, r in (("q", 16), ("k", 8), ("v", 8), ("o", 8))]
    qkv = [
        _tgt(0, "qkv", f"l0.{n}", (0, 0), (r, 8), so, 512) for n, r, so in (("q", 16, 0), ("k", 8, 128), ("v", 8, 192))
    ]
    tgts = [*qkv, _tgt(0, "o", "l0.o", (0, 0), (8, 8))]
    rej = frozenset({"l0.v"})
    sched = sc.build_slot_schedule(
        [_ep(0, "n0", "b0")], [_ep(0, "n1", "b1")], srcs, tgts, slot_bytes=4096, rejected_logical_params=rej
    )
    assert sched.direct_logical_params == frozenset({"l0.o"})
    assert sched.fallback_logical_params == frozenset({"l0.q", "l0.k", "l0.v"})

    r1 = sc.RectOp("h2d_buf", "tx_buf", 32, 0, 4, 16, 32, 16, 2)
    r2 = sc.RectOp("h2d_buf", "tx_buf", 300, 64, 2, 64, 64, 64, 2)
    sl = sc.TransferSlot(
        0, 0, sc.SourceChunkSpec(0, (("a", 128, 0, 256), ("b", 64, 256, 512)), 768), {}, (r1, r2), (), {}
    )
    assert [(r.src_key, r.src_offset) for r in st.remap_remote_packs_to_live_params(sl)] == [("a", 160), ("b", 108)]
    b_ro = (sc.RectOp("h2d_buf", "tx_buf", 48, 0, 2, 32, 32, 32, 2),)
    b_sl = sc.TransferSlot(1, 0, sc.SourceChunkSpec(1, (("a", 0, 0, 64),), 64), {}, b_ro, (), {})
    with pytest.raises(RuntimeError, match="exceeds source slice bounds"):
        st.remap_remote_packs_to_live_params(b_sl)

    drv = cd.ColocateShardP2PDriver(
        rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=4096, device=torch.device("cpu")
    )
    cand = {"w": {"shape": [8, 8], "dtype": "torch.bfloat16"}}
    ok_msg, sr = {"success": True, "message": '{"op":"ok","replies":[]}'}, [_src(0, "m.w", "w", (0, 0), (8, 8))]
    mk = lambda b, h: (
        lambda _e, p: _init_reply(0, h, b, "w", "s.w") if ldr.decode_command(p)["op"] == "init_endpoint" else ok_msg
    )
    pkw = dict(source_regions=sr, all_logical_params=["w"], candidate_specs=cand, source_is_live_gpu=True)
    drv.plan_and_bind(rollout_engines=["r"], rpc_caller=mk("rb", "rh"), **pkw)
    assert drv.pool is not None and drv.pool.h2d_buf is None and len(drv.pool.tx_bufs) == 2
    loc_rpc = mk(drv._actor_identity["boot_id"], drv._actor_identity["hostname"])
    drv.plan_and_bind(rollout_engines=["l"], rpc_caller=loc_rpc, **pkw)
    assert drv.pool.h2d_buf is not None
    drv.close()


def test_device_direct_fully_async_e2e_fallback_and_reset(monkeypatch) -> None:
    """Verify `DeviceDirectBackend` Fully Async bind-once/cache-reuse,
    `actor_fwd` decoupling, receiver admission/reset, and `plan_and_bind`
    failure fallback."""
    dt, ft = torch.ones((8, 8), dtype=torch.bfloat16), torch.ones((8,), dtype=torch.bfloat16)
    ag, afb, bcast_shapes, noop = [], [], [], lambda *_a, **_k: None
    info = {"speculative_algorithm": None, "enable_dp_attention": True, "pp_size": 1, "device": "cuda"}
    info["custom_weight_loader"] = [ldr.SHARD_P2P_LOADER]
    eng = _make_engine(info)
    topo_d = {"0": {"ip": "192.0.2.2", "port": 30000, "metadata": {"num_gpus_per_engine": 1}}}
    sig = DeviceDirectBackend._rollout_topology_signature_of(topo_d)

    be = object.__new__(DeviceDirectBackend)
    for k in "_skip_empty_actor_fwd_ref_sync _lora_enabled _lora_merge_mode _lora_adapter_mode _lora_skip_rollout_base _shard_p2p_has_fallback_non_experts _shard_p2p_has_fallback_experts".split():
        setattr(be, k, False)
    for k in "quantization_config _weights_getter _rollout_bucket_splitter _lora_sync _lora_adapter_full _managed_lora_publisher _shard_p2p_driver _shard_p2p_bound_signature".split():
        setattr(be, k, None)
    be.args = NS(
        **{
            "rollout_num_gpus_per_engine": 1,
            "update_weight_buffer_size": 1 << 20,
            "shard_p2p_staging_buffer_size": 1,
            "check_shard_p2p_weight_consistency": False,
            "num_experts": 0,
        }
    )
    be.role_info, be.model, be.model_name, be.weight_version = NS(role_name="actor"), [object()], "qwen3_5", 0
    be.param_filter, be.device = (
        WeightSyncFilter(NS(train_backend="megatron", qwen_ple_skip_frozen_sync=False), []),
        torch.device("cpu"),
    )
    be._use_bridge = be._is_pp_src_rank = be._use_shard_p2p = True
    be._raw_sync_world_size = be._raw_target_world_size = 1
    be._group_name, be.coordinator_url = "slime-pp_0", "http://coord.test"
    be._model_update_groups, be._model_update_groups_for_actor_fwd_ref = object(), object()
    be.lock = NS(acquire=NS(remote=lambda: True), release=NS(remote=lambda: None))
    be.http_client = NS(post=lambda *_a, **_k: NS(raise_for_status=noop))
    be._bridge_converter = NS(
        init_tasks=noop,
        broadcast_and_apply_configs=noop,
        can_convert=lambda _n: True,
        convert=lambda n, p: [(f"hf.{n}", p)],
    )
    current_params = [("o.w", dt), ("n.w", ft)]
    be._megatron = NS(
        named_params_and_buffers=lambda *_a, **_k: list(current_params),
        all_gather_param=lambda _a, n, p: (ag.append(n), p)[1],
        mpu=NS(model_parallel_is_initialized=lambda: False),
    )
    be.rollout_engines, be.rollout_topology = {0: eng}, topo_d
    be._rollout_topology_signature = be._shard_p2p_active_topology_signature = sig
    be._shard_p2p_sync_seq, be._shard_p2p_parallel_coords = 0, (0, 0, 0, 0, 1, 0, 1, 0)
    be._shard_p2p_direct_megatron_params = frozenset()

    patches = [
        (device_direct, "get_gloo_group", noop),
        (device_direct.dist, "is_initialized", lambda: False),
        (device_direct.dist, "get_rank", lambda group=None: 0),
        (device_direct.dist, "get_world_size", lambda group=None: 1),
        (device_direct.dist, "barrier", noop),
        (
            device_direct.dist,
            "broadcast",
            lambda t, *_a, **_k: (bcast_shapes.append(tuple(t.shape)), NS(wait=noop))[1],
        ),
        (device_direct.dist, "broadcast_object_list", noop),
        (device_direct.dist, "all_reduce", noop),
        (device_direct.ray, "get", lambda x: x),
        (device_direct.device_module, "empty_cache", noop),
        (device_direct, "_serialize_shard_p2p_payload", lambda p: json.dumps(ldr.decode_command(p))),
        (
            be,
            "_update_bucket_weights_from_distributed_for_actor_fwd_ref",
            lambda items: afb.append([n for n, _ in items]),
        ),
    ]
    for mod, attr, val in patches:
        monkeypatch.setattr(mod, attr, val)
    w_hf = "model.layers.0.o_proj.weight"
    cand_w = {w_hf: {"shape": [8, 8], "dtype": "torch.bfloat16"}}
    monkeypatch.setattr(
        us,
        "collect_direct_local_sources",
        lambda _r, nw, **_k: (
            [_src(0, "o.w", w_hf, (0, 0), (8, 8))],
            {"o.w": {w_hf}},
            cand_w,
            {"o.w": dict(nw)["o.w"].detach()},
        ),
    )

    op_of = lambda pl: json.loads(pl["serialized_named_tensors"][0])["op"]
    inits = lambda: sum(
        1 for e, p in eng.requests_log if e == "/update_weights_from_tensor" and op_of(p) == "init_endpoint"
    )
    fb_logs: list[str] = []
    monkeypatch.setattr(us.logger, "info", lambda msg, *a: fb_logs.append(msg % a if a else str(msg)))
    be.update_weights_for_rollout(rollout_only=True, actor_fwd_only=False)
    step1_reqs = list(eng.requests_log)
    step1_buckets = [p for e, p in step1_reqs if e == "/update_weights_from_distributed"]
    assert ag == ["n.w"] and bcast_shapes == [(8,)] and afb == [] and inits() == 1
    assert [(p["names"], p["weight_version"]) for p in step1_buckets] == [(["hf.n.w"], "1")]
    assert not any(e == "/update_weight_version" for e, _ in step1_reqs)
    assert any("[Shard P2P async] fallback_params=1 " in s and "top8=[n.w(" in s and "o.w" not in s for s in fb_logs)
    tp_fb = torch.ones((512, 1024), dtype=torch.bfloat16)  # 1.0 MiB per TP shard
    tp_fb.tensor_model_parallel = True
    tp_entries = [
        (
            {"o.w": [w_hf]},
            list(us._iter_dedup_local_param_sizes([("o.w", dt), ("tp.fb", tp_fb)], (0, 0, dp, tp, 2, 0, 1, dp))),
        )
        for dp in (0, 1)
        for tp in (0, 1)
    ]
    fb_logs.clear()
    monkeypatch.setattr(us.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        us.dist, "all_gather_object", lambda out, _x, group=None: out.__setitem__(slice(None), tp_entries)
    )
    assert us.resolve_direct_megatron_params(
        rank=0,
        world_size=4,
        gloo_group=object(),
        local_megatron_to_logical={"o.w": {w_hf}},
        direct_logical_params=frozenset({w_hf}),
        local_weights=[("o.w", dt), ("tp.fb", tp_fb)],
        parallel_coords=(0, 0, 0, 0, 2, 0, 1, 0),
    ) == frozenset({"o.w"})
    assert fb_logs == ["[Shard P2P async] fallback_params=1 fallback_mib=2.00 top8=[tp.fb(2.0MiB,tp=True)]"]
    monkeypatch.setattr(us.dist, "is_initialized", lambda: False)
    ag.clear(), bcast_shapes.clear()
    step2_start = len(eng.requests_log)
    be.update_weights_for_rollout(rollout_only=True, actor_fwd_only=False)
    step2_reqs = eng.requests_log[step2_start:]
    step2_buckets = [p for e, p in step2_reqs if e == "/update_weights_from_distributed"]
    assert inits() == 1 and ag == ["n.w"] and bcast_shapes == [(8,)]
    assert [(p["names"], p["weight_version"]) for p in step2_buckets] == [(["hf.n.w"], "2")]
    assert not any(e == "/update_weight_version" for e, _ in step2_reqs)
    # Pure-direct step (no fallback bucket): explicit /update_weight_version must precede /continue_generation.
    ag.clear(), bcast_shapes.clear()
    current_params[:] = [("o.w", dt)]
    be._shard_p2p_has_fallback_non_experts = False
    step3_start = len(eng.requests_log)
    be.update_weights_for_rollout(rollout_only=True, actor_fwd_only=False)
    step3_reqs = eng.requests_log[step3_start:]
    step3_eps = [e for e, _ in step3_reqs]
    assert ag == [] and bcast_shapes == [] and "/update_weights_from_distributed" not in step3_eps
    ver_idx = step3_eps.index("/update_weight_version")
    assert ver_idx < step3_eps.index("/continue_generation")
    assert step3_reqs[ver_idx][1]["new_version"] == "3"
    # Hybrid rollout + actor_fwd step: rollout skips direct o.w, actor_fwd receives both o.w and n.w.
    ag.clear(), bcast_shapes.clear(), afb.clear()
    current_params[:] = [("o.w", dt), ("n.w", ft)]
    be._shard_p2p_has_fallback_non_experts = True
    step4_start = len(eng.requests_log)
    be.update_weights_for_rollout(rollout_only=False, actor_fwd_only=False)
    step4_reqs = eng.requests_log[step4_start:]
    assert afb == [["o.w", "n.w"]]
    assert [(p["names"], p["weight_version"]) for e, p in step4_reqs if e == "/update_weights_from_distributed"] == [
        (["hf.n.w"], "4")
    ]
    assert not any(e == "/update_weight_version" for e, _ in step4_reqs)

    be._validate_shard_p2p_receivers(group=None, health_source=0)
    assert be._use_shard_p2p is True
    # Receiver DP Attention + PP > 1 (e.g. from CLI or --sglang-config YAML) must fall back cleanly
    # and the next update must send formerly-direct o.w alongside n.w via native buckets.
    dp_pp_eng = _make_engine({**info, "pp_size": 2, "enable_dp_attention": True})
    be.rollout_engines = {0: dp_pp_eng}
    be._validate_shard_p2p_receivers(group=None, health_source=0)
    assert be._use_shard_p2p is False and be._shard_p2p_driver is None
    fb_start = len(dp_pp_eng.requests_log)
    ag.clear(), bcast_shapes.clear()
    be.update_weights_for_rollout(rollout_only=True, actor_fwd_only=False)
    fb_reqs = dp_pp_eng.requests_log[fb_start:]
    assert ag == ["o.w", "n.w"]
    assert not any(e == "/update_weights_from_tensor" for e, _ in fb_reqs)
    assert [p["names"] for e, p in fb_reqs if e == "/update_weights_from_distributed"] == [["hf.o.w", "hf.n.w"]]
    # Plain PP > 1 without DP Attention remains admitted; speculative decoding still rejects.
    be._use_shard_p2p = True
    be.rollout_engines = {0: _make_engine({**info, "pp_size": 2, "enable_dp_attention": False})}
    be._validate_shard_p2p_receivers(group=None, health_source=0)
    assert be._use_shard_p2p is True
    be.rollout_engines = {0: _make_engine({**info, "speculative_algorithm": "EAGLE"})}
    be._validate_shard_p2p_receivers(group=None, health_source=0)
    assert be._use_shard_p2p is False and be._shard_p2p_driver is None

    # Static CLI admission check mirrors receiver validation for DP Attention + PP > 1.
    from relax.distributed.checkpoint_service.backends.shard_p2p.common import shard_p2p_admission_reason

    base_args = NS(
        use_shard_p2p_weight_sync=True,
        colocate=True,
        fully_async=False,
        hybrid=False,
        rollout_external=False,
        megatron_to_hf_mode="bridge",
        enable_mtp_training=False,
        sglang_enable_dp_attention=True,
        sglang_pp_size=2,
    )
    assert "pipeline parallelism" in (shard_p2p_admission_reason(base_args, accelerator_type="cuda") or "")
    base_args.sglang_pp_size = 1
    assert shard_p2p_admission_reason(base_args, accelerator_type="cuda") is None
    base_args.sglang_enable_dp_attention, base_args.sglang_pp_size = False, 2
    assert shard_p2p_admission_reason(base_args, accelerator_type="cuda") is None

    drv2 = Mock()
    be._shard_p2p_driver, be._shard_p2p_bound_signature, be._model_update_groups = drv2, frozenset({"s2"}), None
    monkeypatch.setattr(device_direct.ray, "kill", Mock())
    be.reset_inference_transport("rollout")
    drv2.close.assert_called_once()
    assert be._shard_p2p_driver is None

    import inspect

    assert inspect.signature(device_direct.RolloutEngine.make_request).parameters["timeout"].default is None

    # Consistency audit at v=1 must skip PLE HF preload so native baseline runs cleanly.
    ple_called = []
    from relax.backends.megatron.weight_update import qwen_ple_filter as qpf

    monkeypatch.setattr(qpf, "try_preload_frozen_ple_on_rollout", lambda **_k: (ple_called.append(1), True)[1])
    be.param_filter.patterns.append(re.compile(QWEN_PLE_TABLE_PATTERN))
    be.args.check_shard_p2p_weight_consistency, be.weight_version = True, 1
    be._use_shard_p2p, be.rollout_engines = True, {0: _make_engine(info)}
    be._shard_p2p_bound_signature, be._shard_p2p_active_topology_signature = None, frozenset({"audit"})
    monkeypatch.setattr(cd, "verify_consistency_fingerprints", noop)
    be._update_weights_via_shard_p2p(rollout_only=True, pbar=None)
    assert ple_called == []
    be.args.check_shard_p2p_weight_consistency = False

    # 1. Timeout during plan_and_bind must fail hard (no retire, no native fallback).
    nat, et = [], _make_engine({})
    be._use_shard_p2p, be._shard_p2p_active_topology_signature, be.rollout_engines = True, frozenset({"t1"}), {0: et}
    monkeypatch.setattr(
        cd.ColocateShardP2PDriver,
        "plan_and_bind",
        lambda self, **_k: (_ for _ in ()).throw(cd.ShardP2PRpcTimeoutError("rpc timeout")),
    )
    monkeypatch.setattr(be, "_run_distributed_weight_passes", lambda **kw: nat.append(kw))
    with pytest.raises(cd.ShardP2PRpcTimeoutError, match="rpc timeout"):
        be._update_weights_via_shard_p2p(rollout_only=True, pbar=None)
    assert nat == [] and not any(op_of(pl) == "retire" for _, pl in et.requests_log)

    # 2. Clean non-timeout plan_and_bind error with unconfirmed or empty-ACK retire must fail hard.
    for e_bad in (_make_engine({}, fail_retire=True), _make_engine({}, empty_retire=True)):
        e0 = _make_engine({})
        be._use_shard_p2p, be._shard_p2p_active_topology_signature, be.rollout_engines = (
            True,
            frozenset({"s3"}),
            {0: e0, 1: e_bad},
        )
        monkeypatch.setattr(
            cd.ColocateShardP2PDriver, "plan_and_bind", lambda self, **_k: (_ for _ in ()).throw(RuntimeError("UCX"))
        )
        with pytest.raises(RuntimeError, match="retire did not confirm"):
            be._update_weights_via_shard_p2p(rollout_only=True, pbar=None)
        assert nat == [] and any(op_of(pl) == "retire" for _, pl in e0.requests_log)

    # 3. Clean non-timeout plan_and_bind error with all engines confirming retire falls back cleanly.
    e0_ok, e1_ok = _make_engine({}), _make_engine({})
    be.rollout_engines, be._shard_p2p_active_topology_signature = {0: e0_ok, 1: e1_ok}, frozenset({"s4"})
    be._update_weights_via_shard_p2p(rollout_only=True, pbar=None)
    assert be._use_shard_p2p is False and be._shard_p2p_driver is None and len(nat) == 1
    assert any(op_of(pl) == "retire" for _, pl in e0_ok.requests_log)
    assert any(op_of(pl) == "retire" for _, pl in e1_ok.requests_log)

    # 4. PP-stage source failure (including deferred convert() error) propagates via _sync_pp_src_action.
    monkeypatch.undo()
    sync_ctxs: list[str] = []
    be._bridge_converter.convert = lambda _n, _p: (_ for _ in ()).throw(RuntimeError("conv boom"))
    monkeypatch.setattr(device_direct, "get_gloo_group", noop)
    monkeypatch.setattr(device_direct.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(be, "_sync_pp_src_action", lambda fn, *, context: (sync_ctxs.append(context), fn())[1])
    with pytest.raises(RuntimeError, match="conv boom"):
        be._run_distributed_weight_passes(rollout_only=True, actor_fwd_only=False, pbar=None, run_experts=False)
    assert sync_ctxs == ["non-expert final weight flush"]
    peer = object.__new__(DeviceDirectBackend)
    peer._is_pp_src_rank = False
    peer._megatron = NS(
        mpu=NS(model_parallel_is_initialized=lambda: True, get_tensor_and_data_parallel_group=lambda **k: object())
    )
    monkeypatch.setattr(device_direct.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(device_direct.dist, "get_world_size", lambda g=None: 2)
    monkeypatch.setattr(device_direct.dist, "get_global_rank", lambda g, r: 0)
    monkeypatch.setattr(
        device_direct.dist,
        "broadcast_object_list",
        lambda box, src=0, group=None: box.__setitem__(0, "RuntimeError: rx"),
    )
    with pytest.raises(RuntimeError, match="PP source rank 0: RuntimeError: rx"):
        peer._sync_pp_src_action(lambda: None, context="non-expert final weight flush")
    be.close()


def test_host_ipc_relay_4x_rdma_dedup_and_channels() -> None:
    """2-node 8+8 (`Actor TP4·DP2·EP8` -> `Rollout 4xTP2`): exact 4.0x RDMA
    dedup, compact codec round-trip, bit-exact CPU sim, and SHM relay
    lifecycle."""
    torch.manual_seed(1234)
    a_eps = [_ep(r, "an", "ba", r) for r in range(8)]
    r_eps = [_ep(e * 2 + tp, "rn", "br", e * 2 + tp, e, tp) for e in range(4) for tp in range(2)]
    dense, exps = (
        torch.randn((64, 32), dtype=torch.bfloat16),
        [torch.randn((32, 16), dtype=torch.bfloat16) for _ in range(8)],
    )
    srcs, aw = [], {}
    for r in range(8):
        tp = r % 4
        aw[r] = {"d": dense[tp * 16 : (tp + 1) * 16].contiguous(), f"e{r}": exps[r]}
        srcs.extend([_src(r, "d", "m.d", (tp * 16, 0), (16, 32)), _src(r, f"e{r}", f"m.e.{r}", (0, 0), (32, 16))])
    tgts, rw = [], {}
    for ep in r_eps:
        tp = ep.tp_rank
        rw[ep.rank] = {
            "d": torch.zeros((32, 32), dtype=torch.bfloat16),
            "e": torch.zeros((8, 16, 16), dtype=torch.bfloat16),
        }
        tgts.append(_tgt(ep.rank, "d", "m.d", (tp * 32, 0), (32, 32)))
        tgts.extend(_tgt(ep.rank, "e", f"m.e.{e}", (tp * 16, 0), (16, 16), e * 256, 4096) for e in range(8))

    s_no = sc.build_slot_schedule(a_eps, r_eps, srcs, tgts, slot_bytes=65536, enable_host_ipc_relay=False)
    s_yes = sc.build_slot_schedule(a_eps, r_eps, srcs, tgts, slot_bytes=65536, enable_host_ipc_relay=True)
    one_copy = (64 * 32 + 8 * 32 * 16) * 2
    assert s_no.total_remote_bytes == 4 * one_copy and s_yes.total_remote_bytes == one_copy
    assert {pw.dst_rank for sl in s_yes.slots_by_src.values() for s in sl for pw in s.remote_writes} == set(range(8))
    for dr, dslots in s_yes.slots_by_dst.items():
        pi, pt = {}, []
        for s in dslots:
            u = ldr.deserialize_compact_slot(ldr.serialize_slot_for_dst(s, dr, pi, pt), dr, pt)
            assert u.relay_followers == ({dr: s.relay_followers[dr]} if dr in s.relay_followers else {})
            assert u.relay_sources == ({dr: s.relay_sources[dr]} if dr in s.relay_sources else {})
    st.execute_schedule_cpu_sim(s_yes.slots_by_src, aw, rw, 65536)
    for ep in r_eps:
        tp = ep.tp_rank
        assert torch.equal(rw[ep.rank]["d"], dense[tp * 32 : (tp + 1) * 32])
        assert all(torch.equal(rw[ep.rank]["e"][e], exps[e][tp * 16 : (tp + 1) * 16]) for e in range(8))

    lm, fm = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16), torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
    for m, rk in ((lm, 0), (fm, 1)):
        ldr.control(
            m, ldr.encode_command("init_endpoint", {"slot_bytes": 4096, "allocate_rx": False, "base_rollout_rank": rk})
        )
    shm = f"rtst_{uuid.uuid4().hex[:8]}_0_1"
    req = {"relay_requests_by_rank": {"0": [{"follower": 1, "src_ranks": [0, 7], "shm_name": shm}]}}
    ldr.control(lm, ldr.encode_command("prepare_rx_and_relay", req))
    b_tpl = {"topology_fingerprint": "fp", "actor_endpoints": {}, "active_relay_leaders": [], "param_table": []}
    bf = {**b_tpl, "remote_srcs_by_dst": {"1": []}, "slots_by_dst": {"1": []}}
    bf["relay_in_signals_by_dst"] = {"1": [{"relay_rank": 0, "src_ranks": [0, 7], "shm_name": shm}]}
    ldr.control(fm, ldr.encode_command("bind_schedule", bf))
    lc, fc = lm._relax_shard_p2p_state.relay_out_channels[1], fm._relax_shard_p2p_state.relay_in_channels[0]
    lc.signal_ready(0, 3, 2), lc.signal_ready(7, 3, 5)
    assert fc.poll_ready() == [(0, 3, 2), (7, 3, 5)]
    fc.signal_ack(7, 3, 5)
    assert lc.poll_ack() == [(7, 3, 5)]
    bl = {**b_tpl, "topology_fingerprint": "fp2", "remote_srcs_by_dst": {"0": []}, "slots_by_dst": {"0": []}}
    bl["clear_relay_out"] = False
    ldr.control(lm, ldr.encode_command("bind_schedule", bl))
    assert lm._relax_shard_p2p_state.relay_out_channels == {}
    ldr.control(fm, ldr.encode_command("retire")), ldr.control(lm, ldr.encode_command("retire"))
    assert not hasattr(lm, "_relax_shard_p2p_state") and not hasattr(fm, "_relax_shard_p2p_state")


def test_vision_and_gemma4_qkv_direct_bit_exact_sim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Qwen3.5 Vision `ConcatenatedQKVMapping` and Gemma-4
    `attention_k_eq_v` QKV direct sync bit-exactly."""

    try:
        from relax.backends.megatron.weight_update.bridge_converter import BridgeConverter
    except ModuleNotFoundError:
        for mn in ("megatron", "megatron.core", "megatron.core.transformer"):
            if mn not in sys.modules:
                monkeypatch.setitem(sys.modules, mn, types.ModuleType(mn))
        sys.modules["megatron.core"].mpu = NS()
        mctl = types.ModuleType("megatron.core.transformer.transformer_layer")
        mctl.get_transformer_layer_offset = lambda *_a, **_k: 0
        monkeypatch.setitem(sys.modules, "megatron.core.transformer.transformer_layer", mctl)
        from relax.backends.megatron.weight_update.bridge_converter import BridgeConverter

    class _Map:
        def __init__(self, hf_param, tp_rank: int, tp_size: int) -> None:
            self.hf_param, self.tp_rank, self.tp_size = hf_param, tp_rank, tp_size
            self.is_expert = self.is_adapter = False
            self.pp_group = self._tp_group = self._etp_group = self.ep_group = None

        _get_config = lambda self, mod: mod.config
        local_hf_params = lambda self, *_a, **_k: []

    ConcatQKV, QKVMap = type("ConcatenatedQKVMapping", (_Map,), {}), type("QKVMapping", (_Map,), {})
    G4Map = type("_Gemma4DenseQKVMapping", (QKVMap,), {})
    pm = types.ModuleType("megatron.bridge.models.conversion.param_mapping")
    pm.MegatronParamMapping = _Map
    pm._module_uses_fsdp, pm.ConcatenatedQKVMapping, pm.QKVMapping = (lambda _m: False), ConcatQKV, QKVMap
    for mn in ("megatron", "megatron.bridge", "megatron.bridge.models", "megatron.bridge.models.conversion"):
        if mn not in sys.modules:
            monkeypatch.setitem(sys.modules, mn, types.ModuleType(mn))
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.conversion.param_mapping", pm)
    monkeypatch.setattr(sys.modules["megatron.bridge.models.conversion"], "param_mapping", pm, raising=False)

    def _collect_qkv(mcls, hf_arg, src_n: str, packed: torch.Tensor, tp: int, cfg):
        srcs, aw, cand = [], {}, {}
        for r in range(tp):
            sh = packed.chunk(tp, dim=0)[r].contiguous()
            sh.partition_dim, sh.partition_stride, aw[r] = 0, 1, {src_n: sh}
            task = NS(mapping=mcls(hf_arg, r, tp), global_param_name=src_n, megatron_module=NS(config=cfg))
            for it in local_tp_regions(src_n, sh, task, r, tp):
                cand.setdefault(it["hf"], {"shape": list(it["global_shape"]), "dtype": it["dtype"]})
                reg = lay.TensorRegion.from_descriptor(it, itemsize=it["itemsize"])
                srcs.append(sc.SourceRegionSpec(r, src_n, it["hf"], reg, it["dtype"]))
        return srcs, aw, cand

    # 1. Qwen3.5 Vision QKV: actor_tp=4 -> rollout 2xTP2
    torch.manual_seed(17)
    hid, h, hd = 16, 8, 2
    vq, vk, vv = (torch.randn((h * hd, hid), dtype=torch.bfloat16) for _ in range(3))
    vp = _pack_qkv(vq, vk, vv, h, h, hd)
    vhf = "model.visual.blocks.0.attn.qkv.weight"
    vsrc = "module.vision_model.decoder.layers.0.self_attention.linear_qkv.weight"
    vcfg = NS(hidden_size=hid, num_attention_heads=h, num_query_groups=h, kv_channels=hd, attention_output_gate=False)
    v_srcs, v_aw, v_cand = _collect_qkv(ConcatQKV, vhf, vsrc, vp, 4, vcfg)
    bias = torch.zeros(vp.shape[0] // 4, dtype=torch.bfloat16)
    bias.partition_dim = 0
    bmap = ConcatQKV("model.visual.blocks.0.attn.qkv.bias", 0, 4)
    with pytest.raises(NotImplementedError):
        local_tp_regions("b", bias, NS(mapping=bmap, global_param_name="b", megatron_module=NS(config=vcfg)), 0, 4)

    def _vis(tp_r: int, th: int = h) -> torch.nn.Module:
        m = type("Qwen3_5ForConditionalGeneration", (torch.nn.Module,), {"__module__": "sglang.srt.models.qwen3_5"})()
        torch.nn.Module.__init__(m)
        m.visual, blk, attn = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
        attn.qkv_proj = _make_sgl("QKVParallelLinear", tp_r, 2, heads=th, groups=th, hd=hd, cols=hid)
        blk.attn, m.visual.blocks = attn, torch.nn.ModuleList([blk])
        return m

    vmods, vreps, vre = {}, [], []
    for rep in range(2):
        for tp in range(2):
            rk = rep * 2 + tp
            vmods[rk], _ = _vis(tp), vre.append(_ep(rk, "n1", "b1", rk, rep, tp))
            regs, rej = ldr.describe_target_regions_with_rejections(vmods[rk], tp, v_cand)
            assert not rej and len(regs) == 3
            vreps.append({"rollout_rank": rk, "target_regions": regs})
    assert ldr.describe_target_regions_with_rejections(_vis(0, h + 2), 0, v_cand) == ([], [vhf])
    a4, vtr = [_ep(r, "n0", "b0", r, 0, r) for r in range(4)], ldr.deserialize_target_regions(vreps)
    vsc = sc.build_slot_schedule(a4, vre, v_srcs, vtr, slot_bytes=65536, all_logical_params=[vhf])
    assert vsc.direct_logical_params == frozenset({vhf}) and vsc.total_remote_bytes == vp.numel() * 2
    vk_p = "visual.blocks.0.attn.qkv_proj.weight"
    vrw = {r: {vk_p: m.visual.blocks[0].attn.qkv_proj.weight.data} for r, m in vmods.items()}
    st.execute_schedule_cpu_sim(vsc.slots_by_src, v_aw, vrw, 65536)
    qs = (h // 2) * hd
    for ep in vre:
        tp = ep.tp_rank
        exp = torch.cat([vq[tp * qs : (tp + 1) * qs], vk[tp * qs : (tp + 1) * qs], vv[tp * qs : (tp + 1) * qs]], 0)
        assert torch.equal(vrw[ep.rank][vk_p], exp)

    # 2. Gemma-4 full-attention (groups=4 < TP=8, attention_k_eq_v) + sliding-window V preservation + kv_shared rejection
    torch.manual_seed(29)
    gh, grp, ghd, gtp = 16, 4, 8, 8
    gq = torch.randn((gh * ghd, hid), dtype=torch.bfloat16)
    gk = torch.randn((grp * ghd, hid), dtype=torch.bfloat16)
    gv_poison = torch.full((grp * ghd, hid), -999.0, dtype=torch.bfloat16)
    gpk = _pack_qkv(gq, gk, gv_poison, gh, grp, ghd)
    sq = torch.randn((gh * ghd, hid), dtype=torch.bfloat16)
    sk = torch.randn((grp * ghd, hid), dtype=torch.bfloat16)
    sv = torch.randn((grp * ghd, hid), dtype=torch.bfloat16)
    spk = _pack_qkv(sq, sk, sv, gh, grp, ghd)
    gsn0 = "module.decoder.layers.0.self_attention.linear_qkv.weight"
    gsn1 = "module.decoder.layers.1.self_attention.linear_qkv.weight"
    ghfn0 = {p: f"model.language_model.layers.0.self_attn.{p}_proj.weight" for p in ("q", "k", "v")}
    ghfn1 = {p: f"model.language_model.layers.1.self_attn.{p}_proj.weight" for p in ("q", "k", "v")}
    gcfg = NS(
        hidden_size=hid, num_attention_heads=gh, num_query_groups=grp, kv_channels=ghd, attention_output_gate=False
    )
    gcfg.attention_k_eq_v, gcfg.window_size = True, (512, 0)
    gcfg.window_attn_skip_freq, gcfg.num_layers, gcfg.num_kv_shared_layers = (
        ["full_attention", "sliding_attention"],
        2,
        0,
    )
    g0_srcs, g0_aw, g0_cand = _collect_qkv(G4Map, ghfn0, gsn0, gpk, gtp, gcfg)
    g1_srcs, g1_aw, g1_cand = _collect_qkv(G4Map, ghfn1, gsn1, spk, gtp, gcfg)
    assert ghfn0["v"] not in g0_cand and ghfn1["v"] in g1_cand
    g_srcs = g0_srcs + g1_srcs
    g_aw = {r: {**g0_aw[r], **g1_aw[r]} for r in range(gtp)}
    g_cand = {**g0_cand, **g1_cand}
    kv_cfg = NS(**{**gcfg.__dict__, "window_attn_skip_freq": ["full_attention"] * 2, "num_layers": 2})
    kv_cfg.num_kv_shared_layers = 1
    kv_hfn = {p: f"model.language_model.layers.1.self_attn.{p}_proj.weight" for p in ("q", "k", "v")}
    kv_t = NS(mapping=G4Map(kv_hfn, 0, gtp), global_param_name="l1", megatron_module=NS(config=kv_cfg))
    with pytest.raises(NotImplementedError):
        local_tp_regions("l1", g0_aw[0][gsn0], kv_t, 0, gtp)

    class Gemma4ForConditionalGeneration(torch.nn.Module):
        packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

        def __init__(self, tp_r: int) -> None:
            super().__init__()
            self.config = NS(
                text_config=NS(
                    attention_k_eq_v=True,
                    layer_types=["full_attention", "sliding_attention"],
                    num_hidden_layers=2,
                    num_kv_shared_layers=0,
                )
            )
            layers, body = torch.nn.ModuleList(), torch.nn.Module()
            for _ in range(2):
                ly, sa = torch.nn.Module(), torch.nn.Module()
                sa.qkv_proj = _make_sgl("QKVParallelLinear", tp_r, gtp, heads=gh, groups=grp, hd=ghd, cols=hid)
                ly.self_attn = sa
                layers.append(ly)
            body.layers, self.language_model = layers, body

        @property
        def model(self):
            return self.language_model

        def __setattr__(self, name, value):
            if name == "model":
                return
            super().__setattr__(name, value)

        def _get_k_eq_v_layers(self) -> set[int]:
            return {0}

    gmods = {r: Gemma4ForConditionalGeneration(r) for r in range(gtp)}
    gk_p0 = "language_model.layers.0.self_attn.qkv_proj.weight"
    gk_p1 = "language_model.layers.1.self_attn.qkv_proj.weight"
    assert gk_p0 in dict(gmods[0].named_parameters(remove_duplicate=False))
    assert "model.layers.0.self_attn.qkv_proj.weight" not in dict(gmods[0].named_parameters(remove_duplicate=False))
    assert (
        target_parameter(gmods[0], ghfn0["q"]) == (gk_p0, "q")
        and target_parameter(gmods[0], ghfn0["k"]) == (gk_p0, ("k", "v"))
        and target_parameter(gmods[0], ghfn0["v"]) is None
        and target_parameter(gmods[0], ghfn1["v"]) == (gk_p1, "v")
    )
    greps = [
        {"rollout_rank": r, "target_regions": ldr.describe_target_regions_with_rejections(gmods[r], r, g_cand)[0]}
        for r in range(gtp)
    ]
    a8, r8 = [_ep(r, "n0", "b0", r, 0, r) for r in range(gtp)], [_ep(r, "n1", "b1", r, 0, r) for r in range(gtp)]
    gtr = ldr.deserialize_target_regions(greps)
    gsc = sc.build_slot_schedule(a8, r8, g_srcs, gtr, slot_bytes=65536, all_logical_params=sorted(g_cand))
    assert not gsc.fallback_logical_params
    assert gsc.total_remote_bytes == (gq.numel() + gk.numel() + sq.numel() + sk.numel() + sv.numel()) * 2
    grw = {
        r: {
            gk_p0: gmods[r].language_model.layers[0].self_attn.qkv_proj.weight.data,
            gk_p1: gmods[r].language_model.layers[1].self_attn.qkv_proj.weight.data,
        }
        for r in range(gtp)
    }
    st.execute_schedule_cpu_sim(gsc.slots_by_src, g_aw, grw, 65536)

    # Compare against real BridgeConverter.convert() output (where Megatron's QKVMapping returns
    # Q, K, and poisoned synthetic V for layer 0 and independent V for layer 1) fed into
    # Gemma4ForConditionalGeneration's native load_weights contract.
    def _mk_g4_export_map(hf_dict, q_t, k_t, v_t):
        m = G4Map(hf_dict, 0, 1)
        m.megatron_to_hf = lambda _p, _mod: {hf_dict["q"]: q_t, hf_dict["k"]: k_t, hf_dict["v"]: v_t}
        return m

    bc = object.__new__(BridgeConverter)
    bc._tasks_initialized, bc._mxfp4_pack_format, bc._hf_alias_checkpoint_keys = True, False, None
    bc._args, bc._quantization_config, bc._bridge_expert_transposes_down = NS(vocab_size=None), None, False
    bc._bridge_task_map = {
        "decoder.layers.0.self_attention.linear_qkv.weight": NS(
            mapping=_mk_g4_export_map(ghfn0, gq, gk, gv_poison), megatron_module=NS(config=gcfg)
        ),
        "decoder.layers.1.self_attention.linear_qkv.weight": NS(
            mapping=_mk_g4_export_map(ghfn1, sq, sk, sv), megatron_module=NS(config=gcfg)
        ),
    }
    exported_l0 = bc.convert("module.module.decoder.layers.0.self_attention.linear_qkv.weight", gpk)
    exported_l1 = bc.convert("module.module.decoder.layers.1.self_attention.linear_qkv.weight", spk)
    assert [n for n, _ in exported_l0] == [ghfn0["q"], ghfn0["k"]]
    assert [n for n, _ in exported_l1] == [ghfn1["q"], ghfn1["k"], ghfn1["v"]]

    native_mods = {r: Gemma4ForConditionalGeneration(r) for r in range(gtp)}
    qr, kvr, reps = (gh // gtp) * ghd, ghd, gtp // grp
    for r in range(gtp):
        pdict = dict(native_mods[r].named_parameters())
        k_eq_v = native_mods[r]._get_k_eq_v_layers()
        for hf_n, w_full in exported_l0 + exported_l1:
            stripped = hf_n.removeprefix("model.")
            layer_idx = int(stripped.split(".layers.")[1].split(".")[0])
            for suffix, sid in ((".q_proj.", "q"), (".k_proj.", "k"), (".v_proj.", "v")):
                if suffix in stripped:
                    p_dst = pdict[stripped.replace(suffix, ".qkv_proj.")]
                    if sid == "q":
                        p_dst.data[:qr].copy_(w_full[r * qr : (r + 1) * qr])
                    elif sid == "k":
                        ki = r // reps
                        p_dst.data[qr : qr + kvr].copy_(w_full[ki * kvr : (ki + 1) * kvr])
                        if layer_idx in k_eq_v:
                            p_dst.data[qr + kvr : qr + 2 * kvr].copy_(w_full[ki * kvr : (ki + 1) * kvr])
                    else:
                        ki = r // reps
                        p_dst.data[qr + kvr : qr + 2 * kvr].copy_(w_full[ki * kvr : (ki + 1) * kvr])
        assert torch.equal(grw[r][gk_p0], native_mods[r].language_model.layers[0].self_attn.qkv_proj.weight.data)
        assert torch.equal(grw[r][gk_p1], native_mods[r].language_model.layers[1].self_attn.qkv_proj.weight.data)


def test_dp_attention_qwen4_exp_disjoint_fused_storage_and_host_dedup() -> None:
    """DP Attention (`tp=8, dp=2 -> attn_tp=4`) + `Qwen4Exp` + disjoint fused
    GDN storage: rejects mismatched `tp_rank`, deduplicates cross-host RDMA to
    1x, and writes bit-exact QKV/GDN/LM-head shards."""
    tp_sz, atp, hid, h, kvh, hd, vocab = 8, 4, 16, 8, 4, 4, 32
    qt, kvt, qkvz_sz, ba_sz = h * hd, kvh * hd, (8, 4, 4, 8), (4, 4)

    def _mk(r: int) -> torch.nn.Module:
        ar = r % atp
        cls = type(
            "Qwen4ExpForConditionalGeneration", (torch.nn.Module,), {"__module__": "sglang.srt.models.qwen4_exp"}
        )
        m = cls()
        torch.nn.Module.__init__(m)
        m._routed_experts_weights_of_layer = {}
        iq = _make_sgl("MergedColumnParallelLinear", ar, atp, out_sizes=qkvz_sz, cols=hid)
        ib = _make_sgl("MergedColumnParallelLinear", ar, atp, out_sizes=ba_sz, cols=hid)
        fused = torch.zeros((iq.weight.shape[0] + ib.weight.shape[0], hid), dtype=torch.bfloat16)
        iq.weight.data, ib.weight.data = fused[: iq.weight.shape[0]], fused[iq.weight.shape[0] :]
        m._fused_in_proj_weight = fused
        lin, l0, body = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
        lin.in_proj_qkvz, lin.in_proj_ba = iq, ib
        l0.qkv_proj = _make_sgl("QKVParallelLinear", ar, atp, heads=h, groups=kvh, hd=hd, cols=hid)
        l0.o_proj = _make_sgl("RowParallelLinear", ar, atp, rows=hid, cols=qt)
        l0.bad_proj = _make_sgl("RowParallelLinear", (ar + 1) % atp, atp, rows=hid, cols=qt)
        l0.linear_attn, body.embed_tokens = lin, _make_sgl("VocabParallelEmbedding", ar, atp, vocab=vocab, cols=hid)
        body.layers, m.model = torch.nn.ModuleList([l0]), body
        m.lm_head = _make_sgl("ParallelLMHead", r, tp_sz, vocab=vocab, cols=hid)
        return m

    models = {r: _mk(r) for r in range(tp_sz)}
    p = "model.language_model.layers.0"
    assert needs_native_refresh(models[0]) is True
    q4_lm = type("Qwen4ExpForCausalLM", (torch.nn.Module,), {"__module__": "sglang.srt.models.qwen4_exp"})()
    q4_lm._routed_experts_weights_of_layer = {}
    assert needs_native_refresh(q4_lm) is True
    # Misaligned Embedding shard_indices and CPU param under require_cuda=True must be rejected.
    from relax.backends.sglang.tp_shard_layout import _linear_module

    bad_emb = _make_sgl("VocabParallelEmbedding", 1, atp, vocab=vocab, cols=hid)
    bad_emb.shard_indices.org_vocab_start_index = 2
    bad_emb.shard_indices.org_vocab_end_index = 10
    models[0].model.bad_embed = bad_emb
    assert (
        ldr.describe_target_regions_with_rejections(
            models[0],
            0,
            {"model.language_model.bad_embed.weight": {"shape": [vocab, hid], "dtype": str(torch.bfloat16)}},
            valid_tp_pairs={(0, tp_sz), (0, atp), (0, 1)},
        )[0]
        == []
    )
    del models[0].model.bad_embed
    o_mod = models[0].model.layers[0].o_proj
    assert _linear_module(o_mod, o_mod.weight, 0, valid_tp_pairs={(0, atp)}, require_cuda=False) == "RowParallelLinear"
    assert _linear_module(o_mod, o_mod.weight, 0, valid_tp_pairs={(0, atp)}, require_cuda=True) is None
    # packed_modules_mapping governs gate_up_proj shard order and rejects unknown orderings.
    rev_m = NS(packed_modules_mapping={"gate_up_proj": ["up_proj", "gate_proj"]}, named_parameters=lambda: [])
    assert target_parameter(rev_m, "model.layers.0.mlp.gate_proj.weight") == (
        "model.layers.0.mlp.gate_up_proj.weight",
        1,
    )
    assert target_parameter(rev_m, "model.layers.0.mlp.up_proj.weight") == (
        "model.layers.0.mlp.gate_up_proj.weight",
        0,
    )
    bad_m = NS(packed_modules_mapping={"gate_up_proj": ["gate_proj", "other_proj"]}, named_parameters=lambda: [])
    assert target_parameter(bad_m, "model.layers.0.mlp.gate_proj.weight") is None
    assert target_parameter(models[0], f"{p}.linear_attn.in_proj_z.weight") == (
        "model.layers.0.linear_attn.in_proj_qkvz.weight",
        3,
    )

    torch.manual_seed(42)
    specs = [
        (f"{p}.self_attn.{c}_proj.weight", (r, c2))
        for c, r, c2 in (("q", qt, hid), ("k", kvt, hid), ("v", kvt, hid), ("o", hid, qt))
    ]
    specs += [
        (f"{p}.linear_attn.in_proj_{c}.weight", (r, hid)) for c, r in (("qkv", 16), ("z", 8), ("b", 4), ("a", 4))
    ]
    specs += [("model.language_model.embed_tokens.weight", (vocab, hid)), ("lm_head.weight", (vocab, hid))]
    gold = {k: torch.randn(sh, dtype=torch.bfloat16) for k, sh in specs}
    cand = {k: {"shape": list(sh), "dtype": str(torch.bfloat16)} for k, sh in specs}
    cand[f"{p}.self_attn.bad_proj.weight"] = {"shape": [hid, qt], "dtype": str(torch.bfloat16)}
    reps = []
    for r in range(tp_sz):
        vp = {(r, tp_sz), (r % atp, atp), (0, 1)}
        regs, rej = ldr.describe_target_regions_with_rejections(models[r], r, cand, valid_tp_pairs=vp)
        assert rej == [f"{p}.self_attn.bad_proj.weight"]
        reps.append({"rollout_rank": r, "target_regions": regs})

    r_eps, srcs = (
        [_ep(r, "r0", "br", r, 0, r) for r in range(tp_sz)],
        [_src(0, f"m.{k}", k, (0, 0), sh) for k, sh in specs],
    )
    tr = ldr.deserialize_target_regions(reps)
    # Dropping one DP-Attention worker's q_proj targets must move q_proj (and its fused qkv component) to fallback.
    q_name = f"{p}.self_attn.q_proj.weight"
    tr_drop = [t for t in tr if not (t.target_rank == 5 and t.logical_param == q_name)]
    gp_drop = sc.plan_global_writes(
        [_ep(0, "a0", "ba")], r_eps, srcs, tr_drop, slot_bytes=65536, all_logical_params=sorted(gold)
    )
    assert q_name not in gp_drop.direct_logical_params and q_name in gp_drop.fallback_logical_params
    sched = sc.build_slot_schedule(
        [_ep(0, "a0", "ba")], r_eps, srcs, tr, slot_bytes=65536, all_logical_params=sorted(gold)
    )
    assert sched.direct_logical_params == frozenset(gold)
    assert sched.total_remote_bytes == sum(v.numel() * 2 for v in gold.values())
    assert {f for s in sched.slots_by_src[0] for fl in s.relay_followers.values() for f in fl} == set(range(1, tp_sz))
    rw = {r: {k: pr.data for k, pr in models[r].named_parameters()} for r in range(tp_sz)}
    st.execute_schedule_cpu_sim(sched.slots_by_src, {0: {f"m.{k}": v for k, v in gold.items()}}, rw, 65536)
    for r in range(tp_sz):
        ar, qr, kvr, lmp = r % atp, qt // atp, kvt // atp, vocab // tp_sz
        qkv_p = [
            gold[f"{p}.self_attn.{c}_proj.weight"][ar * sz : (ar + 1) * sz]
            for c, sz in (("q", qr), ("k", kvr), ("v", kvr))
        ]
        assert torch.equal(models[r].model.layers[0].qkv_proj.weight.data, torch.cat(qkv_p, 0))
        g_qkv = torch.split(gold[f"{p}.linear_attn.in_proj_qkv.weight"], qkvz_sz[:3], 0)
        gdn = (*g_qkv, *(gold[f"{p}.linear_attn.in_proj_{c}.weight"] for c in ("z", "b", "a")))
        g_sl = [t[ar * (s // atp) : (ar + 1) * (s // atp)] for t, s in zip(gdn, (*qkvz_sz, *ba_sz), strict=True)]
        assert torch.equal(models[r]._fused_in_proj_weight, torch.cat(g_sl, 0))
        assert torch.equal(models[r].lm_head.weight.data, gold["lm_head.weight"][r * lmp : (r + 1) * lmp])


def test_frozen_ple_hf_direct_preload_bit_exact_and_mismatch_fallback(tmp_path) -> None:
    """Verified direct HF safetensors preload for frozen PLE: bit-exact across
    multi-file shards & pad zeroing, plus preflight mismatch & S3 fallback."""
    torch.manual_seed(2026)
    rows, dim, nsh, rtp = 104, 16, 8, 8
    full = torch.randn((rows, dim), dtype=torch.bfloat16)
    ssz, rpr, wmap = rows // nsh, rows // rtp, {}
    for fi in range(2):
        fn, hdr, blobs, off = f"model-0000{fi + 1}-of-00002.safetensors", {}, [], 0
        for si in range(fi * 4, (fi + 1) * 4):
            k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{si}.weight"
            raw = full[si * ssz : (si + 1) * ssz].contiguous().view(torch.uint8).numpy().tobytes()
            hdr[k], wmap[k] = {"dtype": "BF16", "shape": [ssz, dim], "data_offsets": [off, off + len(raw)]}, fn
            blobs.append(raw)
            off += len(raw)
        hb = json.dumps(hdr, separators=(",", ":")).encode()
        (tmp_path / fn).write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))

    def _ple(s: int, e: int, pad: int = 0) -> torch.nn.Module:
        emb, wrap, ple, l0, l1, body, m = (torch.nn.Module() for _ in range(7))
        emb.org_vocab_size, emb.shard_indices = rows, NS(org_vocab_start_index=s, org_vocab_end_index=e)
        emb.weight = torch.nn.Parameter(
            torch.full((e - s + pad, dim), -99.0, dtype=torch.bfloat16), requires_grad=False
        )
        wrap.ngram_embedding, ple.ple_embedding, l1.ple = emb, wrap, ple
        body.layers, m.model, m.config = torch.nn.ModuleList([l0, l1]), body, NS(text_config=NS(split_ngram_parts=nsh))
        return m

    models = [_ple(r * rpr, (r + 1) * rpr, pad=(3 if r == rtp - 1 else 0)) for r in range(rtp)]
    disp = lambda cmd, _c: [
        [ldr._handle_load_frozen_ple_from_hf(m, ldr.decode_command(cmd), tp_rank=r) for r, m in enumerate(models)]
    ]
    meg = "language_model.decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight"

    def _run(ckpt: str, tbl: torch.Tensor, custom_disp=None):
        pf = WeightSyncFilter(NS(train_backend="megatron", qwen_ple_skip_frozen_sync=False), [])
        pf.patterns.append(re.compile(QWEN_PLE_TABLE_PATTERN))
        kw = dict(param_filter=pf, consumers=("rollout",), hf_checkpoint=ckpt, local_weights=[(meg, tbl)])
        ok = try_preload_frozen_ple_on_rollout(
            **kw,
            tp_rank=0,
            tp_size=1,
            rank=0,
            gloo_group=None,
            dispatch_control=custom_disp or disp,
            rollout_tp_size=rtp,
        )
        return ok, pf

    # Boundary row mismatch fails fast in preflight without touching target weights.
    bad = full.clone()
    bad[0] += 1.0
    ok_b, pf_b = _run(str(tmp_path), bad)
    assert ok_b is False and pf_b.active is False
    assert torch.all(models[0].model.layers[1].ple.ple_embedding.ngram_embedding.weight == -99.0)
    # Non-boundary interior row flip (row 1) bypasses preflight but is caught by 100% chunk BLAKE2b.
    bad_mid = full.clone()
    bad_mid[1] += 1.0
    ok_mid, pf_mid = _run(str(tmp_path), bad_mid)
    assert ok_mid is False and pf_mid.active is False and "rollout" not in pf_mid.completed
    # Unconfirmed control RPC errors (timeout or transport exception) must propagate instead of silently falling back.
    with pytest.raises(cd.ShardP2PRpcTimeoutError):
        _run(str(tmp_path), full, custom_disp=lambda _c, _ctx: (_ for _ in ()).throw(cd.ShardP2PRpcTimeoutError("t")))
    with pytest.raises(RuntimeError, match="conn reset"):
        _run(str(tmp_path), full, custom_disp=lambda _c, _ctx: (_ for _ in ()).throw(RuntimeError("conn reset")))
    # Prime-factor row counts must stay bounded in _ple_aligned_spans while preserving Rollout TP alignment.
    from relax.backends.megatron.weight_update.qwen_ple_filter import _ple_aligned_spans

    prime_rows = 16 * 524287
    _, p_spans = _ple_aligned_spans(prime_rows, prime_rows, row_bytes=256, rollout_tp_size=8)
    assert len(p_spans) <= 128 and p_spans[0][0] == 0 and p_spans[-1][1] == prime_rows
    assert all(p_spans[i][1] == p_spans[i + 1][0] for i in range(len(p_spans) - 1))
    assert any(hi == prime_rows // 8 for _, hi in p_spans)
    # Non-uniform HF shard row count (all 8 shards present, shard_0 shortened by 1 row) must be rejected cleanly.
    bad_dir = tmp_path / "bad_shards"
    bad_dir.mkdir()
    bhdr, bblobs, bwmap, boff = {}, [], {}, 0
    for si in range(nsh):
        k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{si}.weight"
        part = full[: ssz - 1] if si == 0 else full[si * ssz : (si + 1) * ssz]
        raw = part.contiguous().view(torch.uint8).numpy().tobytes()
        bhdr[k] = {"dtype": "BF16", "shape": [part.shape[0], dim], "data_offsets": [boff, boff + len(raw)]}
        bwmap[k] = "bad.safetensors"
        bblobs.append(raw)
        boff += len(raw)
    hb0 = json.dumps(bhdr, separators=(",", ":")).encode()
    (bad_dir / "bad.safetensors").write_bytes(struct.pack("<Q", len(hb0)) + hb0 + b"".join(bblobs))
    (bad_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": bwmap}))
    assert _run(str(bad_dir), full)[0] is False
    assert _run("s3://bucket/model", full)[0] is False
    # Bit-exact match activates filter for this step without prematurely committing completed.
    ok, pf_ok = _run(str(tmp_path), full)
    assert ok is True and pf_ok.active is True and "rollout" not in pf_ok.completed
    for r, m in enumerate(models):
        w = m.model.layers[1].ple.ple_embedding.ngram_embedding.weight.data
        assert torch.equal(w[:rpr], full[r * rpr : (r + 1) * rpr]) and (r < rtp - 1 or torch.all(w[rpr:] == 0))
