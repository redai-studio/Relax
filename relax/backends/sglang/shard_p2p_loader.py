# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Minimal SGLang custom weight loader for Shard P2P.

Replaces V1's 1,500+ line loader/lease/guard/poison stack with 3 stateless-address ops:
1. `init_endpoint`: allocate fixed 2x128 MiB StagingPool + static_meta ONCE under
   `TMS.disable()`, register ONLY `rx_buf[2]` with NIXL, and return address-free
   `TargetRegionSpec` geometry (ordinary TP/GDN/QKV/Embed/LMHead + BF16/FP8/MXFP4 MoE).
2. `bind_schedule`: open 1 permanent CUDA IPC handle per same-host Actor, add remote
   Actor NIXL peers, and cache the address-free `SlotSchedule` for this worker rank.
3. `execute_sync`: refresh live SGLang `data_ptr()` (~0.01 ms, 0 `ibv_reg_mr`), run the
   non-blocking receiver loop, and trigger Qwen3.5 LazyValue refresh when needed.

Native SGLang TMS (`release_memory_occupation` / `resume_memory_occupation`) is NEVER
intercepted, leased, or poisoned.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import StorageWeakRef

from relax.distributed.checkpoint_service.backends.shard_p2p.common import (
    SHARD_P2P_LOADER,
    endpoint_identity_dict,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.protocol import (
    compare_weight_fingerprints,
    decode_command,
    decode_dst_scatters_binary,
    deserialize_target_regions,
    encode_command,
    encode_src_dst_scatters_binary,
    pack_rank_dst_chunks,
    unpack_rank_dst_chunks,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import (
    DEFAULT_SLOT_BYTES,
    TransferSlot,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.staging import (
    LocalIpcSignalChannel,
    MultiplexedIpcSignalChannel,
    StagingPool,
    make_shm_name,
    run_receiver_slots_gpu,
)
from relax.utils.logging_utils import get_logger

from .native_expert_layout import static_expert_layout
from .tp_shard_adapters import full_copy_module, needs_native_refresh, target_parameter
from .tp_shard_layout import _linear_module, _target_regions


logger = get_logger(__name__)

_BF16_EXPERT_RE = re.compile(
    r"(?P<module>.*\.experts)\.(?P<expert>\d+)\."
    r"(?P<projection>w[123]|gate_proj|down_proj|up_proj)\.weight"
)
_PROJ_MAP = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}

__all__ = [
    "SHARD_P2P_LOADER",
    "compare_weight_fingerprints",
    "control",
    "decode_command",
    "decode_dst_scatters_binary",
    "deserialize_target_regions",
    "encode_command",
    "encode_src_dst_scatters_binary",
    "install_reply_forwarder",
    "pack_rank_dst_chunks",
    "unpack_rank_dst_chunks",
]


@dataclass
class _ShardP2PReceiverState:
    pool: StagingPool
    rollout_rank: int
    tp_rank: int
    pp_rank: int
    replica_id: int
    identity: dict[str, Any]
    needs_native_refresh: bool = False
    topology_fingerprint: str = ""
    slots: tuple[TransferSlot, ...] = ()
    allgather_group: Any = None
    allgather_leader_rank: int = -1
    allgather_params: tuple[str, ...] = ()
    local_channels: dict[int, LocalIpcSignalChannel] = field(default_factory=dict)
    relay_out_channels: dict[int, MultiplexedIpcSignalChannel] = field(default_factory=dict)
    relay_in_channels: dict[int, MultiplexedIpcSignalChannel] = field(default_factory=dict)


def _describe_model_params(model: torch.nn.Module) -> dict[str, dict[str, Any]]:
    """Return address-free shape/dtype/nbytes inventory for every contiguous
    parameter."""
    specs: dict[str, dict[str, Any]] = {}
    for name, param in model.named_parameters():
        tensor = param.detach()
        if not tensor.is_contiguous() or tensor.numel() == 0:
            continue
        specs[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "itemsize": tensor.element_size(),
            "nbytes": tensor.numel() * tensor.element_size(),
        }
    return specs


def _storage_byte_range(tensor: torch.Tensor) -> tuple[int, int] | None:
    if not tensor.is_contiguous():
        return None
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes == 0:
        return (0, 0)
    start = tensor.storage_offset() * tensor.element_size()
    return (start, start + nbytes)


def _byte_ranges_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    if a is None or b is None:
        return True
    return a[0] < b[1] and b[0] < a[1]


def _find_aliased_params(
    model: torch.nn.Module,
    params: Mapping[str, torch.nn.Parameter],
    modules: Mapping[str, torch.nn.Module],
    candidate_specs: Mapping[str, Mapping[str, Any]],
) -> set[str]:
    shared: dict[Any, list[tuple[str, str, tuple[int, int] | None]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for name, value in params.items():
        key = ("param", name)
        if key not in seen:
            seen.add(key)
            shared[StorageWeakRef(value.untyped_storage())].append(("param", name, _storage_byte_range(value)))
    for name, value in model.named_buffers(remove_duplicate=False):
        key = ("buffer", name)
        if key not in seen:
            seen.add(key)
            shared[StorageWeakRef(value.untyped_storage())].append(("buffer", name, _storage_byte_range(value)))
    aliased: set[str] = set()
    overlapping_groups: list[list[tuple[str, str]]] = []
    for owners in shared.values():
        if len(owners) < 2:
            continue
        group_overlaps: list[tuple[str, str]] = []
        for idx, (kind_i, name_i, rng_i) in enumerate(owners):
            if any(
                _byte_ranges_overlap(rng_i, rng_j)
                for jdx, (_kind_j, _name_j, rng_j) in enumerate(owners)
                if jdx != idx
            ):
                group_overlaps.append((kind_i, name_i))
                if kind_i == "param":
                    aliased.add(name_i)
        if len(group_overlaps) >= 2:
            overlapping_groups.append(group_overlaps)
    native_mappings = None
    for owners in overlapping_groups:
        if any(kind != "param" for kind, _ in owners):
            continue
        names = {name for _, name in owners}
        aliases = [modules.get(name.rpartition(".")[0]) for name in names]
        if any(module is not aliases[0] for module in aliases) or aliases[0] is None:
            continue
        parameter = next(iter(names))
        if not full_copy_module(aliases[0], params[parameter]) or any(
            params[name] is not params[parameter] for name in names
        ):
            continue
        if native_mappings is None:
            native_mappings = [target_parameter(model, hf) for hf in candidate_specs]
        selected = [mapping for mapping in native_mappings if mapping is not None and mapping[0] in names]
        if len(selected) == 1 and selected[0][1] is None:
            aliased.discard(selected[0][0])
    return aliased


def _bf16_fused_moe_targets(
    model: torch.nn.Module,
    candidate_specs: Mapping[str, Mapping[str, Any]],
    modules: Mapping[str, torch.nn.Module],
    params: Mapping[str, torch.nn.Parameter],
    aliased: set[str],
    rejected: set[str] | None = None,
    *,
    require_cuda: bool = False,
) -> list[dict[str, Any]]:
    """Extract address-free target regions for BF16 `FusedMoE`
    (`UnquantizedFusedMoEMethod`)."""
    if not any(spec.get("dtype") == str(torch.bfloat16) and ".experts." in hf for hf, spec in candidate_specs.items()):
        return []
    layout = static_expert_layout()
    remap = getattr(model, "remap_weight_name_to_dpsk_hf_format", None)
    mapper = getattr(model, "hf_to_sglang_mapper", None)

    def _reject(hf_name: str) -> None:
        if rejected is not None:
            rejected.add(hf_name)

    if layout is None:
        for hf, spec in sorted(candidate_specs.items()):
            if spec.get("dtype") == str(torch.bfloat16) and ".experts." in hf:
                _reject(hf)
        return []
    fused_moe, locations = layout

    results: list[dict[str, Any]] = []
    for hf, spec in sorted(candidate_specs.items()):
        if spec.get("dtype") != str(torch.bfloat16) or ".experts." not in hf:
            continue
        name = remap(hf) if remap is not None else hf
        if mapper is not None:
            mapped = mapper.apply_list([name])
            if not mapped:
                continue
            name = mapped[0]
        match = _BF16_EXPERT_RE.fullmatch(name)
        if match is None:
            continue
        module_name = match["module"]
        module = modules.get(module_name)
        if module is None and module_name.startswith("model.language_model."):
            module_name = "model." + module_name[len("model.language_model.") :]
            module = modules.get(module_name)
        elif module is None and module_name.startswith("language_model."):
            module_name = module_name[len("language_model.") :]
            module = modules.get(module_name)
        if module is None:
            continue
        if (
            not isinstance(module, fused_moe)
            or getattr(module, "scheme", None) is not None
            or getattr(module, "use_triton_kernels", False)
            or getattr(module, "use_presharded_weights", False)
            or getattr(module, "num_fused_shared_experts", 0) != 0
            or not getattr(getattr(module, "moe_runner_config", None), "is_gated", True)
        ):
            _reject(hf)
            continue
        method = getattr(module, "quant_method", None)
        if type(method).__name__ != "UnquantizedFusedMoEMethod":
            _reject(hf)
            continue

        projection = _PROJ_MAP.get(match["projection"], match["projection"])
        param_name = f"{module_name}.{'w2' if projection == 'w2' else 'w13'}_weight"
        if param_name in aliased:
            _reject(hf)
            continue
        param = params.get(param_name)
        if (
            param is None
            or (require_cuda and param.device.type != "cuda")
            or param.dtype != torch.bfloat16
            or param.ndim != 3
            or not param.is_contiguous()
            or getattr(param, "is_transposed", False)
            or getattr(param, "_sglang_require_global_experts", False)
        ):
            _reject(hf)
            continue

        expert = int(match["expert"])
        num_logical = module._num_global_routed if locations is None else locations.num_logical_experts
        if expert >= num_logical:
            _reject(hf)
            continue
        physical = (
            (expert,) if locations is None else locations.logical_to_all_physical(module.layer_id, expert, False)
        )
        owned = [local for p in physical if (local := module._map_global_expert_id_to_local_expert_id(p)) >= 0]
        if not owned:
            continue
        if len(owned) != 1:
            _reject(hf)
            continue
        local_expert = owned[0]

        source_shape = list(spec["shape"])
        if len(source_shape) != 2:
            _reject(hf)
            continue
        _, rows, columns = param.shape
        gate_or_up = projection != "w2"
        if local_expert >= param.shape[0] or (gate_or_up and rows % 2):
            _reject(hf)
            continue
        shape = [rows // 2 if gate_or_up else rows, columns]
        axis = 0 if gate_or_up else 1
        expected = shape.copy()
        expected[axis] *= module.moe_tp_size
        if source_shape != expected:
            _reject(hf)
            continue
        offset = [0, 0]
        offset[axis] = module.moe_tp_rank * shape[axis]
        # FusedMoE swaps w1/w3 for TRT-LLM before _load_w13 applies the
        # method's own ordering. The direct path bypasses both steps.
        swap = bool(getattr(module, "use_flashinfer_trtllm_moe", False)) ^ bool(
            getattr(method, "load_up_proj_weight_first", False)
        )
        dest_row = (projection == ("w1" if swap else "w3")) * shape[0] if gate_or_up else 0
        results.append(
            {
                "hf": hf,
                "param": param_name,
                "global_shape": source_shape,
                "offset": offset,
                "shape": shape,
                "storage_offset": local_expert * rows * columns + dest_row * columns,
                "stride": columns,
                "dtype": str(param.dtype),
                "itemsize": param.element_size(),
                "nbytes": param.numel() * param.element_size(),
            }
        )
    return results


@torch.no_grad()
def describe_target_regions_with_rejections(
    model: torch.nn.Module,
    tp_rank: int,
    candidate_specs: Mapping[str, Mapping[str, Any]],
    *,
    valid_tp_pairs: set[tuple[int, int]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Resolve address-free target regions AND record any logical params owned
    by this rank that failed direct eligibility so no peer partially syncs
    them."""
    if not candidate_specs:
        return [], []
    if valid_tp_pairs is None:
        valid_tp_pairs = _valid_tp_pairs_for_worker(tp_rank)
    params = dict(model.named_parameters(remove_duplicate=False))
    modules = dict(model.named_modules(remove_duplicate=False))
    has_cuda = any(p.device.type == "cuda" for p in params.values())
    aliased = _find_aliased_params(model, params, modules, candidate_specs)

    results: list[dict[str, Any]] = []
    rejected: set[str] = set()
    # 1. Ordinary BF16 TP / GDN / QKV / Merged MLP / VocabParallelEmbedding / ParallelLMHead / Replicated
    for hf, spec in sorted(candidate_specs.items()):
        mapping = target_parameter(model, hf)
        if mapping is None:
            continue
        name, shard = mapping
        param = params.get(name)
        module = modules.get(name.rpartition(".")[0])
        if param is None or module is None:
            continue
        if name in aliased:
            rejected.add(hf)
            continue
        kind = _linear_module(module, param, tp_rank, valid_tp_pairs=valid_tp_pairs, require_cuda=has_cuda)
        if kind is None:
            rejected.add(hf)
            continue
        nbytes = param.numel() * param.element_size()
        itemsize = param.element_size()
        emitted = list(
            _target_regions(name, param, module, kind, shard, hf, dict(spec), valid_tp_pairs=valid_tp_pairs)
        )
        if not emitted:
            rejected.add(hf)
            continue
        for region in emitted:
            region["itemsize"] = itemsize
            region["nbytes"] = nbytes
            results.append(region)

    # 2. BF16 FusedMoE (`UnquantizedFusedMoEMethod`)
    results.extend(
        _bf16_fused_moe_targets(
            model, candidate_specs, modules, params, aliased, rejected=rejected, require_cuda=has_cuda
        )
    )

    return results, sorted(rejected)


@torch.no_grad()
def describe_target_regions(
    model: torch.nn.Module,
    tp_rank: int,
    candidate_specs: Mapping[str, Mapping[str, Any]],
    *,
    valid_tp_pairs: set[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Resolve address-free target regions for ordinary TP, GDN, Embed/LMHead,
    and MoE experts."""
    regions, _ = describe_target_regions_with_rejections(
        model, tp_rank, candidate_specs, valid_tp_pairs=valid_tp_pairs
    )
    return regions


def _sglang_parallel_state() -> tuple[Any, Any, Any]:
    """Resolve SGLang `(parallel_state_mod, parallel_ctx, tp_group)` in one
    place for both worker context and valid TP-pair derivation."""
    from sglang.srt.distributed import parallel_state

    parallel = None
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
    except Exception:
        get_parallel_ps = getattr(parallel_state, "get_parallel", None)
        if callable(get_parallel_ps):
            parallel = get_parallel_ps()
    tp_group = getattr(parallel, "tp_group", None) if parallel is not None else None
    if tp_group is None:
        tp_group = parallel_state.get_tp_group()
    return parallel_state, parallel, tp_group


def _valid_tp_pairs_for_worker(tp_rank: int) -> set[tuple[int, int]] | None:
    """Return all `(rank, size)` TP pairs valid for linear/embedding modules on
    this SGLang worker, including `attn_tp` under `--enable-dp-attention` and
    replicated `(0, 1)`."""
    multi_rank = dist.is_initialized() and dist.get_world_size() > 1
    try:
        _, parallel, tp_group = _sglang_parallel_state()
        pairs: set[tuple[int, int]] = {(int(tp_group.rank_in_group), int(tp_group.world_size)), (0, 1)}
        attn_r = getattr(parallel, "attn_tp_rank", None) if parallel is not None else None
        attn_sz = getattr(parallel, "attn_tp_size", None) if parallel is not None else None
        if not (isinstance(attn_r, int) and isinstance(attn_sz, int) and attn_sz >= 1):
            try:
                from sglang.srt.layers.dp_attention import get_attention_tp_rank, get_attention_tp_size

                attn_r = int(get_attention_tp_rank())
                attn_sz = int(get_attention_tp_size())
            except Exception:
                attn_r = attn_sz = None
        if isinstance(attn_r, int) and isinstance(attn_sz, int) and attn_sz >= 1:
            pairs.add((attn_r, attn_sz))
        return pairs
    except Exception as exc:
        if multi_rank:
            raise RuntimeError(f"Failed to resolve valid TP pairs in multi-rank worker: {exc}") from exc
        return None


def _get_worker_context() -> tuple[int, int, int, Any | None]:
    """Return `(tp_rank, pp_rank, engine_local_rank, engine_cpu_group)` across
    arbitrary SGLang TP × PP layouts."""
    multi_rank = dist.is_initialized() and dist.get_world_size() > 1
    try:
        parallel_state, parallel, tp_group = _sglang_parallel_state()
        tp_rank = int(tp_group.rank_in_group)

        pp_group = getattr(parallel, "pp_group", None) if parallel is not None else None
        if pp_group is None:
            try:
                pp_group = parallel_state.get_pp_group()
            except Exception:
                if multi_rank and int(tp_group.world_size) < dist.get_world_size():
                    raise
                pp_group = None
        pp_rank = int(pp_group.rank_in_group) if pp_group is not None else 0
        pp_size = int(pp_group.world_size) if pp_group is not None else 1

        if pp_size > 1:
            world_group = getattr(parallel, "world_group", None) if parallel is not None else None
            if world_group is None:
                world_group = parallel_state.get_world_group()
            return tp_rank, pp_rank, int(world_group.rank_in_group), world_group.cpu_group
        return tp_rank, pp_rank, tp_rank, tp_group.cpu_group
    except Exception as exc:
        if multi_rank:
            raise RuntimeError(f"Failed to resolve SGLang parallel context in multi-rank worker: {exc}") from exc
        return 0, 0, 0, None


def _handle_init_endpoint(
    model: torch.nn.Module, cmd: Mapping[str, Any], tp_rank: int, pp_rank: int, local_rank: int
) -> dict[str, Any]:
    slot_bytes = int(cmd.get("slot_bytes", DEFAULT_SLOT_BYTES))
    allocate_rx = bool(cmd.get("allocate_rx", True))
    candidate_specs = cmd.get("candidate_specs") or {}
    model_params = list(model.parameters())
    device = next((p.device for p in model_params if p.device.type == "cuda"), model_params[0].device)
    state: _ShardP2PReceiverState | None = getattr(model, "_relax_shard_p2p_state", None)
    rollout_rank = int(cmd.get("base_rollout_rank", 0)) + local_rank
    if state is None or state.pool.slot_bytes != slot_bytes:
        if state is not None:
            state.pool.close()
        pool = StagingPool(
            device,
            slot_bytes=slot_bytes,
            allocate_h2d=False,
            allocate_tx=False,
            allocate_rx=allocate_rx,
            allocate_static_meta=True,
            agent_prefix=f"rollout-sp2p-p{pp_rank}-t{tp_rank}",
        )
        ident = endpoint_identity_dict(device)
        state = _ShardP2PReceiverState(
            pool=pool,
            rollout_rank=rollout_rank,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
            replica_id=int(cmd.get("replica_id", 0)),
            identity=ident,
            needs_native_refresh=needs_native_refresh(model),
        )
        model._relax_shard_p2p_state = state
    else:
        state.rollout_rank = rollout_rank
        state.tp_rank = tp_rank
        state.pp_rank = pp_rank
        state.replica_id = int(cmd.get("replica_id", 0))
        state.needs_native_refresh = needs_native_refresh(model)
        if allocate_rx:
            state.pool.ensure_rx_allocated(agent_prefix=f"rollout-sp2p-p{pp_rank}-t{tp_rank}")

    target_regions, rejected_logical_params = (
        describe_target_regions_with_rejections(model, tp_rank, candidate_specs) if candidate_specs else ([], [])
    )
    return {
        "rollout_rank": state.rollout_rank,
        "tp_rank": state.tp_rank,
        "pp_rank": state.pp_rank,
        "replica_id": state.replica_id,
        "identity": state.identity,
        "endpoint": state.pool.endpoint_metadata(),
        "params": _describe_model_params(model),
        "target_regions": target_regions,
        "rejected_logical_params": rejected_logical_params,
        "needs_native_refresh": state.needs_native_refresh,
    }


def _handle_prepare_rx_and_relay(model: torch.nn.Module, cmd: Mapping[str, Any]) -> dict[str, Any]:
    """Lazily allocate `rx_buf` + NIXL agent ONLY on ranks that receive cross-
    host RDMA writes, create POSIX SHM signal rings, and export fresh per-
    follower CUDA IPC handles for relay leaders (0 extra VRAM)."""
    state: _ShardP2PReceiverState = model._relax_shard_p2p_state
    my_key = str(state.rollout_rank)
    ensure_rx_ranks = {int(r) for r in cmd.get("ensure_rx_ranks", ())}
    reqs = cmd.get("relay_requests_by_rank", {}).get(my_key, [])
    if state.rollout_rank in ensure_rx_ranks or reqs:
        state.pool.ensure_rx_allocated(agent_prefix=f"rollout-sp2p-p{state.pp_rank}-t{state.tp_rank}")

    if "relay_requests_by_rank" in cmd:
        for ch in state.relay_out_channels.values():
            ch.close()
        state.relay_out_channels.clear()

    unique_followers: set[int] = set()
    relay_shm_names: dict[str, str] = {}
    for req in reqs:
        follower_r = int(req["follower"])
        raw_shm = req.get("shm_name")
        if raw_shm:
            shm_name = str(raw_shm)
        else:
            relay_tag = str(req.get("relay_tag", "rly"))
            shm_name = make_shm_name("rsp_m", relay_tag, state.rollout_rank, follower_r)
        raw_srcs = req.get("src_ranks")
        src_ranks = [int(s) for s in raw_srcs] if raw_srcs is not None else [int(req["src_rank"])]
        state.relay_out_channels[follower_r] = MultiplexedIpcSignalChannel(shm_name, create=True, src_ranks=src_ranks)
        relay_shm_names[str(follower_r)] = shm_name
        unique_followers.add(follower_r)

    exports: dict[str, Any] = {}
    if state.pool.device.type == "cuda" and unique_followers:
        for follower_r in sorted(unique_followers):
            exports[str(follower_r)] = state.pool.export_rx_ipc()
    return {
        "rollout_rank": state.rollout_rank,
        "endpoint": state.pool.endpoint_metadata(),
        "relay_ipc_exports": exports,
        "relay_shm_names": relay_shm_names,
    }


def _handle_bind_schedule(model: torch.nn.Module, cmd: Mapping[str, Any], tp_rank: int) -> dict[str, Any]:
    state: _ShardP2PReceiverState = model._relax_shard_p2p_state
    my_key = str(state.rollout_rank)
    ipc_handles = cmd.get("ipc_handles_by_dst", {}).get(my_key, {})
    active_ipc_srcs = {int(s) for s in ipc_handles}
    for stale_src in sorted(set(state.pool.imported_ipc_bufs) - active_ipc_srcs):
        state.pool.release_source_ipc(stale_src)
    for src_rank_str, ipc_payload in ipc_handles.items():
        state.pool.import_source_ipc(int(src_rank_str), ipc_payload)
    for ch in state.local_channels.values():
        ch.close()
    state.local_channels.clear()
    for src_rank_str, shm_name in cmd.get("ipc_signal_names_by_dst", {}).get(my_key, {}).items():
        state.local_channels[int(src_rank_str)] = LocalIpcSignalChannel(str(shm_name), create=False)

    active_relay_leaders = cmd.get("active_relay_leaders")
    should_clear_relay_out = bool(cmd.get("clear_relay_out", False)) or (
        active_relay_leaders is not None and state.rollout_rank not in {int(r) for r in active_relay_leaders}
    )
    if should_clear_relay_out:
        for ch in state.relay_out_channels.values():
            ch.close()
        state.relay_out_channels.clear()
    relay_ipc_handles = cmd.get("relay_ipc_handles_by_dst", {}).get(my_key, {})
    active_relay_srcs = {int(r) for r in relay_ipc_handles}
    for stale_relay in sorted(set(state.pool.imported_relay_ipc_bufs) - active_relay_srcs):
        state.pool.release_relay_ipc(stale_relay)
    for relay_rank_str, ipc_payload in relay_ipc_handles.items():
        state.pool.import_relay_ipc(int(relay_rank_str), ipc_payload)
    for ch in state.relay_in_channels.values():
        ch.close()
    state.relay_in_channels.clear()
    for item in cmd.get("relay_in_signals_by_dst", {}).get(my_key, ()):
        relay_r = int(item["relay_rank"])
        raw_srcs = item.get("src_ranks")
        src_ranks = [int(s) for s in raw_srcs] if raw_srcs is not None else [int(item["src_rank"])]
        state.relay_in_channels[relay_r] = MultiplexedIpcSignalChannel(
            str(item["shm_name"]), create=False, src_ranks=src_ranks
        )

    actor_endpoints = cmd.get("actor_endpoints", {})
    remote_srcs_by_dst = cmd.get("remote_srcs_by_dst")
    if remote_srcs_by_dst is not None:
        needed_srcs = {str(s) for s in remote_srcs_by_dst.get(my_key, ())}
        actor_endpoints = {k: v for k, v in actor_endpoints.items() if k in needed_srcs}
    state.pool.sync_peers({int(src_rank_str): peer_meta for src_rank_str, peer_meta in actor_endpoints.items()})
    slots_bin_by_dst = cmd.get("slots_bin_by_dst") or {}
    param_table = cmd.get("param_table") or ()
    state.slots = decode_dst_scatters_binary(slots_bin_by_dst.get(my_key, ""), state.rollout_rank, param_table)
    state.topology_fingerprint = str(cmd.get("topology_fingerprint", ""))
    state.allgather_leader_rank = int(cmd.get("rank_to_leader", {}).get(my_key, state.rollout_rank))
    state.allgather_params = tuple(cmd.get("allgather_params", ()))
    return {
        "rollout_rank": state.rollout_rank,
        "bound_slots": len(state.slots),
        "topology_fingerprint": state.topology_fingerprint,
    }


def _handle_execute_sync(model: torch.nn.Module, cmd: Mapping[str, Any]) -> dict[str, Any]:
    state: _ShardP2PReceiverState = model._relax_shard_p2p_state
    version = int(cmd["version"])
    timeout_s = float(cmd.get("timeout_s", 120.0))
    verify = bool(cmd.get("verify", False))
    # Refresh live parameter data_ptr() ONCE (~0.01 ms, 0 ibv_reg_mr, 0 dynamic GPU allocs!)
    live_params = {name: p.detach() for name, p in model.named_parameters(remove_duplicate=False)}
    if state.slots:
        local_channels = state.local_channels
        relay_out = state.relay_out_channels
        relay_in = state.relay_in_channels

        def poll_local_signals() -> list[tuple[int, int, int]]:
            return [(src_r, ver, sid) for src_r, ch in local_channels.items() for ver, sid in ch.poll_ready()]

        def send_local_ack(src_r: int, _dst_r: int, ver: int, slot_id: int) -> None:
            local_channels[src_r].signal_ack(ver, slot_id)

        def send_relay_signal(src_r: int, ver: int, slot_id: int, followers: Sequence[int]) -> None:
            for follower_r in followers:
                relay_out[follower_r].signal_ready(src_r, ver, slot_id)

        def poll_relay_acks() -> list[tuple[int, int, int, int]]:
            return [
                (src_r, follower_r, ver, sid)
                for follower_r, ch in relay_out.items()
                for src_r, ver, sid in ch.poll_ack()
            ]

        def poll_relay_in_signals() -> list[tuple[int, int, int, int]]:
            return [
                (src_r, relay_r, ver, sid) for relay_r, ch in relay_in.items() for src_r, ver, sid in ch.poll_ready()
            ]

        def send_relay_in_ack(src_r: int, relay_r: int, ver: int, slot_id: int) -> None:
            relay_in[relay_r].signal_ack(src_r, ver, slot_id)

        run_receiver_slots_gpu(
            state.pool,
            state.slots,
            state.rollout_rank,
            live_params,
            version=version,
            local_signal_poll=poll_local_signals if local_channels else None,
            local_ack_send=send_local_ack if local_channels else None,
            relay_signal_send=send_relay_signal if relay_out else None,
            relay_ack_poll=poll_relay_acks if relay_out else None,
            relay_in_signal_poll=poll_relay_in_signals if relay_in else None,
            relay_in_ack_send=send_relay_in_ack if relay_in else None,
            timeout_s=timeout_s,
            verify=verify,
        )
    if state.needs_native_refresh and hasattr(model, "load_weights"):
        model.load_weights([])
    return {
        "rollout_rank": state.rollout_rank,
        "version": version,
        "slots_applied": len(state.slots),
        "verified": verify,
    }


_FP_WORD_CHUNK = 4 * 1024 * 1024  # 16 MiB of int32 words -> <= 64 MiB temporary GPU peak


def tensor_bitwise_fingerprint(tensor: torch.Tensor) -> list[int]:
    """Compute a fast, order-sensitive, bit-exact GPU/CPU fingerprint with zero
    D2H bulk copy.

    Returns ``[nbytes, sum_u32, pos_weighted_hash, sum_sq_mix, tail_val]``
    where every raw byte (including IEEE-754 NaN/Inf/sign-bit patterns)
    contributes.
    """
    t = tensor.detach().contiguous()
    u8 = t.reshape(-1).view(torch.uint8)
    nbytes = int(u8.numel())
    if nbytes == 0:
        return [0, 0, 0, 0, 0]
    rem = nbytes & 3
    tail_val = 0
    if rem:
        tail_bytes = u8[nbytes - rem :].to(torch.int64).tolist()
        for shift, b in enumerate(tail_bytes):
            tail_val |= b << (8 * shift)
    nwords = nbytes >> 2
    if nwords == 0:
        return [nbytes, 0, 0, 0, tail_val]
    words = u8[: nwords << 2].view(torch.int32)
    mask32 = 0xFFFFFFFF
    s0 = 0
    s1 = 0
    s2 = 0
    device = words.device
    for start in range(0, nwords, _FP_WORD_CHUNK):
        end = min(nwords, start + _FP_WORD_CHUNK)
        w = words[start:end].to(torch.int64) & mask32
        idx = torch.arange(start + 1, end + 1, dtype=torch.int64, device=device)
        s0 = (s0 + int(w.sum(dtype=torch.int64).item())) & 0xFFFFFFFFFFFFFFFF
        s1 = (s1 + int((((w ^ 0x9E3779B9) * idx) & 0xFFFFFFFFFFFF).sum(dtype=torch.int64).item())) & 0xFFFFFFFFFFFFFFFF
        s2 = (s2 + int((((w * w) ^ (w >> 13)) & 0xFFFFFFFFFFFF).sum(dtype=torch.int64).item())) & 0xFFFFFFFFFFFFFFFF
    return [nbytes, s0, s1, s2, tail_val]


def _handle_fingerprints(model: torch.nn.Module, tp_rank: int) -> dict[str, Any]:
    """Return fast GPU-native bitwise fingerprints for all CUDA parameters
    (~0.15s, 0 CPU copies).

    CPU-offloaded host tables (e.g., Qwen4ExpPinnedHostEmbedding) are never
    touched by Shard P2P and are skipped when CUDA parameters are present so
    audit RPCs do not block hashing tens of GB in host memory.
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    params = list(model.named_parameters())
    has_cuda = any(p.device.type == "cuda" for _, p in params)
    fps: dict[str, list[int]] = {}
    for name, param in params:
        if has_cuda and param.device.type != "cuda":
            continue
        fps[name] = tensor_bitwise_fingerprint(param)
    return {"tp_rank": tp_rank, "fingerprints": fps}


def _handle_zero_params(model: torch.nn.Module, tp_rank: int) -> dict[str, Any]:
    """Zero all CUDA model parameters in-place before Shard P2P consistency-
    check pass (preserving CPU-offloaded host tables untouched by Shard
    P2P)."""
    params = list(model.named_parameters())
    has_cuda = any(p.device.type == "cuda" for _, p in params)
    count = 0
    for _, param in params:
        if has_cuda and param.device.type != "cuda":
            continue
        param.detach().zero_()
        count += 1
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {"tp_rank": tp_rank, "zeroed": count}


@torch.no_grad()
def control(model: torch.nn.Module, weights: Sequence[tuple[str, torch.Tensor]]) -> None:
    """SGLang custom_weight_loader entry point for Shard P2P."""
    tp_rank, pp_rank, local_rank, engine_cpu_group = _get_worker_context()
    op = "unknown"
    try:
        cmd = decode_command(weights)
        op = str(cmd["op"])
        if op == "init_endpoint":
            reply = _handle_init_endpoint(model, cmd, tp_rank, pp_rank, local_rank)
        elif op == "prepare_rx_and_relay":
            reply = _handle_prepare_rx_and_relay(model, cmd)
        elif op == "bind_schedule":
            reply = _handle_bind_schedule(model, cmd, tp_rank)
        elif op == "execute_sync":
            reply = _handle_execute_sync(model, cmd)
        elif op == "fingerprints":
            reply = _handle_fingerprints(model, tp_rank)
            reply["pp_rank"] = pp_rank
            reply["local_rank"] = local_rank
        elif op == "zero_params":
            reply = _handle_zero_params(model, tp_rank)
        elif op == "retire":
            state = model.__dict__.pop("_relax_shard_p2p_state", None)
            if state is not None:
                for ch_map in (state.local_channels, state.relay_out_channels, state.relay_in_channels):
                    for ch in ch_map.values():
                        ch.close()
                    ch_map.clear()
                state.pool.close()
            reply = {"rollout_rank": local_rank, "retired": True}
        else:
            raise ValueError(f"Unsupported Shard P2P control op: {op}")
        entry: dict[str, Any] = {"ok": True, "reply": reply}
    except Exception as exc:
        entry = {
            "ok": False,
            "op": op,
            "tp_rank": tp_rank,
            "pp_rank": pp_rank,
            "local_rank": local_rank,
            "error": str(exc) or type(exc).__name__,
        }

    if engine_cpu_group is not None and dist.is_initialized() and dist.get_world_size(engine_cpu_group) > 1:
        entries: list[dict[str, Any] | None] = [None] * dist.get_world_size(engine_cpu_group)
        dist.all_gather_object(entries, entry, group=engine_cpu_group)
    else:
        entries = [entry]

    errors = [item for item in entries if item is not None and not item.get("ok", False)]
    if errors:
        detail = "; ".join(
            f"rank(local={item.get('local_rank')},tp={item.get('tp_rank')},pp={item.get('pp_rank')}) "
            f"op={item.get('op', op)}: {item.get('error')}"
            for item in errors
        )
        raise RuntimeError(f"Shard P2P receiver control failed: {detail}")

    replies = [item["reply"] for item in entries if item is not None]
    model._relax_shard_p2p_reply = json.dumps({"op": op, "replies": replies}, separators=(",", ":"))


def _resolve_manager_models(manager: Any) -> tuple[Any, ...]:
    selector = getattr(manager, "_select_runners", None)
    if callable(selector):
        return tuple(runner.weight_updater.get_model() for _, runner in selector("all"))
    models = []
    if hasattr(manager, "tp_worker") and hasattr(manager.tp_worker, "model_runner"):
        models.append(manager.tp_worker.model_runner.model)
    return tuple(models)


def install_reply_forwarder(manager_type: type | None = None) -> None:
    """Attach a minimal reply forwarder on `update_weights_from_tensor` (no
    leases, no TMS hooks)."""
    if manager_type is None:
        from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager

        manager_type = SchedulerWeightUpdaterManager
    original = getattr(manager_type, "update_weights_from_tensor", None)
    if original is None or getattr(original, "_relax_shard_p2p_reply_forwarder", False):
        return

    @wraps(original)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        models = _resolve_manager_models(self)
        for model in models:
            model.__dict__.pop("_relax_shard_p2p_reply", None)
        try:
            result = original(self, *args, **kwargs)
            replies = [r for model in models if (r := model.__dict__.pop("_relax_shard_p2p_reply", None)) is not None]
            if replies and getattr(result, "success", True) is True:
                result.message = replies[0]
            return result
        finally:
            for model in models:
                model.__dict__.pop("_relax_shard_p2p_reply", None)

    wrapped._relax_shard_p2p_reply_forwarder = True
    setattr(manager_type, "update_weights_from_tensor", wrapped)
