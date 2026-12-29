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

import base64
import json
import re
import time
import zlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from functools import wraps
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import PrefixStore
from torch.multiprocessing.reductions import StorageWeakRef

from relax.distributed.checkpoint_service.backends.shard_p2p.common import (
    IPC_DTYPES,
    SHARD_P2P_LOADER,
    endpoint_identity_dict,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.protocol import (
    collective_steps_digest,
    compare_weight_fingerprints,
    decode_collective_steps_binary,
    decode_command,
    decode_dst_scatters_binary,
    deserialize_target_regions,
    encode_command,
    encode_src_dst_scatters_binary,
    encode_target_regions_blob,
    pack_rank_dst_chunks,
    unpack_rank_dst_chunks,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import (
    DEFAULT_SLOT_BYTES,
    RectOp,
    ReplicaCollectiveStep,
    TransferSlot,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.staging import (
    _QUARANTINED_RESOURCES,
    LocalIpcSignalChannel,
    MultiplexedIpcSignalChannel,
    ParamCap,
    ReplicaCollectiveCommError,
    StagingPool,
    _accel_module,
    _invert_collective_rects,
    _is_accel_device,
    _tms_disable_ctx,
    make_shm_name,
    resolve_hixl_fabric_mem,
    resolve_scatter_backend,
    resolve_transport_kind,
    run_receiver_slots_gpu,
    run_replica_collective_gpu,
    validate_collective_param_caps,
    validate_collective_rects_against_params,
    validate_param_caps,
    validate_slot_rects_against_params,
)
from relax.utils.distributed_utils import init_process_group
from relax.utils.logging_utils import get_logger

from .native_expert_layout import expert_location_fingerprint, is_eplb_dynamic, static_expert_layout
from .tp_shard_adapters import needs_native_refresh, target_parameter
from .tp_shard_layout import _linear_module, _target_regions, is_npu_fractal_nz


logger = get_logger(__name__)

_EXPERT_PARAM_RE = re.compile(
    r"(?P<module>.*\.experts)\.(?P<expert>\d+)\."
    r"(?P<projection>w[123]|gate_proj|down_proj|up_proj)\."
    r"(?P<suffix>weight|weight_scale_inv|scale|weight_packed|weight_scale)$"
)
_PROJ_MAP = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}
_UE8M0_ONE = 127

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
class _ReplicaCollective:
    pg: Any
    store: Any
    group_name: str
    digest: str
    group_rank: int
    world_size: int
    bucket_bytes: int
    bufs: tuple[torch.Tensor, torch.Tensor]
    steps: tuple[ReplicaCollectiveStep, ...]
    pack_rects: tuple[tuple[RectOp, ...], ...]
    param_caps: dict[str, ParamCap] = field(default_factory=dict)
    streams: tuple[Any, Any] | None = None
    events: tuple[Any, ...] | None = None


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
    eplb_dynamic: bool = False
    bound_eplb_fingerprint: str = ""
    slots: tuple[TransferSlot, ...] = ()
    slot_dst_keys: tuple[str, ...] = ()
    slot_param_caps: dict[str, ParamCap] = field(default_factory=dict)
    scatter_stream: Any = None
    allgather_group: Any = None
    allgather_leader_rank: int = -1
    allgather_params: tuple[str, ...] = ()
    local_channels: dict[int, LocalIpcSignalChannel] = field(default_factory=dict)
    relay_out_channels: dict[int, MultiplexedIpcSignalChannel] = field(default_factory=dict)
    relay_in_channels: dict[int, MultiplexedIpcSignalChannel] = field(default_factory=dict)
    transport_kind: str = "nixl"
    scatter_backend: str = "auto"
    collective_poisoned: bool = False
    coll: _ReplicaCollective | None = None

    def close_replica_collective(self, *, poison_on_error: bool = False, raise_on_error: bool = False) -> None:
        coll, self.coll = self.coll, None
        if coll is None or coll.pg is None:
            return
        if poison_on_error:
            self.collective_poisoned = True
            _QUARANTINED_RESOURCES.append((coll.pg, tuple(coll.bufs)))
            return
        try:
            dist.destroy_process_group(coll.pg)
        except Exception as exc:
            self.collective_poisoned = True
            _QUARANTINED_RESOURCES.append((coll.pg, tuple(coll.bufs)))
            logger.error("destroy_process_group failed on rollout_rank=%d: %s", self.rollout_rank, exc)
            if raise_on_error:
                raise


_encode_target_regions_blob = encode_target_regions_blob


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
        parameter = next(iter(names))
        if any(params[name] is not params[parameter] for name in names):
            continue
        # Either duplicate attribute/module aliases (e.g. Gemma3 duplicate refs or
        # Qwen3-VL `self.lm_head = self.model.embed_tokens`) or tied nn.Parameters
        # sharing the exact same Parameter object across modules: safe iff
        # candidate_specs maps exactly one HF source (unsharded) into this shared
        # storage; downstream `_linear_module`/`_target_regions` still validates the
        # module kind.
        if native_mappings is None:
            native_mappings = [target_parameter(model, hf) for hf in candidate_specs if ".experts." not in hf]
        selected = [mapping for mapping in native_mappings if mapping is not None and mapping[0] in names]
        if len(selected) == 1 and selected[0][1] is None:
            aliased.discard(selected[0][0])
    return aliased


def _supports_native_nz_reload(mod: torch.nn.Module, param: torch.Tensor) -> bool:
    """Return True when SGLang's native FusedMoE loader safely hot-reloads
    this NPU ``FRACTAL_NZ`` weight in place without corrupting its layout."""
    method = getattr(mod, "quant_method", None)
    if getattr(method, "supports_nz_weight_reload", False):
        return True
    # Relax's patched SGLang Turbo image stamps `_sglang_npu_fractal_nz` and
    # unpacks/repacks BF16, gated, non-padded, non-presharded, moe_tp_size=1
    # UnquantizedFusedMoEMethod experts in place during native hot-reload.
    return (
        bool(getattr(param, "_sglang_npu_fractal_nz", False))
        and type(method).__name__ == "UnquantizedFusedMoEMethod"
        and getattr(param, "dtype", None) == torch.bfloat16
        and getattr(param, "ndim", None) == 3
        and getattr(getattr(mod, "moe_runner_config", None), "is_gated", False) is True
        and not getattr(mod, "use_padded_loading", False)
        and not getattr(mod, "use_presharded_weights", False)
        and getattr(mod, "moe_tp_size", None) == 1
    )


def inspect_unsafe_npu_format_params(model: torch.nn.Module) -> list[str]:
    """Return any NPU `FusedMoE` weight parameters in non-ND / `FRACTAL_NZ`
    format whose native loader does not support safe NZ hot-reload."""
    params = dict(model.named_parameters(remove_duplicate=False))
    if not any(param.device.type == "npu" for param in params.values()):
        return []
    unsafe: list[str] = []
    modules = dict(model.named_modules(remove_duplicate=False))
    layout = static_expert_layout()
    fused_moe_cls = layout[0] if layout is not None else None
    for mod_name, mod in modules.items():
        if not (isinstance(mod, fused_moe_cls) if fused_moe_cls is not None else ("FusedMoE" in type(mod).__name__)):
            continue
        for suffix in ("w13_weight", "w2_weight"):
            pname = f"{mod_name}.{suffix}" if mod_name else suffix
            param = params.get(pname)
            if (
                param is not None
                and param.device.type == "npu"
                and is_npu_fractal_nz(param)
                and not _supports_native_nz_reload(mod, param)
            ):
                unsafe.append(pname)
    return sorted(unsafe)


def _fused_moe_targets(
    model: torch.nn.Module,
    candidate_specs: Mapping[str, Mapping[str, Any]],
    modules: Mapping[str, torch.nn.Module],
    params: Mapping[str, torch.nn.Parameter],
    aliased: set[str],
    rejected: set[str] | None = None,
    *,
    require_cuda: bool = False,
) -> list[dict[str, Any]]:
    """Extract address-free target regions for `FusedMoE` supporting:

    - BF16 (`UnquantizedFusedMoEMethod`)
    - Blockwise FP8 (`Fp8MoEMethod`, weights + FP32 `weight_scale_inv`)
    - Packed MXFP4 (`Mxfp4MoEMethod`, pristine unpadded `uint8` weights + scales)
    - EPLB / redundant experts (multiple physical slots across or within EP ranks).
    """
    expert_candidates = [(hf, spec) for hf, spec in sorted(candidate_specs.items()) if ".experts." in hf]
    if not expert_candidates:
        return []
    layout = static_expert_layout()
    remap = getattr(model, "remap_weight_name_to_dpsk_hf_format", None)
    mapper = getattr(model, "hf_to_sglang_mapper", None)

    def _reject(hf_name: str) -> None:
        if rejected is not None:
            rejected.add(hf_name)

    if layout is None:
        for hf, _spec in expert_candidates:
            _reject(hf)
        return []
    fused_moe, locations = layout

    results: list[dict[str, Any]] = []
    # Cache per-module resolution, validity, owned local experts, and per-(module, prefix, suffix)
    # parameter metadata so EP workers skip 98%+ of unowned experts in O(1) while preserving exact
    # module/param rejection semantics.
    _PREFIX_REMAPS = (
        ("model.language_model.layers.", "language_model.model.layers."),
        ("model.language_model.", "language_model.model."),
        ("model.language_model.", "language_model."),
        ("model.language_model.", "model."),
        ("language_model.layers.", "language_model.model.layers."),
        ("language_model.", ""),
    )
    resolved_mod_cache: dict[str, tuple[str, torch.nn.Module | None]] = {}
    mod_info_cache: dict[str, tuple[bool, Any, str, int, dict[int, list[int]]]] = {}
    param_info_cache: dict[tuple[str, str, str], tuple[bool, str, str, bool, torch.nn.Parameter | None]] = {}

    def _resolve_mod(raw_mod_name: str) -> tuple[str, torch.nn.Module | None]:
        cached = resolved_mod_cache.get(raw_mod_name)
        if cached is not None:
            return cached
        mod = modules.get(raw_mod_name)
        if mod is not None:
            res = (raw_mod_name, mod)
            resolved_mod_cache[raw_mod_name] = res
            return res
        for pfx, repl in _PREFIX_REMAPS:
            if raw_mod_name.startswith(pfx):
                cand = repl + raw_mod_name[len(pfx) :]
                if cand in modules:
                    res = (cand, modules[cand])
                    resolved_mod_cache[raw_mod_name] = res
                    return res
        res = (raw_mod_name, None)
        resolved_mod_cache[raw_mod_name] = res
        return res

    def _get_mod_info(mod_name: str, mod: torch.nn.Module) -> tuple[bool, Any, str, int, dict[int, list[int]]]:
        cached = mod_info_cache.get(mod_name)
        if cached is not None:
            return cached
        valid = not (
            not isinstance(mod, fused_moe)
            or getattr(mod, "scheme", None) is not None
            or getattr(mod, "use_triton_kernels", False)
            or getattr(mod, "use_presharded_weights", False)
            or getattr(mod, "num_fused_shared_experts", 0) != 0
            or not getattr(getattr(mod, "moe_runner_config", None), "is_gated", True)
        )
        method = getattr(mod, "quant_method", None)
        method_name = type(method).__name__
        num_logical = 0
        owned_map: dict[int, list[int]] = {}
        if valid:
            num_logical = mod._num_global_routed if locations is None else locations.num_logical_experts
            map_fn = mod._map_global_expert_id_to_local_expert_id
            if locations is None:
                for e in range(num_logical):
                    loc = map_fn(e)
                    if loc >= 0:
                        owned_map[e] = [loc]
            else:
                lid = mod.layer_id
                for e in range(num_logical):
                    phys = locations.logical_to_all_physical(lid, e, False)
                    owned = [loc for p in phys if (loc := map_fn(p)) >= 0]
                    if owned:
                        owned_map[e] = owned
        info = (valid, method, method_name, num_logical, owned_map)
        mod_info_cache[mod_name] = info
        return info

    def _get_param_info(
        mod_name: str, mod: torch.nn.Module, method: Any, method_name: str, prefix: str, suffix: str
    ) -> tuple[bool, str, str, bool, torch.nn.Parameter | None]:
        key = (mod_name, prefix, suffix)
        cached = param_info_cache.get(key)
        if cached is not None:
            return cached
        if method_name == "UnquantizedFusedMoEMethod":
            if suffix != "weight":
                res = (False, "", "", False, None)
                param_info_cache[key] = res
                return res
            param_name = f"{mod_name}.{prefix}_weight"
            expected_dtype = torch.bfloat16
            swap = bool(getattr(mod, "use_flashinfer_trtllm_moe", False)) ^ bool(
                getattr(method, "load_up_proj_weight_first", False)
            )
        elif method_name == "Fp8MoEMethod":
            if (
                not getattr(method, "block_quant", False)
                or getattr(method, "is_fp4_expert", False)
                or getattr(method, "use_mxfp8", False)
                or getattr(method, "use_marlin", False)
                or getattr(method, "use_aiter_and_is_supported", False)
            ):
                res = (False, "", "", False, None)
                param_info_cache[key] = res
                return res
            if suffix == "weight":
                param_name = f"{mod_name}.{prefix}_weight"
                expected_dtype = torch.float8_e4m3fn
            elif suffix in ("weight_scale_inv", "scale"):
                param_name = f"{mod_name}.{prefix}_weight_scale_inv"
                expected_dtype = torch.float32
            else:
                res = (False, "", "", False, None)
                param_info_cache[key] = res
                return res
            swap = bool(getattr(method, "load_up_proj_weight_first", False)) ^ bool(
                getattr(mod, "use_flashinfer_trtllm_moe", False)
            )
        elif method_name == "Mxfp4MoEMethod":
            if not getattr(mod, "_mxfp4_loading", True):
                res = (False, "", "", False, None)
                param_info_cache[key] = res
                return res
            if suffix == "weight_packed":
                param_name = f"{mod_name}.{prefix}_weight"
            elif suffix == "weight_scale":
                param_name = f"{mod_name}.{prefix}_weight_scale"
            else:
                res = (False, "", "", False, None)
                param_info_cache[key] = res
                return res
            expected_dtype = torch.uint8
            swap = bool(getattr(method, "load_up_proj_weight_first", False))
        else:
            res = (False, "", "", False, None)
            param_info_cache[key] = res
            return res

        if param_name in aliased:
            res = (False, "", "", False, None)
            param_info_cache[key] = res
            return res
        param = params.get(param_name)
        if (
            param is None
            or (require_cuda and not _is_accel_device(param.device))
            or param.dtype != expected_dtype
            or param.ndim != 3
            or not param.is_contiguous()
            or getattr(param, "is_transposed", False)
            or getattr(param, "is_shuffled", False)
            or getattr(param, "format_ue8m0", False)
            or getattr(param, "weight_padded", False)
            or getattr(param, "_sglang_require_global_experts", False)
            or is_npu_fractal_nz(param)
        ):
            res = (False, "", "", False, None)
            param_info_cache[key] = res
            return res
        res = (True, param_name, str(expected_dtype), swap, param)
        param_info_cache[key] = res
        return res

    for hf, spec in expert_candidates:
        spec_dtype = spec.get("dtype")
        if spec_dtype not in IPC_DTYPES:
            continue
        name = remap(hf) if remap is not None else hf
        if mapper is not None:
            mapped = mapper.apply_list([name])
            if not mapped:
                continue
            name = mapped[0]
        match = _EXPERT_PARAM_RE.fullmatch(name)
        if match is None:
            continue
        module_name, module = _resolve_mod(match["module"])
        if module is None:
            continue
        valid_mod, method, method_name, num_logical, owned_map = _get_mod_info(module_name, module)
        if not valid_mod:
            _reject(hf)
            continue

        projection = _PROJ_MAP.get(match["projection"], match["projection"])
        suffix = match["suffix"]
        prefix = "w2" if projection == "w2" else "w13"
        param_ok, param_name, expected_dtype_str, swap, param = _get_param_info(
            module_name, module, method, method_name, prefix, suffix
        )
        if not param_ok or param is None or spec_dtype != expected_dtype_str:
            _reject(hf)
            continue

        expert = int(match["expert"])
        if expert >= num_logical:
            _reject(hf)
            continue
        owned = owned_map.get(expert)
        if not owned:
            continue
        if len(set(owned)) != len(owned):
            _reject(hf)
            continue

        source_shape = list(spec["shape"])
        if len(source_shape) != 2:
            _reject(hf)
            continue
        _, rows, columns = param.shape
        gate_or_up = projection != "w2"
        if any(local_expert >= param.shape[0] for local_expert in owned) or (gate_or_up and rows % 2):
            _reject(hf)
            continue
        shape = [rows // 2 if gate_or_up else rows, columns]
        axis = 0 if gate_or_up else 1
        expected = shape.copy()
        expected[axis] *= module.moe_tp_size
        offset = [0, 0]
        offset[axis] = module.moe_tp_rank * shape[axis]
        if source_shape != expected:
            # TRT-LLM's BF16 loader uses the padded TP stride, including
            # whole zero-only ranks (e.g. 1536 / TP8 rounds 192 to 256).
            # Never send into padding or treat it as a logical source slice.
            if not (
                method_name == "UnquantizedFusedMoEMethod"
                and getattr(module, "use_flashinfer_trtllm_moe", False)
                and getattr(module, "use_padded_loading", False)
                and source_shape[1 - axis] == expected[1 - axis]
                and 0 < source_shape[axis] < expected[axis]
                and source_shape[axis] % module.moe_tp_size == 0
                and (source_shape[axis] // module.moe_tp_size + 127) // 128 * 128 == shape[axis]
                and source_shape[axis] % shape[axis] == 0
            ):
                _reject(hf)
                continue
            if offset[axis] >= source_shape[axis]:
                continue
        dest_row = (projection == ("w1" if swap else "w3")) * shape[0] if gate_or_up else 0
        itemsize = param.element_size()
        nbytes = param.numel() * itemsize
        dtype_str = str(param.dtype)
        for local_expert in owned:
            results.append(
                {
                    "hf": hf,
                    "param": param_name,
                    "global_shape": source_shape,
                    "offset": offset,
                    "shape": shape,
                    "storage_offset": local_expert * rows * columns + dest_row * columns,
                    "stride": columns,
                    "dtype": dtype_str,
                    "itemsize": itemsize,
                    "nbytes": nbytes,
                }
            )
    return results


_bf16_fused_moe_targets = _fused_moe_targets


_EMBED_WEIGHT_SUFFIXES = ("embed_tokens.weight", "word_embeddings.weight", "tok_embeddings.weight")
_HEAD_WEIGHT_SUFFIXES = ("lm_head.weight", "shared_head.head.weight")


def _matches_weight_suffix(name: str, suffixes: tuple[str, ...]) -> bool:
    return any(name == suffix or name.endswith("." + suffix) for suffix in suffixes)


def _model_ties_word_embeddings(model: torch.nn.Module) -> bool:
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) or getattr(getattr(model, "language_model", None), "config", None)
    tie_flags = [
        bool(val)
        for c in (cfg, text_cfg)
        if c is not None and (val := getattr(c, "tie_word_embeddings", None)) is not None
    ]
    return not tie_flags or any(tie_flags)


def _unshared_draft_logical_rejections(
    model: torch.nn.Module,
    params: Mapping[str, torch.nn.Parameter],
    candidate_specs: Mapping[str, Mapping[str, Any]],
    draft_models: Sequence[torch.nn.Module],
) -> set[str]:
    """Reject embed/lm_head keys from target-only Shard P2P when an attached
    draft runner owns an unshared copy (e.g. PP > 1 draft embedding or a
    cloned hot_token_id lm_head) so native fallback updates both runners."""
    if not draft_models:
        return set()
    target_storage_ptrs = {p.untyped_storage().data_ptr() for p in params.values() if p.numel() > 0}
    unshared_embed = False
    unshared_head = False
    for draft_model in draft_models:
        for d_name, d_param in draft_model.named_parameters(remove_duplicate=False):
            if d_param.numel() == 0:
                continue
            if d_param.untyped_storage().data_ptr() in target_storage_ptrs:
                continue
            if _matches_weight_suffix(d_name, _EMBED_WEIGHT_SUFFIXES):
                unshared_embed = True
            elif _matches_weight_suffix(d_name, _HEAD_WEIGHT_SUFFIXES):
                unshared_head = True
    if not (unshared_embed or unshared_head):
        return set()
    reject_embed = unshared_embed or (
        unshared_head
        and not any(_matches_weight_suffix(hf, _HEAD_WEIGHT_SUFFIXES) for hf in candidate_specs)
        and _model_ties_word_embeddings(model)
    )
    out: set[str] = set()
    for hf in candidate_specs:
        if reject_embed and _matches_weight_suffix(hf, _EMBED_WEIGHT_SUFFIXES):
            out.add(hf)
        elif unshared_head and _matches_weight_suffix(hf, _HEAD_WEIGHT_SUFFIXES):
            out.add(hf)
    return out


@torch.no_grad()
def describe_target_regions_with_rejections(
    model: torch.nn.Module,
    tp_rank: int,
    candidate_specs: Mapping[str, Mapping[str, Any]],
    *,
    valid_tp_pairs: set[tuple[int, int]] | None = None,
    draft_models: Sequence[torch.nn.Module] | None = None,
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
    has_accel = any(_is_accel_device(p.device) for p in params.values())
    aliased = _find_aliased_params(model, params, modules, candidate_specs)
    active_drafts = (
        tuple(draft_models)
        if draft_models is not None
        else tuple(getattr(model, "_relax_shard_p2p_draft_models", ()) or ())
    )
    draft_rejected = _unshared_draft_logical_rejections(model, params, candidate_specs, active_drafts)

    results: list[dict[str, Any]] = []
    rejected: set[str] = set(draft_rejected)
    # 1. Ordinary BF16/FP8 TP / GDN / QKV / Merged MLP / VocabParallelEmbedding / ParallelLMHead / Replicated
    #    (skip `.experts.` routed-expert candidates handled exclusively by `_fused_moe_targets`).
    for hf, spec in sorted(candidate_specs.items()):
        if ".experts." in hf or hf in draft_rejected:
            continue
        mapping = target_parameter(model, hf)
        if mapping is None:
            continue
        name, shard = mapping
        param = params.get(name)
        module = modules.get(name.rpartition(".")[0])
        if param is None or module is None:
            # Under PP>1 with tie_word_embeddings=True, PP0 owns embed_tokens while the
            # last PP stage owns a separate ParallelLMHead fed by the same logical HF
            # embed_tokens key. Reject that logical key on the last stage so native sync
            # writes both PP stages instead of silently leaving lm_head zeroed.
            if (name.endswith("embed_tokens.weight") or name.endswith("word_embeddings.weight")) and not any(
                c.endswith("lm_head.weight") for c in candidate_specs
            ):
                if any(p_name.endswith("lm_head.weight") for p_name in params) and _model_ties_word_embeddings(model):
                    rejected.add(hf)
            continue
        if name in aliased:
            rejected.add(hf)
            continue
        kind = _linear_module(module, param, tp_rank, valid_tp_pairs=valid_tp_pairs, require_cuda=has_accel)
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

    # 2. BF16 / FP8 / MXFP4 FusedMoE (with EPLB redundant-slot support)
    results.extend(
        _fused_moe_targets(model, candidate_specs, modules, params, aliased, rejected=rejected, require_cuda=has_accel)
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


def _primary_model_device(model: torch.nn.Module) -> torch.device:
    model_params = list(model.parameters())
    return next((p.device for p in model_params if _is_accel_device(p.device)), model_params[0].device)


def _ensure_receiver_state(
    model: torch.nn.Module,
    *,
    slot_bytes: int,
    allocate_rx: bool,
    allocate_static_meta: bool,
    rollout_rank: int,
    tp_rank: int,
    pp_rank: int,
    replica_id: int,
    transport_kind: str | None = None,
) -> _ShardP2PReceiverState:
    device = _primary_model_device(model)
    eff_transport = resolve_transport_kind(device, transport_kind)
    state: _ShardP2PReceiverState | None = getattr(model, "_relax_shard_p2p_state", None)
    if state is not None and (state.pool.poisoned or state.collective_poisoned):
        raise RuntimeError(f"Rollout rank={state.rollout_rank} StagingPool is poisoned; worker restart required")
    if state is None or state.pool.slot_bytes != slot_bytes or state.transport_kind != eff_transport:
        if state is not None:
            state.close_replica_collective(raise_on_error=True)
            state.pool.close()
        pool = StagingPool(
            device,
            slot_bytes=slot_bytes,
            allocate_h2d=False,
            allocate_tx=False,
            allocate_rx=allocate_rx,
            allocate_static_meta=allocate_static_meta,
            agent_prefix=f"rollout-sp2p-p{pp_rank}-t{tp_rank}",
            transport_kind=eff_transport,
        )
        state = _ShardP2PReceiverState(
            pool=pool,
            rollout_rank=rollout_rank,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
            replica_id=replica_id,
            identity=endpoint_identity_dict(device),
            needs_native_refresh=needs_native_refresh(model),
            transport_kind=eff_transport,
        )
        model._relax_shard_p2p_state = state
    else:
        state.rollout_rank = rollout_rank
        state.tp_rank = tp_rank
        state.pp_rank = pp_rank
        state.replica_id = replica_id
        state.needs_native_refresh = needs_native_refresh(model)
        if allocate_rx:
            state.pool.ensure_rx_allocated(
                agent_prefix=f"rollout-sp2p-p{pp_rank}-t{tp_rank}", transport_kind=eff_transport
            )
    return state


def _handle_init_endpoint(
    model: torch.nn.Module, cmd: Mapping[str, Any], tp_rank: int, pp_rank: int, local_rank: int
) -> dict[str, Any]:
    slot_bytes = int(cmd.get("slot_bytes", DEFAULT_SLOT_BYTES))
    allocate_rx = bool(cmd.get("allocate_rx", True))
    transport_kind = cmd.get("transport_kind")
    candidate_specs_blob = cmd.get("candidate_specs_blob")
    if candidate_specs_blob:
        candidate_specs = json.loads(zlib.decompress(base64.b64decode(candidate_specs_blob)).decode("utf-8"))
    else:
        candidate_specs = cmd.get("candidate_specs") or {}
    rollout_rank = int(cmd.get("base_rollout_rank", 0)) + local_rank
    state = _ensure_receiver_state(
        model,
        slot_bytes=slot_bytes,
        allocate_rx=allocate_rx,
        allocate_static_meta=True,
        rollout_rank=rollout_rank,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        replica_id=int(cmd.get("replica_id", 0)),
        transport_kind=str(transport_kind) if transport_kind else None,
    )

    eplb_dyn = is_eplb_dynamic()
    eplb_fp = expert_location_fingerprint()
    if eplb_dyn and not eplb_fp:
        raise RuntimeError("Dynamic EPLB is enabled on Rollout, but expert_location_fingerprint is empty")
    target_regions, rejected_logical_params = (
        describe_target_regions_with_rejections(model, tp_rank, candidate_specs) if candidate_specs else ([], [])
    )
    dev = state.pool.device
    reply: dict[str, Any] = {
        "rollout_rank": state.rollout_rank,
        "tp_rank": state.tp_rank,
        "pp_rank": state.pp_rank,
        "replica_id": state.replica_id,
        "identity": state.identity,
        "endpoint": state.pool.endpoint_metadata(),
        "params": _describe_model_params(model),
        "rejected_logical_params": rejected_logical_params,
        "unsafe_npu_format_params": inspect_unsafe_npu_format_params(model),
        "needs_native_refresh": state.needs_native_refresh,
        "eplb_dynamic": eplb_dyn,
        "eplb_fingerprint": eplb_fp,
        "capabilities": {
            "device_ipc": _is_accel_device(dev),
            "hixl_fabric_mem": resolve_hixl_fabric_mem(dev) if state.transport_kind == "hixl" else False,
            "scatter_backend": resolve_scatter_backend(dev),
            "replica_collective_version": 1,
        },
    }
    if len(target_regions) >= 256:
        reply["target_regions_blob"] = _encode_target_regions_blob(target_regions)
    else:
        reply["target_regions"] = target_regions
    return reply


def _handle_prepare_rx_and_relay(model: torch.nn.Module, cmd: Mapping[str, Any]) -> dict[str, Any]:
    state: _ShardP2PReceiverState = model._relax_shard_p2p_state
    my_key = str(state.rollout_rank)
    ensure_rx_ranks = {int(r) for r in cmd.get("ensure_rx_ranks", ())}
    reqs = cmd.get("relay_requests_by_rank", {}).get(my_key, [])
    transport_kind = cmd.get("transport_kind")
    if state.rollout_rank in ensure_rx_ranks or reqs:
        state.pool.ensure_rx_allocated(
            agent_prefix=f"rollout-sp2p-p{state.pp_rank}-t{state.tp_rank}",
            transport_kind=str(transport_kind) if transport_kind else state.transport_kind,
        )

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
    if _is_accel_device(state.pool.device) and unique_followers:
        for follower_r in sorted(unique_followers):
            exports[str(follower_r)] = state.pool.export_rx_ipc()
    return {
        "rollout_rank": state.rollout_rank,
        "endpoint": state.pool.endpoint_metadata(),
        "relay_ipc_exports": exports,
        "relay_shm_names": relay_shm_names,
    }


def _sync_collective_peer_status(
    coll_store: Any,
    key_prefix: str,
    group_rank: int,
    world_size: int,
    local_err: str | None,
    *,
    timeout_s: float = 120.0,
) -> str | None:
    """Atomic shared-decision barrier via TCPStore before HCCL/NCCL collectives.

    Transitions ``<key_prefix>:decision`` exactly once from empty to either
    ``commit`` (when all ``world_size`` healthy members arrive before any abort)
    or ``abort:<reason>`` (when any member fails locally or times out). Every
    member — including a latecomer arriving after a peer timed out — observes
    the same final decision and never enters a blocking collective alone.
    """
    if coll_store is None or world_size <= 1:
        return local_err
    dec_key = f"{key_prefix}:decision"
    ready_key = f"{key_prefix}:ready"

    def _decode(raw: Any) -> str:
        return raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)

    if local_err is not None:
        try:
            coll_store.compare_set(dec_key, "", f"abort:rank={group_rank}: {local_err[:200]}")
        except Exception:
            pass
        return local_err
    cnt = int(coll_store.add(ready_key, 1))
    if cnt >= world_size:
        dec = _decode(coll_store.compare_set(dec_key, "", "commit"))
    else:
        try:
            coll_store.wait([dec_key], timedelta(seconds=max(0.05, float(timeout_s))))
            dec = _decode(coll_store.get(dec_key))
        except Exception:
            dec = _decode(
                coll_store.compare_set(
                    dec_key, "", f"abort:rank={group_rank} timed out waiting for peers ({timeout_s:.1f}s)"
                )
            )
    if dec == "commit":
        return None
    return f"replica collective aborted: {dec.removeprefix('abort:')}"


def _handle_bind_schedule(model: torch.nn.Module, cmd: Mapping[str, Any], tp_rank: int) -> dict[str, Any]:
    state: _ShardP2PReceiverState = model._relax_shard_p2p_state
    my_key = str(state.rollout_rank)
    coll_cfg = (cmd.get("replica_collective_by_dst") or {}).get(my_key)
    prep_err: str | None = None
    coll_steps: tuple[Any, ...] = ()
    param_caps: dict[str, ParamCap] = {}
    pack_rects: tuple[Any, ...] = ()
    coll_digest = ""
    buf0: torch.Tensor | None = None
    buf1: torch.Tensor | None = None
    coll_streams: tuple[Any, Any] | None = None
    coll_events: tuple[Any, ...] | None = None
    try:
        if state.pool.poisoned or state.collective_poisoned:
            raise RuntimeError(f"Rollout rank={state.rollout_rank} StagingPool is poisoned; worker restart required")
        state.close_replica_collective(raise_on_error=True)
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
        peer_map = {int(src_rank_str): peer_meta for src_rank_str, peer_meta in actor_endpoints.items()}
        sorted_peers = sorted(peer_map)
        rot = state.rollout_rank % len(sorted_peers) if len(sorted_peers) > 1 else 0
        state.pool.sync_peers(peer_map, peer_order=sorted_peers[rot:] + sorted_peers[:rot])
        state.pool.clear_live_pack_cache()
        slots_bin_by_dst = cmd.get("slots_bin_by_dst") or {}
        param_table = cmd.get("param_table") or ()
        state.slots = decode_dst_scatters_binary(slots_bin_by_dst.get(my_key, ""), state.rollout_rank, param_table)
        state.slot_dst_keys = tuple(
            dict.fromkeys(
                op.dst_key
                for s in state.slots
                for rects in (
                    s.local_ipc_scatters.get(state.rollout_rank, ()),
                    s.remote_scatters.get(state.rollout_rank, ()),
                )
                for op in rects
            )
        )
        if _is_accel_device(state.pool.device) and state.scatter_stream is None:
            with _tms_disable_ctx():
                _accel_module(state.pool.device).set_device(state.pool.device)
                state.scatter_stream = _accel_module(state.pool.device).Stream(device=state.pool.device)
        state.scatter_backend = resolve_scatter_backend(state.pool.device, cmd.get("scatter_backend"))
        state.topology_fingerprint = str(cmd.get("topology_fingerprint", ""))
        state.eplb_dynamic = bool(cmd.get("eplb_dynamic", False)) or is_eplb_dynamic()
        eplb_fps_map = cmd.get("eplb_fingerprints_by_dst")
        if isinstance(eplb_fps_map, Mapping) and my_key in eplb_fps_map:
            state.bound_eplb_fingerprint = str(eplb_fps_map[my_key])
        else:
            state.bound_eplb_fingerprint = expert_location_fingerprint()
        if state.eplb_dynamic and not state.bound_eplb_fingerprint:
            raise RuntimeError("Dynamic EPLB bind_schedule requires a non-empty expert_location_fingerprint")
        state.allgather_leader_rank = int(cmd.get("rank_to_leader", {}).get(my_key, state.rollout_rank))
        state.allgather_params = tuple(cmd.get("allgather_params", ()))
        live_params = {n: p.detach() for n, p in model.named_parameters(remove_duplicate=False)}
        state.slot_param_caps = {}
        if state.slots:
            validate_slot_rects_against_params(
                state.slots,
                state.rollout_rank,
                live_params,
                expected_device=state.pool.device,
                param_caps_out=state.slot_param_caps,
            )
        if coll_cfg:
            gname = str(coll_cfg["group_name"])
            grank = int(coll_cfg["group_rank"])
            wsize = int(coll_cfg["world_size"])
            bbytes = int(coll_cfg["bucket_bytes"])
            device = state.pool.device
            coll_steps = decode_collective_steps_binary(
                str(coll_cfg.get("steps_bin", "")),
                param_table,
                bucket_bytes=bbytes,
                world_size=wsize,
                require_non_empty=True,
            )
            validate_collective_rects_against_params(
                coll_steps,
                live_params,
                bucket_bytes=bbytes,
                expected_device=device,
                param_caps_out=param_caps,
            )
            pack_rects = tuple(
                _invert_collective_rects(s.unpack_rects) if s.owner_group_rank == grank else () for s in coll_steps
            )
            coll_digest = collective_steps_digest(gname, grank, wsize, bbytes, coll_steps)
            with _tms_disable_ctx():
                if _is_accel_device(device):
                    dev_mod = _accel_module(device)
                    dev_mod.set_device(device)
                    coll_streams = (dev_mod.Stream(device=device), dev_mod.Stream(device=device))
                    coll_events = tuple(dev_mod.Event() for _ in range(5))
                    cur_s = dev_mod.current_stream(device)
                    for ev in coll_events:
                        ev.record(cur_s)
                buf0, buf1 = (
                    torch.zeros(bbytes, dtype=torch.uint8, device=device),
                    torch.zeros(bbytes, dtype=torch.uint8, device=device),
                )
    except Exception as exc:
        if not coll_cfg:
            raise
        prep_err = str(exc) or type(exc).__name__

    if coll_cfg:
        mip = str(coll_cfg["master_ip"])
        mport = int(coll_cfg["master_port"])
        gname = str(coll_cfg["group_name"])
        grank = int(coll_cfg["group_rank"])
        wsize = int(coll_cfg["world_size"])
        bbytes = int(coll_cfg["bucket_bytes"])
        device = state.pool.device
        coll_backend = "hccl" if device.type == "npu" else ("nccl" if device.type == "cuda" else "gloo")
        coll_pg = None
        try:
            coll_store = dist.TCPStore(
                host_name=mip, port=mport, is_master=False, wait_for_workers=False, timeout=timedelta(seconds=120)
            )
            gate_err = _sync_collective_peer_status(coll_store, f"{gname}:bind", grank, wsize, prep_err)
            if gate_err is not None:
                raise RuntimeError(gate_err)
            assert buf0 is not None and buf1 is not None
            with _tms_disable_ctx():
                coll_pg = init_process_group(
                    backend=coll_backend,
                    store=PrefixStore(gname, coll_store),
                    world_size=wsize,
                    rank=grank,
                    group_name=gname,
                    timeout=timedelta(seconds=120),
                )
                dist.broadcast(buf0[:1], src=0, group=coll_pg)
                if _is_accel_device(device):
                    _accel_module(device).current_stream(device).synchronize()
        except Exception:
            if coll_pg is not None:
                state.collective_poisoned = True
                _QUARANTINED_RESOURCES.append((coll_pg, tuple(b for b in (buf0, buf1) if b is not None)))
            raise
        state.coll = _ReplicaCollective(
            coll_pg,
            coll_store,
            gname,
            coll_digest,
            grank,
            wsize,
            bbytes,
            (buf0, buf1),
            coll_steps,
            pack_rects,
            param_caps=param_caps,
            streams=coll_streams,
            events=coll_events,
        )

    return {
        "rollout_rank": state.rollout_rank,
        "bound_slots": len(state.slots),
        "replica_collective_group": state.coll.group_name if state.coll is not None else "",
        "collective_steps": len(state.coll.steps) if state.coll is not None else 0,
        "collective_digest": state.coll.digest if state.coll is not None else "",
        "topology_fingerprint": state.topology_fingerprint,
        "eplb_fingerprint": state.bound_eplb_fingerprint,
    }


def _handle_check_eplb_layout(model: torch.nn.Module) -> dict[str, Any]:
    """Return this worker's live EPLB expert placement fingerprint and whether
    it diverged from the bound schedule."""
    state: _ShardP2PReceiverState | None = getattr(model, "_relax_shard_p2p_state", None)
    cur_fp = expert_location_fingerprint()
    bound_fp = state.bound_eplb_fingerprint if state is not None else ""
    return {
        "rollout_rank": state.rollout_rank if state is not None else -1,
        "eplb_fingerprint": cur_fp,
        "changed": bool(state is not None and (not cur_fp or not bound_fp or cur_fp != bound_fp)),
    }


def _run_native_post_load_refresh(model: torch.nn.Module) -> None:
    """Refresh derived SGLang weight caches (MLA `w_kc`/`w_vc` via
    `post_load_weights()`, Qwen3.5/etc. via `load_weights([])`)."""
    lang = getattr(model, "language_model", model)
    if getattr(lang, "_relax_defer_post_load", False):
        return
    # A V4.1 online bucket already refreshes sinks and mHC and finalizes Engram.
    # An empty full load would report every directly updated weight as missing.
    load_bucket = getattr(model, "load_npu_weight_bucket", None)
    if callable(load_bucket) and getattr(getattr(model, "config", None), "model_type", None) == "deepseek_v41":
        load_bucket([])
        return
    post_load = getattr(model, "post_load_weights", None)
    has_post_load = callable(post_load)
    if has_post_load:
        post_load()
    if hasattr(model, "load_weights"):
        mod = type(model).__module__
        if not has_post_load or mod.startswith(
            (
                "sglang.srt.models.qwen3_5",
                "sglang.srt.models.qwen4_exp",
                "sglang.srt.models.deepseek_v4",
                "sglang.srt.models.kimi_k3",
            )
        ):
            model.load_weights([])


def _handle_execute_sync(model: torch.nn.Module, cmd: Mapping[str, Any]) -> dict[str, Any]:
    state: _ShardP2PReceiverState = model._relax_shard_p2p_state
    version = int(cmd["version"])
    timeout_s = float(cmd.get("timeout_s", 120.0))
    verify = bool(cmd.get("verify", False))
    t_recv0 = time.monotonic()
    recv_profile: dict[str, Any] = {}
    has_coll = bool(state.coll is not None and state.coll.steps and state.coll.pg is not None)
    live_params: dict[str, torch.Tensor] = {}
    coll_param_ptrs: dict[str, int] | None = None
    coll_buf_ptrs: list[int] | None = None
    stage1_err: str | None = None
    try:
        if state.pool.poisoned or state.collective_poisoned:
            raise RuntimeError(f"Rollout rank={state.rollout_rank} StagingPool is poisoned; worker restart required")
        if state.eplb_dynamic or state.bound_eplb_fingerprint:
            live_eplb_fp = expert_location_fingerprint()
            if not state.bound_eplb_fingerprint or not live_eplb_fp or live_eplb_fp != state.bound_eplb_fingerprint:
                raise RuntimeError(
                    f"EPLB expert layout changed or unavailable after bind_schedule "
                    f"(bound={state.bound_eplb_fingerprint[:12]}, live={live_eplb_fp[:12]}); rebind required"
                )
        live_params = {name: p.detach() for name, p in model.named_parameters(remove_duplicate=False)}
        if state.slot_param_caps:
            validate_param_caps(state.slot_param_caps, live_params, expected_device=state.pool.device)
        if state.coll is not None and state.coll.steps and state.coll.param_caps:
            coll_param_ptrs, coll_buf_ptrs = validate_collective_param_caps(
                state.coll.param_caps,
                live_params,
                bucket_bytes=state.coll.bucket_bytes,
                coll_bufs=state.coll.bufs,
                expected_device=state.pool.device,
            )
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
                    (src_r, relay_r, ver, sid)
                    for relay_r, ch in relay_in.items()
                    for src_r, ver, sid in ch.poll_ready()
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
                scatter_backend=state.scatter_backend,
                timeout_s=timeout_s,
                verify=verify,
                profile_out=recv_profile,
                scatter_stream=state.scatter_stream,
                referenced_dst_keys=state.slot_dst_keys or None,
            )
    except Exception as exc:
        if not has_coll:
            raise
        stage1_err = str(exc) or type(exc).__name__

    if has_coll:
        assert state.coll is not None and state.coll.pg is not None
        gate_err = _sync_collective_peer_status(
            state.coll.store,
            f"{state.coll.group_name}:v{version}",
            state.coll.group_rank,
            state.coll.world_size,
            stage1_err,
            timeout_s=max(120.0, float(timeout_s)),
        )
        if gate_err is not None:
            raise RuntimeError(gate_err)
        try:
            run_replica_collective_gpu(
                state.pool,
                state.coll.steps,
                state.coll.group_rank,
                state.coll.pg,
                state.coll.bufs,
                live_params,
                pack_rects_by_step=state.coll.pack_rects,
                scatter_backend=state.scatter_backend,
                verify=verify,
                profile_out=recv_profile,
                copy_stream=state.coll.streams[0] if state.coll.streams is not None else None,
                comm_stream=state.coll.streams[1] if state.coll.streams is not None else None,
                events=state.coll.events,
                param_ptrs=coll_param_ptrs,
                buf_ptrs=coll_buf_ptrs,
            )
        except ReplicaCollectiveCommError:
            state.close_replica_collective(poison_on_error=True)
            raise
    if state.needs_native_refresh:
        _run_native_post_load_refresh(model)
    if state.pool.device.type == "npu":
        try:
            from relax.backends.sglang.npu_linear_attn_patch import refresh_npu_linear_attn_conv_cache

            refresh_npu_linear_attn_conv_cache(model)
        except Exception:
            logger.debug("Optional NPU linear-attn conv cache refresh skipped", exc_info=True)
    return {
        "rollout_rank": state.rollout_rank,
        "version": version,
        "slots_applied": len(state.slots),
        "verified": verify,
        "recv_s": round(time.monotonic() - t_recv0, 3),
        "recv_profile": recv_profile,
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
    """Return fast device-native bitwise fingerprints for all CUDA/NPU
    parameters (~0.15s, 0 CPU copies), including attached draft runner
    parameters under ``draft.*`` when speculative decoding is active.

    CPU-offloaded host tables (e.g., Qwen4ExpPinnedHostEmbedding) are never
    touched by Shard P2P and are skipped when accelerator parameters are present
    so audit RPCs do not block hashing tens of GB in host memory.
    """
    params = list(model.named_parameters())
    draft_models = tuple(getattr(model, "_relax_shard_p2p_draft_models", ()) or ())
    draft_params = [list(draft_model.named_parameters()) for draft_model in draft_models]
    accel_types = {p.device.type for plist in (params, *draft_params) for _, p in plist if _is_accel_device(p.device)}
    for dev_type in accel_types:
        _accel_module(dev_type).synchronize()
    has_accel = bool(accel_types)
    fps: dict[str, list[int]] = {}
    for name, param in params:
        if has_accel and not _is_accel_device(param.device):
            continue
        fps[name] = tensor_bitwise_fingerprint(param)
    for draft_idx, plist in enumerate(draft_params):
        prefix = "draft." if draft_idx == 0 else f"draft{draft_idx}."
        for name, param in plist:
            if has_accel and not _is_accel_device(param.device):
                continue
            fps[f"{prefix}{name}"] = tensor_bitwise_fingerprint(param)
    return {"tp_rank": tp_rank, "fingerprints": fps}


def _zero_model_params(model: torch.nn.Module, *, has_accel: bool) -> int:
    count = 0
    hy4 = type(model).__name__ == "HYV4FlashForConditionalGeneration"
    for name, param in model.named_parameters():
        if has_accel and not _is_accel_device(param.device):
            continue
        # HY4 restores these assets solely from the base checkpoint. Keep
        # them in both fingerprints, but never erase them between passes.
        if hy4 and (
            name.startswith("visual.")
            or name.endswith(
                (".engram_layer.multi_head_embedding.weight", ".engram_layer.multi_head_embedding.weight_scale_inv")
            )
        ):
            continue
        param.detach().zero_()
        count += 1
    for mod in model.modules():
        method = getattr(mod, "quant_method", None)
        restore = getattr(method, "restore_weights_before_loading", None)
        if callable(restore) and getattr(mod, "_mxfp4_pristine_params", None) is not None:
            mod._mxfp4_loading = False
            restore(mod)
        elif type(method).__name__ == "Mxfp4MoEMethod":
            for sname in ("w13_weight_scale", "w2_weight_scale"):
                sparam = getattr(mod, sname, None)
                if isinstance(sparam, torch.nn.Parameter) and (not has_accel or _is_accel_device(sparam.device)):
                    sparam.detach().fill_(_UE8M0_ONE)
    return count


def _handle_zero_params(
    model: torch.nn.Module, tp_rank: int, *, zero_draft: bool = False, updated_only: bool = False
) -> dict[str, Any]:
    """Zero selected CUDA/NPU model parameters in-place before Shard P2P consistency-
    check pass (preserving CPU-offloaded host tables untouched by Shard P2P and
    restoring MXFP4 pristine synthetic biases / `_UE8M0_ONE` scale padding that
    native loading does not overwrite)."""
    active_models = (model, *(getattr(model, "_relax_shard_p2p_draft_models", ()) or ())) if zero_draft else (model,)
    accel_types = {p.device.type for m in active_models for _, p in m.named_parameters() if _is_accel_device(p.device)}
    has_accel = bool(accel_types)
    if updated_only:
        # Frozen V4.1 assets have no sender. Clear exactly the parameters that
        # the native loader wrote, so a missing direct write remains visible.
        targets = model.__dict__.pop("_relax_native_targets", None)
        valid = (p for p in model.parameters() if not has_accel or _is_accel_device(p.device))
        if not targets or not targets.issubset(valid):
            raise RuntimeError("Missing or invalid native destinations for partial Shard P2P audit")
        for param in targets:
            param.detach().zero_()
        count = len(targets)
    else:
        count = sum(_zero_model_params(m, has_accel=has_accel) for m in active_models)
    for dev_type in accel_types:
        _accel_module(dev_type).synchronize()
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
        elif op == "check_eplb_layout":
            reply = _handle_check_eplb_layout(model)
        elif op == "execute_sync":
            reply = _handle_execute_sync(model, cmd)
        elif op == "fingerprints":
            reply = _handle_fingerprints(model, tp_rank)
            reply["pp_rank"] = pp_rank
            reply["local_rank"] = local_rank
        elif op == "record_native_targets":
            model._relax_native_targets = set()
            reply = {"tp_rank": tp_rank, "recording": True}
        elif op == "zero_params":
            reply = _handle_zero_params(
                model, tp_rank, zero_draft=bool(cmd.get("zero_draft")), updated_only=bool(cmd.get("updated_only"))
            )
        elif op == "retire":
            state = getattr(model, "_relax_shard_p2p_state", None)
            if state is not None:
                was_poisoned = bool(state.pool.poisoned or state.collective_poisoned)
                state.close_replica_collective(raise_on_error=True)
                for ch_map in (state.local_channels, state.relay_out_channels, state.relay_in_channels):
                    for ch in ch_map.values():
                        ch.close()
                    ch_map.clear()
                state.pool.close()
                if was_poisoned or state.pool.poisoned or state.collective_poisoned:
                    raise RuntimeError(
                        f"Rollout rank={state.rollout_rank} Shard P2P state is poisoned after close; worker restart required"
                    )
                model.__dict__.pop("_relax_shard_p2p_state", None)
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


def _resolve_target_and_draft_models(manager: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    selector = getattr(manager, "_select_runners", None)
    if callable(selector):
        targets = tuple(runner.weight_updater.get_model() for _, runner in selector("target"))
        drafts = tuple(runner.weight_updater.get_model() for _, runner in selector("draft"))
        return targets, drafts
    targets = (
        [manager.tp_worker.model_runner.model]
        if hasattr(manager, "tp_worker") and hasattr(manager.tp_worker, "model_runner")
        else []
    )
    draft_worker = getattr(manager, "draft_worker", None)
    drafts: list[Any] = []
    if draft_worker is not None:
        inner = getattr(draft_worker, "_draft_worker", None)
        runners: list[Any] = []
        for owner in (draft_worker, inner):
            if owner is None:
                continue
            runners.extend(getattr(owner, "draft_runners", None) or ())
            for attr in ("model_runner", "draft_model_runner", "draft_runner"):
                if (runner := getattr(owner, attr, None)) is not None:
                    runners.append(runner)
        seen: set[int] = set()
        for runner in runners:
            if (model := getattr(runner, "model", None)) is not None and id(model) not in seen:
                seen.add(id(model))
                drafts.append(model)
    return tuple(targets), tuple(drafts)


def _resolve_manager_models(manager: Any) -> tuple[Any, ...]:
    targets, drafts = _resolve_target_and_draft_models(manager)
    return targets + drafts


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
        targets, drafts = _resolve_target_and_draft_models(self)
        models = targets + drafts
        for model in models:
            model.__dict__.pop("_relax_shard_p2p_reply", None)
        for model in targets:
            model._relax_shard_p2p_draft_models = drafts
        try:
            result = original(self, *args, **kwargs)
            replies = [r for model in models if (r := model.__dict__.pop("_relax_shard_p2p_reply", None)) is not None]
            if replies and getattr(result, "success", True) is True:
                result.message = replies[0]
            return result
        finally:
            for model in models:
                model.__dict__.pop("_relax_shard_p2p_reply", None)
            for model in targets:
                model.__dict__.pop("_relax_shard_p2p_draft_models", None)

    wrapped._relax_shard_p2p_reply_forwarder = True
    manager_type.update_weights_from_tensor = wrapped
