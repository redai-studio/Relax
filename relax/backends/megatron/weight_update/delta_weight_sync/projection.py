# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from verl, Copyright 2025 Bytedance Ltd. and/or its affiliates, Apache-2.0.

"""Communication-free local Megatron-Bridge NaN probes for shard delta
projection."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch

from relax.distributed.delta_weight_sync.driver import NativeFullFallback
from relax.distributed.delta_weight_sync.sparse_gather import shard_delta_indices
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


logger = get_logger(__name__)


@dataclass
class ShardSpec:
    """Rank placement and gather group for one Megatron parameter."""

    full_shape: tuple[int, ...]
    gather_group: Any = None
    contributes: bool = True


class _ProbeGroup:
    """Size/rank-faithful stand-in for a process group during local NaN
    probes."""

    def __init__(self, size: int, rank: int) -> None:
        self._size = int(size)
        self._rank = int(rank)

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(
            f"Probe process group asked for {name!r}: mapping communicates outside stubbed Bridge helpers"
        )


_NAN_POOL: dict[tuple[tuple[int, ...], torch.dtype, str], torch.Tensor] = {}


def clear_nan_pool() -> None:
    """Release cached GPU NaN probe buffers when leaving delta sync."""
    _NAN_POOL.clear()


def _nan_block(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (tuple(shape), dtype, str(device))
    t = _NAN_POOL.get(key)
    if t is None:
        t = torch.full(tuple(shape), float("nan"), dtype=dtype, device=device)
        _NAN_POOL[key] = t
    return t


def _warm_lazy_mappings(mapping: Any, module: Any) -> None:
    from megatron.bridge.models.conversion.param_mapping import AutoMapping

    if isinstance(mapping, AutoMapping) and mapping._mapping is None:
        detected = mapping._detect_parallelism_type(module)
        mapping._mapping = mapping._get_or_create_mapping(detected)
        mapping._detected_type = detected


def make_probe(mapping: Any, module: Any) -> Any:
    """Clone a Megatron-Bridge param mapping tree with communication stubbed
    for local NaN probing."""
    from megatron.bridge.models.conversion.param_mapping import MegatronParamMapping
    from megatron.core.utils import get_pg_rank, get_pg_size

    _warm_lazy_mappings(mapping, module)

    def _stub(c: Any) -> Any:
        c.pp_group = _ProbeGroup(1, 0)
        for attr in ("ep_group", "_tp_group", "_etp_group"):
            g = getattr(c, attr, None)
            setattr(c, attr, _ProbeGroup(get_pg_size(g), get_pg_rank(g)))

        def _gather_tp(tensor: torch.Tensor, _c: Any = c) -> list[torch.Tensor]:
            if _c.tp_size <= 1:
                return [tensor]
            nan = _nan_block(tuple(tensor.shape), tensor.dtype, tensor.device)
            out = [nan] * _c.tp_size
            out[_c.tp_rank] = tensor
            return out

        c.gather_from_tp_ranks = _gather_tp
        c.gather_from_ep_ranks = lambda w, mod, name: {str(name): w}
        return c

    def _inject(m: Any) -> Any:
        c = _stub(copy.copy(m))
        for attr, value in list(vars(c).items()):
            if isinstance(value, MegatronParamMapping):
                _warm_lazy_mappings(value, module)
                setattr(c, attr, _inject(value))
        return c

    return _inject(mapping)


@dataclass
class McoreParamExport:
    """One Megatron parameter's export descriptor: geometry, probe, and global
    HF slots."""

    megatron_name: str
    param: torch.Tensor | None
    spec: ShardSpec
    probe: Any
    module: Any
    slots: list[tuple[str, tuple[int, ...]]] | None = None
    postprocess: Callable[[str, dict], dict] | None = None
    local_hf_views: frozenset[str] = frozenset()
    local_hf_ranges: dict[str, tuple[int, int]] | None = None
    native_full_slots: frozenset[str] = frozenset()
    module_sources: dict[str, str] | None = None


def _local_hf_views(mapping: Any, name: str) -> frozenset[str]:
    from megatron.bridge.models.conversion import param_mapping

    canonical = (
        param_mapping.AutoMapping,
        param_mapping.DirectMapping,
        param_mapping.ColumnParallelMapping,
        param_mapping.RowParallelMapping,
        param_mapping.ReplicatedMapping,
    )
    for cls in type(mapping).__mro__:
        if "local_hf_param_specs" in vars(cls):
            break
        if "megatron_to_hf" in vars(cls):
            if type(mapping) not in canonical:
                return frozenset()
            break
    try:
        return frozenset(spec.name for spec in mapping.local_hf_param_specs(name))
    except (NotImplementedError, ValueError):
        return frozenset()


def _local_hf_ranges(
    rec: McoreParamExport, local_slots: list | None, schema: dict
) -> dict[str, tuple[int, int]] | None:
    from megatron.bridge.models.conversion.param_mapping import LocalHFParamSpec

    if (
        not rec.local_hf_views
        or not local_slots
        or type(rec.param) not in (torch.Tensor, torch.nn.Parameter)
        or rec.param.dtype != torch.bfloat16
        or rec.param.ndim not in (1, 2)
        or rec.probe.tp_size != 1
        or getattr(rec.probe, "is_grouped_export", False)
    ):
        return None
    specs = rec.probe.local_hf_param_specs(rec.megatron_name)
    if {spec.name for spec in specs} != {name for name, _ in local_slots}:
        return None
    shapes = dict(local_slots)
    ranges: dict[str, tuple[int, int]] = {}
    for spec in specs:
        if not isinstance(spec, LocalHFParamSpec) or spec.name not in rec.local_hf_views:
            return None
        shape = list(rec.param.shape)
        if spec.split_count > 1:
            if spec.split_dim % len(shape) != 0 or shape[0] % spec.split_count:
                return None
            shape[0] //= spec.split_count
        shape_t = tuple(shape)
        if shapes[spec.name] != shape_t or schema.get(spec.name) != (shape_t, torch.bfloat16):
            return None
        size = rec.param.numel() // spec.split_count
        start = spec.split_index * size
        ranges[spec.name] = (start, start + size)
    return ranges


def _is_ple_mapping(mapping: Any) -> bool:
    from ..bridge_converter import BridgeConverter

    return type(mapping).__name__ == "PLENGramEmbeddingMapping" or BridgeConverter.is_ple_mapping(mapping)


def build_export_index(
    bridge: Any,
    megatron_model: Any,
    slot_cache: dict[str, list[tuple[str, tuple[int, ...]]]],
    *,
    metadata_group: Any,
    postprocess: Callable[[str, dict], dict] | None = None,
    postprocess_preserves_bits: bool | Callable[[str, frozenset[str]], bool] = False,
    native_schema: dict | None = None,
    frozen_rows: frozenset[str] = frozenset(),
    extra_local_tasks: Mapping[str, Any] | None = None,
) -> list[McoreParamExport]:
    """Enumerate all Megatron conversion tasks and build their global slot
    tables."""
    from megatron.core import parallel_state as mpu

    from ..bridge_converter import _normalize_global_name

    pp_world = mpu.get_pipeline_model_parallel_world_size()
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_world = torch.distributed.get_world_size(group=tp_group)
    world = torch.distributed.group.WORLD
    publisher = torch.distributed.get_process_group_ranks(metadata_group)[0]
    tp_owner = torch.distributed.get_process_group_ranks(tp_group)[0] == publisher
    expert_group = None
    expert_owner = False

    tasks = list(bridge.get_conversion_tasks(megatron_model))
    extra_names: set[str] = set()
    if extra_local_tasks is not None:
        seen = {_normalize_global_name(t.global_param_name) for t in tasks if t is not None}
        local_by_norm = {
            _normalize_global_name(getattr(task, "global_param_name", None) or str(key)): task
            for key, task in extra_local_tasks.items()
            if task is not None
            and getattr(task, "param_weight", None) is not None
            and not _is_ple_mapping(getattr(task, "mapping", None))
        }
        local_extra = sorted(name for name in local_by_norm if name not in seen)
        gathered_extra: list[Any] = [None] * torch.distributed.get_world_size(metadata_group)
        torch.distributed.all_gather_object(gathered_extra, (sorted(seen), local_extra), group=metadata_group)
        global_seen = {name for seen_names, _ in gathered_extra if seen_names for name in seen_names}
        all_extra = sorted({name for _, names in gathered_extra if names for name in names if name not in global_seen})
        if all_extra:
            extra_names.update(all_extra)
            model_chunks = megatron_model if isinstance(megatron_model, (list, tuple)) else [megatron_model]
            param_owner: dict[int, Any] = {}
            for chunk in model_chunks:
                if hasattr(chunk, "modules"):
                    for mod in chunk.modules():
                        for _, p in (*mod.named_parameters(recurse=False), *mod.named_buffers(recurse=False)):
                            param_owner.setdefault(id(p), mod)
            model_bridge = getattr(bridge, "_model_bridge", None)
            registry = model_bridge.mapping_registry() if model_bridge is not None else None
            for extra_name in all_extra:
                local_task = local_by_norm.get(extra_name)
                if local_task is None:
                    tasks.append(
                        SimpleNamespace(
                            global_param_name=extra_name,
                            mapping=None,
                            param_weight=None,
                            megatron_module=None,
                        )
                    )
                    continue
                param = local_task.param_weight
                real_mod = param_owner.get(id(param))
                module = real_mod if real_mod is not None else local_task.megatron_module
                looked_up = (
                    registry.megatron_to_hf_lookup(extra_name)
                    if registry is not None and real_mod is not None
                    else None
                )
                tasks.append(
                    SimpleNamespace(
                        global_param_name=extra_name,
                        mapping=looked_up if looked_up is not None else local_task.mapping,
                        param_weight=param,
                        megatron_module=module,
                    )
                )
    index: list[McoreParamExport] = []
    probe_error: str | NativeFullFallback | None = None

    for task in tasks:
        if task is None:
            continue
        mapping = task.mapping
        param = task.param_weight
        name = task.global_param_name
        norm_name = _normalize_global_name(name)
        if norm_name in frozen_rows or name in frozen_rows:
            continue
        if _is_ple_mapping(mapping):
            continue
        if param is None:
            if pp_world == 1 and norm_name not in extra_names:
                continue
            index.append(
                McoreParamExport(
                    megatron_name=name,
                    param=None,
                    spec=ShardSpec(full_shape=(0,), gather_group=world, contributes=False),
                    probe=None,
                    module=None,
                )
            )
            continue

        module = task.megatron_module
        local_shape = tuple(int(x) for x in param.shape)
        is_expert = mapping.is_expert
        if is_expert and expert_group is None:
            expert_group = mpu.get_expert_tensor_and_model_parallel_group()
            expert_owner = torch.distributed.get_process_group_ranks(expert_group)[0] == publisher
        is_tp_sharded = getattr(param, "tensor_model_parallel", False) and tp_world > 1

        if pp_world > 1:
            if is_expert:
                contributes = mpu.get_expert_data_parallel_rank() == 0
            elif is_tp_sharded:
                contributes = mpu.get_data_parallel_rank(with_context_parallel=True) == 0
            else:
                contributes = (
                    mpu.get_tensor_model_parallel_rank() == 0
                    and mpu.get_data_parallel_rank(with_context_parallel=True) == 0
                )
            spec = ShardSpec(full_shape=local_shape, gather_group=world, contributes=contributes)
        elif is_expert:
            spec = ShardSpec(
                full_shape=local_shape,
                gather_group=expert_group if expert_owner else None,
                contributes=expert_owner,
            )
        elif is_tp_sharded:
            spec = ShardSpec(
                full_shape=local_shape,
                gather_group=tp_group if tp_owner else None,
                contributes=tp_owner,
            )
        else:
            spec = ShardSpec(full_shape=local_shape)

        try:
            probe = make_probe(mapping, module)
            local_hf_views = _local_hf_views(mapping, name)
            if local_hf_views and postprocess is not None:
                preserves_bits = (
                    postprocess_preserves_bits(name, local_hf_views)
                    if callable(postprocess_preserves_bits)
                    else postprocess_preserves_bits
                )
                if not preserves_bits:
                    local_hf_views = frozenset()
        except Exception as exc:
            probe_error = f"{name}: {type(exc).__name__}: {exc}"
            break

        index.append(
            McoreParamExport(
                megatron_name=name,
                param=param,
                spec=spec,
                probe=probe,
                module=module,
                local_hf_views=local_hf_views,
            )
        )

    for row in index:
        row.postprocess = postprocess
    _exchange_slot_tables(index, slot_cache, metadata_group, probe_error)
    if native_schema is not None:
        for rec in index:
            rec.local_hf_ranges = _local_hf_ranges(rec, slot_cache.get(rec.megatron_name), native_schema)
    unowned = [rec.megatron_name for rec in index if rec.slots is None]
    if unowned:
        logger.warning("Delta export drops %d unmapped bridge row(s): %s", len(unowned), unowned[:8])
        index = [rec for rec in index if rec.slots is not None]
    return index


def _exchange_slot_tables(
    index: list[McoreParamExport],
    slot_cache: dict[str, list[tuple[str, tuple[int, ...]]]],
    metadata_group: Any,
    error: str | NativeFullFallback | None,
) -> None:
    local_rows: list[list[tuple[str, tuple[int, ...]]] | None] = []
    if error is None:
        for rec in index:
            if rec.param is None:
                local_rows.append(None)
                continue
            if rec.megatron_name not in slot_cache:
                try:
                    empty_idx = torch.empty(0, dtype=torch.int64, device=rec.param.device)
                    empty_val = torch.empty(0, dtype=torch.bfloat16, device=rec.param.device)
                    slots, _, counts, _, _ = mcore_hf_delta_entry(rec, empty_idx, empty_val, slot_cache)
                    rec.native_full_slots = frozenset(
                        name for (name, _), count in zip(slots, counts.tolist(), strict=True) if count
                    )
                except Exception as exc:
                    error = f"{rec.megatron_name}: {type(exc).__name__}: {exc}"
                    break
            local_rows.append(slot_cache[rec.megatron_name])

    world = torch.distributed.get_world_size(group=metadata_group)
    gathered: list[Any] = [None] * world
    native_full = {i: rec.native_full_slots for i, rec in enumerate(index) if rec.native_full_slots}
    torch.distributed.all_gather_object(gathered, (error, local_rows, native_full), group=metadata_group)

    errors = [msg for msg, _, _ in gathered if msg]
    if errors:
        if all(isinstance(msg, NativeFullFallback) for msg in errors):
            raise NativeFullFallback(", ".join(dict.fromkeys(map(str, errors))))
        raise RuntimeError(f"Delta projection setup failed across source ranks: {errors}")

    native_full_tables = [table for _, _, table in gathered]
    row_tables = [rows for _, rows, _ in gathered]
    n_rows = len(local_rows)
    if not all(len(rows) == n_rows for rows in row_tables):
        raise RuntimeError(f"Bridge directory row counts diverge across ranks: {[len(r) for r in row_tables]}")

    for k, rec in enumerate(index):
        rec.native_full_slots = frozenset().union(*(table.get(k, ()) for table in native_full_tables))
        union: dict[tuple[str, tuple[int, ...]], None] = {}
        for rows in row_tables:
            row = rows[k]
            if row is None:
                continue
            for slot in row:
                union[(slot[0], tuple(slot[1]))] = None
        rec.slots = list(union.keys()) if union else None
        if rec.slots:
            import math

            max_i32 = torch.iinfo(torch.int32).max
            for slot_name, slot_shape in rec.slots:
                if math.prod(slot_shape) > max_i32:
                    raise NativeFullFallback(
                        f"Ordinary tensor {slot_name} with shape {slot_shape} exceeds int32 sparse index range"
                    )


def _probe_outputs(rec: McoreParamExport, indices: torch.Tensor, values: torch.Tensor) -> dict[str, torch.Tensor]:
    buf = torch.full(tuple(rec.param.shape), float("nan"), dtype=values.dtype, device=values.device)
    if indices.numel():
        buf.view(-1)[indices] = values
    outputs = rec.probe.megatron_to_hf(buf, rec.module)
    return rec.postprocess(rec.megatron_name, outputs) if rec.postprocess is not None else outputs


def mcore_hf_delta_entry(
    rec: McoreParamExport,
    lidx: torch.Tensor,
    lval: torch.Tensor,
    slot_cache: dict[str, list[tuple[str, tuple[int, ...]]]],
    *,
    previous_shard: torch.Tensor | None = None,
    wire_dtype: torch.dtype | None = None,
    nan_flag: torch.Tensor | None = None,
) -> tuple[list[tuple[str, tuple[int, ...]]], str, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project one Megatron shard's local changed words into final HF
    coordinates."""
    dtype = wire_dtype or lval.dtype
    dtype_str = str(dtype).removeprefix("torch.")
    if lval.numel() > 0:
        if not lval.is_floating_point():
            raise ValueError(f"{rec.megatron_name}: NaN probe requires floating-point tensor, got {lval.dtype}")
        if nan_flag is not None:
            nan_flag.logical_or_(torch.isnan(lval).any())
        elif torch.isnan(lval).any():
            raise ValueError(f"{rec.megatron_name}: real NaN update cannot be encoded with NaN-masked sparse delta")

    cached = rec.slots if rec.slots is not None else slot_cache.get(rec.megatron_name)
    if rec.param is None:
        if cached is None or lidx.numel() != 0:
            raise ValueError(f"{rec.megatron_name}: invalid non-owned PP placeholder row")
    if lidx.numel() == 0 and cached is not None:
        return (
            cached,
            dtype_str,
            torch.zeros(len(cached), dtype=torch.int64),
            torch.empty(0, dtype=torch.int32, device=lval.device),
            torch.empty(0, dtype=dtype, device=lval.device),
        )

    if rec.local_hf_ranges is not None and cached is not None and dtype == lval.dtype == rec.param.dtype:
        counts = torch.zeros(len(cached), dtype=torch.int64)
        idx_pieces, val_pieces = [], []
        for slot, (name, _) in enumerate(cached):
            if name not in rec.local_hf_ranges:
                continue
            start, stop = rec.local_hf_ranges[name]
            selected = ((lidx >= start) & (lidx < stop)).nonzero(as_tuple=False).view(-1)
            counts[slot] = selected.numel()
            idx_pieces.append((lidx[selected] - start).to(torch.int32))
            val_pieces.append(lval[selected])
        hf_idx = idx_pieces[0] if len(idx_pieces) == 1 else torch.cat(idx_pieces)
        hf_val = val_pieces[0] if len(val_pieces) == 1 else torch.cat(val_pieces)
        return cached, dtype_str, counts, hf_idx, hf_val

    outs = _probe_outputs(rec, lidx, lval)
    key = rec.megatron_name
    slots = rec.slots if rec.slots is not None else slot_cache.get(key)
    if slots is None:
        slots = [(n, tuple(int(x) for x in t.shape)) for n, t in outs.items()]
        slot_cache[key] = slots
    unknown = set(outs) - {n for n, _ in slots}
    if unknown:
        raise ValueError(f"{key}: probe emitted unexpected slots {sorted(unknown)[:4]}")

    counts = torch.zeros(len(slots), dtype=torch.int64)
    idx_pieces, val_pieces = [], []
    need_confirmed: list[tuple[int, int, str]] = []
    native_views = rec.local_hf_views if dtype == lval.dtype else frozenset()
    for s_i, (sname, shape) in enumerate(slots):
        if sname not in outs:
            continue
        if tuple(outs[sname].shape) != shape:
            raise ValueError(f"Projection geometry changed for {sname}")
        flat = outs[sname].reshape(-1)
        if wire_dtype is not None:
            flat = flat.to(wire_dtype)
        positions = (~torch.isnan(flat)).nonzero(as_tuple=False).view(-1)
        if positions.numel():
            if previous_shard is not None and sname not in native_views:
                need_confirmed.append((len(idx_pieces), s_i, sname))
            counts[s_i] = positions.numel()
            idx_pieces.append(positions.to(torch.int32))
            val_pieces.append(flat[positions])
        del flat, positions
    del outs

    if need_confirmed:
        old_outputs = _probe_outputs(rec, lidx, previous_shard.reshape(-1)[lidx])
        for piece, slot, name in need_confirmed:
            if tuple(old_outputs[name].shape) != slots[slot][1]:
                raise ValueError(f"Confirmed projection geometry changed for {name}")
            old = old_outputs[name].reshape(-1).index_select(0, idx_pieces[piece]).to(val_pieces[piece].dtype)
            changed, val_pieces[piece] = shard_delta_indices(val_pieces[piece], old)
            idx_pieces[piece] = idx_pieces[piece][changed]
            counts[slot] = changed.numel()
            del old, changed
        del old_outputs

    if len(idx_pieces) == 1:
        hf_idx, hf_val = idx_pieces[0], val_pieces[0]
    elif idx_pieces:
        hf_idx = torch.cat(idx_pieces)
        hf_val = torch.cat(val_pieces)
    else:
        hf_idx = torch.empty(0, dtype=torch.int32, device=lval.device)
        hf_val = torch.empty(0, dtype=dtype, device=lval.device)
    return slots, dtype_str, counts, hf_idx, hf_val
