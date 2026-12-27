# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from verl, Copyright 2025 Bytedance Ltd. and/or its affiliates, Apache-2.0.

"""Megatron Bridge shard source for seed export, sparse delta projection, and
atomic fusion groups."""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing, contextmanager, nullcontext
from copy import copy
from dataclasses import replace
from math import prod
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from relax.distributed.delta_weight_sync.codec import WIRE_ALIGNMENT, DeltaWeight
from relax.distributed.delta_weight_sync.driver import NativeFullFallback, ShardDeltaExporter
from relax.distributed.delta_weight_sync.snapshot import CudaShardInputs
from relax.distributed.delta_weight_sync.sparse_gather import GatherQueue, shard_delta_indices

from ..fusion import fusion_groups
from .projection import McoreParamExport, _is_ple_mapping, build_export_index, clear_nan_pool, mcore_hf_delta_entry


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping


class _SkipNamesFilter:
    """Wrap an optional param_filter to also exclude streamed trainable PLE
    tables."""

    def __init__(self, base: Any, skip_names: frozenset[str]) -> None:
        self._base = base
        self._skip_names = skip_names

    def should_skip(self, name: str) -> bool:
        from ..bridge_converter import _normalize_global_name

        if name in self._skip_names or _normalize_global_name(name.replace(".to_wrap.", ".")) in self._skip_names:
            return True
        return bool(self._base.should_skip(name)) if self._base is not None else False


class BridgeShardSource:
    """Bind local Megatron-Bridge probes, frozen PLE skipping, and atomic
    fusion groups to Relax Actor weights."""

    def __init__(self, iterator: Any, *, param_filter: Any = None) -> None:
        self.iterator = iterator
        self.param_filter = param_filter
        self.schema: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        self.index: list[McoreParamExport] | None = None
        self.frozen_rows: frozenset[str] = frozenset()
        self._frozen_hf_names: frozenset[str] | None = None
        self.ple_exports: list[tuple[str, str | None, bool, bool, int]] = []
        self._trainable_ple_vkeys: set[str] = set()
        self._trainable_ple_hf_names: frozenset[str] = frozenset()
        self._trainable_ple_global_names: frozenset[str] = frozenset()
        self._ple_group: Any = None
        self._pre_seed_schema: dict[str, tuple[tuple[int, ...], torch.dtype]] | None = None
        self.keys: list[str | None] = []
        self.dtypes: list[torch.dtype] = []
        self.output_dtypes: list[torch.dtype] = []
        self.group: Any = None
        self._param_filter_active_override: bool | None = None

    def clear_cache(self) -> None:
        """Release cached GPU NaN projection scratch buffers."""
        clear_nan_pool()

    def param_filter_override(self, *, active: bool | None) -> None:
        """Synchronize the internal Bridge iterator's filter with seed vs
        verify mode."""
        self._param_filter_active_override = active

    def frozen_shards(self) -> set[str]:
        """Return all snapshot-excluded vanilla keys (frozen host PLE tables
        and streamed trainable PLE tables)."""
        from ..common import _named_params_and_buffers_vanilla

        iterator = self.iterator
        sources = getattr(iterator, "host_ple_sources", {})
        patterns = self.param_filter.patterns if self.param_filter is not None else ()
        vanilla_tensors = dict(
            _named_params_and_buffers_vanilla(getattr(iterator, "model", ()), include_persistent_buffers=True)
        )
        frozen: set[str] = set()
        for name, global_name in sources.items():
            if any(p.search(global_name) for p in patterns):
                frozen.add(name)
                continue
            vkey = iterator._vanilla_key_map.get(name)
            tensor = vanilla_tensors.get(vkey) if vkey is not None else None
            if tensor is not None and not tensor.requires_grad and tensor.device.type == "cpu":
                frozen.add(name)
        self.frozen_rows = frozenset(sources[name] for name in frozen)
        frozen_vkeys = {iterator._vanilla_key_map[name] for name in frozen if name in iterator._vanilla_key_map}
        trainable_ple_vkeys = set(self._trainable_ple_vkeys)
        if self._ple_group is None:
            task_map = getattr(getattr(iterator, "_bridge_converter", None), "_bridge_task_map", None) or {}
            by_obj = {id(t): vkey for vkey, t in vanilla_tensors.items()}
            for task in task_map.values():
                param = getattr(task, "param_weight", None)
                if _is_ple_mapping(getattr(task, "mapping", None)) and param is not None:
                    vkey = by_obj.get(id(param))
                    if vkey is not None:
                        trainable_ple_vkeys.add(vkey)
        snapshot_excluded_keys = frozen_vkeys | trainable_ple_vkeys
        return snapshot_excluded_keys

    def _collect_frozen_hf_names(
        self, metadata_group: Any | None = None, global_names: Iterable[str] | None = None
    ) -> frozenset[str]:
        """Collect frozen host PLE HF names globally across PP stages."""
        from ..bridge_converter import _resolve_hf_name_against_checkpoint

        converter = self.iterator._bridge_converter
        target_names = self.frozen_rows if global_names is None else set(global_names)
        local_names: set[str] = set()
        for global_name in target_names:
            _, task = converter._lookup_task(global_name)
            mapping = task.mapping if task is not None else converter._lookup_mapping(global_name)[1]
            if mapping is not None:
                hf_params = (
                    [mapping.hf_param] if isinstance(mapping.hf_param, str) else list(mapping.hf_param.values())
                )
                local_names.update(_resolve_hf_name_against_checkpoint(hf, self.schema) for hf in hf_params)
        if metadata_group is not None and dist.get_world_size(metadata_group) > 1:
            gathered: list[Any] = [None] * dist.get_world_size(metadata_group)
            dist.all_gather_object(gathered, sorted(local_names), group=metadata_group)
            return frozenset(name for items in gathered if items for name in items)
        return frozenset(local_names)

    def preserved_native_names(self) -> set[str]:
        """Return HF shard names belonging to skipped frozen host PLE
        tables."""
        if self._frozen_hf_names is not None:
            return set(self._frozen_hf_names)
        return set(self._collect_frozen_hf_names(self.group))

    def _sync_frozen_rows(self, metadata_group: Any) -> None:
        self.frozen_shards()
        if metadata_group is not None and dist.get_world_size(metadata_group) > 1:
            gathered: list[Any] = [None] * dist.get_world_size(metadata_group)
            dist.all_gather_object(gathered, sorted(self.frozen_rows), group=metadata_group)
            self.frozen_rows = frozenset(name for items in gathered if items for name in items)

    @staticmethod
    def _local_tensor_index(args: Any, model: Any) -> tuple[dict[int, str], dict[tuple, str], Any]:
        from ..common import named_params_and_buffers

        tensors = list(
            named_params_and_buffers(args, model, convert_to_global_name=False, include_persistent_buffers=True)
        )

        def identity(t: torch.Tensor) -> tuple:
            return (t.device, t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)

        return {id(t): key for key, t in tensors}, {identity(t): key for key, t in tensors if t.numel()}, identity

    def ensure_trainable_ple_exports(self, metadata_group: Any) -> None:
        """Discover trainable PLE tables before seed/verify so native chunks
        skip full-table PP broadcasts."""
        if self._ple_group is metadata_group:
            return
        converter = getattr(self.iterator, "_bridge_converter", None)
        if converter is None:
            self._ple_group = metadata_group
            return
        from ..bridge_converter import _normalize_global_name
        from ..common import is_host_ple_table

        converter.init_tasks()
        self._sync_frozen_rows(metadata_group)
        ple_recs: list[Any] = []
        for task_key, task in (getattr(converter, "_bridge_task_map", None) or {}).items():
            if task is None or not _is_ple_mapping(getattr(task, "mapping", None)):
                continue
            gname = getattr(task, "global_param_name", None) or str(task_key)
            if gname in self.frozen_rows or _normalize_global_name(gname) in self.frozen_rows:
                continue
            if is_host_ple_table(gname):
                continue
            ple_recs.append(SimpleNamespace(megatron_name=gname, param=task.param_weight))
        by_obj, by_storage, identity = self._local_tensor_index(self.iterator.args, self.iterator.model)
        self._prepare_trainable_ple(ple_recs, by_obj, by_storage, identity, metadata_group)
        self._ple_group = metadata_group

    def native_chunks(self, shards: Mapping[str, torch.Tensor], *, backup_done: Any = None) -> Iterator:
        saved_filter = self.iterator.param_filter
        saved_active: bool | None = None
        base_filter = self.param_filter if self.param_filter is not None else saved_filter
        if self._trainable_ple_global_names:
            self.iterator.param_filter = _SkipNamesFilter(base_filter, self._trainable_ple_global_names)
        elif self.param_filter is not None:
            self.iterator.param_filter = self.param_filter
        if base_filter is not None and self._param_filter_active_override is not None:
            saved_active = base_filter.active
            base_filter.active = self._param_filter_active_override
        try:
            yield from self.iterator.get_hf_weight_chunks(shards, backup_done=backup_done)
        finally:
            if base_filter is not None and saved_active is not None:
                base_filter.active = saved_active
            self.iterator.param_filter = saved_filter

    def dense_chunks(
        self,
        entries: list[tuple[str, torch.Tensor]],
        *,
        verify: bool = False,
        max_bytes: int | None = None,
    ) -> Iterator[list[DeltaWeight]]:
        """Group SGLang-fused parameter pairs into atomic dense batches."""
        values = dict(entries)
        groups = fusion_groups(values, getattr(self.iterator, "_hf_weight_fusion_groups", ()))
        by_name = {name: grp for grp in groups for name in grp}
        emitted: set[str] = set()
        ordinary: list[DeltaWeight] = []
        ordinary_bytes = 0

        def make_weight(name: str, *, atomic: bool = False) -> DeltaWeight:
            value = values[name]
            return DeltaWeight(
                name, tuple(value.shape), value.dtype, None, value.detach().contiguous().reshape(-1), verify, atomic
            )

        for name, _ in entries:
            if name in emitted:
                continue
            grp = by_name.get(name)
            if grp is None:
                item = make_weight(name)
                item_bytes = item.values.numel() * item.dtype.itemsize
                if max_bytes is not None and item_bytes > max_bytes:
                    if ordinary:
                        yield ordinary
                        ordinary = []
                        ordinary_bytes = 0
                    yield [item]
                    continue
                if max_bytes is not None and ordinary and ordinary_bytes + item_bytes > max_bytes:
                    yield ordinary
                    ordinary = []
                    ordinary_bytes = 0
                ordinary.append(item)
                ordinary_bytes += item_bytes
                continue
            if ordinary:
                yield ordinary
                ordinary = []
                ordinary_bytes = 0
            if len({values[member].dtype for member in grp}) != 1:
                raise ValueError(f"Atomic loader dependency group has mixed dtypes: {grp}")
            yield [make_weight(member, atomic=True) for member in grp]
            emitted.update(grp)
        if ordinary:
            yield ordinary

    def seed(self, shards: Mapping[str, torch.Tensor], *, backup_done: Any = None) -> Iterator:
        self._pre_seed_schema = dict(self.schema)
        schema: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        for chunk in self.native_chunks(shards, backup_done=backup_done):
            for name, tensor in chunk:
                sig = (tuple(tensor.shape), tensor.dtype)
                if name in schema:
                    raise ValueError(f"Duplicate native FULL slot {name}: {schema[name]} followed by {sig}")
                schema[name] = sig
            tensor = None
            yield chunk
            del chunk
        self.schema = schema
        if not self.ple_exports:
            if self._pre_seed_schema != self.schema:
                self.index = None
            self._pre_seed_schema = None

    def _postprocess(self, name: str, outputs: dict) -> dict:
        from relax.backends.megatron.weight_conversion.processors import remove_padding

        cropped = {key: remove_padding(name, tensor, self.iterator.args.vocab_size) for key, tensor in outputs.items()}
        return dict(self.iterator._bridge_converter.postprocess_hf_outputs(name, cropped))

    def prepare(self, metadata_group: Any) -> None:
        if self.index is not None and self.group is metadata_group:
            return
        from megatron.bridge import AutoBridge

        from relax.utils.megatron_bridge_utils import patch_megatron_model

        model, args = self.iterator.model, self.iterator.args
        if self._ple_group is not metadata_group:
            self.ensure_trainable_ple_exports(metadata_group)
        else:
            self._sync_frozen_rows(metadata_group)
        self.iterator._bridge_converter.init_tasks()
        bridge = getattr(self.iterator._bridge_converter, "_bridge", None) or AutoBridge.from_hf_pretrained(
            args.hf_checkpoint, trust_remote_code=True
        )

        with patch_megatron_model(model):
            index = build_export_index(
                bridge,
                model,
                {},
                metadata_group=metadata_group,
                postprocess=self._postprocess,
                postprocess_preserves_bits=self.iterator._bridge_converter.local_hf_postprocess_preserves_bits,
                native_schema=self.schema,
                frozen_rows=self.frozen_rows | self._trainable_ple_global_names,
                extra_local_tasks=getattr(self.iterator._bridge_converter, "_bridge_task_map", None) or {},
            )

        by_object, by_storage, identity = self._local_tensor_index(args, model)
        keys: list[str | None] = []
        local_types: list[torch.dtype | None] = []
        lookup_error: str | None = None
        for rec in index:
            if rec.param is None:
                keys.append(None)
                local_types.append(None)
                continue
            key = by_object.get(id(rec.param)) or by_storage.get(identity(rec.param))
            if key is None and lookup_error is None:
                lookup_error = f"No Actor-local weight for Bridge task {rec.megatron_name}"
            if rec.native_full_slots:
                rec.module_sources = {}
                for attr_name, tensor in (
                    *rec.module.named_parameters(recurse=False),
                    *rec.module.named_buffers(recurse=False),
                ):
                    source = by_object.get(id(tensor)) or by_storage.get(identity(tensor))
                    if source is not None:
                        rec.module_sources[attr_name] = source
            keys.append(key)
            local_types.append(rec.param.dtype)

        gathered_types: list[Any] = [None] * dist.get_world_size(metadata_group)
        dist.all_gather_object(gathered_types, (lookup_error, local_types), group=metadata_group)
        errors = [msg for msg, _ in gathered_types if msg]
        if errors:
            raise ValueError(f"Source directory has missing inputs: {errors}")

        dtypes: list[torch.dtype] = []
        for column in zip(*(rank_types for _, rank_types in gathered_types), strict=True):
            owned = {dt for dt in column if dt is not None}
            if len(owned) != 1:
                raise ValueError("Bridge ranks disagree on weight storage dtype")
            dtypes.append(owned.pop())

        # Exclude frozen host PLE and streamed trainable PLE HF slots from ordinary projection schema check.
        self._frozen_hf_names = (
            self._collect_frozen_hf_names(metadata_group, self.frozen_rows) if self.frozen_rows else frozenset()
        )
        trainable_ple_names = frozenset(name for name, *_ in self.ple_exports)
        self._trainable_ple_hf_names = (
            self._collect_frozen_hf_names(metadata_group, trainable_ple_names) if trainable_ple_names else frozenset()
        )
        missing_ple_schema = sorted(self._trainable_ple_hf_names - set(self.schema.keys()))
        if missing_ple_schema:
            raise ValueError(f"Trainable PLE HF shards missing from native FULL schema: {missing_ple_schema[:8]}")
        excluded_hf = self._frozen_hf_names | self._trainable_ple_hf_names

        projected = {n: tuple(shape) for rec in index for n, shape in (rec.slots or ())}
        native = {name: shape for name, (shape, _) in self.schema.items() if name not in excluded_hf}
        if native != projected:
            missing = sorted(native.keys() - projected.keys())
            extra = sorted(projected.keys() - native.keys())
            wrong = sorted(n for n in native.keys() & projected.keys() if native[n] != projected[n])
            raise NativeFullFallback(
                f"Bridge projection differs from native FULL: missing={missing[:8]} "
                f"extra={extra[:8]} geometry={[(n, native[n], projected[n]) for n in wrong[:4]]}"
            )

        outputs: list[torch.dtype] = []
        for rec in index:
            slot_dtypes = {self.schema[name][1] for name, _ in (rec.slots or ())}
            if len(slot_dtypes) != 1:
                raise ValueError(f"Projection row has mixed output dtypes: {rec.megatron_name}")
            outputs.append(slot_dtypes.pop())

        self.index = index
        self.keys = keys
        self.dtypes = dtypes
        self.output_dtypes = outputs
        self.group = metadata_group

    @staticmethod
    def _local(mapping: Mapping[str, torch.Tensor], key: str, device: torch.device) -> torch.Tensor:
        if isinstance(mapping, CudaShardInputs):
            mapping = mapping.active if key in mapping.active else mapping.shards
        return mapping[key].detach().to(device=device, non_blocking=True).contiguous().view(-1)

    @contextmanager
    def _prefetch_rows(
        self, batch: range, previous: Mapping[str, torch.Tensor], root: bool
    ) -> Iterator[Iterator[int]]:
        if not isinstance(previous, CudaShardInputs) or not previous.slot_bytes:
            yield iter(batch)
            return
        assert self.index is not None
        buckets, pending, size = [], [], 0
        batch_keys: dict[int, str] = {}
        for i in batch:
            rec = self.index[i]
            key = self.keys[i]
            owns = (
                rec.param is not None
                and key is not None
                and rec.spec.contributes
                and (rec.spec.gather_group is not None or root)
            )
            if owns:
                assert key is not None
                batch_keys[i] = key
            value = previous.shards[key] if owns else None
            length = value.nbytes + value.element_size() - 1 if value is not None else 0
            if pending and size + length > previous.slot_bytes:
                buckets.append(pending)
                pending, size = [], 0
            pending.append(SimpleNamespace(name=i, src_rank=0 if owns else -1))
            size += length
        if pending:
            buckets.append(pending)
        with closing(previous.prefetch(buckets, batch_keys, 0)) as copies:
            yield (row.name for grp in copies for row in grp)

    def _project_local(
        self,
        i: int,
        current: Mapping[str, torch.Tensor],
        previous: Mapping[str, torch.Tensor] | None,
        device: torch.device,
        root: bool,
        *,
        dense: bool = False,
        nonfinite: torch.Tensor | None = None,
        nan_flag: torch.Tensor | None = None,
    ) -> tuple:
        assert self.index is not None
        rec, key, dtype = self.index[i], self.keys[i], self.dtypes[i]
        base = None
        if rec.param is not None and rec.spec.contributes and (rec.spec.gather_group is not None or root):
            assert key is not None
            now = self._local(current, key, device)
            base = None if dense or previous is None else self._local(previous, key, device)
            if now.numel() != rec.param.numel() or (
                base is not None and (now.shape != base.shape or now.dtype != base.dtype)
            ):
                raise ValueError(f"Local snapshot geometry changed for {rec.megatron_name}")
            if dense:
                if now.is_floating_point() and not torch.isfinite(now).all():
                    raise ValueError(f"Nonfinite atomic group source: {rec.megatron_name}")
                indices = torch.arange(now.numel(), dtype=torch.int64, device=device)
                values = now
            else:
                assert base is not None
                indices, values = shard_delta_indices(now, base)
                if nonfinite is not None:
                    if now.is_floating_point():
                        nonfinite.logical_or_(~torch.isfinite(now).all())
                    for source_key in (rec.module_sources or {}).values():
                        aux = self._local(current, source_key, device)
                        if aux.is_floating_point():
                            nonfinite.logical_or_(~torch.isfinite(aux).all())
        else:
            indices = torch.empty(0, dtype=torch.int64, device=device)
            values = torch.empty(0, dtype=dtype, device=device)

        if dense and rec.module_sources and rec.param is not None and rec.spec.contributes:
            module = copy(rec.module)
            module._parameters = dict(module._parameters)
            module._buffers = dict(module._buffers)
            for attr_name, source_key in rec.module_sources.items():
                table = module._parameters if attr_name in module._parameters else module._buffers
                table[attr_name] = self._local(current, source_key, device).view_as(table[attr_name])
            rec = replace(rec, module=module)

        slots, _, counts, idx, val = mcore_hf_delta_entry(
            rec, indices, values, {}, previous_shard=base, wire_dtype=self.output_dtypes[i], nan_flag=nan_flag
        )
        return slots, counts, idx, val

    @staticmethod
    def _select_slots(
        slots: list, counts: torch.Tensor, idx: torch.Tensor, val: torch.Tensor, names: set[str] | tuple[str, ...]
    ) -> tuple:
        selected, amounts, positions, values = [], [], [], []
        offset = 0
        for slot, count in zip(slots, counts.tolist(), strict=True):
            if slot[0] in names:
                selected.append(slot)
                amounts.append(count)
                positions.append(idx[offset : offset + count])
                values.append(val[offset : offset + count])
            offset += count
        return (
            selected,
            torch.tensor(amounts, dtype=counts.dtype),
            torch.cat(positions) if positions else idx[:0],
            torch.cat(values) if values else val[:0],
        )

    def _dense_group(
        self,
        names: tuple[str, ...],
        rows: list[int],
        current: Mapping[str, torch.Tensor],
        device: torch.device,
        root: bool,
        limit: int,
        max_round_bytes: int,
        metadata_group: Any | None = None,
    ) -> list[DeltaWeight]:
        assert self.index is not None
        buffers: dict[str, torch.Tensor] = {}
        received: dict[str, int] = defaultdict(int)
        sizes = {name: prod(self.schema[name][0]) for name in names}
        native_bytes = sum(sizes[name] * self.schema[name][1].itemsize for name in names)
        if 2 * native_bytes > limit:
            from relax.distributed.delta_weight_sync.driver import NativeFullFallback

            raise NativeFullFallback(
                f"Complete atomic group peak ({2 * native_bytes} B) exceeds dense frame budget ({limit} B)"
            )
        if root:
            buffers = {name: torch.empty(sizes[name], dtype=self.schema[name][1], device=device) for name in names}

        def consume(name: str, _dtype_str: str, _shape: tuple, indices: torch.Tensor, values: torch.Tensor) -> None:
            buffers[name].index_copy_(0, indices.long(), values)
            received[name] += indices.numel()

        queue = GatherQueue(max_round_bytes, root, consume)
        for i in rows:
            slots, counts, idx, val = self._project_local(i, current, None, device, root, dense=True)
            slots, counts, idx, val = self._select_slots(slots, counts, idx, val, names)
            queue.put(
                self.index[i].spec.gather_group,
                slots,
                str(self.output_dtypes[i]).removeprefix("torch."),
                counts,
                idx,
                val,
            )
        queue.prepare()
        queue.flush_all()
        err: str | None = None
        if root:
            for name in names:
                if received[name] != sizes[name]:
                    err = f"Incomplete atomic group member: {name}"
                    break
                if buffers[name].is_floating_point() and not torch.isfinite(buffers[name]).all():
                    err = f"Nonfinite atomic group member: {name}"
                    break
        if metadata_group is not None and dist.get_world_size(metadata_group) > 1:
            msg = [err]
            dist.broadcast_object_list(msg, src=dist.get_process_group_ranks(metadata_group)[0], group=metadata_group)
            err = msg[0]
        if err is not None:
            raise ValueError(err)
        return (
            [
                DeltaWeight(name, self.schema[name][0], self.schema[name][1], None, buffers[name], atomic=True)
                for name in names
            ]
            if root
            else []
        )

    def chunks(
        self,
        current: Mapping[str, torch.Tensor],
        previous: Mapping[str, torch.Tensor],
        *,
        metadata_group: Any,
        device: torch.device,
        max_round_bytes: int,
        staging_budget_bytes: int,
        dense_budget_bytes: int | None = None,
    ) -> Iterator[list[DeltaWeight]]:
        """Yield sparse ``DeltaWeight`` chunks plus dirty atomic fusion
        groups."""
        if self.index is None:
            raise RuntimeError("Delta source requires an acknowledged FULL seed before exporting deltas")
        ranks = dist.get_process_group_ranks(metadata_group)
        root = dist.get_rank(metadata_group) == 0
        control = torch.zeros(
            1, dtype=torch.int32, device=device if dist.get_backend(metadata_group) == "nccl" else "cpu"
        )
        limit = min(max_round_bytes, staging_budget_bytes)
        min_round_bytes = max(
            (
                rec.spec.gather_group.size() * (torch.int32.itemsize + self.output_dtypes[i].itemsize)
                for i, rec in enumerate(self.index)
                if rec.spec.gather_group is not None
            ),
            default=0,
        )
        control.fill_(min_round_bytes)
        dist.all_reduce(control, op=dist.ReduceOp.MAX, group=metadata_group)
        if max_round_bytes < int(control.item()):
            raise ValueError(
                f"Sparse gather budget ({max_round_bytes}) cannot hold one index and value per process-group rank "
                f"(minimum {int(control.item())} bytes)"
            )

        groups = fusion_groups(self.schema, getattr(self.iterator, "_hf_weight_fusion_groups", ()))
        native_full = set().union(*(rec.native_full_slots for rec in self.index))
        grouped = {name for names in groups for name in names}
        groups += tuple((name,) for name in sorted(native_full - grouped))
        group_slots = {name: g for g, names in enumerate(groups) for name in names}
        group_rows: list[list[int]] = [[] for _ in groups]
        for i, rec in enumerate(self.index):
            for g in {group_slots[n] for n, _ in (rec.slots or ()) if n in group_slots}:
                group_rows[g].append(i)
        dirty = [bool(native_full.intersection(names)) for names in groups]
        nonfinite = torch.zeros((), dtype=torch.bool, device=device)
        nan_flag = torch.zeros((), dtype=torch.bool, device=device)

        for start in range(0, len(self.index), 64):
            batch = range(start, min(start + 64, len(self.index)))
            out_chunks: list[list[DeltaWeight]] = []
            used = 0

            def consume(name: str, dtype_str: str, shape: tuple, idx: torch.Tensor, values: torch.Tensor) -> None:
                nonlocal used
                if not idx.numel():
                    return
                dtype = getattr(torch, dtype_str)
                width = torch.int32.itemsize + values.element_size()
                alignment_reserve = 2 * WIRE_ALIGNMENT
                max_count = max(1, (limit - alignment_reserve) // width)
                for lo in range(0, idx.numel(), max_count):
                    indices = idx[lo : lo + max_count]
                    data = values[lo : lo + max_count]
                    size = indices.numel() * width + alignment_reserve
                    if not out_chunks or used + size > limit:
                        out_chunks.append([])
                        used = 0
                    out_chunks[-1].append(DeltaWeight(name, shape, dtype, indices, data))
                    used += size

            queue = GatherQueue(max_round_bytes, root, consume)
            nan_flag.zero_()
            with self._prefetch_rows(batch, previous, root) as rows:
                for i in rows:
                    rec = self.index[i]
                    slots, counts, idx, val = self._project_local(
                        i,
                        current,
                        previous,
                        device,
                        root,
                        nonfinite=nonfinite if any(n in group_slots for n, _ in (rec.slots or ())) else None,
                        nan_flag=nan_flag,
                    )
                    if any(name in group_slots for name, _ in slots):
                        for (name, _), count in zip(slots, counts.tolist(), strict=True):
                            if name in group_slots and count:
                                dirty[group_slots[name]] = True
                        slots, counts, idx, val = self._select_slots(
                            slots, counts, idx, val, {n for n, _ in slots if n not in group_slots}
                        )
                    queue.put(
                        rec.spec.gather_group,
                        slots,
                        str(self.output_dtypes[i]).removeprefix("torch."),
                        counts,
                        idx,
                        val,
                    )
                queue.prepare()
            control.fill_(int(nan_flag.item()))
            dist.all_reduce(control, op=dist.ReduceOp.MAX, group=metadata_group)
            if control.item():
                raise ValueError("Real NaN update cannot be encoded with NaN-masked sparse delta")
            queue.flush_all()

            control.fill_(len(out_chunks) if root else 0)
            dist.broadcast(control, src=ranks[0], group=metadata_group)
            for j in range(int(control.item())):
                yield out_chunks[j] if root else []
            out_chunks.clear()

        if groups:
            flags = torch.tensor([*dirty, False], dtype=torch.int32, device=device)
            flags[-1] = nonfinite
            flags = flags.to(control.device)
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=metadata_group)
            agreed = flags.cpu().tolist()
            if agreed[-1]:
                raise ValueError("Nonfinite changed source in an atomic dependency group")
            for g, changed in enumerate(agreed[:-1]):
                if changed:
                    yield self._dense_group(
                        groups[g],
                        group_rows[g],
                        current,
                        device,
                        root,
                        max(limit, dense_budget_bytes or limit),
                        max_round_bytes,
                        metadata_group=metadata_group,
                    )

        if self.ple_exports:
            yield from self.stream_trainable_ple(
                current, metadata_group=metadata_group, device=device, max_bytes=limit
            )

    def _prepare_trainable_ple(
        self,
        ple_recs: list[Any],
        by_object: dict[int, str],
        by_storage: dict[tuple, str],
        identity: Any,
        metadata_group: Any,
    ) -> None:
        """Build a rank-uniform deterministic export plan for trainable PLE
        tables."""
        from megatron.core import parallel_state as mpu

        from ..bridge_converter import _normalize_global_name

        self.ple_exports = []
        self._trainable_ple_vkeys = set()
        self._trainable_ple_global_names = frozenset()
        if metadata_group is None:
            return
        world = dist.get_world_size(metadata_group)
        global_rank = dist.get_process_group_ranks(metadata_group)[dist.get_rank(metadata_group)]
        pp_rank = int(mpu.get_pipeline_model_parallel_rank())
        dp_rank = int(mpu.get_data_parallel_rank(with_context_parallel=True))
        tp_rank = int(mpu.get_tensor_model_parallel_rank())

        local_ple: dict[str, str] = {}
        local_err: str | None = None
        for rec in ple_recs:
            if rec.param is None:
                continue
            key = by_object.get(id(rec.param)) or by_storage.get(identity(rec.param))
            if key is None:
                local_err = f"rank {global_rank}: No Actor-local weight for trainable PLE task {rec.megatron_name}"
                break
            local_ple[rec.megatron_name] = key

        gathered: list[Any] = [None] * world
        payload = (global_rank, pp_rank, dp_rank, tp_rank, sorted(local_ple), local_err)
        if world > 1:
            dist.all_gather_object(gathered, payload, group=metadata_group)
        else:
            gathered[0] = payload
        errors = [err for *_, err in gathered if err is not None]
        if errors:
            raise ValueError("; ".join(errors))

        all_names = sorted({name for _, _, _, _, names, _ in gathered for name in names})
        self._trainable_ple_global_names = frozenset(
            n for ple_name in all_names for n in (ple_name, _normalize_global_name(ple_name.replace(".to_wrap.", ".")))
        )
        for ple_name in all_names:
            owners = [
                (g_rank, p_rank, d_rank, t_rank)
                for g_rank, p_rank, d_rank, t_rank, names, _ in gathered
                if ple_name in names
            ]
            target_pp, target_dp = min((p_rank, d_rank) for _, p_rank, d_rank, _ in owners)
            tp_members = [
                (t_rank, g_rank)
                for g_rank, p_rank, d_rank, t_rank in owners
                if p_rank == target_pp and d_rank == target_dp
            ]
            rep_rank = min(tp_members, key=lambda x: x[0])[1]
            in_tp_group = ple_name in local_ple and pp_rank == target_pp and dp_rank == target_dp
            local_key = local_ple.get(ple_name)
            if local_key is not None:
                self._trainable_ple_vkeys.add(local_key)
            self.ple_exports.append((ple_name, local_key, in_tp_group, global_rank == rep_rank, rep_rank))

    def stream_trainable_ple(
        self,
        current: Mapping[str, torch.Tensor],
        *,
        metadata_group: Any,
        device: torch.device,
        max_bytes: int,
        verify: bool = False,
        record_schema: bool = False,
    ) -> Iterator[list[DeltaWeight]]:
        """Stream trainable PLE tables via TP-coordinated ``iter_ple_shards``
        and bounded dense slices."""
        ranks = dist.get_process_group_ranks(metadata_group)
        rank = dist.get_rank(metadata_group)
        root_global, is_root = ranks[0], rank == 0
        converter = self.iterator._bridge_converter

        for ple_name, local_key, in_tp_group, is_rep, rep_rank in self.ple_exports:
            cnt_err: BaseException | None = None
            cnt_box: list[Any] = [0]
            if is_rep:
                try:
                    cnt_box = [int(converter.ple_shard_count(ple_name))]
                except Exception as exc:
                    cnt_err = exc
            ShardDeltaExporter._sync_group_error(metadata_group, rank, cnt_err)
            dist.broadcast_object_list(cnt_box, src=rep_rank, group=metadata_group)
            n_shards = int(cnt_box[0])

            it_err: BaseException | None = None
            it: Iterator[tuple[str, torch.Tensor]] | None = None
            if in_tp_group:
                try:
                    assert local_key is not None
                    it = iter(converter.iter_ple_shards(ple_name, current[local_key].detach(), all_pp_stages=False))
                except Exception as exc:
                    it_err = exc

            with closing(it) if it is not None else nullcontext():
                ShardDeltaExporter._sync_group_error(metadata_group, rank, it_err)
                for _ in range(n_shards):
                    flat: torch.Tensor | None = None
                    meta_box: list[Any] = [None]
                    shard_err: BaseException | None = None
                    if in_tp_group:
                        try:
                            assert it is not None
                            hf_name, shard = next(it)
                            try:
                                if is_rep:
                                    flat = shard.detach().contiguous().reshape(-1)
                                    dtype = shard.dtype
                                    max_elems = max(1, (max_bytes - 2 * WIRE_ALIGNMENT) // dtype.itemsize)
                                    nonfinite = False
                                    if flat.is_floating_point():
                                        nf = torch.zeros((), dtype=torch.bool, device=flat.device)
                                        for lo in range(0, flat.numel(), max_elems):
                                            nf.logical_or_(~torch.isfinite(flat[lo : lo + max_elems]).all())
                                        nonfinite = bool(nf.item())
                                    if nonfinite:
                                        flat = None
                                        meta_box = [("__error__", f"Nonfinite trainable PLE shard: {hf_name}")]
                                    else:
                                        n_chunks = max(1, (flat.numel() + max_elems - 1) // max_elems)
                                        meta_box = [
                                            (
                                                hf_name,
                                                tuple(shard.shape),
                                                str(dtype).removeprefix("torch."),
                                                n_chunks,
                                                max_elems,
                                            )
                                        ]
                            finally:
                                del shard
                        except Exception as exc:
                            flat = None
                            shard_err = exc
                    ShardDeltaExporter._sync_group_error(metadata_group, rank, shard_err)
                    dist.broadcast_object_list(meta_box, src=rep_rank, group=metadata_group)
                    if meta_box[0][0] == "__error__":
                        raise ValueError(meta_box[0][1])
                    b_name, b_shape, b_dtype_str, n_chunks, max_elems = meta_box[0]
                    b_dtype = getattr(torch, b_dtype_str)
                    if record_schema:
                        sig = (tuple(b_shape), b_dtype)
                        if b_name in self.schema:
                            raise ValueError(
                                f"Duplicate native FULL slot {b_name}: {self.schema[b_name]} followed by {sig}"
                            )
                        self.schema[b_name] = sig

                    total = prod(b_shape)
                    cross_rank = rep_rank != root_global
                    buf_elems = min(total, max_elems)
                    prep_err: BaseException | None = None
                    send_buf: torch.Tensor | None = None
                    recv_buf: torch.Tensor | None = None
                    if cross_rank:
                        try:
                            if is_rep:
                                send_buf = torch.empty(buf_elems, dtype=b_dtype, device="cpu")
                            elif is_root:
                                recv_buf = torch.empty(buf_elems, dtype=b_dtype, device="cpu")
                        except Exception as exc:
                            prep_err = exc
                        ShardDeltaExporter._sync_group_error(metadata_group, rank, prep_err)

                    for c_idx in range(n_chunks):
                        lo, hi = c_idx * max_elems, min(total, (c_idx + 1) * max_elems)
                        n_elems = hi - lo
                        if cross_rank:
                            copy_err: BaseException | None = None
                            send_view: torch.Tensor | None = None
                            if is_rep:
                                assert flat is not None and send_buf is not None
                                try:
                                    send_view = send_buf[:n_elems]
                                    send_view.copy_(flat[lo:hi])
                                except Exception as exc:
                                    copy_err = exc
                            ShardDeltaExporter._sync_group_error(metadata_group, rank, copy_err)
                            if is_rep:
                                assert send_view is not None
                                dist.send(send_view, dst=root_global, group=metadata_group)
                                send_view = None
                            elif is_root:
                                assert recv_buf is not None
                                dist.recv(recv_buf[:n_elems], src=rep_rank, group=metadata_group)

                        chunk_t: torch.Tensor | None = None
                        device_err: BaseException | None = None
                        if is_root:
                            try:
                                if is_rep:
                                    assert flat is not None
                                    chunk_t = flat[lo:hi].to(device=device, copy=True)
                                else:
                                    assert recv_buf is not None
                                    chunk_t = recv_buf[:n_elems].to(device=device, copy=True)
                            except Exception as exc:
                                device_err = exc
                        ShardDeltaExporter._sync_group_error(metadata_group, rank, device_err)

                        if is_root:
                            assert chunk_t is not None
                            yield [
                                DeltaWeight(
                                    b_name,
                                    b_shape,
                                    b_dtype,
                                    None,
                                    chunk_t,
                                    verify=verify,
                                    slice_start=lo if n_chunks > 1 else None,
                                    always_full=True,
                                )
                            ]
                        else:
                            yield []
                    flat = None

        if record_schema and self._pre_seed_schema is not None:
            if self._pre_seed_schema != self.schema:
                self.index = None
            self._pre_seed_schema = None
