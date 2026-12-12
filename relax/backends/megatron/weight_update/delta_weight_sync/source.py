# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from verl, Copyright 2025 Bytedance Ltd. and/or its affiliates, Apache-2.0.

"""Megatron Bridge shard source for seed export, sparse delta projection, and
atomic fusion groups."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing, contextmanager
from copy import copy
from dataclasses import replace
from math import prod
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from relax.distributed.delta_weight_sync.codec import WIRE_ALIGNMENT, DeltaWeight
from relax.distributed.delta_weight_sync.snapshot import CudaShardInputs
from relax.distributed.delta_weight_sync.sparse_gather import (
    GatherQueue,
    agree_on_sparse_work,
    shard_delta_indices,
)

from ..fusion import fusion_groups
from .projection import McoreParamExport, build_export_index, mcore_hf_delta_entry


class BridgeShardSource:
    """Bind local Megatron-Bridge probes, frozen PLE skipping, and atomic
    fusion groups to Relax Actor weights."""

    def __init__(self, iterator: Any, *, param_filter: Any = None) -> None:
        self.iterator = iterator
        self.param_filter = param_filter
        self.schema: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        self.index: list[McoreParamExport] | None = None
        self.frozen_rows: frozenset[str] = frozenset()
        self._frozen_hf_names: frozenset[str] = frozenset()
        self.keys: list[str | None] = []
        self.dtypes: list[torch.dtype] = []
        self.output_dtypes: list[torch.dtype] = []
        self.group: Any = None
        self._saved_iter_filter_active: bool | None = None

    def param_filter_override(self, *, active: bool | None) -> None:
        """Synchronize the internal Bridge iterator's filter with seed vs
        verify mode."""
        iter_filter = getattr(self.iterator, "param_filter", None)
        if iter_filter is None:
            return
        if active is None:
            if self._saved_iter_filter_active is not None:
                iter_filter.active = self._saved_iter_filter_active
                self._saved_iter_filter_active = None
        else:
            if self._saved_iter_filter_active is None:
                self._saved_iter_filter_active = iter_filter.active
            iter_filter.active = active

    def frozen_shards(self) -> set[str]:
        """Return vanilla keys of frozen host PLE tables to skip from snapshot
        and delta scan."""
        from ..common import _named_params_and_buffers_vanilla

        iterator = self.iterator
        sources = getattr(iterator, "host_ple_sources", {})
        patterns = self.param_filter.patterns if self.param_filter is not None else ()
        vanilla_tensors = dict(
            _named_params_and_buffers_vanilla(getattr(iterator, "model", ()), include_persistent_buffers=True)
        )
        frozen: set[str] = set()
        for name, global_name in sources.items():
            if any(p.search(global_name) if hasattr(p, "search") else str(p) in global_name for p in patterns):
                frozen.add(name)
                continue
            vkey = iterator._vanilla_key_map.get(name)
            tensor = vanilla_tensors.get(vkey) if vkey is not None else None
            if tensor is not None and not tensor.requires_grad and tensor.device.type == "cpu":
                frozen.add(name)
        self.frozen_rows = frozenset(sources[name] for name in frozen)
        return {iterator._vanilla_key_map[name] for name in frozen if name in iterator._vanilla_key_map}

    def _collect_frozen_hf_names(
        self, metadata_group: Any | None = None, global_names: Iterable[str] | None = None
    ) -> frozenset[str]:
        """Collect frozen host PLE HF names globally across PP stages.

        Uses explicit ``frozen_rows`` / configured skip patterns independent of
        ``param_filter.active`` so the initial seed step excludes the exact
        same frozen PLE slots as projection.
        """
        from ..bridge_converter import _resolve_hf_name_against_checkpoint

        iterator = self.iterator
        converter = iterator._bridge_converter
        if global_names is None:
            if self.frozen_rows:
                target_names = self.frozen_rows
            else:
                host_ple = getattr(iterator, "host_ple_sources", {})
                target_names = {
                    global_name
                    for raw_name, global_name in host_ple.items()
                    if self._is_frozen_ple_name(raw_name, global_name)
                }
        else:
            target_names = set(global_names)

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
            merged: set[str] = set()
            for items in gathered:
                if items:
                    merged.update(items)
            return frozenset(merged)
        return frozenset(local_names)

    def _is_frozen_ple_name(self, raw_name: str, global_name: str) -> bool:
        if self.param_filter is None:
            return False
        patterns = getattr(self.param_filter, "patterns", None)
        if patterns is None:
            return bool(self.param_filter.should_skip(raw_name) or self.param_filter.should_skip(global_name))
        return any(
            (p.search(raw_name) or p.search(global_name))
            if hasattr(p, "search")
            else (p in raw_name or p in global_name)
            for p in patterns
        )

    def preserved_native_names(self) -> set[str]:
        """Return HF shard names belonging to skipped frozen host PLE
        tables."""
        if self._frozen_hf_names:
            return set(self._frozen_hf_names)
        return set(self._collect_frozen_hf_names(self.group))

    def native_chunks(self, shards: Mapping[str, torch.Tensor], *, backup_done: Any = None) -> Iterator:
        iter_filter = getattr(self.iterator, "param_filter", None)
        saved = None
        if iter_filter is not None and self.param_filter is not None:
            saved = iter_filter.active
            iter_filter.active = self.param_filter.active
        try:
            yield from self.iterator.get_hf_weight_chunks(shards, backup_done=backup_done)
        finally:
            if iter_filter is not None and saved is not None:
                iter_filter.active = saved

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
        schema: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        for chunk in self.iterator.get_hf_weight_chunks(shards, backup_done=backup_done):
            for name, tensor in chunk:
                sig = (tuple(tensor.shape), tensor.dtype)
                if name in schema:
                    raise ValueError(f"Duplicate native FULL slot {name}: {schema[name]} followed by {sig}")
                schema[name] = sig
            yield chunk
        if self.schema != schema:
            self.index = None
        self.schema = schema

    def _postprocess(self, name: str, outputs: dict) -> dict:
        from relax.backends.megatron.weight_conversion.processors import remove_padding

        cropped = {key: remove_padding(name, tensor, self.iterator.args.vocab_size) for key, tensor in outputs.items()}
        return dict(self.iterator._bridge_converter.postprocess_hf_outputs(name, cropped))

    def prepare(self, metadata_group: Any) -> None:
        if self.index is not None and self.group is metadata_group:
            return
        from megatron.bridge import AutoBridge

        from relax.utils.megatron_bridge_utils import patch_megatron_model

        from ..common import named_params_and_buffers

        model, args = self.iterator.model, self.iterator.args
        bridge = AutoBridge.from_hf_pretrained(args.hf_checkpoint, trust_remote_code=True)
        self.iterator._bridge_converter.init_tasks()
        self.frozen_shards()
        if metadata_group is not None and dist.get_world_size(metadata_group) > 1:
            gathered_frozen: list[Any] = [None] * dist.get_world_size(metadata_group)
            dist.all_gather_object(gathered_frozen, sorted(self.frozen_rows), group=metadata_group)
            self.frozen_rows = frozenset(name for items in gathered_frozen if items for name in items)

        with patch_megatron_model(model):
            index = build_export_index(
                bridge,
                model,
                {},
                metadata_group=metadata_group,
                postprocess=self._postprocess,
                postprocess_preserves_bits=self.iterator._bridge_converter.local_hf_postprocess_preserves_bits,
                native_schema=self.schema,
                frozen_rows=self.frozen_rows,
            )

        tensors = list(
            named_params_and_buffers(args, model, convert_to_global_name=False, include_persistent_buffers=True)
        )
        by_object = {id(t): key for key, t in tensors}

        def identity(t: torch.Tensor) -> tuple:
            return (t.device, t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)

        by_storage = {identity(t): key for key, t in tensors if t.numel()}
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

        # Exclude frozen host PLE HF slots globally across PP stages when validating schema.
        self._frozen_hf_names = (
            self._collect_frozen_hf_names(metadata_group, self.frozen_rows) if self.frozen_rows else frozenset()
        )
        frozen_hf = self._frozen_hf_names

        projected = {n: tuple(shape) for rec in index for n, shape in (rec.slots or ())}
        native = {name: shape for name, (shape, _) in self.schema.items() if name not in frozen_hf}
        if native != projected:
            missing = sorted(native.keys() - projected.keys())
            extra = sorted(projected.keys() - native.keys())
            wrong = sorted(n for n in native.keys() & projected.keys() if native[n] != projected[n])
            raise ValueError(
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
        for i in batch:
            rec = self.index[i]
            owns = rec.param is not None and rec.spec.contributes and (rec.spec.gather_group is not None or root)
            value = previous.shards[self.keys[i]] if owns and self.keys[i] is not None else None
            length = value.nbytes + value.element_size() - 1 if value is not None else 0
            if pending and size + length > previous.slot_bytes:
                buckets.append(pending)
                pending, size = [], 0
            pending.append(SimpleNamespace(name=i, src_rank=0 if owns else -1))
            size += length
        if pending:
            buckets.append(pending)
        with closing(previous.prefetch(buckets, dict(enumerate(self.keys)), 0)) as copies:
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
                indices, values = shard_delta_indices(now, base, 0)
                if nonfinite is not None and values.is_floating_point():
                    nonfinite.logical_or_(~torch.isfinite(values).all())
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
            rec, 0, indices, values, {}, previous_shard=base, wire_dtype=self.output_dtypes[i]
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
        metadata_group: Any,
        control: torch.Tensor,
        limit: int,
        max_round_bytes: int,
        gpu_budget: int | None,
    ) -> list[DeltaWeight]:
        assert self.index is not None
        buffers: dict[str, torch.Tensor] = {}
        covered: dict[str, torch.Tensor] = {}
        received: dict[str, int] = defaultdict(int)
        sizes = {name: prod(self.schema[name][0]) for name in names}
        native_bytes = sum(sizes[name] * self.schema[name][1].itemsize for name in names)
        if native_bytes > limit:
            from relax.distributed.delta_weight_sync.driver import NativeFullFallback

            raise NativeFullFallback(
                f"Complete atomic group ({native_bytes} B) exceeds dense frame budget ({limit} B)"
            )
        with agree_on_sparse_work(metadata_group, control, "atomic group admission"):
            if root:
                buffers = {name: torch.empty(sizes[name], dtype=self.schema[name][1], device=device) for name in names}
                covered = {name: torch.zeros(sizes[name], dtype=torch.bool, device=device) for name in names}

        def consume(name: str, _dtype_str: str, _shape: tuple, indices: torch.Tensor, values: torch.Tensor) -> None:
            buffers[name].index_copy_(0, indices.long(), values)
            covered[name][indices.long()] = True
            received[name] += indices.numel()

        queue = GatherQueue(max_round_bytes, root, consume)
        with agree_on_sparse_work(metadata_group, control, "atomic group projection"):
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
        with agree_on_sparse_work(metadata_group, control, "atomic group gather"):
            queue.flush_all()
        with agree_on_sparse_work(metadata_group, control, "atomic group completeness"):
            if root:
                for name in names:
                    if received[name] != sizes[name] or not covered[name].all():
                        raise ValueError(f"Incomplete atomic group member: {name}")
                    if buffers[name].is_floating_point() and not torch.isfinite(buffers[name]).all():
                        raise ValueError(f"Nonfinite atomic group member: {name}")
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
        gpu_budget_bytes: int | None = None,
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

        for start in range(0, len(self.index), 32):
            batch = range(start, min(start + 32, len(self.index)))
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
            with (
                agree_on_sparse_work(metadata_group, control),
                self._prefetch_rows(batch, previous, root) as rows,
            ):
                for i in rows:
                    rec = self.index[i]
                    slots, counts, idx, val = self._project_local(
                        i,
                        current,
                        previous,
                        device,
                        root,
                        nonfinite=nonfinite if any(n in group_slots for n, _ in (rec.slots or ())) else None,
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
            with agree_on_sparse_work(metadata_group, control, "sparse gather"):
                queue.flush_all()

            control.fill_(len(out_chunks) if root else 0)
            dist.broadcast(control, src=ranks[0], group=metadata_group)
            for j in range(int(control.item())):
                yield out_chunks[j] if root else []
            out_chunks.clear()

        if groups:
            with agree_on_sparse_work(metadata_group, control, "atomic group dirty agreement"):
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
                        metadata_group,
                        control,
                        max(limit, dense_budget_bytes or limit),
                        max_round_bytes,
                        gpu_budget_bytes,
                    )
