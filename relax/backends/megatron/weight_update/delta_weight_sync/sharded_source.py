# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from verl, Copyright 2025 Bytedance Ltd. and/or its affiliates, Apache-2.0.

"""Bind verl's local Megatron probes and sparse gather to the selected Relax
Actor weights."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from copy import copy
from dataclasses import asdict, replace
from itertools import islice
from math import prod
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from relax.distributed.delta_weight_sync.codec import WIRE_ALIGNMENT, DeltaWeight
from relax.distributed.delta_weight_sync.shard_snapshot import CudaShardInputs
from relax.distributed.delta_weight_sync.sparse_gather import (
    SparseGatherTraffic,
    _GatherQueue,
    agree_on_sparse_work,
    shard_delta_indices,
)

from ..fusion import fusion_groups
from .projection import build_export_index, mcore_hf_delta_entry
from .streamed_row_projection import UnsupportedStreamedLayout


class BridgeShardSource:
    def __init__(self, iterator: Any, *, param_filter: Any = None) -> None:
        self.iterator = iterator
        self.param_filter = param_filter
        self.schema: dict = {}
        self.index: list | None = None
        self.frozen_rows: set[str] = set()
        self.keys: list[str | None] = []
        self.dtypes: list[torch.dtype] = []
        self.output_dtypes: list[torch.dtype] = []
        self.metrics: dict = {}
        self.native_only_reason: str | None = None
        self.group = None

    def frozen_shards(self) -> set[str]:
        iterator = self.iterator
        sources = getattr(iterator, "host_ple_sources", {})
        patterns = self.param_filter.patterns if self.param_filter is not None else ()
        frozen = {name for name, global_name in sources.items() if any(p.search(global_name) for p in patterns)}
        self.frozen_rows = {sources[name] for name in frozen}
        return {iterator._vanilla_key_map[name] for name in frozen if name in iterator._vanilla_key_map}

    def preserved_native_names(self) -> set[str]:
        from ..bridge_converter import _resolve_hf_name_against_checkpoint

        iterator = self.iterator
        names = set()
        for name in getattr(iterator, "host_ple_sources", {}).values():
            if self.param_filter is not None and self.param_filter.should_skip(name):
                _, task = iterator._bridge_converter._lookup_task(name)
                if task is not None:
                    names.update(
                        _resolve_hf_name_against_checkpoint(hf, self.schema) for hf in task.mapping.hf_param.values()
                    )
        return names

    def native_chunks(self, shards: Mapping) -> Iterator:
        """Read the native stream without changing the schema or sparse
        metrics."""
        return self.iterator.get_hf_weight_chunks(shards)

    def dense_chunks(self, entries: list, *, verify: bool = False) -> Iterator[list[DeltaWeight]]:
        """Keep native loader dependencies atomic in seeds and FULL
        verification."""
        values = dict(entries)
        groups = fusion_groups(values, getattr(self.iterator, "_hf_weight_fusion_groups", ()))
        by_name = {name: group for group in groups for name in group}
        emitted = set()
        ordinary = []

        def weight(name, *, atomic=False):
            value = values[name]
            return DeltaWeight(
                name, tuple(value.shape), value.dtype, None, value.detach().contiguous().reshape(-1), verify, atomic
            )

        for name, _ in entries:
            if name in emitted:
                continue
            group = by_name.get(name)
            if group is None:
                ordinary.append(weight(name))
                continue
            if ordinary:
                yield ordinary
                ordinary = []
            if len({values[member].dtype for member in group}) != 1:
                raise ValueError(f"Native loader dependency group has mixed dtypes: {group}")
            yield [weight(member, atomic=True) for member in group]
            emitted.update(group)
        if ordinary:
            yield ordinary

    def seed(self, shards: Mapping) -> Iterator:
        schema = {}
        for chunk in self.iterator.get_hf_weight_chunks(shards):
            for name, tensor in chunk:
                signature = (tuple(tensor.shape), tensor.dtype)
                if name in schema:
                    raise ValueError(f"Duplicate native FULL slot {name}: {schema[name]} followed by {signature}")
                schema[name] = signature
            yield chunk
        self.adopt_schema(schema)

    def adopt_schema(self, schema: dict) -> None:
        """Register the directory from an already completed native FULL
        stream."""
        if self.schema != schema:
            self.index = None
            self.native_only_reason = None
        self.schema = schema
        self.metrics = {"native_full_reason": self.native_only_reason} if self.native_only_reason else {}

    def _postprocess(self, name: str, outputs: dict) -> dict:
        from relax.backends.megatron.weight_conversion.processors import remove_padding

        cropped = {key: remove_padding(name, tensor, self.iterator.args.vocab_size) for key, tensor in outputs.items()}
        return dict(self.iterator._bridge_converter.postprocess_hf_outputs(name, cropped))

    def prepare(self, metadata_group, *, selected_sources=None) -> None:
        if (self.index is not None or self.native_only_reason is not None) and self.group is metadata_group:
            return
        from megatron.bridge import AutoBridge

        from relax.utils.megatron_bridge_utils import patch_megatron_model

        from ..common import named_params_and_buffers

        model, args = self.iterator.model, self.iterator.args
        bridge = AutoBridge.from_hf_pretrained(args.hf_checkpoint, trust_remote_code=True)
        self.iterator._bridge_converter.init_tasks()
        self.native_only_reason = None
        try:
            with patch_megatron_model(model):
                index = build_export_index(
                    bridge,
                    model,
                    {},
                    metadata_group=metadata_group,
                    postprocess=self._postprocess,
                    postprocess_preserves_bits=self.iterator._bridge_converter.local_hf_postprocess_preserves_bits,
                    native_schema=self.schema,
                    selected_sources=selected_sources,
                )
        except UnsupportedStreamedLayout as exc:
            # The native FULL just completed. Preserve that exact stream on subsequent versions.
            self.index, self.group, self.native_only_reason = None, metadata_group, str(exc)
            self.metrics = {"native_full_reason": str(exc)}
            return
        tensors = list(
            named_params_and_buffers(args, model, convert_to_global_name=False, include_persistent_buffers=True)
        )
        by_object = {id(t): key for key, t in tensors}

        def identity(t):
            return t.device, t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype

        by_storage = {identity(t): key for key, t in tensors if t.numel()}
        keys, local_types = [], []
        lookup_error = None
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
                for name, tensor in (
                    *rec.module.named_parameters(recurse=False),
                    *rec.module.named_buffers(recurse=False),
                ):
                    source = by_object.get(id(tensor)) or by_storage.get(identity(tensor))
                    if source is not None:
                        rec.module_sources[name] = source
            keys.append(key)
            local_types.append(rec.param.dtype)
        types = [None] * dist.get_world_size(metadata_group)
        dist.all_gather_object(types, (lookup_error, local_types), group=metadata_group)
        errors = [message for message, _ in types if message]
        if errors:
            raise ValueError(f"Source native FULL directory has missing inputs: {errors}")
        dtypes = []
        for column in zip(*(rank_types for _, rank_types in types), strict=True):
            owned = {dt for dt in column if dt is not None}
            if len(owned) != 1:
                raise ValueError("Bridge ranks disagree on a weight storage dtype")
            dtypes.append(owned.pop())
        projected = {n: tuple(shape) for rec in index for n, shape in rec.slots}
        native = {name: shape for name, (shape, _) in self.schema.items()}
        if native != projected:
            missing = sorted(self.schema.keys() - projected.keys())
            extra = sorted(projected.keys() - self.schema.keys())
            wrong = sorted(n for n in self.schema.keys() & projected.keys() if native[n] != projected[n])
            raise ValueError(
                f"Bridge projection differs from native FULL: missing={missing[:8]} extra={extra[:8]} geometry={[(n, self.schema[n], projected[n]) for n in wrong[:4]]}"
            )
        outputs = []
        for rec in index:
            types = {self.schema[name][1] for name, _ in rec.slots}
            if len(types) != 1:
                raise ValueError(f"One verl projection row must have one native output dtype: {rec.megatron_name}")
            outputs.append(types.pop())
        self.index, self.keys, self.dtypes, self.output_dtypes, self.group = (
            index,
            keys,
            dtypes,
            outputs,
            metadata_group,
        )

    @staticmethod
    def _local(mapping: Mapping, key: str, device) -> torch.Tensor:
        if isinstance(mapping, CudaShardInputs):
            mapping = mapping.active if key in mapping.active else mapping.shards
        return mapping[key].detach().to(device=device, non_blocking=True).contiguous().view(-1)

    @contextmanager
    def _prefetch_rows(self, batch, previous, root, *, enabled=True):
        if not enabled or not isinstance(previous, CudaShardInputs) or not previous.slot_bytes:
            yield iter(batch)
            return
        # Local copy sub-buckets do not change the 32-row collective batches.
        # Two slots charge at most 2 * slot_bytes against the existing CUDA
        # workspace peak guard. Oversized inputs retain the ordinary H2D path.
        buckets, pending, size = [], [], 0
        for i in batch:
            rec = self.index[i]
            owns = rec.param is not None and rec.spec.contributes and (rec.spec.gather_group is not None or root)
            value = previous.shards[self.keys[i]] if owns else None
            length = value.nbytes + value.element_size() - 1 if value is not None else 0
            if pending and size + length > previous.slot_bytes:
                buckets.append(pending)
                pending, size = [], 0
            pending.append(SimpleNamespace(name=i, src_rank=0 if owns else -1))
            size += length
        if pending:
            buckets.append(pending)
        # The sparse projector only reads these ACK views. Keep its old-value
        # probe on the consumer stream inside prefetch's event-fenced yield;
        # close on exceptions too, before any copy slot can be reused.
        with closing(previous.prefetch(buckets, dict(enumerate(self.keys)), 0)) as copies:
            yield (row.name for group in copies for row in group)

    def _project_local(self, i, current, previous, device, root, *, dense=False, nonfinite=None):
        rec, key, dtype = self.index[i], self.keys[i], self.dtypes[i]
        base = None
        if rec.param is not None and rec.spec.contributes and (rec.spec.gather_group is not None or root):
            now = self._local(current, key, device)
            base = None if dense else self._local(previous, key, device)
            if now.numel() != rec.param.numel() or (
                base is not None and (now.shape != base.shape or now.dtype != base.dtype)
            ):
                raise ValueError(f"Local snapshot geometry changed for {rec.megatron_name}")
            if dense:
                if not torch.isfinite(now).all():
                    raise ValueError(f"Nonfinite native group source: {rec.megatron_name}")
                indices, values = torch.arange(now.numel(), device=device), now
            else:
                indices, values = shard_delta_indices(now, base, 0)
                if nonfinite is not None:
                    nonfinite.logical_or_(~torch.isfinite(values).all())
        else:
            indices = torch.empty(0, dtype=torch.int64, device=device)
            values = torch.empty(0, dtype=dtype, device=device)
        if dense and rec.module_sources and rec.param is not None and rec.spec.contributes:
            # A native mapping may read peer parameters. Replay the selected
            # Actor snapshot without replacing tensors on the live module.
            module = copy(rec.module)
            module._parameters = dict(module._parameters)
            module._buffers = dict(module._buffers)
            for name, source in rec.module_sources.items():
                table = module._parameters if name in module._parameters else module._buffers
                table[name] = self._local(current, source, device).view_as(table[name])
            rec = replace(rec, module=module)
        slots, _, counts, idx, val = mcore_hf_delta_entry(
            rec, 0, indices, values, {}, previous_shard=base, wire_dtype=self.output_dtypes[i]
        )
        return slots, counts, idx, val

    @staticmethod
    def _select_slots(slots, counts, idx, val, names):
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
        names,
        rows,
        current,
        device,
        root,
        metadata_group,
        control,
        limit,
        max_round_bytes,
        gpu_budget,
        traffic,
        group_stats,
    ):

        buffers, covered, received = {}, {}, defaultdict(int)
        with agree_on_sparse_work(metadata_group, control, "native group admission"):
            sizes = {name: prod(self.schema[name][0]) for name in names}
            native_bytes = sum(sizes[name] * self.schema[name][1].itemsize for name in names)
            if native_bytes > limit:
                raise ValueError("Complete native group exceeds the admitted wire frame budget")
            if any(self.index[i].streamed_rows is not None for i in rows):
                raise ValueError("Streamed row mappings cannot form an atomic native group")
            # Full local coordinates, probe outputs, gather copies and the root's
            # dense/coverage storage coexist. Admit this small replay before allocating.
            projection_bytes = sum(
                (self.index[i].param.numel() * (self.dtypes[i].itemsize + 8) if self.index[i].param is not None else 0)
                + sum(prod(shape) for _, shape in self.index[i].slots) * (self.dtypes[i].itemsize + 16)
                + sum(getattr(self.index[i].module, name).nbytes for name in self.index[i].module_sources or ())
                for i in rows
            )
            gather_bytes = min(max_round_bytes, sum(sizes.values()) * 6 * dist.get_world_size(metadata_group))
            workspace = projection_bytes + 3 * gather_bytes + native_bytes + sum(sizes.values())
            if gpu_budget is not None and workspace > gpu_budget:
                raise ValueError("Complete native group exceeds the source GPU workspace budget")
            if root:
                buffers = {name: torch.empty(sizes[name], dtype=self.schema[name][1], device=device) for name in names}
                covered = {name: torch.zeros(sizes[name], dtype=torch.bool, device=device) for name in names}

        def consume(name, dtype_str, shape, indices, values):
            buffers[name].index_copy_(0, indices.long(), values)
            covered[name][indices.long()] = True
            received[name] += indices.numel()

        queue = _GatherQueue(max_round_bytes, root, consume, traffic)
        with agree_on_sparse_work(metadata_group, control, "native group projection"):
            for i in rows:
                slots, counts, idx, val = self._project_local(i, current, None, device, root, dense=True)
                slots, counts, idx, val = self._select_slots(slots, counts, idx, val, names)
                totals = group_stats.setdefault(self.index[i].spec.gather_group, [0, 0, 0])
                totals[0] += 1
                totals[1] += idx.nbytes
                totals[2] += val.nbytes
                queue.put(
                    self.index[i].spec.gather_group,
                    slots,
                    str(self.output_dtypes[i]).removeprefix("torch."),
                    counts,
                    idx,
                    val,
                )
            queue.prepare()
        with agree_on_sparse_work(metadata_group, control, "native group gather"):
            queue.flush_all()
        with agree_on_sparse_work(metadata_group, control, "native group completeness"):
            if root:
                for name in names:
                    if received[name] != sizes[name] or not covered[name].all():
                        raise ValueError(f"Incomplete native group member: {name}")
                    if not torch.isfinite(buffers[name]).all():
                        raise ValueError(f"Nonfinite native group member: {name}")
        return (
            [
                DeltaWeight(name, self.schema[name][0], self.schema[name][1], None, buffers[name], atomic=True)
                for name in names
            ]
            if root
            else []
        )

    def _batches(self, window_budget, current, previous, device, group, control, stats):
        start = 0
        for i, rec in enumerate(self.index):
            if rec.streamed_rows is None:
                if i + 1 - start == 32:
                    yield range(start, i + 1), None
                    start = i + 1
                continue
            if start < i:
                yield range(start, i), None
            if rec.megatron_name in self.frozen_rows:
                start = i + 1
                continue
            table = rec.streamed_rows
            max_words = table.word_budget(window_budget, self.dtypes[i].itemsize, dist.get_world_size(group))
            windows = table.windows(max_words)
            # Bound both the raw input read per window and the total sparse workspace
            # per native slot batch. The prescan count is an upper bound after TP SUM.
            pending = []
            words = 0
            count_batch = max(1, min(128, window_budget // 32))
            while batch := list(islice(windows, count_batch)):
                started = perf_counter()
                with agree_on_sparse_work(group, control):
                    counts = table.change_counts(
                        batch,
                        current,
                        previous,
                        self.keys[i],
                        self.dtypes[i],
                        device,
                        rec.spec.contributes,
                        control.device,
                    )
                # Exactly one rank owns each window. All Actors can skip unchanged windows together.
                dist.all_reduce(counts, op=dist.ReduceOp.MAX, group=group)
                stats["count_input_bytes"] += counts.nbytes
                amounts = counts.cpu().tolist()
                del counts
                stats["prescan_host_wall_s"] += perf_counter() - started
                stats["windows"] += len(batch)
                for window, amount in zip(batch, amounts, strict=True):
                    if pending and (
                        window.name != pending[0][0].name or words + amount > max_words or len(pending) == count_batch
                    ):
                        yield range(i, i + 1), pending
                        pending, words = [], 0
                    if amount:
                        pending.append((window, amount))
                        words += amount
                        stats["changed_windows"] += 1
            if pending:
                yield range(i, i + 1), pending
            start = i + 1
        if start < len(self.index):
            yield range(start, len(self.index)), None

    def chunks(
        self,
        current,
        previous,
        *,
        full_names,
        metadata_group,
        device,
        max_round_bytes,
        staging_budget_bytes,
        gpu_budget_bytes=None,
        atomic_group_limit_bytes=None,
    ):

        if self.index is None or full_names:
            raise RuntimeError("The verl sparse source needs its acknowledged native FULL seed")
        ranks = dist.get_process_group_ranks(metadata_group)
        rank = dist.get_rank(metadata_group)
        root = rank == 0
        control = torch.zeros(
            1, dtype=torch.int32, device=device if dist.get_backend(metadata_group) == "nccl" else "cpu"
        )
        limit = min(max_round_bytes, staging_budget_bytes)
        groups = fusion_groups(self.schema, getattr(self.iterator, "_hf_weight_fusion_groups", ()))
        native_full = set().union(*(rec.native_full_slots for rec in self.index))
        grouped = {name for names in groups for name in names}
        groups += tuple((name,) for name in sorted(native_full - grouped))
        group_slots = {name: g for g, names in enumerate(groups) for name in names}
        group_rows = [[] for _ in groups]
        for i, rec in enumerate(self.index):
            for g in {group_slots[n] for n, _ in rec.slots if n in group_slots}:
                group_rows[g].append(i)
        dirty = [bool(native_full.intersection(names)) for names in groups]
        nonfinite = torch.zeros((), dtype=torch.bool, device=device)
        projection_s = gather_s = 0.0
        native_group_s = 0.0
        native_group_count = native_group_bytes = 0
        group_stats = {}
        traffic = defaultdict(SparseGatherTraffic)
        streamed = dict(
            windows=0,
            changed_windows=0,
            slot_batches=0,
            prescan_host_wall_s=0.0,
            count_input_bytes=0,
            tp_sum_input_bytes=0,
        )

        # Every Actor walks the same directory. Only the wire publisher retains gathered slots.
        for batch, windows in self._batches(
            min(limit, gpu_budget_bytes or limit), current, previous, device, metadata_group, control, streamed
        ):
            chunks: list[list] = []
            used = 0

            def consume(name, dtype_str, shape, idx, values):
                nonlocal used
                if not idx.numel():
                    return
                dtype = getattr(torch, dtype_str)
                # Each change carries an int32 position and one native value.
                width = torch.int32.itemsize + values.element_size()
                # Reserve padding for the frame start and its aligned value section.
                alignment_reserve = 2 * WIRE_ALIGNMENT
                max_count = max(1, (limit - alignment_reserve) // width)
                for lo in range(0, idx.numel(), max_count):
                    indices = idx[lo : lo + max_count]
                    data = values[lo : lo + max_count]
                    size = indices.numel() * width + alignment_reserve
                    if not chunks or used + size > limit:
                        chunks.append([])
                        used = 0
                    chunks[-1].append(DeltaWeight(name, shape, dtype, indices, data))
                    used += size

            queue = _GatherQueue(max_round_bytes, root, consume, traffic)
            started = perf_counter()
            with (
                agree_on_sparse_work(metadata_group, control),
                self._prefetch_rows(batch, previous, root, enabled=windows is None) as rows,
            ):
                for i in rows:
                    rec = self.index[i]
                    group = rec.spec.gather_group
                    wire_dtype = self.output_dtypes[i]
                    if windows is None:
                        slots, counts, idx, val = self._project_local(
                            i,
                            current,
                            previous,
                            device,
                            root,
                            nonfinite=nonfinite if any(n in group_slots for n, _ in rec.slots) else None,
                        )
                    else:
                        slots, counts, idx, val, native_bytes = rec.streamed_rows.native_entry(
                            windows,
                            current,
                            previous,
                            self.keys[i],
                            self.dtypes[i],
                            device,
                            rec.spec.contributes,
                            lambda: agree_on_sparse_work(metadata_group, control),
                        )
                        streamed["tp_sum_input_bytes"] += native_bytes
                        streamed["slot_batches"] += 1
                    if any(name in group_slots for name, _ in slots):
                        for (name, _), count in zip(slots, counts.tolist(), strict=True):
                            if name in group_slots and count:
                                dirty[group_slots[name]] = True
                        slots, counts, idx, val = self._select_slots(
                            slots, counts, idx, val, {n for n, _ in slots if n not in group_slots}
                        )
                    totals = group_stats.setdefault(group, [0, 0, 0])
                    totals[0] += 1
                    totals[1] += idx.nbytes
                    totals[2] += val.nbytes
                    queue.put(group, slots, str(wire_dtype).removeprefix("torch."), counts, idx, val)
                queue.prepare()
                projection_s += perf_counter() - started
            started = perf_counter()
            with agree_on_sparse_work(metadata_group, control, "sparse gather"):
                queue.flush_all()
            gather_s += perf_counter() - started
            control.fill_(len(chunks) if root else 0)
            dist.broadcast(control, src=ranks[0], group=metadata_group)
            for j in range(int(control.item())):
                yield chunks[j] if root else []
            chunks.clear()
        if groups:
            with agree_on_sparse_work(metadata_group, control, "native group dirty agreement"):
                flags = torch.tensor([*dirty, False], dtype=torch.int32, device=device)
                flags[-1] = nonfinite
                flags = flags.to(control.device)
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=metadata_group)
            agreed = flags.cpu().tolist()
            if agreed[-1]:
                raise ValueError("Nonfinite changed source in a native dependency group")
            for g, changed in enumerate(agreed[:-1]):
                if changed:
                    started = perf_counter()
                    chunk = self._dense_group(
                        groups[g],
                        group_rows[g],
                        current,
                        device,
                        root,
                        metadata_group,
                        control,
                        min(limit, atomic_group_limit_bytes or limit),
                        max_round_bytes,
                        gpu_budget_bytes,
                        traffic,
                        group_stats,
                    )
                    native_group_s += perf_counter() - started
                    native_group_count += 1
                    native_group_bytes += sum(prod(self.schema[n][0]) * self.schema[n][1].itemsize for n in groups[g])
                    yield chunk
        self.metrics = dict(
            source="delta_sharded",
            source_global_rank=ranks[rank],
            directory_rows=len(self.index),
            hf_slots=len(self.schema),
            projection_host_wall_s=projection_s + streamed["prescan_host_wall_s"],
            canonical_view_rows=sum(getattr(rec, "local_hf_ranges", None) is not None for rec in self.index),
            gather_host_wall_s=gather_s,
            native_group_host_wall_s=native_group_s,
            native_group_count=native_group_count,
            native_group_bytes=native_group_bytes,
            streamed_rows=streamed,
            groups=[
                dict(
                    ranks=dist.get_process_group_ranks(group) if group is not None else [],
                    rows=stats[0],
                    local_index_bytes=stats[1],
                    local_value_bytes=stats[2],
                    **asdict(traffic[group]),
                )
                for group, stats in group_stats.items()
            ],
        )
