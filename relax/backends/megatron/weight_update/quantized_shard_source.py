# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compare acknowledged Megatron shards before re-encoding affected native
quantization groups."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from math import prod
from time import perf_counter

import torch
import torch.distributed as dist

from relax.distributed.weight_sync.native_groups import encoded_member, native_groups

from .bridge_converter import _normalize_global_name
from .shard_snapshot import CudaShardInputs
from .sharded_source import BridgeShardSource, _agree_on_projection
from .verl_sparse_gather import changed_words, shard_delta_indices


_SPARSE_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}


def _storage_changes(previous, current, limit):
    old = previous.contiguous().view(-1).view(torch.uint8)
    new = current.contiguous().view(-1).view(torch.uint8)
    width = current.element_size()
    # The byte mask and any per-word mask must fit even for wide fused inputs.
    window = max(1, min(limit, 64 << 20) // (width + 1)) * width
    # Also return device scalars for an empty native input.
    for start in range(0, max(1, new.numel()), window):
        changed = old[start : start + window] != new[start : start + window]
        nbytes = torch.count_nonzero(changed)
        nwords = nbytes if width == 1 else torch.count_nonzero(changed.view(-1, width).any(dim=1))
        if start == 0:
            byte_count, word_count = nbytes, nwords
        else:
            byte_count = byte_count + nbytes
            word_count = byte_count if width == 1 else word_count + nwords
        del changed
    return word_count, byte_count


def _mxfp4_workspace(rows, cols):
    """Logical temporary bytes in Bridge's quantize_mxfp4_e2m1_like_scale."""
    words = rows * cols
    # The quantizer always processes at least one entire row.
    tile = min(rows, max(1, 16_000_000 // cols)) * cols
    # Whole FP32 copy, packed output, scale template + FP32 scales + returned scale and seven FP32 boundaries.
    full = 4 * words + words // 2 + 6 * (words // 32) + 7 * 4
    # Old/new normalized FP32, abs FP32, bucketize int64, sign/codes uint8
    # intermediates and four half-width int16 pack intermediates. Include the
    # previous iteration's live codes/lo/hi and float scale arithmetic.
    scratch = tile * (2 * 4 + 4 + 8 + 6 + 4) + 10 * 4 * (tile // 32)
    return full + scratch


class _OwnerFrames:
    """Accumulate whole EP slabs by reference.

    All ranks use the same payload sizes.
    """

    def __init__(self, limit: int):
        self.limit = limit
        self.pending = []
        self.size = self.slots = self.last_slots = 0

    def offer(self, entries, size, slots):
        if not slots:
            return []
        # Include potential codec alignment between all native entries.
        size += 8 * slots
        ready = []
        if self.slots and (self.size + size > self.limit or self.slots + slots > 4096):
            ready.append(self.pending)
            self.pending = []
            self.size = self.slots = 0
        if size >= self.limit or slots >= 4096:
            ready.append(entries)
        else:
            self.pending.extend(entries)
            self.size += size
            self.slots += slots
            self.last_slots = slots
        return ready

    def finish(self, before_fallback):
        if not self.slots:
            return []
        if before_fallback and self.slots > self.last_slots:
            # The next converter has its own workspace model; leave only the last original
            # EP batch live in the publisher while it starts reading fallback inputs.
            last = self.pending[-self.last_slots :]
            del self.pending[-self.last_slots :]
            return [self.pending, last]
        return [self.pending]


class QuantizedShardSource:
    def __init__(self, iterator) -> None:
        self.iterator = iterator
        self.native_only_reason = None
        self.metrics = {}
        self.origins = {}
        self.groups = {}
        self.names = ()
        self.projected = BridgeShardSource(iterator)
        self.combined = {}
        self.signatures = {}
        self._expert_group = None
        self._expert_units = {}
        self._expert_sources = set()
        self._expert_sizes = {}

    def seed(self, shards):
        origins = {}
        combined = defaultdict(set)
        signatures = {}

        def observe(source, outputs):
            combined_key = self.iterator._bridge_converter.combined_source_group(source)
            if combined_key is not None:
                combined[combined_key].add(source)
            for name, tensor in outputs:
                signatures[name] = (tuple(tensor.shape), tensor.dtype)
                if name in origins:
                    raise ValueError(f"Duplicate native output for {name}")
                origins[name] = source

        yield from self.iterator.iter_native_rows(shards, observe=observe)
        if not origins:
            raise ValueError("Empty native checkpoint directory")
        self.native_only_reason = None
        self.origins = origins
        groups = native_groups(
            (name, str(dtype).removeprefix("torch."), shape) for name, (shape, dtype) in signatures.items()
        )
        self.groups = groups
        self.group_by_name = {name: key for key, members in groups.items() for name in members}
        self.signatures = signatures
        self.combined = dict(combined)
        for group, sources in combined.items():
            roles = {source.rpartition(".")[2] for source in sources}
            if roles != {"alpha_pre", "alpha_post", "alpha_res"} or not any(
                source in sources for source in origins.values()
            ):
                raise ValueError(f"Incomplete native mHC conversion for {group}")
        native_sources = {source for name, source in origins.items() if signatures[name][1] not in _SPARSE_DTYPES}
        native_sources.update(origins[name] for names in groups.values() if len(names) > 1 for name in names)
        native_sources.update(source for sources in combined.values() for source in sources)
        self.names = tuple(sorted(native_sources))
        self.projected = BridgeShardSource(self.iterator)
        self.projected.schema = {name: sig for name, sig in signatures.items() if origins[name] not in native_sources}
        self.directory_storage = dict(
            complete_native_storage_words=0,
            complete_native_storage_bytes=0,
            sparse_directory_storage_words=0,
            sparse_directory_storage_bytes=0,
        )
        for name, (shape, dtype) in signatures.items():
            words = prod(shape)
            sparse = name in self.projected.schema or (
                name not in self.group_by_name and dtype in _SPARSE_DTYPES and words < 1 << 31
            )
            prefix = "sparse_directory" if sparse else "complete_native"
            self.directory_storage[f"{prefix}_storage_words"] += words
            self.directory_storage[f"{prefix}_storage_bytes"] += words * dtype.itemsize
        self.metrics = dict(self.directory_storage)

    def _mxfp4_source(self, info, names, weight_dtype, scale_dtype):
        # Use only closed weight/scale pairs belonging to this unique BF16 input.
        if not names or info.dtype != torch.bfloat16:
            return None
        units = defaultdict(dict)
        ordered = []
        matrices = []
        for name in names:
            shape, dtype = self.signatures[name]
            member = encoded_member(name, str(dtype).removeprefix("torch."), shape)
            if member is None or self.group_by_name.get(name) != member[0]:
                return None
            base, role = member
            pair = units[base]
            pair[role] = name
            if len(pair) != 2:
                continue
            if set(pair.values()) != self.groups[base]:
                return None
            shape, dtype = self.signatures[pair["weight"]]
            if len(shape) != 2 or min(shape) <= 0 or dtype != weight_dtype:
                return None
            rows, cols = shape[0], shape[1] * 2
            if cols % 32 or self.signatures[pair["scale"]] != ((rows, cols // 32), scale_dtype):
                return None
            # The original loader stream emits the pair when the last member arrives.
            ordered.append(list(pair.values()))
            matrices.append((rows, cols))
        if len(ordered) != len(units) or info.size != sum(2 * r * c for r, c in matrices):
            return None
        wire = sum(prod(self.signatures[n][0]) + 8 for n in names)
        # Keep raw inputs, old + new encoded outputs, a contiguous copy and the EP slab.
        resident = info.size + 4 * wire
        # One native matrix at a time, with raw gather, original restore and mapping copies.
        peak = 3 * info.size + max(_mxfp4_workspace(r, c) for r, c in matrices)
        return ordered, (wire, resident, peak)

    def _expert_schedule(self, metadata_group):
        mesh = getattr(self.iterator, "_unique_expert_owner_mesh", None)
        self._expert_group = mesh(metadata_group) if mesh is not None else None
        self._expert_units = {}
        self._expert_sources = set()
        self._expert_sizes = {}
        if self._expert_group is None:
            return None
        outputs = defaultdict(list)
        for name, source in self.origins.items():
            outputs[source].append(name)
        # A source may expand FC1 into several independent loader pairs.
        # Use only closed, byte-encoded weight/scale outputs from one owner.
        schedule = []
        members = set(dist.get_process_group_ranks(self._expert_group))
        config = self.iterator.quantization_config or {}
        if config.get("quant_method") == "compressed-tensors" and config.get("format") == "mxfp4-pack-quantized":
            weight_dtype = scale_dtype = torch.uint8
        elif config.get("quant_method") == "fp8" and config.get("scale_fmt") == "ue8m0":
            weight_dtype, scale_dtype = torch.int8, getattr(torch, "float8_e8m0fnu", None)
        else:
            return None
        for bucket in self.iterator._expert_buckets:
            schedule.append([(info.name, info.src_rank, info.size) for info in bucket])
            for info in bucket:
                self._expert_sources.add(info.name)
                if info.src_rank in members:
                    known = self._mxfp4_source(info, outputs[info.name], weight_dtype, scale_dtype)
                    if known is not None:
                        self._expert_units[info.name], self._expert_sizes[info.name] = known
        if len(self._expert_sources) != sum(map(len, schedule)):
            self._expert_units.clear()
        return hashlib.sha256(json.dumps([schedule, self._expert_units, self._expert_sizes]).encode()).hexdigest()

    def prepare(self, metadata_group) -> None:
        directory = [(name, source, *self.signatures[name]) for name, source in sorted(self.origins.items())]
        dependencies = sorted((group, sorted(sources)) for group, sources in self.combined.items())
        signature = hashlib.sha256(json.dumps([directory, self.names, dependencies], default=str).encode()).hexdigest()
        try:
            schedule = self._expert_schedule(metadata_group)
        except (RuntimeError, ValueError, AssertionError):
            # An optional mesh lookup can fail on just one rank. Agree on
            # fallback before selecting a shared EP collective schedule.
            schedule = None
        identities = [None] * dist.get_world_size(metadata_group)
        dist.all_gather_object(identities, (signature, schedule), group=metadata_group)
        if len({entry[0] for entry in identities}) != 1:
            raise ValueError("Source ranks disagree on the native quantized output directory")
        if schedule is None or len({entry[1] for entry in identities}) != 1:
            self._expert_group = None
            self._expert_units.clear()
            self._expert_sources.clear()
        if self.projected.schema:
            selected_sources = frozenset(
                _normalize_global_name(self.origins[name]).replace(".to_wrap.", ".") for name in self.projected.schema
            )
            self.projected.prepare(metadata_group, selected_sources=selected_sources)
            if self.projected.native_only_reason is not None:
                self.native_only_reason = self.projected.native_only_reason
                self.metrics["native_full_reason"] = self.native_only_reason

    def _changed(self, current, previous, group, device, window_bytes):
        # Limit readback to one flag per global source parameter. Local snapshots
        # may reside on host. Compare their stored words on the source GPU in windows.
        now = current.shards if isinstance(current, CudaShardInputs) else current
        before = previous.shards if isinstance(previous, CudaShardInputs) else previous
        flags = torch.zeros(len(self.names), dtype=torch.uint8, device=device)
        ctl = torch.zeros(1, dtype=torch.int32, device=device if dist.get_backend(group) == "nccl" else "cpu")
        with _agree_on_projection(group, ctl):
            for i, name in enumerate(self.names):
                key = self.iterator._vanilla_key_map.get(name)
                if key is None:
                    continue
                a, b = now[key], before[key]
                if a.shape != b.shape or a.dtype != b.dtype:
                    raise ValueError(f"Quantized source shard changed schema: {name}")
                a, b = a.reshape(-1), b.reshape(-1)
                width = max(1, window_bytes // max(1, 4 * a.element_size()))
                for offset in range(0, a.numel(), width):
                    new = a[offset : offset + width].to(device, non_blocking=True)
                    old = b[offset : offset + width].to(device, non_blocking=True)
                    flags[i].bitwise_or_(changed_words(new, old).any().to(torch.uint8))
        flags = flags.to(device=ctl.device)
        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group)
        selected = {name for name, changed in zip(self.names, flags.cpu().tolist(), strict=True) if changed}
        # Co-select both source owners of an MLA/packed pair. Fused input can
        # share a source with another pair, so take the transitive closure.
        by_group = [{self.origins[name] for name in names} for names in self.groups.values()]
        by_group.extend(self.combined.values())
        initial = len(selected)
        while True:
            size = len(selected)
            for sources in by_group:
                if sources & selected:
                    selected.update(sources)
            if len(selected) == size:
                return selected, initial

    def _diff_bucket(self, old, new, limit, changes):
        from .delta_export import DeltaWeight

        if [n for n, _ in old] != [n for n, _ in new]:
            raise ValueError("Native outputs changed order within an acknowledged version")
        groups = {}
        for (name, prior), (_, value) in zip(old, new, strict=True):
            if (
                self.signatures.get(name) != (tuple(value.shape), value.dtype)
                or prior.shape != value.shape
                or prior.dtype != value.dtype
            ):
                raise ValueError(f"Native input differs from its acknowledged schema: {name}")
            group = self.group_by_name.get(name)
            members = self.groups.get(group, ())
            if len(members) > 1:
                groups.setdefault(group, []).append((name, prior, value))
            else:
                groups[name] = [(name, prior, value)]
        # Keep only scalar counts on GPU between tensors. Make one host decision
        # for the bucket, preserving the original loader group and sparse order.
        dense = {}
        counters = []
        for group, entries in groups.items():
            if group in self.groups and {n for n, _, _ in entries} != self.groups[group]:
                raise ValueError(f"Native group straddled two conversion buckets: {group}")
            if len(entries) == 1 and entries[0][2].dtype in _SPARSE_DTYPES and entries[0][2].numel() < 1 << 31:
                continue
            dense[group] = len(counters)
            for _, prior, value in entries:
                counters.extend(_storage_changes(prior, value, limit))
        counts = torch.stack(counters).cpu().tolist() if counters else []
        del counters
        changes["changed_complete_native_storage_words"] += sum(counts[::2])
        changes["changed_complete_native_storage_bytes"] += sum(counts[1::2])
        for group, entries in groups.items():
            if group not in dense:
                name, prior, val = entries[0]
                flat, old_flat = val.contiguous().view(-1), prior.contiguous().view(-1)
                # Bound projection even when every native input word changes.
                window = max(1, (limit - 16) // (4 + val.element_size()))
                for offset in range(0, flat.numel(), window):
                    idx, values = shard_delta_indices(
                        flat[offset : offset + window], old_flat[offset : offset + window], offset
                    )
                    if idx.numel():
                        yield [DeltaWeight(name, tuple(val.shape), val.dtype, idx.int(), values)]
                continue
            start = dense[group]
            if any(counts[start : start + 2 * len(entries) : 2]):
                # Quantization can couple an entire block through the scale. Native
                # reload must see all original encoded inputs of the touched pair.
                yield [
                    DeltaWeight(n, tuple(b.shape), b.dtype, None, b.detach().contiguous().view(-1))
                    for n, _, b in entries
                ]

    def _owner_bucket(self, infos, previous, current, device, agree, root, changes, frames):
        from .delta_export import DeltaWeight

        # Only singleton ETP collectives can occur inside _convert_owned_experts.
        # Validate both snapshots on their unique owner before any EP collective.
        with agree():
            units = [(info, pair) for info in infos for pair in self._expert_units[info.name]]
            before = self.iterator._convert_owned_experts(infos, previous, device)
            after = self.iterator._convert_owned_experts(infos, current, device)
            latest = {}
            local_counts = {}
            rank = dist.get_rank(group=dist.group.WORLD)
            for info in infos:
                if info.src_rank != rank:
                    continue
                old, new = before.pop(info.name), after.pop(info.name)
                if [name for name, _ in old] != [name for name, _ in new]:
                    raise ValueError(f"Native expert output order changed: {info.name}")
                expected = {name for pair in self._expert_units[info.name] for name in pair}
                if len(new) != len(expected) or {name for name, _ in new} != expected:
                    raise ValueError(f"Native expert conversion differs from seed directory: {info.name}")
                for (name, a), (_, b) in zip(old, new, strict=True):
                    if self.signatures[name] != (tuple(b.shape), b.dtype) or a.shape != b.shape or a.dtype != b.dtype:
                        raise ValueError(f"Native expert input differs from seed schema: {name}")
                    latest[name] = b
                    local_counts[name] = torch.count_nonzero(
                        changed_words(a.contiguous().view(-1), b.contiguous().view(-1))
                    )
                del old, new, a, b
            zero = torch.zeros((), dtype=torch.int64, device=device)
            counts = (
                torch.stack([local_counts.get(name, zero) for _, pair in units for name in pair]).view(-1, 2).sum(1)
            )
            # One positive receipt per group proves owner validation even for zero changed bytes.
            counts += torch.tensor([int(info.src_rank == rank) for info, _ in units], device=device)
            del before, after, local_counts
        dist.all_reduce(counts, group=self._expert_group)
        with agree():
            count_list = counts.cpu().tolist()
            if any(n < 1 for n in count_list):
                raise ValueError("Missing native expert owner validation")
            owners = {info.src_rank: [] for info in infos}
            for (info, pair), n in zip(units, count_list, strict=True):
                if n > 1:
                    owners[info.src_rank].extend(pair)
            owners = {owner: names for owner, names in owners.items() if names}
            buffers = {}
            for owner, names in owners.items():
                if owner == dist.get_rank(group=dist.group.WORLD):
                    buffers[owner] = torch.cat([latest[n].contiguous().view(-1).view(torch.uint8) for n in names])
                else:
                    size = sum(prod(self.signatures[n][0]) for n in names)
                    buffers[owner] = torch.empty(size, dtype=torch.uint8, device=device)
            del latest
        for owner, buffer in buffers.items():
            dist.broadcast(buffer, src=owner, group=self._expert_group)
        with agree():
            result = []
            if root:
                by_name = {}
                for owner, names in owners.items():
                    offset = 0
                    for name in names:
                        shape, dtype = self.signatures[name]
                        length = prod(shape)
                        data = buffers[owner].narrow(0, offset, length).view(dtype)
                        by_name[name] = DeltaWeight(name, shape, dtype, None, data)
                        offset += length
                result = [by_name[name] for _, pair in units for name in pair if name in by_name]
                different = sum(count_list) - len(units)
                changes["changed_complete_native_storage_words"] += different
                changes["changed_complete_native_storage_bytes"] += different
            size = sum(buffer.nbytes for buffer in buffers.values())
            ready = frames.offer(result, size, sum(map(len, owners.values())))
        return ready, size

    def _owner_batches(self, selected, limit, budget):
        owned = selected & self._expert_sources
        if not owned or not owned.issubset(self._expert_units):
            return []
        batches = []
        for original in self.iterator._expert_buckets:
            batch = []
            wire = resident = temporary = 0
            for info in original:
                if info.name not in owned:
                    continue
                volume, retained, peak = self._expert_sizes[info.name]
                if volume > limit or retained + peak > budget:
                    return []
                if batch and (wire + volume > limit or resident + retained + max(temporary, peak) > budget):
                    batches.append(batch)
                    batch, wire, resident, temporary = [], 0, 0, 0
                batch.append(info)
                wire += volume
                resident += retained
                temporary = max(temporary, peak)
            if batch:
                batches.append(batch)
        return batches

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
    ):
        if full_names or not self.origins:
            raise ValueError("A native quantized delta requires its acknowledged complete directory")
        started = perf_counter()
        device = torch.device(device)
        limit = min(max_round_bytes, staging_budget_bytes)
        if self.projected.schema:
            yield from self.projected.chunks(
                current,
                previous,
                full_names=full_names,
                metadata_group=metadata_group,
                device=device,
                max_round_bytes=max_round_bytes,
                staging_budget_bytes=staging_budget_bytes,
                gpu_budget_bytes=gpu_budget_bytes,
            )
        selected, changed = (
            self._changed(current, previous, metadata_group, device, min(limit, 64 << 20))
            if self.names
            else (set(), 0)
        )
        ranks = dist.get_process_group_ranks(metadata_group)
        root = dist.get_rank(metadata_group) == 0
        ctl = torch.zeros(1, dtype=torch.int32, device=device if dist.get_backend(metadata_group) == "nccl" else "cpu")
        sparse_words = dense_bytes = converted = 0
        changes = dict(changed_complete_native_storage_words=0, changed_complete_native_storage_bytes=0)
        owner_bytes = owner_slots = 0
        selected_count = len(selected)
        owner_batches = []
        merge_limit = 0
        if self._expert_units and selected:
            with _agree_on_projection(metadata_group, ctl):
                owner_batches = self._owner_batches(selected, limit, gpu_budget_bytes or limit)
                if len(owner_batches) > 1 and gpu_budget_bytes:
                    wire_limit = min(staging_budget_bytes, gpu_budget_bytes // 8)
                    target = min(limit, wire_limit)
                    # The publisher can retain the previous yield and an encoded WireBucket
                    # while this source holds a new pending frame and converts another EP batch.
                    available = gpu_budget_bytes - wire_limit - 2 * target
                    if all(
                        sum(self._expert_sizes[i.name][1] for i in batch)
                        + max(self._expert_sizes[i.name][2] for i in batch)
                        <= available
                        for batch in owner_batches
                    ):
                        merge_limit = target
        if owner_batches:

            def agree():
                return _agree_on_projection(metadata_group, ctl)

            frames = _OwnerFrames(merge_limit)
            for batch in owner_batches:
                ready, size = self._owner_bucket(batch, previous, current, device, agree, root, changes, frames)
                selected.difference_update(info.name for info in batch)
                if root:
                    owner_slots += sum(2 * len(self._expert_units[i.name]) for i in batch)
                    owner_bytes += size
                yield from ready
                del ready
            if frames.slots:
                with agree():
                    ready = frames.finish(before_fallback=bool(selected))
                yield from ready
                del ready
            del frames
            converted += owner_slots
            dense_bytes += owner_bytes
        if selected:
            expected = {name for name, source in self.origins.items() if source in selected}
            observed = set()
            old = self.iterator.iter_native_rows(
                previous, selected=selected, converter=self.iterator._bridge_converter.for_snapshot()
            )
            new = self.iterator.iter_native_rows(
                current, selected=selected, converter=self.iterator._bridge_converter.for_snapshot()
            )
            for prior, latest in zip(old, new, strict=True):
                chunks = []
                with _agree_on_projection(metadata_group, ctl):
                    if root:
                        for name, _ in latest:
                            if name not in expected or name in observed:
                                raise ValueError(f"Unexpected or duplicated selected native output: {name}")
                            observed.add(name)
                        converted += len(latest)
                        chunk, used = [], 0
                        for entries in self._diff_bucket(prior, latest, limit, changes):
                            volume = sum(
                                v.values.nbytes + (v.positions.nbytes if v.positions is not None else 0) + 8
                                for v in entries
                            )
                            if volume > limit:
                                raise ValueError(
                                    "An indivisible native loader group exceeds the configured staging budget"
                                )
                            if chunk and used + volume > limit:
                                chunks.append(chunk)
                                chunk, used = [], 0
                            for v in entries:
                                if v.positions is None:
                                    dense_bytes += v.values.nbytes
                                else:
                                    sparse_words += v.positions.numel()
                            chunk.extend(entries)
                            used += volume
                        if chunk:
                            chunks.append(chunk)
                ctl.fill_(len(chunks))
                dist.broadcast(ctl, src=ranks[0], group=metadata_group)
                for i in range(int(ctl.item())):
                    yield chunks[i] if root else []
            with _agree_on_projection(metadata_group, ctl):
                if root and observed != expected:
                    raise ValueError(f"Selected native conversion omitted {sorted(expected - observed)[:4]}")
        self.metrics = dict(self.projected.metrics)
        if root:
            self.metrics.update(self.directory_storage, **changes)
        self.metrics.update(
            source="verl_delta_sharded",
            source_global_rank=ranks[dist.get_rank(metadata_group)],
            projection="sharded_coordinates_and_native_quantized_groups",
            projected_slots=len(self.projected.schema),
            native_group_source_parameters=len(self.names),
            changed_source_parameters=changed,
            selected_source_parameters=selected_count,
            owner_compared_native_slots=owner_slots,
            owner_broadcast_native_bytes=owner_bytes,
            converted_native_slots=converted,
            native_sparse_words=sparse_words,
            complete_native_bytes=dense_bytes,
            source_wall_s=perf_counter() - started,
        )
