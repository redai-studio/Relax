# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Megatron-side delta export machinery, built on Megatron-Bridge param
mappings.

The delta engine consumes final HF-coordinate entries; everything mcore-specific
lives here: enumerating parameters through :meth:`AutoBridge.get_conversion_tasks`,
routing each parameter's entries to its wire merge group, and probing the
bridge's own ``megatron_to_hf`` converters with NaN sentinels to translate a
shard-local delta into HF coordinates.

The probe never runs a collective, yet executes the mapping's REAL parallel
code paths: a "group" carries two separable meanings -- its SIZE/RANK (which
value math like Mamba's ``local_dim = global // tp_size`` consumes) and its
COMMUNICATION. The probe copies keep the first faithful and replace only the
second: groups become :class:`_ProbeGroup` (real size/rank, any actual use for
communication raises), and the bridge's comm helpers are stubbed with local
synthesis -- ``gather_from_tp_ranks`` returns this rank's shard at its true
rank index with NaN placeholders for every other rank (their contributions are
exported by those ranks' own probes). Feeding ``megatron_to_hf`` the LOCAL
shard as a NaN buffer with the rank's own delta scattered in yields HF tensors
whose non-NaN survivors are exactly this rank's contributions in final HF
coordinates.

Scope (asserted in the exporter): TP + EP + PP/VPP, no LoRA. Under PP the
bridge's conversion tasks already enumerate the GLOBAL parameter directory
(identical order on every rank, tied embeddings deduped, placeholders for
other stages); non-owner ranks ship zero-count lockstep rows and every
param merges over the WORLD group, so the wire master needs no relay.

Safety boundary: communication must stay confined to the four stubbed helpers
(``gather_from_tp_ranks`` / ``gather_from_ep_ranks[_scale]`` / the PP
broadcasts, whose ``pp_size == 1`` fast path the probe keeps) -- anything else
touching a probe group raises instead of skewing silently. The remaining
assumption is that transforms REARRANGE elements rather than arithmetically
BLEND chunks (blending would eat the NaN sentinels); the TP>1 differential
test (real ``megatron_to_hf`` vs probe assembly, bitwise) is the regression
oracle for both assumptions on every Megatron-Bridge upgrade.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch

from relax.distributed.delta_weight_sync.sparse_gather import shard_delta_indices
from relax.utils.logging_utils import get_logger

from .streamed_row_projection import StreamedRowTable, UnsupportedStreamedLayout


@dataclass
class ShardSpec:
    """Megatron rank placement for verl’s flat-coordinate sparse gather."""

    full_shape: tuple
    place: int | None = None
    gather_group: Any = None
    contributes: bool = True


logger = get_logger(__name__)


class _ProbeGroup:
    """Size/rank-faithful stand-in for a process group on probe copies: value
    math inside ``megatron_to_hf`` (e.g. Mamba's per-rank de-interleave dims)
    sees the REAL parallel sizes, while any attempt to actually communicate
    through the group fails loud (the probe stubs the bridge's comm helpers;
    anything else reaching a group is an unstubbed communication pattern)."""

    def __init__(self, size: int, rank: int):
        self._size = int(size)
        self._rank = int(rank)

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank

    def __getattr__(self, name):
        raise RuntimeError(
            f"probe process group asked for {name!r}: this mapping communicates outside "
            "the stubbed helpers (gather_from_tp_ranks / gather_from_ep_ranks[_scale] / "
            "pp broadcasts) -- extend make_probe's comm stubs before trusting its export"
        )


_NAN_POOL: dict = {}


def _nan_block(shape, dtype, device) -> torch.Tensor:
    """Read-only all-NaN placeholder for another rank's gather chunk, pooled by
    (shape, dtype, device): the gather stub hands these out on every probe call
    for every param, and they are only ever READ (the transforms are
    functional), so one block per distinct shape serves the whole model for the
    run's lifetime instead of a fresh cudaMalloc+fill per param per sync."""
    key = (tuple(shape), dtype, str(device))
    t = _NAN_POOL.get(key)
    if t is None:
        t = torch.full(tuple(shape), float("nan"), dtype=dtype, device=device)
        _NAN_POOL[key] = t
    return t


def _warm_lazy_mappings(mapping, module) -> None:
    """Force AutoMapping's lazy concrete delegate into existence: AutoMapping
    resolves its Column/Row/Replicated delegate on first use, snapshotting
    whatever process groups exist at that moment -- if that first use happened
    inside the probe, the delegate would be born with the REAL groups and
    gather for real (the qkv-bias double-size bug).

    Self-only on purpose: ``_inject`` warms every child right before copying
    it, so each node of the mapping tree is warmed exactly once.
    """
    if hasattr(mapping, "_detect_parallelism_type") and getattr(mapping, "_mapping", None) is None:
        try:
            t = mapping._detect_parallelism_type(module)
            mapping._mapping = mapping._get_or_create_mapping(t)
            mapping._detected_type = t
        except Exception as e:  # pragma: no cover - defensive; probe falls back to real groups
            logger.warning("could not warm lazy mapping %s: %s", type(mapping).__name__, e)


def make_probe(mapping, module):
    """Copy a Megatron-Bridge param mapping tree and turn ``megatron_to_hf``
    into a communication-free LOCAL transform that still runs the REAL
    (tp_size > 1) code paths: every copy's groups become size-faithful
    :class:`_ProbeGroup` stand-ins and the bridge's comm helpers are stubbed
    with local synthesis. The copy is recursive (composite mappings delegate to
    inner mappings -- QKVMapping._tp_mapping is an AutoMapping which itself
    delegates to a lazily-created concrete mapping; none of these receive the
    outer stubbing on their own)."""
    from megatron.bridge.models.conversion.param_mapping import MegatronParamMapping
    from megatron.core.utils import get_pg_rank, get_pg_size

    _warm_lazy_mappings(mapping, module)

    def _stub(c):
        # size-faithful groups, sizes/ranks read from the ORIGINAL (real) groups
        # BEFORE replacement. The probe only ever runs on the stage that OWNS
        # the param, where a pp broadcast is the identity -- a (1, 0) group
        # keeps the pp helpers on that fast path regardless of the real pp size.
        c.pp_group = _ProbeGroup(1, 0)
        for attr in ("ep_group", "_tp_group", "_etp_group"):
            g = getattr(c, attr, None)
            setattr(c, attr, _ProbeGroup(get_pg_size(g), get_pg_rank(g)))

        def _gather_tp(tensor, _c=c):
            # what a real all_gather over the tp group would produce, minus the
            # other ranks' data: our shard rides at its true rank index, every
            # other chunk is a pooled read-only NaN block (those ranks export
            # their own contributions; transforms never write into their inputs,
            # which the TP>1 bitwise differential revalidates).
            nan = _nan_block(tensor.shape, tensor.dtype, tensor.device)
            out = [nan] * _c.tp_size
            out[_c.tp_rank] = tensor
            return out

        c.gather_from_tp_ranks = _gather_tp
        # each rank's probe emits only its own local experts, under the hf name
        # bound with the GLOBAL expert id at task construction; the engine
        # merges entries over the etp x ep group, so the ep fan-out reduces to
        # the bound name.
        c.gather_from_ep_ranks = lambda w, mod, name: {str(name): w}
        # mirrors the real helper's tail (unsqueeze(0) ... squeeze().unsqueeze(-1))
        c.gather_from_ep_ranks_scale = lambda w, mod, name: {str(name): w.unsqueeze(0).squeeze().unsqueeze(-1)}
        return c

    def _inject(m):
        c = _stub(copy.copy(m))
        for attr, value in list(vars(c).items()):
            if isinstance(value, MegatronParamMapping):
                # warm BEFORE copying the child: the lazy delegate must exist so
                # the child copy's vars() include it and the recursion reaches it.
                _warm_lazy_mappings(value, module)
                setattr(c, attr, _inject(value))
        return c

    return _inject(mapping)


@dataclass
class McoreParamExport:
    """One mcore parameter's export record: geometry + probe + module handle.

    ``param is None`` marks a parameter owned by another pipeline stage: the
    rank ships a zero-count lockstep row for it (probe/module unused).
    """

    megatron_name: str
    param: Optional[torch.Tensor]
    spec: ShardSpec
    probe: Any  # comm-stubbed mapping copy (local megatron_to_hf evaluator)
    module: Any  # module handle megatron_to_hf reads config from
    # GLOBAL slot table for this directory row (set by the index-build
    # exchange): identical on every rank of the row's merge group.
    slots: Optional[list] = None
    postprocess: Any = None
    local_hf_views: frozenset[str] = frozenset()
    streamed_rows: StreamedRowTable | None = None
    local_hf_ranges: dict[str, tuple[int, int]] | None = None
    native_full_slots: frozenset[str] = frozenset()
    module_sources: dict[str, str] | None = None


def _local_hf_views(mapping, name: str) -> frozenset[str]:
    """Only bypass old-value conversion for named, native layout-only views."""
    from megatron.bridge.models.conversion import param_mapping

    describe = getattr(mapping, "local_hf_param_specs", None)
    if describe is None:
        return frozenset()
    # These native one-tensor mappings implement the base class's view contract.
    # A custom override of the conversion must explicitly declare its own views.
    canonical_types = (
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
            if type(mapping) not in canonical_types:
                return frozenset()
            break
    try:
        return frozenset(spec.name for spec in describe(name))
    except (NotImplementedError, ValueError):
        return frozenset()


def _local_hf_ranges(rec: McoreParamExport, local_slots: list | None, schema: dict) -> dict | None:
    """Qualify contiguous native BF16 views against the probe and real FULL
    directory."""
    from megatron.bridge.models.conversion import param_mapping

    spec_type = getattr(param_mapping, "LocalHFParamSpec", None)
    if (
        not rec.local_hf_views
        or not local_slots
        or spec_type is None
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
    ranges = {}
    for spec in specs:
        if not isinstance(spec, spec_type) or spec.name not in rec.local_hf_views:
            return None
        shape = list(rec.param.shape)
        if spec.split_count > 1:
            if spec.split_dim % len(shape) != 0 or shape[0] % spec.split_count:
                return None
            shape[0] //= spec.split_count
        shape = tuple(shape)
        if shapes[spec.name] != shape or schema.get(spec.name) != (shape, torch.bfloat16):
            return None
        size = rec.param.numel() // spec.split_count
        start = spec.split_index * size
        ranges[spec.name] = (start, start + size)
    return ranges


def build_export_index(
    bridge,
    megatron_model,
    slot_cache: dict,
    *,
    metadata_group,
    postprocess=None,
    postprocess_preserves_bits: bool | Callable[[str, frozenset[str]], bool] = False,
    native_schema: dict | None = None,
    selected_sources: frozenset[str] | None = None,
) -> list[McoreParamExport]:
    """Enumerate every mcore parameter through the bridge's conversion tasks
    and precompute its probe + wire routing.

    No shard geometry is hand-computed here: the comm-stubbed probe emits final
    HF coordinates straight from the local shard, so the engine only needs to
    know WHICH group's entries to merge per parameter (the spec's
    ``gather_group``; ``full_shape`` is the nominal local shape) and which
    ranks contribute. The index is built once (parameter sets are static) and
    reused by both the shard export and the delta entry hook.

    Lockstep: ``get_conversion_tasks`` already enumerates the GLOBAL parameter
    list in an order identical on every rank (the bridge allgathers and sorts
    names across pp ranks, dedupes tied embeddings, and leaves
    ``param_weight=None`` placeholders for parameters owned by other pipeline
    stages). Under PP>1 those placeholders become zero-count lockstep rows and
    every param's entries merge over the WORLD group (owner-stage ranks
    contribute, dp/cp replicas and other stages stay empty); their slot tables
    are pre-seeded once via :func:`_preseed_slot_tables`. Under PP=1 the
    routing is unchanged (tp / etp x ep subgroups, replicated rank-0 direct).
    """
    from megatron.core import parallel_state as mpu

    pp_world = mpu.get_pipeline_model_parallel_world_size()
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_world = torch.distributed.get_world_size(group=tp_group)
    world = torch.distributed.group.WORLD
    publisher = torch.distributed.get_process_group_ranks(metadata_group)[0]
    tp_owner = torch.distributed.get_process_group_ranks(tp_group)[0] == publisher
    expert_group = None
    expert_owner = False

    tasks = bridge.get_conversion_tasks(megatron_model)
    index: list[McoreParamExport] = []
    probe_error = None
    for task in tasks:
        if task is None:
            continue
        mapping = task.mapping
        param = task.param_weight
        name = task.global_param_name
        if selected_sources is not None:
            from ..bridge_converter import _normalize_global_name

            if _normalize_global_name(name).replace(".to_wrap.", ".") not in selected_sources:
                continue
        if native_schema is not None:
            try:
                table = StreamedRowTable.for_mapping(mapping, param, native_schema, tp_group)
            except UnsupportedStreamedLayout as exc:
                probe_error = UnsupportedStreamedLayout(f"{name}: {exc}")
                break
            except Exception as exc:
                probe_error = f"{name}: {type(exc).__name__}: {exc}"
                break
            if table is not None:
                active = mpu.get_data_parallel_rank(with_context_parallel=True) == 0 if pp_world > 1 else tp_owner
                group = world if pp_world > 1 else (tp_group if tp_owner else None)
                spec = ShardSpec(table.local_shape, gather_group=group, contributes=active and param is not None)
                index.append(McoreParamExport(name, param, spec, None, None, list(table.slots), streamed_rows=table))
                continue
        if param is None:
            if pp_world == 1:
                # not a pp placeholder (e.g. a skipped mapping); nothing to ship
                continue
            # owned by another pipeline stage: zero-count lockstep row -- the
            # rank walks the same global directory and contributes nothing.
            index.append(
                McoreParamExport(
                    megatron_name=name,
                    param=None,
                    spec=ShardSpec(full_shape=(0,), place=0, gather_group=world, contributes=False),
                    probe=None,
                    module=None,
                )
            )
            continue
        module = task.megatron_module
        local_shape = tuple(int(x) for x in param.shape)

        is_expert = mapping.is_expert
        if is_expert and expert_group is None:
            # Expert TP may differ from ordinary TP even at EP=1.
            expert_group = mpu.get_expert_tensor_and_model_parallel_group()
            expert_owner = torch.distributed.get_process_group_ranks(expert_group)[0] == publisher
        is_tp_sharded = getattr(param, "tensor_model_parallel", False) and tp_world > 1

        if pp_world > 1:
            # single WORLD merge group for every param: the wire master (global
            # rank 0) sits in every gather regardless of which stage owns the
            # param, so no relay hop is needed. Owner-stage ranks contribute
            # their shard pieces; dp/cp replicas dedupe via ``contributes``
            # (identical copies -- exactly one replica set ships).
            if is_expert:
                contributes = mpu.get_expert_data_parallel_rank() == 0
            elif is_tp_sharded:
                contributes = mpu.get_data_parallel_rank(with_context_parallel=True) == 0
            else:
                contributes = (
                    mpu.get_tensor_model_parallel_rank() == 0
                    and mpu.get_data_parallel_rank(with_context_parallel=True) == 0
                )
            spec = ShardSpec(full_shape=local_shape, place=0, gather_group=world, contributes=contributes)
        elif is_expert:
            # every rank holding a piece of this expert set contributes; the
            # engine merges their probe entries over the joint etp x ep group.
            spec = ShardSpec(
                full_shape=local_shape,
                place=0,
                gather_group=expert_group if expert_owner else None,
                contributes=expert_owner,
            )
        elif is_tp_sharded:
            # A PP=1 replica group has the same weights as the publisher's
            # group. It participates in the global directory walk with no payload.
            spec = ShardSpec(
                full_shape=local_shape, place=0, gather_group=tp_group if tp_owner else None, contributes=tp_owner
            )
        else:
            # replicated: engine's pg=None path (rank 0 consumes its own entry
            # directly, replicas stay in lockstep via zero counts).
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
    _exchange_slot_tables(index, slot_cache, metadata_group, probe_error, tp_group)
    if native_schema is not None:
        for rec in index:
            rec.local_hf_ranges = _local_hf_ranges(rec, slot_cache.get(rec.megatron_name), native_schema)
    # a row with an empty union has no owner on ANY rank: the bridge skipped
    # it everywhere (no mapping / missing HF key), so it is outside the
    # bridge's own export scope -- exactly what PP=1 does by skipping
    # param_weight=None tasks. Drop it (all ranks agree: the exchange result
    # is identical) instead of shipping unsized rows.
    unowned = [rec.megatron_name for rec in index if rec.slots is None]
    if unowned:
        logger.warning(
            "delta export drops %d row(s) the bridge skipped on every rank "
            "(no mapping or missing HF key; out of export scope): %s",
            len(unowned),
            unowned[:8],
        )
        index = [rec for rec in index if rec.slots is not None]
    return index


def _exchange_slot_tables(
    index: list[McoreParamExport],
    slot_cache: dict,
    metadata_group,
    error: str | UnsupportedStreamedLayout | None,
    tp_group=None,
) -> None:
    """One-time GLOBAL slot-table exchange, run at every world size, keyed by
    DIRECTORY ROW (not by param name).

    The engine's batched gather merges entries BY SLOT POSITION within each
    directory row and rank 0 names the merged pieces from ITS OWN list, so the
    per-row list must be identical on every rank of the row's merge group.
    Name-keyed merging is not enough on mcore: expert param NAMES embed the
    expert ids (``...experts.linear_fc1.weight0`` on ep rank 0 vs ``weight1``
    on ep rank 1), so the same row carries different names per rank while still
    gathering together. Each rank therefore probes a zero delta through its
    OWNED rows to reveal its local ``(hf_name, hf_shape)`` list, one
    ``all_gather_object`` over WORLD exchanges the ordered row lists, and every
    row's table becomes the rank-order first-seen union -- identical everywhere
    by construction. Dense/TP rows (same list on every rank) dedup to
    themselves; expert rows concatenate the per-ep-rank lists; PP placeholder
    rows inherit the owners' union.
    """
    local_rows: list = []
    for rec in index:
        if rec.streamed_rows is not None:
            # Its real FULL slots already provided all geometry. A NaN probe would expand the whole table.
            local_rows.append(rec.slots)
            continue
        if rec.param is None:
            local_rows.append(None)
            continue
        if rec.megatron_name not in slot_cache:
            try:
                empty_idx = torch.empty(0, dtype=torch.int64, device=rec.param.device)
                empty_val = torch.empty(0, dtype=torch.bfloat16, device=rec.param.device)
                slots, _, counts, _, _ = mcore_hf_delta_entry(rec, 0, empty_idx, empty_val, slot_cache)
                # Output surviving an all-NaN input reads live module peers
                # (or constants), so this output cannot follow primary dirtiness.
                rec.native_full_slots = frozenset(
                    name for (name, _), count in zip(slots, counts.tolist(), strict=True) if count
                )
            except Exception as exc:
                error = f"{rec.megatron_name}: {type(exc).__name__}: {exc}"
                break
        local_rows.append(slot_cache[rec.megatron_name])

    world = torch.distributed.get_world_size(group=metadata_group)
    gathered: list = [None] * world
    streamed = {
        i: (
            rec.streamed_rows.local_shape,
            rec.streamed_rows.tp_size,
            tuple(torch.distributed.get_process_group_ranks(rec.streamed_rows.tp_group)),
            rec.spec.contributes,
        )
        for i, rec in enumerate(index)
        if rec.streamed_rows is not None
    }
    native_full = {i: rec.native_full_slots for i, rec in enumerate(index) if rec.native_full_slots}
    torch.distributed.all_gather_object(gathered, (error, local_rows, streamed, native_full), group=metadata_group)
    errors = [message for message, _, _, _ in gathered if message]
    if errors:
        if all(isinstance(message, UnsupportedStreamedLayout) for message in errors):
            raise UnsupportedStreamedLayout(", ".join(dict.fromkeys(map(str, errors))))
        raise RuntimeError(f"Native FULL projection setup failed across source ranks: {errors}")
    native_full_tables = [table for _, _, _, table in gathered]
    streamed_tables = [tables for _, _, tables, _ in gathered]
    streamed_indices = set().union(*(table.keys() for table in streamed_tables))
    actor_ranks = torch.distributed.get_process_group_ranks(metadata_group) if streamed_indices else []
    gathered = [rows for _, rows, _, _ in gathered]
    n_rows = len(local_rows)
    assert all(len(rows) == n_rows for rows in gathered), (
        f"directory row counts diverge across ranks: {[len(r) for r in gathered]} -- "
        "the bridge's global enumeration is expected to be structurally parallel"
    )
    for k, rec in enumerate(index):
        rec.native_full_slots = frozenset().union(*(table.get(k, ()) for table in native_full_tables))
        union: dict = {}
        for rows in gathered:  # rank order -> identical result on every rank
            row = rows[k]
            if row is None:
                continue
            for slot in row:
                union[(slot[0], tuple(slot[1]))] = None  # ordered-set semantics
        rec.slots = [(n, tuple(shape)) for (n, shape) in union.keys()] if union else None
        if k not in streamed_indices:
            continue
        descriptions = {table[k][:2] for table in streamed_tables if k in table}
        if len(descriptions) != 1 or any(
            rows[k] is not None and k not in table for rows, table in zip(gathered, streamed_tables, strict=True)
        ):
            raise UnsupportedStreamedLayout("Bridge ranks disagree on the native streamed row mapping")
        owners = {
            rank: table[k][2]
            for rank, table in zip(actor_ranks, streamed_tables, strict=True)
            if k in table and table[k][3]
        }
        groups = set(owners.values())
        if len(groups) != 1 or set(next(iter(groups))) != owners.keys():
            raise UnsupportedStreamedLayout("Streamed HF rows require one complete native TP owner group")
        local_shape, tp_size = descriptions.pop()
        if any(k in table and rows[k] != rec.slots for rows, table in zip(gathered, streamed_tables, strict=True)):
            raise UnsupportedStreamedLayout("Bridge ranks disagree on the native streamed slot order")
        if rec.streamed_rows is None:
            # A PP placeholder may lack the owning stage's mapping entirely. Walk exactly its window schedule.
            rec.streamed_rows = StreamedRowTable(tuple(rec.slots), local_shape, tp_group, tp_size, 0)


def _probe_outputs(rec, indices, values):
    buf = torch.full(tuple(rec.param.shape), float("nan"), dtype=values.dtype, device=values.device)
    if indices.numel():
        buf.view(-1)[indices] = values
    outputs = rec.probe.megatron_to_hf(buf, rec.module)
    return rec.postprocess(rec.megatron_name, outputs) if rec.postprocess is not None else outputs


def mcore_hf_delta_entry(
    rec: McoreParamExport,
    _place,
    lidx: torch.Tensor,
    lval: torch.Tensor,
    slot_cache: dict,
    *,
    previous_shard: torch.Tensor | None = None,
    wire_dtype: torch.dtype | None = None,
):
    """Probe one mcore param's shard-local delta into its final HF-coordinate
    entry ``(slots, dtype_str, counts, hf_idx, hf_val)``.

    Scatters the delta into a NaN buffer of the LOCAL shard shape (exactly what
    the real ``megatron_to_hf`` receives), runs the comm-stubbed probe -- real
    group sizes, gathers synthesized locally, so the mapping executes its real
    TP>1 code paths -- and extracts each output slot's surviving positions. The
    slot list is cached after the first call (the converter's output names are
    deterministic, so every rank's cache agrees and the batched gather stays
    aligned).
    """
    dtype = wire_dtype or lval.dtype
    dtype_str = str(dtype).removeprefix("torch.")
    assert lval.numel() == 0 or lval.is_floating_point(), (
        f"{rec.megatron_name}: NaN sentinels require a floating-point param, got {lval.dtype}"
    )

    cached = rec.slots if rec.slots is not None else slot_cache.get(rec.megatron_name)
    if rec.param is None:
        # owned by another pipeline stage: pure lockstep row. The slot table
        # was pre-seeded from the owner stage (fail loud if not -- an
        # unsized entry would silently misalign the batched gather).
        assert cached is not None, f"{rec.megatron_name}: slot table not pre-seeded for a non-owned PP param"
        assert lidx.numel() == 0, f"{rec.megatron_name}: delta reported for a param this rank does not own"
    if lidx.numel() == 0 and cached is not None:
        # empty delta: the slot table froze after the first probe, so the
        # zero-count lockstep entry needs no probe run at all -- skip the
        # buffer build, the transform and the full-output NaN scan.
        return (
            cached,
            dtype_str,
            torch.zeros(len(cached), dtype=torch.int64),
            torch.empty(0, dtype=torch.int32, device=lval.device),
            torch.empty(0, dtype=dtype, device=lval.device),
        )

    if (
        rec.local_hf_ranges is not None
        and cached is not None
        and dtype == lval.dtype == rec.param.dtype
        and tuple(rec.param.shape) == rec.spec.full_shape
    ):
        # Native TP1 views preserve flat coordinates within each contiguous
        # component. Work only on changed words, retaining the probe's NaN holes.
        counts = torch.zeros(len(cached), dtype=torch.int64)
        idx_pieces, val_pieces = [], []
        present = ~torch.isnan(lval)
        for slot, (name, _) in enumerate(cached):
            if name not in rec.local_hf_ranges:
                continue  # another EP rank's slot
            start, stop = rec.local_hf_ranges[name]
            selected = ((lidx >= start) & (lidx < stop) & present).nonzero(as_tuple=False).view(-1)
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
        # only reachable from the index-build exchange itself, which probes a
        # zero delta to reveal this rank's local list before the row unions
        # are installed on the recs; steady entries always find rec.slots.
        slots = [(n, tuple(int(x) for x in t.shape)) for n, t in outs.items()]
        slot_cache[key] = slots
    unknown = set(outs) - {n for n, _ in slots}
    assert not unknown, (
        f"{key}: probe emitted slots missing from the global table {sorted(unknown)[:4]} -- "
        "non-deterministic converter naming would misalign the batched gather"
    )
    counts = torch.zeros(len(slots), dtype=torch.int64)
    idx_pieces, val_pieces = [], []
    need_confirmed = []
    native_views = rec.local_hf_views if dtype == lval.dtype else frozenset()
    for s_i, (sname, shape) in enumerate(slots):
        if sname not in outs:
            continue  # another rank's slot (e.g. its ep-local experts): zero count here
        if tuple(outs[sname].shape) != shape:
            raise ValueError(f"Native projection geometry changed for {sname}")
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

    # Rounding in a native numerical transform or the wire cast can erase a
    # real local update. Probe only the same changed local words in the
    # acknowledged shard. The two communication-free probes are sequential.
    if need_confirmed:
        old_outputs = _probe_outputs(rec, lidx, previous_shard.reshape(-1)[lidx])
        for piece, slot, name in need_confirmed:
            if tuple(old_outputs[name].shape) != slots[slot][1]:
                raise ValueError(f"Confirmed native projection geometry changed for {name}")
            old = old_outputs[name].reshape(-1).index_select(0, idx_pieces[piece]).to(val_pieces[piece].dtype)
            changed, val_pieces[piece] = shard_delta_indices(val_pieces[piece], old, 0)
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
