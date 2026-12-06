# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Ordinary TP and expert adapters sharing one versioned IPC transaction."""

from math import prod

import torch.distributed as dist
from megatron.core import parallel_state as mpu

from relax.backends.sglang.shard_p2p_weight_loader import target_shapes
from relax.distributed.checkpoint_service.backends.shard_p2p.common import snapshot_digests
from relax.distributed.checkpoint_service.backends.shard_p2p.ipc import target_shape_and_dtype
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger

from .quantized_expert_source import QuantizedExpertSource, supports_quantized_expert_source
from .tp_shard_source import OrdinaryTPSource, observe_native_specs


logger = get_logger(__name__)


class CombinedShardSource:
    def __init__(self, owner, *, process_group, expert=None, quantized_experts: bool = False) -> None:
        self.expert = expert
        self.group = process_group
        self.rank = dist.get_rank(self.group)
        self.ordinary = OrdinaryTPSource(owner._hf_weight_iterator, process_group=self.group)
        self.quantized = (
            QuantizedExpertSource(owner._hf_weight_iterator)
            if quantized_experts and supports_quantized_expert_source(owner._hf_weight_iterator)
            else None
        )
        self._tp_size = owner.args.rollout_num_gpus_per_engine
        self._num_layers = owner.args.num_layers
        self.has_experts = expert is not None
        self.has_ordinary = True
        self._plans = None

    def describe(self) -> dict:
        base = self.expert.describe() if self.expert is not None else {}
        self.parallel_sizes = (mpu.get_context_parallel_world_size(), mpu.get_expert_tensor_parallel_world_size())
        return dict(
            base,
            tp_size=self._tp_size,
            num_layers=self._num_layers,
            source_world_size=dist.get_world_size(self.group),
            expert_enabled=self.has_experts,
            ordinary_targets=[{} for _ in range(self._tp_size)],
        )

    def validate_axes(self) -> None:
        if self.expert is not None:
            self.expert.validate_axes()

    def reset(self) -> None:
        if self.expert is not None:
            self.expert.reset()
        self.ordinary.selected = frozenset()
        if self.quantized is not None:
            self.quantized.selected = frozenset()
        self.native_skip_names = frozenset()
        self._plans = None

    @property
    def raw_recipe_available(self) -> bool:
        return self.expert is None or self.expert.raw_recipe_available

    def select_raw_recipe(self, enabled: bool) -> None:
        if self.expert is not None:
            self.expert.select_raw_recipe(enabled)

    def observe_native(self, values) -> None:
        observe_native_specs(self.ordinary.native_specs, values, include_experts=self.quantized is not None)

    def begin_native_seed(self) -> None:
        self.ordinary.native_specs.clear()

    def replica_record(self, weights) -> dict:
        # DP/CP parameter synchronization is the training contract. Cold native
        # parity still checks every actual receiver against its original source;
        # hashing all source replicas is an additional content diagnostic.
        hashes = {}
        if Envs.RELAX_P2P_WEIGHT_CONSISTENCY_CHECK and len(self.ordinary.replica_ranks) > 1:
            tensors, _, _ = self.ordinary._views(weights)
            hashes = snapshot_digests(tensors)
        return dict(
            expert=self.expert.replica_record(weights) if self.expert is not None else None,
            global_rank=dist.get_global_rank(self.group, self.rank),
            replicas=self.ordinary.replica_ranks,
            hashes=hashes,
        )

    def validate_replicas(self, records) -> None:
        if self.expert is not None:
            self.expert.validate_replicas([record["expert"] for record in records])
        by_global = {record["global_rank"]: record for record in records}
        for record in records:
            if any(
                by_global[rank]["replicas"] != record["replicas"] or by_global[rank]["hashes"] != record["hashes"]
                for rank in record["replicas"]
            ):
                raise ValueError("Ordinary TP DP/CP replica weights differ")

    def target_catalogue(self, weights) -> dict:
        record = self.ordinary.catalogue(weights)
        if self.quantized is not None:
            regions, groups = self.quantized.catalogue(weights)
            record["regions"].extend(regions)
            record["groups"].update(groups)
        return record

    def target_description(self, records) -> dict | None:
        if self.rank != 0:
            return None
        specs = {}
        by_global = {record["global_rank"]: record for record in records}
        if len(by_global) != len(records):
            raise ValueError("Duplicate ordinary TP source owner")
        for rank, record in enumerate(records):
            if record["rank"] != rank or record["replica_ranks"][record["replica_rank"]] != record["global_rank"]:
                raise ValueError("Ordinary TP source ownership disagrees")
            for position, peer in enumerate(record["replica_ranks"]):
                other = by_global[peer]
                if other["replica_ranks"] != record["replica_ranks"] or other["replica_rank"] != position:
                    raise ValueError("Ordinary TP replica groups disagree")
            for name, spec in record["native_specs"].items():
                if name in specs and specs[name] != spec:
                    raise ValueError("Native HF schema differs across Actor stages")
                specs[name] = spec
        return dict(records=records, native_specs=specs, source_world_size=len(records))

    def select_targets(self, description, replies, *, engine_count: int) -> dict | None:
        if self.rank != 0:
            return None
        records = description["records"]
        selected = set.union(*(set(reply["selected_hf"]) for reply in replies))
        selected.intersection_update(
            *(set(reply["selected_hf"]) | set(reply.get("unowned_experts", ())) for reply in replies)
        )
        groups = [group for reply in replies for group in reply["components"]]
        groups.extend(names for record in records for names in record["groups"].values())
        if self.quantized is not None:
            source_groups = {name: hfs for record in records for name, hfs in record["groups"].items()}
            groups.extend(self.quantized.complete_families(source_groups, selected))
        previous = None
        while previous != selected:
            previous = set(selected)
            for names in groups:
                if not set(names) <= selected:
                    selected.difference_update(names)
        layouts, plans = [], [[] for _ in records]
        for tp, reply in enumerate(replies):
            targets = {
                name: shape
                for name, shape in reply["target_shapes"].items()
                if set(reply["target_hf"][name]) <= selected
            }
            layouts.append(targets)
            for rank in range(len(records)):
                plans[rank].append(
                    [
                        write
                        for write in reply["writes"]
                        if write["source_rank"] == rank and write["param"] in targets and write["hf"] in selected
                    ]
                )
        names = [[name for name, hfs in record["groups"].items() if set(hfs) <= selected] for record in records]
        selected_specs = [description["native_specs"][name] for name in selected]
        logger.info(
            "SHARD_P2P_TP selected_hf=%d logical_bytes=%d quantized_bytes=%d receiver_bytes=%d effective=%s",
            len(selected),
            sum(layout_nbytes(spec) for spec in selected_specs),
            sum(layout_nbytes(spec) for spec in selected_specs if spec["dtype"] != "torch.bfloat16"),
            sum(layout_nbytes(shape) for layout in layouts for shape in layout.values()) * engine_count,
            bool(selected),
        )
        return dict(
            layouts=layouts,
            plans=plans,
            names=names,
            selected_hf=sorted(selected),
            refresh=[bool(reply.get("native_refresh", False)) for reply in replies],
        )

    def apply_targets(self, result, weights) -> None:
        names = frozenset(result["names"][self.rank])
        if self.quantized is not None:
            self.quantized.select(names)
            names -= self.quantized.selected
        self.ordinary.selected = names
        self.native_skip_names = frozenset(name for names in result["names"] for name in names)
        self._plans = result["plans"][self.rank]
        self._target_shapes = result["layouts"]
        self._native_refresh = result["refresh"]
        self.empty = not result["selected_hf"] and not self.has_experts
        self.ordinary.bind(weights, seed=True)

    def local_plan(self, weights, *, sources_only: bool = False):
        sources = self.ordinary.bind(weights)
        if self.quantized is not None:
            sources.update(self.quantized.bind(weights))
        plans = None if sources_only else [[dict(write) for write in pair] for pair in self._plans]
        if self.expert is not None:
            extra, expert_plans = self.expert.local_plan(weights, sources_only=sources_only)
            sources.update({"expert:" + name: value for name, value in extra.items()})
            if not sources_only:
                for plan, writes in zip(plans, expert_plans, strict=True):
                    plan.extend(dict(write, source="expert:" + write["source"]) for write in writes)
        return sources, plans

    def complete_geometry(self, plans, geometry: dict) -> dict:
        if self.expert is not None:
            geometry = self.expert.complete_geometry(plans, geometry)
        return dict(geometry, ordinary_targets=self._target_shapes)

    def geometries(self, geometry: dict) -> list[dict]:
        return [
            dict(geometry, ordinary_targets=targets, native_refresh=refresh)
            for targets, refresh in zip(self._target_shapes, self._native_refresh, strict=True)
        ]

    @staticmethod
    def target_layouts(geometry: dict) -> dict:
        return {
            name: dict(nbytes=layout_nbytes(shape), **({"dtype": shape["dtype"]} if isinstance(shape, dict) else {}))
            for name, shape in target_shapes(geometry).items()
        }


def layout_nbytes(spec) -> int:
    shape, dtype = target_shape_and_dtype(spec)
    return prod(shape) * dtype.itemsize
