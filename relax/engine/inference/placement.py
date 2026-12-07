# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from typing import Any

from relax.engine.inference.phase_plans import PHASE_GENERATE
from relax.engine.inference.types import Role


class ProbedPlacementGroup(tuple):
    """Keep the public three-tuple while carrying the original node probes.

    Probing happens before trainers claim fractional GPU resources. Re-probing
    with a full-GPU actor at rollout startup would deadlock colocated jobs.
    """

    def __new__(
        cls,
        pg: Any,
        bundle_indices: list[int],
        gpu_ids: list[int],
        node_ids: tuple[str, ...],
        local_gpu_ids: tuple[int, ...] | None = None,
    ):
        value = super().__new__(cls, (pg, bundle_indices, gpu_ids))
        value.node_ids = node_ids
        value.local_gpu_ids = local_gpu_ids
        return value

    def __getnewargs__(self) -> tuple:
        return (*self, self.node_ids, self.local_gpu_ids)


class PlacementPlanner:
    """Track physical GPUs assigned across a task’s placement groups and
    phases."""

    def __init__(self, binding: ProbedPlacementGroup | None, gpus_per_node: int) -> None:
        self.binding = binding
        self.gpus_per_node = gpus_per_node
        self._occupied: dict[str, dict[Any, set[tuple[str, int]]]] = {}

    def check_borrowed_binding(self, binding: ProbedPlacementGroup, owned: bool) -> None:
        if owned or binding[0] != self.binding[0]:
            raise ValueError("Shared inference engines must borrow the controller's placement group")
        if binding[1:] != self.binding[1:] or (binding.node_ids, binding.local_gpu_ids) != (
            self.binding.node_ids,
            self.binding.local_gpu_ids,
        ):
            raise ValueError("Shared inference placement differs from the probed node and GPU binding")

    def plan(
        self,
        role: Role,
        model_id: str,
        offset: int,
        num_gpus: int,
        gpus_per_replica: int,
        phase: str,
        *,
        binding: ProbedPlacementGroup | None = None,
    ) -> None:
        end = offset + num_gpus
        binding = self.binding if binding is None else binding
        _, bundles, physical_gpus = binding
        if end > len(bundles):
            raise ValueError(f"Placement group has too few bundles for {model_id}")
        width = min(gpus_per_replica, self.gpus_per_node)
        if min(width, num_gpus) < 1 or num_gpus % gpus_per_replica or gpus_per_replica % width:
            raise ValueError(f"Placement must contain complete replicas for {model_id}")
        nodes = binding.node_ids
        local_gpus = binding.local_gpu_ids or physical_gpus
        for first in range(offset, end, gpus_per_replica):
            replica_nodes = set()
            for head in range(first, first + gpus_per_replica, width):
                slot = slice(head, head + width)
                node = nodes[head]
                gpu = local_gpus[head]
                if (
                    node in replica_nodes
                    or any(other != node for other in nodes[slot])
                    or list(local_gpus[slot]) != list(range(gpu, gpu + width))
                ):
                    raise ValueError(f"Invalid node or GPU layout for {model_id} at bundle {head}")
                replica_nodes.add(node)

        devices = set(zip(nodes[offset:end], physical_gpus[offset:end], strict=True))
        if len(devices) != num_gpus or any(
            devices & used
            for assigned_phase, groups in self._occupied.items()
            if assigned_phase == phase or "resident" in (assigned_phase, phase)
            for used in groups.values()
        ):
            raise ValueError(f"GPU assignments overlap for {role.value}/{model_id} in phase {phase}")
        self._occupied.setdefault(phase, {}).setdefault(binding[0], set()).update(devices)

    def release(self, pg: Any, phase: str) -> None:
        """Release all GPUs registered to this placement group in the given
        phase."""
        self._occupied[phase].pop(pg)

    def plan_rollout(self, args: Any) -> None:
        from relax.distributed.ray.rollout import _resolve_sglang_config

        _, bundles, physical_gpus = self.binding
        if len(set(zip(self.binding.node_ids, physical_gpus, strict=True))) != len(bundles):
            raise ValueError("Placement bundles reuse a physical GPU")
        models = _resolve_sglang_config(args).models
        if len({model.name for model in models}) != len(models):
            raise ValueError("Rollout models must have unique names")
        offset = 0
        for model in models:
            model.resolve(args)
            for group in model.engine_groups:
                if group.worker_type != "placeholder":
                    self.plan(
                        Role.ROLLOUT, model.name, offset, group.num_gpus, group.num_gpus_per_engine, PHASE_GENERATE
                    )
                elif offset + group.num_gpus > len(bundles):
                    raise ValueError(f"Placement group has too few bundles for {model.name}")
                offset += group.num_gpus
