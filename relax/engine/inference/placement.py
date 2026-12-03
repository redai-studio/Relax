# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from typing import Any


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
