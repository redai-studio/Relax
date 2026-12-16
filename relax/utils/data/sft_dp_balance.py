# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Equal-count token balancing for SFT before rank-local packing."""

import inspect
from typing import Any

from transfer_queue import SeqlenBalancedSampler

from relax.utils.data.seqlen_balancing import refine_partitions_by_swap


class KkSwapSampler(SeqlenBalancedSampler):
    """Refine the global assignment once, before TransferQueue caches it."""

    def __init__(self, dp_size: int) -> None:
        if "assignment_transform" not in inspect.signature(SeqlenBalancedSampler.sample).parameters:
            raise RuntimeError("kk_swap requires TransferQueue with assignment_transform support")
        super().__init__(n_samples_per_prompt=1, dp_size=dp_size)

    def sample(
        self,
        ready_indexes: list[int],
        batch_size: int,
        task_name: str = "",
        partition_id: str = "",
        *args: Any,
        **kwargs: Any,
    ) -> tuple[list[int], list[int]]:
        partition = kwargs.get("partition")

        def transform(groups: list[list[int]]) -> list[list[int]]:
            if partition is None:
                raise ValueError("kk_swap requires partition metadata for SFT training")
            ids = [idx for group in groups for idx in group]
            metadata = partition.get_custom_meta(ids)
            return refine_partitions_by_swap(groups, {idx: int(metadata[idx]["total_lengths"]) for idx in ids})

        if task_name == "sft_train" and self.dp_size > 1 and batch_size > 1:
            kwargs["assignment_transform"] = transform
        return super().sample(ready_indexes, batch_size, task_name, partition_id, *args, **kwargs)
