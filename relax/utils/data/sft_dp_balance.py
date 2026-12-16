# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Variable-count DP assignments for supervised training."""

import inspect
from typing import Any

from transfer_queue import SeqlenBalancedSampler

from relax.utils.data.seqlen_balancing import lpt_partitions


class LptSampler(SeqlenBalancedSampler):
    """Reassign the selected batch before TransferQueue caches it for all
    replicas."""

    def __init__(self, dp_size: int) -> None:
        if "assignment_transform" not in inspect.signature(SeqlenBalancedSampler.sample).parameters:
            raise RuntimeError("lpt requires TransferQueue with assignment_transform support")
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
                raise ValueError("lpt requires SFT partition length metadata")
            ids = [idx for group in groups for idx in group]
            # Validate once per global shard, before publishing the assignment to all ranks.
            if len(ids) != batch_size * self.dp_size:
                raise RuntimeError(f"Incomplete LPT shard: expected {batch_size * self.dp_size} rows, got {len(ids)}")
            metadata = partition.get_custom_meta(ids)
            lengths = {idx: int(metadata[idx]["total_lengths"]) for idx in ids}
            return lpt_partitions(lengths, self.dp_size)

        if task_name == "sft_train" and self.dp_size > 1 and batch_size > 1:
            kwargs["assignment_transform"] = transform
        return super().sample(ready_indexes, batch_size, task_name, partition_id, *args, **kwargs)
