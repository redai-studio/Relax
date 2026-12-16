# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Variable-count DP assignments for supervised training."""

import inspect
from typing import Any

from transfer_queue import SeqlenBalancedSampler

from relax.utils.data.seqlen_balancing import lpt_partitions


class LptSampler(SeqlenBalancedSampler):
    """Use LPT for SFT training and the default sampler for evaluation."""

    def __init__(self, dp_size: int) -> None:
        if "partition_fn" not in inspect.signature(SeqlenBalancedSampler.sample).parameters:
            raise RuntimeError("lpt requires TransferQueue with partition_fn support")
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
        if task_name == "sft_train":
            kwargs["partition_fn"] = lpt_partitions
        return super().sample(ready_indexes, batch_size, task_name, partition_id, *args, **kwargs)
