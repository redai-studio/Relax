# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Variable-count DP assignments for supervised training."""

import heapq
import inspect
from argparse import Namespace
from typing import Any

from transfer_queue import SeqlenBalancedSampler
from transfer_queue.sampler.base import BaseSampler

from relax.utils.data.packing import (
    get_binpack_partitions,
    needs_unsplit_forward,
    padded_document_length,
    padded_token_budget,
    vl_cp_document_alignment,
)
from relax.utils.data.seqlen_balancing import lpt_partitions_with_peak
from relax.utils.env import Envs


def build_sft_sampler(args: Namespace, dp_size: int) -> BaseSampler:
    lpt = lpt_options(args, dp_size) if args.sft_dp_balance_strategy == "lpt" else None
    if (getattr(args, "sft_updates", None) or {}).get("parallel_topology"):
        from relax.hot_tune.sft.topology_sampler import SFTTopologySampler

        return SFTTopologySampler(args.n_samples_per_prompt, dp_size, lpt=lpt)
    if lpt is not None:
        return LptSampler(dp_size, **lpt)
    return SeqlenBalancedSampler(n_samples_per_prompt=args.n_samples_per_prompt, dp_size=dp_size)


def lpt_options(args: Namespace, dp_size: int) -> dict[str, Any]:
    if args.global_batch_size % dp_size:
        raise ValueError("lpt requires global_batch_size divisible by DP size")

    cp, tp = args.context_parallel_size, args.tensor_model_parallel_size
    budget = args.max_tokens_per_gpu
    mimo = getattr(args, "mimo_local_image_cp", False)
    if args.allgather_cp or mimo:
        budget = padded_token_budget(budget, tp * args.data_pad_size_multiplier)
    alignment = 2 * cp if mimo else 1
    if cp > 1 and args.qkv_format == "thd" and needs_unsplit_forward(args):
        alignment = vl_cp_document_alignment(args, tp, cp)
    group = 1
    if (getattr(args, "virtual_pipeline_model_parallel_size", None) or 1) > 1:
        group = getattr(args, "microbatch_group_size_per_vp_stage", None) or args.pipeline_model_parallel_size
    return dict(capacity=cp * budget, alignment=alignment, group=group, strategy=args.sft_packing_strategy)


class LptSampler(SeqlenBalancedSampler):
    """Use LPT for SFT training and the default sampler for evaluation."""

    def __init__(
        self, dp_size: int, *, capacity: int, alignment: int = 1, group: int = 1, strategy: str = "balanced"
    ) -> None:
        if "partition_fn" not in inspect.signature(SeqlenBalancedSampler.sample).parameters:
            raise RuntimeError("lpt requires TransferQueue with partition_fn support")
        super().__init__(n_samples_per_prompt=1, dp_size=dp_size)

        self.capacity = capacity
        self.alignment = alignment
        self.group = group
        self.strategy = strategy

    def _partition(self, lengths: list[int], dp_size: int) -> list[list[int]]:
        ranks, peak = lpt_partitions_with_peak(lengths, dp_size)
        minimum = min(map(len, ranks))
        average = len(lengths) // dp_size
        if minimum == average:
            return ranks
        limit = minimum // self.group * self.group
        if self.alignment > 1:
            peak += max(map(len, ranks)) * (self.alignment - 1)
        # The token-only bound on pack count does not account for a padded-row limit.
        row_limited = self.strategy == "binpack" and Envs.RELAX_SFT_MAX_PADDED_ROWS
        if not row_limited and 2 * peak <= limit * self.capacity:
            return ranks

        from relax.utils.data.data import get_minimum_num_micro_batch_size

        def count(ids: list[int]) -> int:
            sizes = [padded_document_length(lengths[i], self.alignment) for i in ids]
            if self.strategy == "binpack":
                return len(get_binpack_partitions(sizes, self.capacity))
            return get_minimum_num_micro_batch_size(sizes, self.capacity)

        # Moving a row can change K. Each repair raises the minimum count,
        # bounded by GBS / DP. Preserve TQ order within each rank.
        while minimum < average:
            k = max(map(count, ranks))
            target = min(average, (k + self.group - 1) // self.group * self.group)
            if minimum >= target:
                break
            donors = [(-len(ids), rank) for rank, ids in enumerate(ranks) if len(ids) > target]
            heapq.heapify(donors)
            for ids in ranks:
                while len(ids) < target:
                    neg_size, rank = heapq.heappop(donors)
                    donor = ranks[rank]
                    idx = min(donor, key=lengths.__getitem__)
                    donor.remove(idx)
                    ids.append(idx)
                    if len(donor) > target:
                        heapq.heappush(donors, (neg_size + 1, rank))
                ids.sort()
            minimum = target
        return ranks

    def sample(
        self,
        ready_indexes: list[int],
        batch_size: int,
        task_name: str = "",
        partition_id: str = "",
        *args: Any,
        **kwargs: Any,
    ) -> tuple[list[int], list[int]]:
        if task_name == "sft_train" or task_name.startswith("sft_train:executor"):
            kwargs["partition_fn"] = self._partition
        return super().sample(ready_indexes, batch_size, task_name, partition_id, *args, **kwargs)
