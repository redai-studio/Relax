# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Sort optimizer batches into ascending, synchronous length rounds."""

from typing import Any

from transfer_queue.sampler import BaseSampler


def assign_rounds(lengths: dict[int, int], dp_size: int, ep_width: int, micro_batch_size: int = 1) -> list[list[int]]:
    """Each column is a consecutive length bucket; interleave contiguous EP
    domains."""
    if dp_size <= 0 or ep_width <= 0 or dp_size % ep_width:
        raise ValueError("Length rounds require complete EP data domains")
    if type(micro_batch_size) is not int or micro_batch_size <= 0:
        raise ValueError("Length rounds require a positive integer micro_batch_size")
    if not lengths or len(lengths) % dp_size or any(v <= 0 for v in lengths.values()):
        raise ValueError("Length rounds require positive lengths and complete data rounds")
    ordered = sorted(lengths, key=lambda i: (lengths[i], i))
    domains = dp_size // ep_width
    destinations = [g * ep_width + j for j in range(ep_width) for g in range(domains)]
    result = [[] for _ in range(dp_size)]
    width = dp_size * micro_batch_size
    for r, start in enumerate(range(0, len(ordered), width)):
        # Alternate within-round placement without reversing the short-to-long rounds.
        ranks = destinations if r % 2 == 0 else destinations[::-1]
        for offset, identity in enumerate(ordered[start : start + width]):
            rank = ranks[offset % dp_size]
            result[rank].append(identity)
    return result


def round_microbatches(
    rank_lengths: list[list[int]], micro_batch_size: int, local_batch_size: int, max_tokens: int | None
) -> list[list[int]]:
    """Split each nominal round identically on all ranks under the padded-token
    budget.

    Never merge adjacent length buckets or optimizer batches. A final partial
    round is supported. As in build_microbatches, an oversized single row is
    allowed; this function never increases the configured token allowance.
    """
    if micro_batch_size <= 0 or local_batch_size <= 0 or not rank_lengths:
        raise ValueError("Invalid length-round microbatch geometry")
    count = len(rank_lengths[0])
    if any(len(rows) != count for rows in rank_lengths) or count % local_batch_size:
        raise ValueError("Length rounds require equal complete optimizer batches on every data rank")
    if any(length <= 0 for rows in rank_lengths for length in rows):
        raise ValueError("Length rounds require positive lengths")
    result = []
    for batch in range(0, count, local_batch_size):
        for start in range(batch, batch + local_batch_size, micro_batch_size):
            end = min(start + micro_batch_size, batch + local_batch_size)
            longest = max(max(rows[start:end]) for rows in rank_lengths)
            rows_per_microbatch = end - start
            if max_tokens:
                rows_per_microbatch = max(1, min(rows_per_microbatch, max_tokens // longest))
            result.extend(
                list(range(i, min(i + rows_per_microbatch, end))) for i in range(start, end, rows_per_microbatch)
            )
    return result


class LengthSortedRoundSampler(BaseSampler):
    """Publish every rank's plan atomically using the existing TQ cache
    protocol."""

    def __init__(
        self,
        dp_size: int,
        global_batch_size: int,
        ep_width: int,
        micro_batch_size: int = 1,
        *,
        packing_limit: int | None = None,
        cp_size: int = 1,
        compress_ratio: int = 4,
        greedy: bool = False,
        sort_rounds: bool = True,
        allow_oversize_singleton: bool = False,
    ) -> None:
        super().__init__()
        if dp_size <= 0 or global_batch_size <= 0 or global_batch_size % dp_size:
            raise ValueError("Length rounds require positive GBS divisible by input data size")
        if ep_width <= 0 or dp_size % ep_width:
            raise ValueError("Length rounds require complete EP data domains")
        if type(micro_batch_size) is not int or micro_batch_size <= 0:
            raise ValueError("Length rounds require a positive integer micro_batch_size")
        self.micro_batch_size = micro_batch_size
        self.dp_size = dp_size
        self.global_batch_size = global_batch_size
        self.ep_width = ep_width
        if packing_limit is not None and (packing_limit <= 0 or cp_size <= 0 or compress_ratio <= 0):
            raise ValueError("Invalid packed-round token/padding geometry")
        self.packing_limit, self.cp_size, self.compress_ratio = packing_limit, cp_size, compress_ratio
        self.greedy = greedy
        self.sort_rounds = sort_rounds
        self.allow_oversize_singleton = allow_oversize_singleton
        self.plan_metadata: dict[tuple, dict] = {}

    def sample(
        self,
        ready_indexes: list[int],
        batch_size: int,
        task_name: str = "",
        partition_id: str = "",
        *args: Any,
        **kwargs: Any,
    ) -> tuple[list[int], list[int]]:
        rank = kwargs.get("dp_rank", 0)
        batch_index = kwargs.get("batch_index", 0)
        if not 0 <= rank < self.dp_size:
            raise ValueError("Length rounds received an invalid data rank")
        is_eval = "eval" in task_name or "eval" in partition_id
        if batch_size <= 0 or (not is_eval and batch_size * self.dp_size != self.global_batch_size):
            raise ValueError("Length rounds require a full optimizer batch per fetch")
        cached = self._states.get(partition_id, {}).get(task_name, {}).get(rank, {}).get(batch_index)
        key = (partition_id, task_name, batch_index)
        if cached is not None:
            if self.packing_limit is not None:
                self._publish_metadata(key, kwargs.get("partition"))
            return list(cached[0]), list(cached[1])
        # Same selection as GRPOGroupNSampler(n_samples_per_prompt=1), before length sorting.
        count = batch_size * self.dp_size
        if len(ready_indexes) < count:
            return [], []
        selected = sorted(ready_indexes)[:count]
        if len(set(selected)) != count:
            raise ValueError("Length rounds received duplicate sample identities")
        partition = kwargs.get("partition")
        if partition is None:
            raise ValueError("Length rounds require partition total_lengths metadata")
        metadata = partition.get_custom_meta(selected)
        lengths = {i: int(metadata[i]["total_lengths"]) for i in selected}
        if self.packing_limit is not None:
            from .packed_length_rounds import PLAN_KEY, packed_assignments

            assignments, updates = packed_assignments(
                lengths,
                self.dp_size,
                self.ep_width,
                self.micro_batch_size,
                self.packing_limit,
                self.cp_size,
                self.compress_ratio,
                greedy=self.greedy,
                sort_rounds=self.sort_rounds,
                allow_oversize_singleton=self.allow_oversize_singleton,
            )
            self.plan_metadata[key] = updates
            self._publish_metadata(key, partition)
            units = [[sum(lengths[i] for i in p) for p in updates[a[0]][PLAN_KEY]["groups"]] for a in assignments]
        else:
            assignments = assign_rounds(lengths, self.dp_size, self.ep_width, self.micro_batch_size)
            units = [[lengths[i] for i in a] for a in assignments]
        states = self._states.setdefault(partition_id, {}).setdefault(task_name, {})
        for dp_rank, ids in enumerate(assignments):
            states.setdefault(dp_rank, {})[batch_index] = (ids, ids.copy())
        from relax.utils.logging_utils import get_logger

        get_logger(__name__).info(
            "[sft_length_rounds] partition=%s batch=%s data_size=%s ep_data_width=%s round_min_max=%s",
            partition_id,
            batch_index,
            self.dp_size,
            self.ep_width,
            [
                (
                    min(size for a in units for size in a[r : r + self.micro_batch_size]),
                    max(size for a in units for size in a[r : r + self.micro_batch_size]),
                )
                for r in range(0, len(units[0]), self.micro_batch_size)
            ],
        )
        return assignments[rank].copy(), assignments[rank].copy()

    def _publish_metadata(self, key: tuple, partition: Any) -> None:
        if partition is None or key not in self.plan_metadata:
            raise ValueError("Packed-round replay requires matching plan metadata")
        updates = self.plan_metadata[key]
        current = partition.get_custom_meta(list(updates))
        partition.set_custom_meta({i: {**current[i], **value} for i, value in updates.items()})

    def clear_cache(self, partition_id: str) -> None:
        super().clear_cache(partition_id)
        self.plan_metadata = {k: v for k, v in self.plan_metadata.items() if k[0] != partition_id}

    def _geometry(self) -> tuple:
        return (
            3,
            self.dp_size,
            self.global_batch_size,
            self.ep_width,
            self.micro_batch_size,
            self.packing_limit,
            self.cp_size,
            self.compress_ratio,
            *((self.greedy, self.sort_rounds) if self.greedy or not self.sort_rounds else ()),
            *((("allow_oversize_singleton", True),) if self.allow_oversize_singleton else ()),
        )

    def save_checkpoint(self) -> dict:
        return {
            **super().save_checkpoint(),
            "length_rounds_geometry": self._geometry(),
            "packed_plan_metadata": self.plan_metadata,
        }

    def load_checkpoint(self, state: dict) -> None:
        expected = self._geometry()
        previous = (2, self.dp_size, self.global_batch_size, self.ep_width, self.micro_batch_size)
        geometry = tuple(state.get("length_rounds_geometry", ()))
        if geometry != expected and not (self.packing_limit is None and geometry == previous):
            raise ValueError("Length-round checkpoint policy/geometry mismatch")
        if self.packing_limit is not None and "packed_plan_metadata" not in state:
            raise ValueError("Packed-round checkpoint is missing plan metadata")
        super().load_checkpoint(state)
        self.plan_metadata = state.get("packed_plan_metadata", {})
