# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Sort optimizer batches into ascending, synchronous length rounds."""

from typing import Any

from transfer_queue.sampler import BaseSampler

from .packing import build_microbatches, padded_document_length


def _balance_two_rounds(ids: list[int], widths: list[int], dp_size: int, budget: int) -> list[list[int]] | None:
    """Pair short and long rows when uniform microbatch sizes require a third forward.

    Start with an even split. Give ranks with the longest rows one extra
    short row in the first forward and one fewer row in the second. Among feasible
    splits, minimize the sum of the two largest per-rank padded token counts.
    """
    rows = len(ids) // dp_size
    first = rows // 2
    second = rows - first
    best = None
    for count in range(1, dp_size):
        # Sorted ranges: extra short rows, smaller half of the middle rows,
        # larger half of the middle rows, long rows. Process the larger half
        # first to balance the two forwards across ranks.
        short_end = count * (first + 1)
        middle = short_end + (dp_size - count) * second
        long_start = len(ids) - count * (second - 1)
        peak1 = max(widths[short_end - 1] * (first + 1), widths[long_start - 1] * first)
        peak2 = max(widths[middle - 1] * second, widths[-1] * (second - 1))
        if max(peak1, peak2) > budget:
            continue
        # The actor must recover both cuts by applying the same greedy budget.
        if widths[long_start] * (first + 2) <= budget or widths[middle] * (first + 1) <= budget:
            continue
        score = (peak1 + peak2, count, short_end, middle, long_start)
        if best is None or score < best:
            best = score
    if best is None:
        return None
    _, count, short_end, middle, long_start = best
    assignment = []
    for i in range(count):
        left, right = i * (first + 1), long_start + i * (second - 1)
        assignment.append(ids[left : left + first + 1] + ids[right : right + second - 1])
    for i in range(dp_size - count):
        left, right = middle + i * first, short_end + i * second
        assignment.append(ids[left : left + first] + ids[right : right + second])
    return assignment


def assign_rounds(
    lengths: dict[int, int],
    dp_size: int,
    ep_width: int,
    micro_batch_size: int = 1,
    *,
    token_budget: int | None = None,
    pad_multiple: int = 1,
) -> list[list[int]]:
    """Interleave EP domains and assign a complete length bucket to each round."""
    if dp_size <= 0 or ep_width <= 0 or dp_size % ep_width:
        raise ValueError("Length rounds require complete EP data domains")
    if type(micro_batch_size) is not int or micro_batch_size <= 0:
        raise ValueError("Length rounds require a positive integer micro_batch_size")
    if not lengths or len(lengths) % dp_size or any(v <= 0 for v in lengths.values()):
        raise ValueError("Length rounds require positive lengths and complete data rounds")
    if token_budget is not None and (token_budget <= 0 or pad_multiple <= 0):
        raise ValueError("Length rounds require positive token and padding budgets")
    ordered = sorted(lengths, key=lambda i: (lengths[i], i))
    domains = dp_size // ep_width
    destinations = [g * ep_width + j for j in range(ep_width) for g in range(domains)]
    result = [[] for _ in range(dp_size)]
    width = dp_size * micro_batch_size
    for r, start in enumerate(range(0, len(ordered), width)):
        # Alternate within-round placement without reversing the short-to-long rounds.
        ranks = destinations if r % 2 == 0 else destinations[::-1]
        block = ordered[start : start + width]
        if token_budget is None:
            for offset, identity in enumerate(block):
                result[ranks[offset % dp_size]].append(identity)
            continue

        # The last row in each sorted column bounds its cost on every rank.
        widths = [padded_document_length(lengths[i], pad_multiple) for i in block]
        groups = build_microbatches(widths[dp_size - 1 :: dp_size], token_budget, None)
        if len(groups) > 2:
            pairs = _balance_two_rounds(block, widths, dp_size, token_budget)
            if pairs is not None:
                for rank, ids in zip(ranks, pairs, strict=True):
                    result[rank].extend(ids)
                continue
        # Adjacent lengths minimize padding within each uniform microbatch.
        for group in groups:
            for slot, rank in enumerate(ranks):
                offset = group[0] * dp_size + slot * len(group)
                result[rank].extend(block[offset : offset + len(group)])
    return result


def round_microbatches(
    rank_lengths: list[list[int]],
    micro_batch_size: int,
    local_batch_size: int,
    max_tokens: int | None,
    *,
    rank: int | None = None,
) -> list[list[int]]:
    """Keep forward counts aligned without crossing optimizer or length rounds.

    A rank can take its own cuts if all participants agree on the number
    of microbatches. Otherwise compute shared cuts from the column maxima.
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
            if rank is not None and max_tokens:
                block = [row[start:end] for row in rank_lengths]
                splits = [build_microbatches(row, max_tokens, None) for row in block]
                if all(len(plan) == len(splits[0]) for plan in splits):
                    groups = splits[rank]
                else:
                    maxima = [max(column) for column in zip(*block, strict=True)]
                    groups = build_microbatches(maxima, max_tokens, None)
                result.extend([start + i for i in group] for group in groups)
                continue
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
        token_budget: int | None = None,
        pad_multiple: int = 1,
        packing_limit: int | None = None,
        cp_size: int = 1,
        compress_ratio: int = 4,
        greedy: bool = False,
        sort_rounds: bool = True,
        sealed: bool = False,
    ) -> None:
        super().__init__()
        self.sealed = sealed
        if dp_size <= 0 or global_batch_size <= 0 or (not sealed and global_batch_size % dp_size):
            raise ValueError("Length rounds require positive GBS divisible by input data size")
        if ep_width <= 0 or dp_size % ep_width:
            raise ValueError("Length rounds require complete EP data domains")
        if type(micro_batch_size) is not int or micro_batch_size <= 0:
            raise ValueError("Length rounds require a positive integer micro_batch_size")
        self.token_budget = token_budget
        self.pad_multiple = pad_multiple
        self.micro_batch_size = micro_batch_size
        self.dp_size = dp_size
        self.global_batch_size = global_batch_size
        self.ep_width = ep_width
        if packing_limit is not None and (packing_limit <= 0 or cp_size <= 0 or compress_ratio <= 0):
            raise ValueError("Invalid packed-round token/padding geometry")
        self.packing_limit, self.cp_size, self.compress_ratio = packing_limit, cp_size, compress_ratio
        self.greedy = greedy
        self.sort_rounds = sort_rounds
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
        if self.sealed and not is_eval:
            return self._sealed_batch(ready_indexes, task_name, partition_id, rank, batch_index, kwargs["partition"])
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
            )
            self.plan_metadata[key] = updates
            self._publish_metadata(key, partition)
            units = [[sum(lengths[i] for i in p) for p in updates[a[0]][PLAN_KEY]["groups"]] for a in assignments]
        else:
            assignments = assign_rounds(
                lengths,
                self.dp_size,
                self.ep_width,
                self.micro_batch_size,
                token_budget=self.token_budget,
                pad_multiple=self.pad_multiple,
            )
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

    def _sealed_batch(self, ready, task, partition_id, rank, batch_index, partition):
        """Resolve stable source ordinals to TQ storage keys once for all replicas."""
        if batch_index != 0:
            raise ValueError("A sealed SFT partition holds exactly one update")
        states = self._states.setdefault(partition_id, {}).setdefault(task, {})
        if rank in states:
            ids = states[rank][0][0]
            return ids.copy(), ids.copy()
        if not ready:
            return [], []
        from .packed_length_rounds import PLAN_KEY

        metadata = partition.get_custom_meta(ready)
        count = metadata[ready[0]]["sealed_count"]
        if len(ready) < count:
            return [], []
        by_ordinal = {metadata[i]["sealed_id"]: i for i in ready}
        if (
            len(ready) != count
            or len(by_ordinal) != count
            or any(m["sealed_count"] != count for m in metadata.values())
        ):
            raise ValueError("Inconsistent sealed SFT partition size or identities")
        assignments = {}
        for row in metadata.values():
            header = row[PLAN_KEY]
            if "groups" in header:
                dest = header["data_rank"]
                if dest in assignments or header["global_count"] != count:
                    raise ValueError("Duplicate or inconsistent SFT rank header")
                keys = [by_ordinal[i] for i in header["ids"]]
                assignments[dest] = {0: (keys, keys.copy())}
        if set(assignments) != set(range(self.dp_size)) or sorted(
            i for result in assignments.values() for i in result[0][0]
        ) != sorted(ready):
            raise ValueError("Incomplete sealed rank coverage")
        states.update(assignments)
        ids = states[rank][0][0]
        return ids.copy(), ids.copy()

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
            *(("sealed",) if self.sealed else ()),
            *((self.greedy, self.sort_rounds) if self.greedy or not self.sort_rounds else ()),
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
