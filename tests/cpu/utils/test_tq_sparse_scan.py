# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Readiness scans must not copy holes in the shared global-ID space."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten


def _partition(count=5):
    module = pytest.importorskip("transfer_queue.controller")
    allocator = module.PartitionIndexManager()
    # Model an allocator restored after other partitions used lower global IDs.
    allocator.global_index_counter = 1_048_576
    ids = allocator.allocate_indexes("train_0", count)
    partition = module.DataPartitionStatus("train_0")
    partition.global_indexes.update(ids)
    fields = ["tokens", "advantages", "loss_mask"]
    schema = {name: {"dtype": "torch.int64", "shape": [1]} for name in fields}
    assert partition.update_production_status(ids, fields, schema)
    return partition, ids, fields


def test_sparse_readiness_preserves_backfill_consumption_and_clear():
    partition, ids, fields = _partition()
    partition.production_status[ids[1], 1] = 0
    partition.mark_consumed("train", [ids[2]])
    assert partition.scan_data_status(fields, "train") == [ids[0], ids[3], ids[4]]
    assert partition.update_production_status(
        [ids[1]], [fields[1]], {fields[1]: {"dtype": "torch.int64", "shape": [1]}}
    )
    partition.clear_data([ids[0]])
    assert partition.scan_data_status(fields, "train") == [ids[1], ids[3], ids[4]]
    assert partition.scan_data_status(fields, "other_task") == ids[1:]
    assert partition.scan_data_status(["unknown_field"], "train") == []


def test_repeated_readiness_scan_bounds_scratch_by_partition_rows():
    partition, ids, fields = _partition(count=128)
    assert partition.scan_data_status(fields, "train") == ids

    class ActualTensorWork(TorchDispatchMode):
        """Observe real operator results without replacing computation."""

        largest_result = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            for value in tree_flatten(result)[0]:
                if isinstance(value, torch.Tensor):
                    self.largest_result = max(self.largest_result, value.numel())
            return result

    with ActualTensorWork() as work:
        assert partition.scan_data_status(fields, "train") == ids
    # Allow generous temporary space, but not a copy of the sparse global-ID
    # range. This protects the resource property without a wall-clock threshold.
    assert work.largest_result <= 8 * len(ids) * len(fields)
