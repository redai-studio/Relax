# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Readiness scans must not copy holes in the shared global-ID space."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten


class ActualTensorWork(TorchDispatchMode):
    """Observe real operator results without replacing computation."""

    largest_result = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for value in tree_flatten(result)[0]:
            if isinstance(value, torch.Tensor):
                self.largest_result = max(self.largest_result, value.numel())
        return result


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

    with ActualTensorWork() as work:
        assert partition.scan_data_status(fields, "train") == ids
    # Allow generous temporary space, but not a copy of the sparse global-ID
    # range. This protects the resource property without a wall-clock threshold.
    assert work.largest_result <= 8 * len(ids) * len(fields)


@pytest.mark.parametrize("consumption_rows", [0, 1_700_768])
def test_sparse_scan_treats_missing_consumption_entries_as_unconsumed(consumption_rows):
    module = pytest.importorskip("transfer_queue.controller")
    partition = module.DataPartitionStatus("train_0")
    high_index = 6_516_704  # Exact failing global ID from the R3 run.
    ids = [0, high_index]
    partition.global_indexes.update(ids)
    partition.actual_sample_count = len(ids)
    schema = {"tokens": {"dtype": "torch.int64", "shape": [1]}}
    assert partition.update_production_status(ids, ["tokens"], schema)
    # Existing tasks may have a shorter consumption bitmap than production.
    # Missing entries mean unconsumed, as in the existing streaming-drain contract.
    partition.consumption_status["train"] = torch.zeros(consumption_rows, dtype=torch.int8)
    if consumption_rows:
        partition.mark_consumed("train", [0])
    expected = [high_index] if consumption_rows else ids
    with ActualTensorWork() as work:
        assert partition.scan_data_status(["tokens"], "train") == expected
    assert work.largest_result <= 8 * len(ids), "Do not pad/copy the entire global-ID range on reads"
    # A real consume must still grow/write the bitmap, so the new row is not
    # silently dropped or repeatedly returned after it has been consumed.
    partition.mark_consumed("train", [high_index])
    assert partition.scan_data_status(["tokens"], "train") == ([] if consumption_rows else [0])


def test_sparse_scan_defers_preallocated_rows_until_production_exists():
    module = pytest.importorskip("transfer_queue.controller")
    partition = module.DataPartitionStatus("train_0")
    schema = {"tokens": {"dtype": "torch.int64", "shape": [1]}}
    partition.global_indexes.add(0)
    assert partition.update_production_status([0], ["tokens"], schema)
    partition.get_consumption_status("train", mask=False)
    future_index = 6_516_704
    partition.pre_allocated_global_indexes.add(future_index)
    with ActualTensorWork() as work:
        assert partition.scan_data_status(["tokens"], "train") == [0]
    assert work.largest_result <= 16
    assert partition.activate_pre_allocated_indexes(1) == [future_index]
    assert partition.scan_data_status(["tokens"], "train") == [0]
    assert partition.update_production_status([future_index], ["tokens"], schema)
    assert partition.scan_data_status(["tokens"], "train") == [0, future_index]


def test_controller_fetch_consumes_a_new_row_beyond_existing_bitmap():
    from threading import RLock

    module = pytest.importorskip("transfer_queue.controller")
    from transfer_queue.sampler.sequential_sampler import SequentialSampler

    partition = module.DataPartitionStatus("train_0")
    ids = [0, 128]
    schema = {"tokens": {"dtype": "torch.int64", "shape": [1]}}
    partition.global_indexes.update(ids)
    assert partition.update_production_status(ids, ["tokens"], schema)
    partition.consumption_status["train"] = torch.ones(1, dtype=torch.int8)
    controller_type = module.TransferQueueController.__ray_metadata__.modified_class
    controller = object.__new__(controller_type)  # Exclude socket/actor setup only.
    controller.partitions = {"train_0": partition}
    controller.polling_mode = True
    controller._lifecycle_lock = RLock()
    controller.sampler = SequentialSampler()
    meta = controller.get_metadata(
        data_fields=["tokens"], partition_id="train_0", mode="fetch", task_name="train", batch_size=1
    )
    assert meta.global_indexes == [128]
    assert partition.scan_data_status(["tokens"], "train") == []
