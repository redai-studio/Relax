# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Deleting a few replay bodies must not scan every live body's shape."""

import pickle

import pytest
import torch


def _partition(shapes):
    module = pytest.importorskip("transfer_queue.controller")
    partition = module.DataPartitionStatus("replay_bodies")
    indexes = list(shapes)
    partition.global_indexes.update(indexes)
    schema = {
        "body": {
            "dtype": torch.uint8,
            "shape": None,
            "is_nested": True,
            "is_non_tensor": False,
            "per_sample_shapes": shapes,
        }
    }
    assert partition.update_production_status(indexes, ["body"], schema)
    return partition, partition.field_metadata["body"]


def test_clear_preserves_shape_overwrites_transitions_and_empty_reset():
    module = pytest.importorskip("transfer_queue.controller")
    partition = module.DataPartitionStatus("replay_bodies")
    partition.global_indexes.update(range(4))

    def put(indexes, shape):
        assert partition.update_production_status(indexes, ["body"], {"body": {"dtype": torch.uint8, "shape": shape}})

    put([0, 1, 2, 3], [4])
    put([1, 3], [2])
    field = partition.field_metadata["body"]
    assert field.to_batch_schema([1, 0, 3])["per_sample_shapes"] == [[2], [4], [2]]
    put([1], [4])  # Overwriting must subtract the old shape, not just count inserts.
    partition.clear_data([3])
    field.remove_samples([3, 3, 99])  # Repeated/absent deletes must not underflow counts.
    assert field.to_batch_schema([0, 1, 2]) == {
        "dtype": torch.uint8,
        "shape": (4,),
        "is_nested": False,
        "is_non_tensor": False,
    }
    partition.clear_data([0, 1, 2])
    assert field.to_batch_schema([]) == {"dtype": None, "shape": None, "is_nested": None, "is_non_tensor": None}
    partition.global_indexes.add(0)
    assert partition.update_production_status([0], ["body"], {"body": {"dtype": torch.float32, "shape": [7]}})
    assert partition.field_metadata["body"].to_batch_schema([0])["dtype"] == torch.float32


def test_nested_updates_preserve_scalar_and_list_shape_identity():
    _, field = _partition({0: [], 1: [2]})
    field.update({"dtype": torch.uint8, "is_nested": True, "per_sample_shapes": {0: (), 2: [3]}}, [0, 2])
    field.remove_samples([1, 2])
    assert field.to_batch_schema([0])["shape"] == ()
    assert field.to_batch_schema([0])["is_nested"] is False
    field.update({"dtype": torch.uint8, "shape": [5]}, [0])
    field.remove_samples([])
    assert field.to_batch_schema([0])["shape"] == (5,)
    field.update({"dtype": torch.uint8, "is_nested": True, "per_sample_shapes": {0: [7], 2: (9,)}}, [0, 2])
    field.remove_samples([0])
    assert field.to_batch_schema([2])["shape"] == (9,)


def test_cleanup_restores_legacy_metadata_and_snapshots_are_independent():
    partition, field = _partition({0: [2], 1: [2], 2: [4]})
    snapshot = partition.to_snapshot()
    snapshot.clear_data([2])
    assert snapshot.field_metadata["body"].to_batch_schema([0, 1])["shape"] == (2,)
    assert field.to_batch_schema([0, 2])["per_sample_shapes"] == [[2], [4]]
    partition.clear_data([0])
    assert field.to_batch_schema([1, 2])["per_sample_shapes"] == [[2], [4]]

    # Simulate the old pickle state, which predates the derived shape index.
    field.__dict__.pop("_shape_counts", None)
    restored = pickle.loads(pickle.dumps(field))
    restored.remove_samples([0])
    assert restored.to_batch_schema([1, 2])["is_nested"] is True
    restored.remove_samples([2])
    assert restored.to_batch_schema([1])["shape"] == (2,)


class ShapeReads(dict):
    """Count actual mapping visits; all reads still return the real
    metadata."""

    visits = 0

    def __getitem__(self, key):
        self.visits += 1
        return super().__getitem__(key)

    def pop(self, key, *default):
        self.visits += 1
        return super().pop(key, *default)

    def values(self):
        for value in super().values():
            self.visits += 1
            yield value

    def items(self):
        for item in super().items():
            self.visits += 1
            yield item

    def __iter__(self):
        for key in super().__iter__():
            self.visits += 1
            yield key


def test_partial_clear_bounds_shape_work_by_deleted_rows():
    partition, field = _partition({i: [128 if i % 5 else 64, 16] for i in range(8192)})
    shapes = ShapeReads(field.per_sample_shapes)
    field.per_sample_shapes = shapes
    removed = list(range(8))
    partition.clear_data(removed)
    assert partition.global_indexes == set(range(8, 8192))
    assert field.to_batch_schema([8, 10])["per_sample_shapes"] == [[128, 16], [64, 16]]
    # A generous resource bound, independent of wall-clock or machine speed.
    assert shapes.visits <= 8 * len(removed)
