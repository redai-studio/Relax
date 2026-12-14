# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Native force-fetch readiness must preserve field conjunction and row
identity."""

import numpy as np
import pytest
import torch


def _controller(status):
    module = pytest.importorskip("transfer_queue.controller")
    kind = module.TransferQueueController.__ray_metadata__.modified_class
    controller = object.__new__(kind)
    controller.controller_id = "isolated-readiness-test"
    partition = module.DataPartitionStatus("replay")
    partition.production_status = status
    partition.field_name_mapping = {"a": 0, "b": 1}
    partition.field_metadata = {
        name: module.FieldMeta(
            global_indexes=set(range(len(status))),
            dtype=torch.int32,
            shape=(1,),
            is_nested=False,
            is_non_tensor=False,
        )
        for name in ("a", "b")
    }
    controller.partitions = {"replay": partition}
    return controller, partition


@pytest.mark.parametrize("fields,expected", [(["a", "b"], [0, 1, 0, 0, 1]), (["a"], [1, 1, 0, 0, 1]), ([], [0] * 5)])
def test_force_fetch_preserves_unordered_duplicate_and_unallocated_rows(fields, expected):
    controller, partition = _controller(torch.tensor([[1, 1], [1, 0], [0, 1]], dtype=torch.int8))
    partition.custom_meta[1] = {"identity": "row-one"}
    indexes = [1, 0, 3, 2, 0]
    meta = controller.generate_batch_meta("replay", indexes, fields, mode="force_fetch")
    assert meta.global_indexes == indexes
    np.testing.assert_array_equal(meta.production_status, expected)
    assert meta.custom_meta[0] == {"identity": "row-one"}
    assert meta.custom_meta[1] == {}


def test_force_fetch_preserves_readiness_across_vectorization_chunks():
    count = 65539
    status = torch.ones(count, 2, dtype=torch.int8)
    status[1, 0] = 0
    status[65536, 1] = 0
    controller, _ = _controller(status)
    indexes = [65536, 1, count, 0] + list(reversed(range(count)))
    meta = controller.generate_batch_meta("replay", indexes, ["a", "b"], mode="force_fetch")
    expected = [int(i not in (1, 65536, count)) for i in indexes]
    assert meta.global_indexes == indexes
    np.testing.assert_array_equal(meta.production_status, expected)
    assert meta.size == len(indexes)
