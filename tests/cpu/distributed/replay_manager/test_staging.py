# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import numpy as np
import pytest
import torch

from relax.distributed.replay_manager._staging import EncodedBatch


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.float32])
def test_encoded_batch_preserves_body_order_and_owns_copy(dtype):
    backing = np.arange(24, dtype=dtype).reshape(4, 6)
    # Exercise noncontiguous bodies and varying shapes without codec assumptions.
    blocks = [backing[:, ::2], np.array([37, 41], dtype=dtype)]
    expected = np.concatenate([block.reshape(-1) for block in blocks])
    batch = EncodedBatch(blocks, torch.device("cpu"))
    assert batch.element_offsets == [0, 12]
    np.testing.assert_array_equal(batch.slab.numpy(), expected)
    backing[:] = 0
    blocks[1][:] = 0
    np.testing.assert_array_equal(batch.slab.numpy(), expected)
    assert batch.slab.nbytes == expected.nbytes


def test_encoded_batch_rejects_missing_or_mixed_body_types():
    with pytest.raises(ValueError, match="homogeneous"):
        EncodedBatch([], torch.device("cpu"))
    with pytest.raises(ValueError, match="homogeneous"):
        EncodedBatch([np.zeros(2, np.int32), np.zeros(2, np.uint8)], torch.device("cpu"))
