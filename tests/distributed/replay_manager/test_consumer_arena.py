# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-GPU coverage for pinned replay ownership and physical budgeting."""

import numpy as np
import pytest
import torch

from relax.distributed.replay_manager.consumer import ConsumerBatchLayout, ConsumerLayerReader, ConsumerTensorCache
from tests.cpu.distributed.replay_manager.test_reference import published  # noqa: F401


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires one CUDA GPU and pinned memory")
@pytest.mark.parametrize("capacity", [256, 320, 512])
def test_consumer_arena_preserves_replay_and_charges_backing_until_release(published, capacity):  # noqa: F811
    _, store, body, inventory, ref, values = published
    store.attach([ref], "train_0")
    store.commit([ref])
    cache = ConsumerTensorCache(capacity)
    layout = ConsumerBatchLayout.from_coordinates(np.array([[0, 3], [0, 0], [-1, 0], [0, 2]]))
    with store.reader([ref], partition="train_0") as session:
        sources = [
            ConsumerLayerReader(session, layout, layer=layer, kind="moe", device="cuda", num_experts=128, cache=cache)
            for layer in range(3)
        ]
    try:
        cache.prepare_pinned_arena()
        # Three 4x2 int64 slices need 192 bytes, plus 128 transport scratch.
        assert cache.pinned_arena_bytes == (192 if capacity >= 320 else 0)
        store.retire_partition("train_0")
        for phase in range(2):
            for layer, source in enumerate(sources):
                expected = np.stack((values[3, layer], values[0, layer], [layer * 2, layer * 2 + 1], values[2, layer]))
                actual = source.read()
                np.testing.assert_array_equal(actual.cpu().numpy(), expected)
                actual.fill_(99)
                assert cache.bytes + cache.prefetch_bytes <= capacity
        if capacity >= 320:
            assert cache.bytes == 192
            assert all(entry[0][0].is_pinned() for entry in cache.entries.values())
            old = cache.get(sources[0]._cache_key)[0]
            saved = old.clone()
            cache.discard(sources[0]._cache_key)
            assert cache.bytes == 192  # Eviction cannot free a slice's backing allocation.
            if capacity == 320:
                with pytest.raises(RuntimeError, match="rebuild the batch consumer cache"):
                    sources[0].read()
            else:
                sources[0].read()  # Retry must not overwrite the old slice during a pending H2D.
                assert cache.get(sources[0]._cache_key)[0].data_ptr() != old.data_ptr()
            assert torch.equal(old, saved)
    finally:
        for source in sources:
            source.release()
    assert cache.bytes == cache.pinned_arena_bytes == cache.prefetch_bytes == 0
    assert not inventory.state["objects"] and not body.blocks
