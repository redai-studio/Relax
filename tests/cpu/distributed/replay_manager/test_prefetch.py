# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Raw replay storage rejects ambiguous output layouts before body I/O."""

import numpy as np
import pytest

from tests.cpu.distributed.replay_manager.test_reference import published  # noqa: F401


def test_progressive_read_rejects_overlapping_outputs_before_io(published):  # noqa: F811
    _, store, body, _, ref, _ = published
    store.attach([ref], "train_0")
    store.commit([ref])
    with store.reader([ref], partition="train_0") as reader:
        output = np.zeros((4, 2), dtype=np.int32)
        request = [(ref, np.arange(4), np.arange(4), reader._leases[0])]
        reads = body.reads
        with pytest.raises(ValueError, match="non-overlapping"):
            store._read_layers_into([(request, 0, output), (request, 1, output)], on_layer=lambda _: None)
        assert body.reads == reads
    store.retire_partition("train_0")


def test_encoded_layer_prefetch_consumes_ready_batch_before_next_batch_finishes():
    from threading import Event

    from relax.distributed.replay_manager._encoded_prefetch import _EncodedReadAhead

    entered, unblock = Event(), Event()
    ahead, owner = _EncodedReadAhead(16), object()

    def load(keys):
        if keys == ("second",):
            entered.set()
            assert unblock.wait(5)
        return [np.array([7, 1] if key == "first" else [4, 2], dtype=np.int32) for key in keys]

    try:
        assert ahead.schedule_batches(owner, ((("first",), 8), (("second",), 8)), load)
        assert entered.wait(5)
        first = ahead.take_some(owner, ("first",))
        np.testing.assert_array_equal(first["first"], [7, 1])
        assert ahead.reserved_bytes == 16  # In-flight and ready storage stay charged.
        assert ahead.pending is not None
        unblock.set()
        second = ahead.take_some(owner, ("second",))
        np.testing.assert_array_equal(second["second"], [4, 2])
        assert ahead.pending is None and ahead.reserved_bytes == 0
    finally:
        unblock.set()
        ahead.close()


def test_encoded_later_batch_error_survives_consumed_prefix_and_owner_finish():
    from threading import Event

    from relax.distributed.replay_manager._encoded_prefetch import _EncodedReadAhead

    entered, unblock = Event(), Event()
    ahead, owner = _EncodedReadAhead(16), object()

    def load(keys):
        if keys == ("bad",):
            entered.set()
            assert unblock.wait(5)
            raise RuntimeError("transport failed after first batch")
        return [np.array([3, 2], dtype=np.int32)]

    try:
        assert ahead.schedule_batches(owner, ((("good",), 8), (("bad",), 8)), load)
        assert entered.wait(5)
        np.testing.assert_array_equal(ahead.take_some(owner, ("good",))["good"], [3, 2])
        unblock.set()
        with pytest.raises(RuntimeError, match="transport failed"):
            ahead.finish(owner)
        assert ahead.pending is None
    finally:
        unblock.set()
        ahead.close()
