# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import pytest
import torch

from relax.backends.megatron.adaptive_offload_pool import Lease, Pool


M = 1 << 20


def test_pool_reclaims_only_a_completed_fifo_prefix_and_never_waits_on_forward():
    pool = Pool(12 * M, torch.device("cpu"))
    leases = [Lease(pool) for _ in range(3)]
    for lease in leases:
        assert lease.allocate(3 * M)

    class Fence:
        ready = False

        def query(self):
            return self.ready

    fence = Fence()
    leases[1].written(fence)
    assert not Lease(pool).allocate(1)
    fence.ready = True
    replacement = Lease(pool)
    assert not replacement.allocate(4 * M)
    leases[0].written(fence)
    assert replacement.allocate(4 * M)
    assert replacement.start == 0
    with pytest.raises(RuntimeError):
        replacement.view(4 * M, 1, torch.bfloat16)


def test_two_backward_reservations_survive_alternating_sizes():
    pool = Pool(12 * M, torch.device("cpu"))
    assert not Lease(pool).allocate(6 * M + 1)
    stream = object()
    leases = [Lease(pool) for _ in range(3)]
    for lease, size in zip(leases, (4, 2, 6), strict=True):
        assert lease.allocate(size * M)
        pool.retire(lease.start, [])
    first, second, third = leases
    first.acquire(stream)
    second.acquire(stream)
    assert (first.start, second.start) == (0, 6 * M)
    pool.retire(first.start, [])
    third.acquire(stream)
    assert third.start == 0
    pool.retire(second.start, [])
    pool.retire(third.start, [])
    assert not pool.active


def test_wrap_padding_and_mandatory_space_survive_inflight_copies():
    pool = Pool(16, torch.device("cpu"))
    waits = []

    class Pending:
        def query(self):
            return False

    class Producer:
        def wait_event(self, event):
            waits.append(event)

    first, second = Pending(), Pending()
    assert pool.take(7) == 0
    pool.retire(0, [first])
    assert pool.take(6) == 7
    pool.retire(7, [second])
    # 3 bytes left at the end. A local write cannot borrow the next 4-byte reservation.
    assert pool.take(2, reserve=4) is None
    assert not waits
    assert pool.take(4, Producer()) == 0
    assert waits == [first]
    # Until the second transfer completes, only [4, 7) is writable.
    assert pool.take(4) is None
    assert pool.take(3) == 4
