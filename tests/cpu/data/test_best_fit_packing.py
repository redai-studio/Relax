# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from relax.utils.data.packing import get_binpack_partitions


def test_best_fit_leaves_room_for_later_documents():
    lengths = [2, 2, 3, 6, 7]
    compact = get_binpack_partitions(lengths, 10, best_fit=True)
    assert sorted(i for group in compact for i in group) == list(range(len(lengths)))
    assert [sum(lengths[i] for i in group) for group in compact] == [10, 10]
    assert len(get_binpack_partitions(lengths, 10)) == 3
