# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import inspect

import pytest

from relax.utils.data.seqlen_balancing import refine_partitions_by_swap


def test_swap_tries_next_rank_when_lightest_cannot_improve():
    # The lightest rank has only extremes. Swapping 7 for 6 with the middle rank helps.
    lengths = {0: 7, 1: 7, 2: 1, 3: 10, 4: 6, 5: 6}
    groups = refine_partitions_by_swap([[0, 1], [2, 3], [4, 5]], lengths)
    assert sorted(idx for rank in groups for idx in rank) == list(range(6))
    assert [len(rank) for rank in groups] == [2, 2, 2]
    assert [sum(lengths[i] for i in rank) for rank in groups] == [13, 11, 13]


def test_swap_preserves_equal_counts_on_a_long_tail():
    lengths = dict(enumerate([100, 30, 25, 20, 15, 10, 8, 4, 3, 2, 1, 1]))
    groups = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    result = refine_partitions_by_swap(groups, lengths)
    assert sorted(idx for group in result for idx in group) == sorted(lengths)
    assert all(len(group) == 4 for group in result)
    assert max(sum(lengths[i] for i in group) for group in result) < 130
    assert result == refine_partitions_by_swap(groups, lengths)


def test_sft_swap_cached_across_ranks_and_resume():
    import transfer_queue

    base = getattr(transfer_queue, "SeqlenBalancedSampler", None)
    if base is None or "assignment_transform" not in inspect.signature(base.sample).parameters:
        pytest.skip("Requires the image-built TransferQueue assignment_transform patch")

    from relax.utils.data.sft_dp_balance import KkSwapSampler

    lengths = dict(enumerate([1, 1, 2, 2, 3, 5], start=10))

    class Partition:
        def get_custom_meta(self, ids):
            return {idx: {"total_lengths": lengths[idx]} for idx in ids}

    sampler = KkSwapSampler(dp_size=2)
    ready = list(lengths)
    train, consumed = sampler.sample(ready, 3, "sft_train", "sft_0", partition=Partition(), dp_rank=1)
    assert train == consumed
    restored = KkSwapSampler(dp_size=2)
    restored.load_checkpoint(sampler.save_checkpoint())
    other, consumed = restored.sample([], 3, "sft_train", "sft_0", dp_rank=0)
    assert other == consumed
    assert sorted(train + other) == ready
    assert len(train) == len(other) == 3
    assert [sum(lengths[i] for i in group) for group in (train, other)] == [7, 7]

    baseline = base(n_samples_per_prompt=1, dp_size=2)
    for rank in range(2):
        kwargs = dict(partition=Partition(), dp_rank=rank)
        assert sampler.sample(ready, 3, "sft_eval", "eval", **kwargs) == baseline.sample(
            ready, 3, "sft_eval", "eval", **kwargs
        )
