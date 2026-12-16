# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import inspect
from unittest.mock import patch

import pytest

from relax.utils.data.seqlen_balancing import lpt_partitions


def test_lpt_balances_by_length_and_breaks_ties_by_offset():
    assert lpt_partitions([2, 10, 2, 2, 2, 2], 2) == [[1], [0, 2, 3, 4, 5]]
    assert lpt_partitions([4, 4, 4, 4], 2) == [[0, 2], [1, 3]]


@pytest.fixture
def sampler_module():
    import transfer_queue

    base = getattr(transfer_queue, "SeqlenBalancedSampler", None)
    if base is None or "partition_fn" not in inspect.signature(base.sample).parameters:
        pytest.skip("Requires the image-built TransferQueue partition_fn callback")
    from transfer_queue.sampler import seqlen_balanced_sampler

    return seqlen_balanced_sampler


class Partition:
    def __init__(self, lengths):
        self.lengths = lengths
        self.reads = 0

    def get_custom_meta(self, ids):
        self.reads += 1
        return {idx: {"total_lengths": self.lengths[idx]} for idx in ids}


def test_lpt_replays_variable_rank_sizes_and_keeps_eval_equal(sampler_module):
    from relax.utils.data.sft_dp_balance import LptSampler

    partition = Partition({4: 2, 8: 10, 3: 2, 7: 2, 1: 2, 2: 2})
    sampler = LptSampler(dp_size=2)
    ready = sorted(partition.lengths)
    with patch.object(
        sampler_module, "get_seqlen_balanced_partitions", wraps=sampler_module.get_seqlen_balanced_partitions
    ) as kk:
        assert sampler(ready, 3, "sft_train", "sft_0", dp_rank=0, partition=partition) == ([8], [8])
        restored = LptSampler(dp_size=2)
        restored.load_checkpoint(sampler.save_checkpoint())
        remaining = [1, 2, 3, 4, 7]
        assert restored([], 3, "sft_train", "sft_0", dp_rank=1) == (remaining, remaining)
        assert restored([], 3, "sft_train", "sft_0", dp_rank=0) == ([8], [8])
        assert partition.reads == 1
        kk.assert_not_called()
        for rank in range(2):
            ids, _ = sampler(ready, 3, "sft_eval", "eval", dp_rank=rank, partition=partition)
            assert len(ids) == 3
        kk.assert_called_once()


def test_custom_partition_keeps_prompt_groups_intact(sampler_module):
    sampler = sampler_module.SeqlenBalancedSampler(n_samples_per_prompt=2, dp_size=2)
    partition = Partition({0: 2, 1: 2, 4: 6, 5: 6, 6: 2, 7: 2, 8: 2, 9: 2})
    ids, _ = sampler(sorted(partition.lengths), 4, partition=partition, partition_fn=lpt_partitions, dp_rank=1)
    assert ids == [0, 1, 6, 7, 8, 9]


@pytest.mark.parametrize(
    "groups", [[[0, 1, 2, 3]], [[], [0, 1, 2, 3]], [[0], [1, 2]], [[0, 1], [1, 3]], [[0, 1], [2, -1]]]
)
def test_invalid_partition_is_rejected_before_caching(sampler_module, groups):
    sampler = sampler_module.SeqlenBalancedSampler(dp_size=2)
    partition = Partition(dict.fromkeys(range(4), 1))
    with pytest.raises(ValueError, match="partition_fn"):
        sampler(list(range(4)), 2, "sft_train", "sft_0", partition=partition, partition_fn=lambda *_: groups)
    assert not sampler.has_cached_result("sft_0", "sft_train", {"dp_rank": 0, "batch_index": 0})
