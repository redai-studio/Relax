# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import inspect

import pytest

from relax.utils.data.seqlen_balancing import lpt_partitions


def test_lpt_balances_by_length_independent_of_input_order():
    # Equal totals require assigning one long row against five shorter rows.
    lengths = {4: 2, 8: 10, 3: 2, 7: 2, 1: 2, 2: 2}
    assert lpt_partitions(lengths, 2) == [[8], [1, 2, 3, 4, 7]]
    tied = {6: 4, 3: 4, 1: 4, 9: 4}
    assert lpt_partitions(tied, 2) == [[1, 6], [3, 9]]


def test_lpt_replays_variable_rank_sizes_and_keeps_eval_equal():
    import transfer_queue

    base = getattr(transfer_queue, "SeqlenBalancedSampler", None)
    if base is None or "assignment_transform" not in inspect.signature(base.sample).parameters:
        pytest.skip("Requires the image-built TransferQueue assignment_transform patch")

    from relax.utils.data.sft_dp_balance import LptSampler

    lengths = {4: 2, 8: 10, 3: 2, 7: 2, 1: 2, 2: 2}

    class Partition:
        def get_custom_meta(self, ids):
            return {idx: {"total_lengths": lengths[idx]} for idx in ids}

    sampler = LptSampler(dp_size=2)
    ready = sorted(lengths)
    assert sampler(ready, 3, "sft_train", "sft_0", dp_rank=0, partition=Partition()) == ([8], [8])
    restored = LptSampler(dp_size=2)
    restored.load_checkpoint(sampler.save_checkpoint())
    remaining = [1, 2, 3, 4, 7]
    assert restored([], 3, "sft_train", "sft_0", dp_rank=1) == (remaining, remaining)
    assert restored([], 3, "sft_train", "sft_0", dp_rank=0) == ([8], [8])
    for rank in range(2):
        ids, _ = sampler(ready, 3, "sft_eval", "eval", dp_rank=rank, partition=Partition())
        assert len(ids) == 3
