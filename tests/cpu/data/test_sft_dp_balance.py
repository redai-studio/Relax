# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from unittest.mock import patch

import pytest
from transfer_queue.sampler import seqlen_balanced_sampler

from relax.utils.data.seqlen_balancing import lpt_partitions
from relax.utils.data.sft_dp_balance import LptSampler, build_sft_sampler, lpt_options


def test_lpt_balances_by_length_and_breaks_ties_by_offset():
    assert lpt_partitions([2, 10, 2, 2, 2, 2], 2) == [[1], [0, 2, 3, 4, 5]]
    assert lpt_partitions([4, 4, 4, 4], 2) == [[0, 2], [1, 3]]


class Partition:
    def __init__(self, lengths):
        self.lengths = lengths
        self.reads = 0

    def get_custom_meta(self, ids):
        self.reads += 1
        return {idx: {"total_lengths": self.lengths[idx]} for idx in ids}


def test_lpt_replays_variable_rank_sizes_and_keeps_eval_equal():
    partition = Partition({4: 2, 8: 10, 3: 2, 7: 2, 1: 2, 2: 2})
    sampler = LptSampler(dp_size=2, capacity=10)
    ready = sorted(partition.lengths)
    with patch.object(
        seqlen_balanced_sampler,
        "get_seqlen_balanced_partitions",
        wraps=seqlen_balanced_sampler.get_seqlen_balanced_partitions,
    ) as kk:
        assert sampler(ready, 3, "sft_train", "sft_0", dp_rank=0, partition=partition) == ([8], [8])
        restored = LptSampler(dp_size=2, capacity=10)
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


def test_custom_partition_keeps_prompt_groups_intact():
    sampler = seqlen_balanced_sampler.SeqlenBalancedSampler(n_samples_per_prompt=2, dp_size=2)
    partition = Partition({0: 2, 1: 2, 4: 6, 5: 6, 6: 2, 7: 2, 8: 2, 9: 2})
    ids, _ = sampler(sorted(partition.lengths), 4, partition=partition, partition_fn=lpt_partitions, dp_rank=1)
    assert ids == [0, 1, 6, 7, 8, 9]


@pytest.mark.parametrize(
    "groups", [[[0, 1, 2, 3]], [[], [0, 1, 2, 3]], [[0], [1, 2]], [[0, 1], [1, 3]], [[0, 1], [2, -1]]]
)
def test_invalid_partition_is_rejected_before_caching(groups):
    sampler = seqlen_balanced_sampler.SeqlenBalancedSampler(dp_size=2)
    partition = Partition(dict.fromkeys(range(4), 1))
    with pytest.raises(ValueError, match="partition_fn"):
        sampler(list(range(4)), 2, "sft_train", "sft_0", partition=partition, partition_fn=lambda *_: groups)
    assert not sampler.has_cached_result("sft_0", "sft_train", {"dp_rank": 0, "batch_index": 0})


def test_controller_sampler_selection_and_batch_contract():
    args = Namespace(sft_dp_balance_strategy="kk", n_samples_per_prompt=1, global_batch_size=5)
    assert type(build_sft_sampler(args, 2)) is seqlen_balanced_sampler.SeqlenBalancedSampler
    args.sft_dp_balance_strategy = "lpt"
    with pytest.raises(ValueError, match="divisible"):
        build_sft_sampler(args, 2)
    args.global_batch_size = 48
    args.context_parallel_size, args.tensor_model_parallel_size = 2, 1
    args.max_tokens_per_gpu, args.allgather_cp = 131072, False
    args.qkv_format, args.sft_packing_strategy = "thd", "balanced"
    sampler = build_sft_sampler(args, 2)
    assert isinstance(sampler, LptSampler)
    # One rank would repeat a 254 Ki sample when the other needs two packs.
    lengths = [254 * 1024] + [5632] * 47
    partition = Partition(dict(enumerate(lengths)))
    left, _ = sampler(list(range(48)), 24, "sft_train", "tail", dp_rank=0, partition=partition)
    right, _ = sampler([], 24, "sft_train", "tail", dp_rank=1)
    assert sorted(left + right) == list(range(48))
    assert 0 in left and len(left) == 2
    assert sum(lengths[i] for i in right) == 253 * 1024


def test_lpt_reserves_rows_for_padded_binpack(monkeypatch):
    # The initial split is [86, 1] and [51, 34, 1, 1]. The second rank needs
    # three padded packs, so the first rank must receive one more sample.
    monkeypatch.setenv("RELAX_SFT_MAX_PADDED_ROWS", "100")
    sampler = LptSampler(dp_size=2, capacity=100, strategy="binpack")
    partition = Partition(dict(enumerate([86, 51, 34, 1, 1, 1])))
    left, _ = sampler(list(range(6)), 3, "sft_train", "padded", dp_rank=0, partition=partition)
    right, _ = sampler([], 3, "sft_train", "padded", dp_rank=1)
    assert len(left) == len(right) == 3
    assert sorted(left + right) == list(range(6))


def test_lpt_topology_switch_uses_active_packing_budget():
    args = Namespace(
        sft_updates={"parallel_topology": {"timeout": 30}},
        sft_dp_balance_strategy="lpt",
        global_batch_size=6,
        n_samples_per_prompt=1,
        context_parallel_size=1,
        tensor_model_parallel_size=2,
        max_tokens_per_gpu=5,
        allgather_cp=False,
        qkv_format="thd",
        sft_packing_strategy="balanced",
    )
    sampler = build_sft_sampler(args, 2)
    partition = Partition(dict(enumerate([10, 2, 2, 2, 2, 2])))
    args.context_parallel_size, args.tensor_model_parallel_size = 2, 1
    config = dict(dp_rank=0, batch_index=0, sft_lpt=lpt_options(args, 2))
    task = "sft_train:executornew:dp2"
    ids, _ = sampler(list(range(6)), 3, task, "sft_0", partition=partition, **config)
    assert ids == [0]
    assert sampler.has_cached_result("sft_0", task, config)
    assert sampler([], 3, task, "sft_0", dp_rank=1, sft_lpt=config["sft_lpt"])[0] == [1, 2, 3, 4, 5]


def test_lpt_reserves_rows_for_vpp_groups():
    # VPP groups of four require at least four rows even for a single pack.
    sampler = LptSampler(dp_size=2, capacity=32, group=4)
    partition = Partition(dict(enumerate([16] + [1] * 9)))
    left, _ = sampler(list(range(10)), 5, "sft_train", "vpp", dp_rank=0, partition=partition)
    right, _ = sampler([], 5, "sft_train", "vpp", dp_rank=1)
    assert [len(left), len(right)] == [4, 6]
    assert sorted(left + right) == list(range(10))
