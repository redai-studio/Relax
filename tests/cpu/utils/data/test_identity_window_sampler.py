# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest


pytest.importorskip("transfer_queue")

from transfer_queue import StreamingTokenBudgetSampler

from relax.utils.data.identity_window_sampler import IdentityWindowSampler


pytestmark = pytest.mark.skipif(
    not callable(getattr(StreamingTokenBudgetSampler, "sample", None)),
    reason="requires the real TransferQueue sampler, not the CI import stub",
)


class _Partition:
    def __init__(self, lengths: dict[int, int]) -> None:
        self.global_indexes = set(lengths)
        self._custom_meta = {
            index: {"sample_index": index, "total_lengths": length} for index, length in lengths.items()
        }

    def get_custom_meta(self, global_indexes: list[int]) -> dict[int, dict]:
        return {index: self._custom_meta[index] for index in global_indexes}


@pytest.mark.parametrize("rows,length", [(7, 10), (7, 15), (8, 2)])
def test_turbo_packing_rejects_multirow_identities_before_placement(rows, length):
    partition = _Partition(dict.fromkeys(range(rows), length))
    for i in range(6, rows):
        partition._custom_meta[i]["sample_index"] = 0
    sampler = IdentityWindowSampler(dp_size=2, placement="sequential")
    with pytest.raises(ValueError, match="one physical row per sample identity"):
        sampler.sample(
            list(range(rows)),
            batch_size=3,
            partition_id="p",
            task_name="train",
            batch_index=0,
            partition=partition,
            dp_rank=0,
            rl_train_packing=dict(ep_width=2, mbs=1, limit=16, cp=1, ratio=4),
        )


def test_rl_train_packs_the_complete_identity_window_and_replays_metadata():
    from relax.utils.data.packed_length_rounds import PLAN_KEY, packed_microbatches, restore_packed_plans

    lengths = dict(enumerate([15, 5, 4, 3, 2, 1]))
    partition = _Partition(lengths)
    partition.set_custom_meta = partition._custom_meta.update
    sampler = IdentityWindowSampler(dp_size=2, placement="sequential")
    kwargs = dict(
        batch_size=3,
        partition_id="p",
        task_name="train",
        batch_index=0,
        partition=partition,
        rl_train_packing=dict(ep_width=2, mbs=1, limit=16, cp=1, ratio=4),
    )
    assert sampler.sample(list(range(5)), dp_rank=1, **kwargs) == ([], [])
    plans = []
    for rank in (0, 1):
        ids, used = sampler.sample(list(lengths), dp_rank=rank, **kwargs)
        assert ids == used
        metadata = [partition._custom_meta[i] for i in ids]
        assert all(m["total_lengths"] == lengths[i] for i, m in zip(ids, metadata))
        plans.append(
            restore_packed_plans([lengths[i] for i in ids], [dict(ids=ids, metadata=metadata)], rank, 1, 16, 1, 4)
        )
    groups = packed_microbatches(plans, 1, 2)
    assert [len(rank) for rank in groups] == [1, 1]
    assert max(len(rank[0]) for rank in groups) > 2
    assert sorted(i for rank in plans for i in rank[0]["ids"]) == list(lengths)
    restored = IdentityWindowSampler(dp_size=2, placement="sequential")
    restored.load_checkpoint(sampler.save_checkpoint())
    for meta in partition._custom_meta.values():
        meta.pop(PLAN_KEY)
    ids, _ = restored.sample([], dp_rank=1, **kwargs)
    assert ids == plans[1][0]["ids"]
    assert all(PLAN_KEY in partition._custom_meta[i] for i in ids)
    # Other consumers still see the original sequential sampler.
    kwargs["task_name"] = "ref"
    assert sampler.sample(list(lengths), dp_rank=0, **kwargs)[0] == [0, 1, 2]


@pytest.mark.parametrize("first_rank,initial_dp", [(0, 2), (1, 2), (1, 4), (0, 1)])
def test_identity_window_sampler_balances_count_windows_after_delayed_arrival(
    first_rank: int, initial_dp: int
) -> None:
    sampler = IdentityWindowSampler(dp_size=initial_dp, placement="balanced")
    lengths = {index: 1000 if index % 8 < 4 else 7000 for index in range(16)}
    partition = _Partition(lengths)
    common = {
        "batch_size": 4,
        "task_name": "train",
        "partition_id": "train_0",
        "partition": partition,
    }
    if initial_dp != 2:
        common["training_dp_size"] = 2
    consumed: list[int] = []
    for batch_index in range(2):
        start = batch_index * 8
        ready = list(range(start + 4))
        assert sampler.sample(ready, dp_rank=first_rank, batch_index=batch_index, **common)[0] == []
        ready = list(range(start + 8))
        rank_rows = {}
        for rank in (first_rank, 1 - first_rank):
            rows = sampler.sample(ready, dp_rank=rank, batch_index=batch_index, **common)[0]
            rank_rows[rank] = rows
            assert len(rows) == 4
            # Model-parallel partners and checkpoint recovery must replay the same assignment.
            restored = IdentityWindowSampler(dp_size=initial_dp, placement="balanced")
            restored.load_checkpoint(sampler.save_checkpoint())
            assert restored.sample(ready, dp_rank=rank, batch_index=batch_index, **common)[0] == rows
        assert set(rank_rows[0]).isdisjoint(rank_rows[1])
        assert sum(lengths[index] for index in rank_rows[0]) == sum(lengths[index] for index in rank_rows[1])
        consumed.extend(rank_rows[0] + rank_rows[1])
        assert sampler.is_window_drained("train_0", "train", batch_index, 8, False, False)
    assert sorted(consumed) == list(range(16))


@pytest.mark.parametrize("initial_dp", [2, 4])
def test_identity_window_sampler_backfills_lagging_dp_dummy_round(initial_dp: int) -> None:
    """A DP that revisits an old empty round must not be blocked by window
    closure."""
    sampler = IdentityWindowSampler(dp_size=initial_dp, placement="streaming")
    partition = _Partition({0: 20, 1: 1, 2: 20, 3: 1, 4: 20, 5: 1, 6: 20, 7: 1})
    common = {
        "batch_size": 0,
        "task_name": "actor_train",
        "partition_id": "train_0",
        "token_budget": 10,
        "dp_size": 2,
        "partition": partition,
        "rollout_mini_index": 0,
        "window_quota": 8,
    }

    first_ready = [0, 1, 2, 3]
    assert sampler.sample(first_ready, dp_rank=0, batch_index=0, production_done=False, **common)[0] == [0]
    assert sampler.sample(first_ready, dp_rank=1, batch_index=0, production_done=False, **common)[0] == [1, 3]
    assert sampler.sample(first_ready, dp_rank=0, batch_index=1, production_done=False, **common)[0] == [2]
    assert sampler.sample(first_ready, dp_rank=1, batch_index=1, production_done=False, **common)[0] == []
    assert not sampler.is_dummy_round("train_0", "actor_train", 1, 1)

    all_ready = list(range(8))
    assert sampler.sample(all_ready, dp_rank=0, batch_index=2, production_done=False, **common)[0] == [4]
    assert sampler.sample(all_ready, dp_rank=0, batch_index=3, production_done=False, **common)[0] == [6]

    # DP1 is still waiting on index 1 when DP0 closes the window at index 3.
    # It must receive a dummy for the old hole before consuming its already
    # cached real data and trailing dummy from indexes 2 and 3.
    assert sampler.sample(all_ready, dp_rank=1, batch_index=1, production_done=False, **common)[0] == []
    assert sampler.is_dummy_round("train_0", "actor_train", 1, 1)
    assert sampler.sample(all_ready, dp_rank=1, batch_index=2, production_done=False, **common)[0] == [5, 7]
    assert sampler.sample(all_ready, dp_rank=1, batch_index=3, production_done=False, **common)[0] == []
    assert sampler.is_dummy_round("train_0", "actor_train", 1, 3)

    window = sampler._partition_task_states[("train_0", "actor_train")].windows[0]
    assert window.terminal_batch_by_dp == {0: 3, 1: 3}
    assert window.finalized_dps == {0, 1}
    assert sampler.is_window_drained("train_0", "actor_train", 0, 8, False, False)
