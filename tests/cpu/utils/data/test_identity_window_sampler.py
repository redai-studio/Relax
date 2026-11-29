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


@pytest.mark.parametrize("task", ["actor_train", "forward_only"])
def test_streaming_budget_charges_physical_rows_and_preserves_response_lengths(task):
    lengths = dict.fromkeys(range(18), 112)
    partition = _Partition(lengths)
    sampler = IdentityWindowSampler(1, "streaming", document_alignment=128, workspace_tokens=2048)
    ready = list(lengths)
    config = dict(
        batch_size=0,
        task_name=task,
        partition_id="p",
        partition=partition,
        dp_rank=0,
        dp_size=1,
        token_budget=2048,
        production_done=True,
    )
    first, _ = sampler.sample(ready, batch_index=0, **config)
    assert len(first) == 16
    restored = IdentityWindowSampler(1, "streaming", document_alignment=128, workspace_tokens=2048)
    restored.load_checkpoint(sampler.save_checkpoint())
    remaining = [row for row in ready if row not in first]
    second, _ = restored.sample(remaining, batch_index=1, **config)
    assert sorted(first + second) == ready
    assert [meta["total_lengths"] for meta in partition.get_custom_meta(ready).values()] == [112] * 18


@pytest.mark.parametrize("length", [1048576, 1048577])
def test_streaming_singleton_is_limited_by_workspace_not_packing_target(length):
    sampler = IdentityWindowSampler(1, "streaming", document_alignment=1024, workspace_tokens=1048576)
    kwargs = dict(
        batch_size=0,
        task_name="actor_train",
        partition_id="p",
        partition=_Partition({0: length}),
        dp_rank=0,
        dp_size=1,
        token_budget=524288,
        batch_index=0,
        production_done=True,
    )
    if length == 1048576:
        assert sampler.sample([0], **kwargs)[0] == [0]
    else:
        with pytest.raises(ValueError, match="fixed MoK workspace"):
            sampler.sample([0], **kwargs)


@pytest.mark.parametrize("first_rank", [0, 1])
def test_identity_window_sampler_balances_count_windows_after_delayed_arrival(first_rank: int) -> None:
    sampler = IdentityWindowSampler(dp_size=2, placement="balanced")
    lengths = {index: 1000 if index % 8 < 4 else 7000 for index in range(16)}
    partition = _Partition(lengths)
    common = {
        "batch_size": 4,
        "task_name": "train",
        "partition_id": "train_0",
        "partition": partition,
    }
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
            restored = IdentityWindowSampler(dp_size=2, placement="balanced")
            restored.load_checkpoint(sampler.save_checkpoint())
            assert restored.sample(ready, dp_rank=rank, batch_index=batch_index, **common)[0] == rows
        assert set(rank_rows[0]).isdisjoint(rank_rows[1])
        assert sum(lengths[index] for index in rank_rows[0]) == sum(lengths[index] for index in rank_rows[1])
        consumed.extend(rank_rows[0] + rank_rows[1])
        assert sampler.is_window_drained("train_0", "train", batch_index, 8, False, False)
    assert sorted(consumed) == list(range(16))


def test_identity_window_sampler_backfills_lagging_dp_dummy_round() -> None:
    """A DP that revisits an old empty round must not be blocked by window
    closure."""
    sampler = IdentityWindowSampler(dp_size=2, placement="streaming")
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


@pytest.mark.parametrize("ref_first", [False, True])
def test_streaming_roles_share_logical_rows_but_use_their_own_workspace(ref_first):
    from argparse import Namespace

    from relax.utils.data.packing import streaming_mok_layout
    from relax.utils.utils import process_args

    args = Namespace(
        qkv_format="thd",
        moe_megakernel_backend="mok",
        fp8="e4m3",
        fp8_recipe="mxfp8",
        moe_megakernel_backend_config={"fixed_num_local_tokens": 768},
        context_parallel_size=4,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        log_probs_max_tokens_per_gpu=768,
        ref_load=None,
    )
    ref = Namespace(**vars(args), ref_actor_config={"moe_megakernel_backend_config": {"fixed_num_local_tokens": 512}})
    actor_fwd = Namespace(**vars(args), ref_actor_config={"fp8": None})
    process_args(ref, "reference")
    process_args(actor_fwd, "actor_fwd")
    ready = list(range(18))
    partition = _Partition(dict.fromkeys(ready, 112))
    sampler = IdentityWindowSampler(1, "streaming")
    roles = [("actor_train", args, 18), ("ref_log_probs", ref, 16), ("actor_log_probs", actor_fwd, 18)]
    if ref_first:
        roles.reverse()
    for task, role, expected_rows in roles:
        config = dict(
            task_name=task,
            partition_id="p",
            partition=partition,
            dp_rank=0,
            dp_size=1,
            token_budget=role.log_probs_max_tokens_per_gpu * role.context_parallel_size,
            production_done=True,
            **streaming_mok_layout(role),
        )
        first, _ = sampler.sample(ready, 0, batch_index=0, **config)
        assert len(first) == expected_rows
        restored = IdentityWindowSampler(1, "streaming")
        restored.load_checkpoint(sampler.save_checkpoint())
        assert restored.sample(ready, 0, batch_index=0, **config)[0] == first
        remaining, _ = restored.sample(ready, 0, batch_index=1, **config)
        assert sorted(first + remaining) == ready
        sampler = restored
    assert all(meta["total_lengths"] == 112 for meta in partition.get_custom_meta(ready).values())


def test_initial_dummy_borrows_one_cached_row_without_consuming_it():
    sampler = IdentityWindowSampler(2, "streaming")
    kwargs = dict(
        task_name="ref_log_probs",
        partition_id="ref",
        partition=_Partition({1: 112}),
        dp_size=2,
        token_budget=2048,
        batch_index=0,
        production_done=True,
    )
    assert sampler.sample([1], 0, dp_rank=1, **kwargs) == ([], [])
    assert sampler.is_dummy_round("ref", "ref_log_probs", 1, 0)
    assert sampler.sample([1], 0, dp_rank=1, dummy_template=True, **kwargs) == ([1], [])
    assert sampler.window_dispatched("ref", "ref_log_probs", 0) == 0
    assert sampler.sample([1], 0, dp_rank=0, **kwargs) == ([1], [1])
    assert sampler.window_dispatched("ref", "ref_log_probs", 0) == 1


def test_old_cached_slice_is_checked_before_replay_on_a_smaller_workspace():
    from copy import deepcopy

    rows = list(range(18))
    partition = _Partition(dict.fromkeys(rows, 112))
    kwargs = dict(
        task_name="ref",
        partition_id="p",
        partition=partition,
        dp_rank=0,
        dp_size=1,
        token_budget=3072,
        batch_index=0,
        production_done=True,
    )
    sampler = IdentityWindowSampler(1, "streaming")
    assert sampler.sample(rows, 0, **kwargs)[0] == rows
    checkpoint = deepcopy(sampler.save_checkpoint())
    del checkpoint["partition_task_states"][("p", "ref")].streaming_layout
    restored = IdentityWindowSampler(1, "streaming")
    restored.load_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="Cached batch exceeds.*fixed MoK workspace"):
        restored.sample([], 0, document_alignment=128, workspace_tokens=2048, **kwargs)
