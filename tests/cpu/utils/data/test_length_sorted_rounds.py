# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Round membership, unchanged selection, polling/retry and recovery
contracts."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest


pytest.importorskip("transfer_queue.sampler")

from relax.backends.fsdp_turbo.performance_config import PerformanceConfig
from relax.backends.fsdp_turbo.turbo_config_utils import get_turbo_dp_size, length_round_sampler
from relax.utils.data.length_sorted_rounds import LengthSortedRoundSampler, assign_rounds, round_microbatches


@pytest.mark.parametrize("dp,rounds,width", [(128, 4, 64), (8, 4, 8), (12, 3, 3), (1, 5, 1)])
def test_round_membership_and_identity_preservation(dp, rounds, width):
    lengths = {i: (i * 47) % 193 + 1 for i in range(dp * rounds)}
    actual = assign_rounds(lengths, dp, width)
    ordered = sorted(lengths, key=lambda i: (lengths[i], i))
    assert sorted(i for rank in actual for i in rank) == list(range(dp * rounds))
    for r in range(rounds):
        assert sorted(rank[r] for rank in actual) == sorted(ordered[r * dp : (r + 1) * dp])
    assert assign_rounds(dict(reversed(list(lengths.items()))), dp, width) == actual


def test_ep_domains_receive_neighboring_lengths():
    plan = assign_rounds({i: i + 1 for i in range(512)}, 128, 64)
    for r in range(4):
        for j in range(64):
            assert abs(plan[j][r] - plan[j + 64][r]) == 1


class Partition:
    def get_custom_meta(self, indexes):
        return {i: {"total_lengths": 100 - i} for i in indexes}


def test_sampler_waits_selects_once_replays_and_restores():
    sampler = LengthSortedRoundSampler(4, 8, 2)
    kw = dict(partition=Partition(), batch_index=0, task_name="train", partition_id="p")
    assert sampler.sample([0, 1, 2, 3], 2, dp_rank=3, **kw) == ([], [])
    first = sampler.sample(list(reversed(range(12))), 2, dp_rank=3, **kw)
    assert first[0] == first[1]
    recovered = LengthSortedRoundSampler(4, 8, 2)
    recovered.load_checkpoint(deepcopy(sampler.save_checkpoint()))
    ids = []
    for rank in range(4):
        assert recovered.has_cached_result("p", "train", {"dp_rank": rank, "batch_index": 0})
        result = recovered.sample([], 2, dp_rank=rank, **kw)
        assert result == sampler.sample([], 2, dp_rank=rank, **kw)
        ids.extend(result[0])
    assert sorted(ids) == list(range(8))  # Original n1 sampler's selection, not shortest globally.
    with pytest.raises(ValueError, match="geometry"):
        LengthSortedRoundSampler(4, 8, 4).load_checkpoint(sampler.save_checkpoint())
    with pytest.raises(ValueError, match="geometry"):
        recovered.load_checkpoint({"_states": {}})
    recovered.clear_cache("p")
    assert not recovered.has_cached_result("p", "train", {"dp_rank": 3, "batch_index": 0})


def test_invalid_geometry_and_lengths_fail():
    with pytest.raises(ValueError):
        LengthSortedRoundSampler(3, 8, 1)
    with pytest.raises(ValueError):
        assign_rounds({0: 1, 1: 0}, 2, 1)
    with pytest.raises(ValueError):
        assign_rounds({0: 1}, 2, 1)


def test_switch_defaults_off_and_requires_boolean():
    assert not PerformanceConfig.from_dict({}).sft_length_sorted_rounds
    assert PerformanceConfig.from_dict({"sft_length_sorted_rounds": True}).sft_length_sorted_rounds
    with pytest.raises(ValueError, match="boolean"):
        PerformanceConfig.from_dict({"sft_length_sorted_rounds": "false"})


def test_controller_factory_uses_turbo_geometry_and_opt_in():
    payload = {
        "distributed": {
            "fully_shard_parallel_size": 128,
            "expert_parallel_size": 128,
            "ulysses_parallel_size": 2,
            "tensor_parallel_size": 1,
        },
        "relax_performance": {"sft_length_sorted_rounds": True, "use_packing": False},
    }
    args = SimpleNamespace(
        train_backend="fsdp_turbo",
        turbo_config=json.dumps(payload),
        resource={"actor": [1, 256]},
        micro_batch_size=1,
        global_batch_size=512,
        n_samples_per_prompt=1,
        loss_type="sft",
        generation_task=None,
        use_dynamic_batch_size=True,
    )
    sampler = length_round_sampler(args, "sft", get_turbo_dp_size(args))
    assert (sampler.dp_size, sampler.global_batch_size, sampler.ep_width) == (128, 512, 64)
    args.micro_batch_size = 2
    assert length_round_sampler(args, "sft", 128).micro_batch_size == 2
    args.micro_batch_size = 0
    with pytest.raises(ValueError, match="micro_batch_size"):
        length_round_sampler(args, "sft", 128)
    args.micro_batch_size = 1
    payload["relax_performance"]["use_packing"] = True
    args.turbo_config = json.dumps(payload)
    with pytest.raises(ValueError, match="use_packing"):
        length_round_sampler(args, "sft", 128)
    payload["relax_performance"]["sft_length_sorted_rounds"] = False
    args.turbo_config = json.dumps(payload)
    assert length_round_sampler(args, "sft", 128) is None


@pytest.mark.parametrize("mbs", [1, 2, 3, 4, 8])
def test_general_mbs_preserves_buckets_including_partial_round(mbs):
    dp, per_rank = 12, 5
    lengths = {i: (i * 17) % 61 + 1 for i in range(dp * per_rank)}
    plan = assign_rounds(lengths, dp, 3, mbs)
    ordered = sorted(lengths, key=lambda i: (lengths[i], i))
    assert all(len(ids) == per_rank for ids in plan)
    actual_lengths = [[lengths[i] for i in ids] for ids in plan]
    groups = round_microbatches(actual_lengths, mbs, per_rank, None)
    for r, group in enumerate(groups):
        actual_ids = sorted(ids[j] for ids in plan for j in group)
        assert actual_ids == sorted(ordered[r * dp * mbs : (r + 1) * dp * mbs])
    assert sorted(i for ids in plan for i in ids) == list(range(dp * per_rank))


def test_token_budget_splits_synchronously_without_crossing_rounds():
    lengths = [[2, 3, 8, 9, 11], [4, 5, 10, 12, 15]]
    groups = round_microbatches(lengths, 2, 5, 20)
    assert groups == [[0, 1], [2], [3], [4]]
    for rows in lengths:
        for group in groups:
            assert len(group) * max(rows[i] for i in group) <= 20
    # An oversize singleton follows the existing backend policy.
    assert round_microbatches([[25, 30]], 2, 2, 20) == [[0], [1]]


def test_kv_rounds_balance_short_and_long_samples_under_one_budget() -> None:
    # Only one slot can take the longest row, and it must be alone. That slot
    # needs three short samples to finish in two forwards with the other slot.
    lengths = [384, 512, 512, 512, 640, 640, 768, 1152]
    budget = 1536
    shards = assign_rounds(dict(enumerate(lengths)), 2, 2, 4, token_budget=budget, pad_multiple=128)
    rows = [[lengths[i] for i in shard] for shard in shards]
    assert sorted(i for shard in shards for i in shard) == list(range(len(lengths)))
    for rank, row in enumerate(rows):
        groups = round_microbatches(rows, 4, 4, budget, rank=rank)
        assert len(groups) == 2
        assert [i for group in groups for i in group] == list(range(4))
        for group in groups:
            assert len(group) * max(row[i] for i in group) <= budget


def test_kv_rounds_fall_back_to_shared_cuts_when_local_counts_differ() -> None:
    # The first slot can take three rows at once. The second must split both
    # long rows off. Different forward counts would strand EP collectives.
    rows = [[2, 3, 4, 5], [3, 4, 6, 9]]
    plans = [round_microbatches(rows, 4, 4, 12, rank=rank) for rank in range(2)]
    assert plans[0] == plans[1] == [[0, 1], [2], [3]]


def test_multiple_optimizer_batches_do_not_merge_partial_rounds():
    assert round_microbatches([[1] * 10, [2] * 10], 3, 5, None) == [[0, 1, 2], [3, 4], [5, 6, 7], [8, 9]]
    with pytest.raises(ValueError, match="equal complete"):
        round_microbatches([[1, 2], [1]], 2, 2, None)


def test_general_mbs_checkpoint_rejects_changed_mbs():
    sampler = LengthSortedRoundSampler(4, 8, 2, 2)
    sampler.sample(list(range(8)), 2, partition=Partition(), dp_rank=0)
    restored = LengthSortedRoundSampler(4, 8, 2, 2)
    restored.load_checkpoint(deepcopy(sampler.save_checkpoint()))
    assert restored.sample([], 2, dp_rank=2) == sampler.sample([], 2, dp_rank=2)
    with pytest.raises(ValueError, match="geometry"):
        LengthSortedRoundSampler(4, 8, 2, 1).load_checkpoint(sampler.save_checkpoint())


def test_cp_packing_caps_uniform_documents_at_single_document_peak():
    from relax.utils.data.packed_length_rounds import PLAN_KEY, packed_assignments

    lengths = dict.fromkeys(range(8), 4095)
    _, metadata = packed_assignments(lengths, 2, 2, 1, 32768, 2, 4, greedy=True)
    headers = [row[PLAN_KEY] for row in metadata.values() if "groups" in row[PLAN_KEY]]
    assert len(headers) == 2
    for header in headers:
        assert header["capacity"] == 4096
        assert [len(group) for group in header["groups"]] == [1] * 4


def test_greedy_packing_keeps_membership_when_round_sort_changes():
    from relax.utils.data.packed_length_rounds import packed_assignments, packed_microbatches, restore_packed_plans

    lengths = dict(enumerate([10, 9, 8, 6, 4, 4, 4, 1]))
    memberships = []
    for sort_rounds in (True, False):
        assignments, metadata = packed_assignments(lengths, 2, 2, 1, 12, 1, 4, greedy=True, sort_rounds=sort_rounds)
        plans = []
        for rank, ids in enumerate(assignments):
            envelope = {"ids": ids, "metadata": [metadata[i] for i in ids]}
            plans.append(restore_packed_plans([lengths[i] for i in ids], [envelope], rank, 1, 12, 1, 4))
        batches = packed_microbatches(plans, 1, 2)
        packs = [tuple(assignments[r][i] for i in group) for r, groups in enumerate(batches) for group in groups]
        assert sorted(i for pack in packs for i in pack) == list(lengths)
        assert all(sum(lengths[i] for i in pack) <= 12 for pack in packs)
        memberships.append(sorted(packs))
    assert memberships[0] == memberships[1]
