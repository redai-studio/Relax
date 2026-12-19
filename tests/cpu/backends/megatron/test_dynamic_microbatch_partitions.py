# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Keep balanced packing capacity protection and dummy padding compatible."""

from types import SimpleNamespace

import pytest
import torch

from tests.cpu.backends.megatron.test_data_vpp import _load_data_module


@pytest.fixture
def data_module(monkeypatch):
    module = _load_data_module(monkeypatch)
    module.mpu.get_data_parallel_world_size = lambda **kwargs: 1
    module.mpu.get_data_parallel_group = lambda: "dp"
    module.mpu.get_virtual_pipeline_model_parallel_world_size = lambda: None
    monkeypatch.setattr(module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    return module


@pytest.mark.parametrize("lengths,count", [([8, 8, 2, 2], 2), ([20, 4, 6], 3), ([4, 6], 4)])
def test_capacity_and_exact_sample_coverage_with_dummy_padding(data_module, lengths, count):
    partitions, dummy = data_module._get_seqlen_partitions_with_dummy_padding(lengths, count, 10)
    assert len(partitions) == count
    real = [part for i, part in enumerate(partitions) if i not in dummy]
    assert sorted(index for part in real for index in part) == list(range(len(lengths)))
    for part in real:
        assert sum(lengths[index] for index in part) <= 10 or len(part) == 1


def test_archived_binpack_count_membership_and_dummy_padding(data_module):
    lengths = [4, 3, 5, 5, 11, 14, 12, 14, 14, 15, 6, 2]
    expected = [[9, 11], [3, 5], [0, 7], [1, 8], [2, 6], [4, 10]]
    real, dummy = data_module._get_seqlen_partitions_with_dummy_padding(lengths, 6, 20, packing_strategy="binpack")
    assert real == expected
    assert dummy == set()
    padded, dummy = data_module._get_seqlen_partitions_with_dummy_padding(lengths, 8, 20, packing_strategy="binpack")
    assert padded[:6] == expected
    assert padded[6:] == [expected[0], expected[0]]
    assert dummy == {6, 7}
    assert sorted(index for part in padded[:6] for index in part) == list(range(len(lengths)))
    assert all(sum(lengths[index] for index in part) <= 20 for part in padded)


def test_explicit_balanced_matches_default(data_module):
    lengths = [4, 3, 5, 5, 11, 14, 12, 14, 14, 15, 6, 2]
    assert data_module._get_seqlen_partitions_with_dummy_padding(
        lengths, 7, 20
    ) == data_module._get_seqlen_partitions_with_dummy_padding(lengths, 7, 20, packing_strategy="balanced")


@pytest.mark.parametrize("strategy", ["balanced", "binpack"])
@pytest.mark.parametrize("unsplit", ["is_vl_model", "uses_unsplit_forward", "multimodal_train_inputs", None])
@pytest.mark.parametrize("cp_size", [1, 4])
def test_iterator_plans_physical_cp_lengths_without_changing_samples(
    data_module, monkeypatch, strategy, unsplit, cp_size
):
    data_module.mpu.get_context_parallel_world_size = lambda: cp_size
    data_module.mpu.get_tensor_model_parallel_world_size = lambda: 2
    monkeypatch.setattr(data_module.dist, "all_reduce", lambda *a, **kw: None)
    # With CP4, raw lengths fit one 48-token pack, but physical lengths are 32+32.
    args = SimpleNamespace(
        global_batch_size=2,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=12 if cp_size > 1 else 48,
        sft_packing_strategy=strategy,
        qkv_format="thd",
        dynamic_context_parallel=True,
        partial_rollout=False,
        balance_data=False,
        allgather_cp=False,
        enable_mtp_training=False,
        qwen38_sft_mok_packing=False,
        num_steps_per_rollout=None,
        use_dynamic_global_batch_size=False,
    )
    lengths = [17, 17]
    data = {"total_lengths": lengths}
    if unsplit == "multimodal_train_inputs":
        data[unsplit] = [{}, {}]
    elif unsplit is not None:
        setattr(args, unsplit, True)
    iterators, counts = data_module.get_data_iterator(args, [], data)
    padded = cp_size > 1 and unsplit is not None
    assert counts == [2 if padded else 1]
    assert sorted(i for pack in iterators[0].micro_batch_indices for i in pack) == [0, 1]
    if padded:
        assert all(len(pack) * 32 <= args.max_tokens_per_gpu * cp_size for pack in iterators[0].micro_batch_indices)
    assert data["total_lengths"] is lengths
    assert lengths == [17, 17]


@pytest.mark.parametrize("strategy", ["balanced", "binpack"])
def test_iterator_uses_selected_packing_and_dp_aligned_count(data_module, monkeypatch, strategy):
    reductions = []

    def all_reduce(counts, *, op, group):
        assert group == "dp"
        reductions.append(counts.tolist())
        counts.fill_(8)  # Another DP rank needs eight microbatches.

    data_module.mpu.get_context_parallel_world_size = lambda: 1
    data_module.mpu.get_tensor_model_parallel_world_size = lambda: 1
    monkeypatch.setattr(data_module.dist, "all_reduce", all_reduce)
    lengths = [4, 3, 5, 5, 11, 14, 12, 14, 14, 15, 6, 2]
    args = SimpleNamespace(
        global_batch_size=12,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=20,
        sft_packing_strategy=strategy,
        qkv_format="thd",
        sft_whole_pack=False,
        pad_multiplier=1,
        is_vl_model=False,
        uses_unsplit_forward=False,
        partial_rollout=False,
        balance_data=False,
        allgather_cp=False,
        enable_mtp_training=False,
        qwen38_sft_mok_packing=False,
        num_steps_per_rollout=None,
        use_dynamic_global_batch_size=False,
    )
    rollout = {"total_lengths": lengths, "tokens": [torch.zeros(n) for n in lengths]}
    iterators, counts = data_module.get_data_iterator(args, [], rollout)
    expected, dummy = data_module._get_seqlen_partitions_with_dummy_padding(lengths, 8, 20, packing_strategy=strategy)
    assert counts == [8]
    assert iterators[0].micro_batch_indices == expected
    assert iterators[0].dummy_micro_batch_offsets == dummy
    assert reductions == [[6 if strategy == "binpack" else 7]]
    if strategy == "binpack":
        assert expected[:6] == [[9, 11], [3, 5], [0, 7], [1, 8], [2, 6], [4, 10]]
        assert dummy == {6, 7}


@pytest.mark.parametrize("lengths,expected_dummy", [([12], {1}), ([2] * 5, set())])
def test_lpt_shards_share_one_step_despite_unequal_counts(data_module, monkeypatch, lengths, expected_dummy):
    data_module.mpu.get_context_parallel_world_size = lambda: 2
    data_module.mpu.get_tensor_model_parallel_world_size = lambda: 1
    data_module.mpu.get_data_parallel_world_size = lambda **kwargs: 2

    def all_reduce(counts, *, op, group):
        # CP padding rounds each short sequence to 4 tokens, so the five-row rank needs two packs.
        assert op == torch.distributed.ReduceOp.MAX
        counts.fill_(2)

    monkeypatch.setattr(data_module.dist, "all_reduce", all_reduce)
    args = SimpleNamespace(
        loss_type="sft",
        task_type="causal_lm",
        global_batch_size=6,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=6,
        sft_packing_strategy="balanced",
        qkv_format="thd",
        is_vl_model=True,
        partial_rollout=True,
        use_dynamic_global_batch_size=True,
        sft_dp_balance_strategy="lpt",
        balance_data=False,
        allgather_cp=False,
        qwen38_sft_mok_packing=False,
    )
    rollout = {"total_lengths": lengths, data_module.ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY: [len(lengths)]}
    iterators, counts = data_module.get_data_iterator(args, [], rollout)
    assert rollout[data_module.ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY] == [6]
    assert counts == [2]
    assert iterators[0].dummy_micro_batch_offsets == expected_dummy
    real = [part for i, part in enumerate(iterators[0].micro_batch_indices) if i not in expected_dummy]
    assert sorted(idx for part in real for idx in part) == list(range(len(lengths)))

    # Real peers must also use reduced global token counts when a rank pads.
    args.num_experts = 8

    def reduce_with_min_rows(bounds, *, op, group):
        assert op == torch.distributed.ReduceOp.MAX
        assert bounds.tolist() == [1 if len(lengths) == 1 else 2, -len(lengths)]
        bounds.copy_(torch.tensor([2, -1]))

    monkeypatch.setattr(data_module.dist, "all_reduce", reduce_with_min_rows)
    iterators, counts = data_module.get_data_iterator(args, [], rollout)
    assert counts == [2]
    assert iterators[0].dummy_micro_batch_offsets == expected_dummy
    first, last = (iterators[0].get_next(["total_lengths"]) for _ in range(2))
    assert "__lpt_dummy_peer__" not in first
    assert last.get("__is_dummy__", False) == bool(expected_dummy)
    assert last.get("__lpt_dummy_peer__", False) == (not expected_dummy)


def test_cp2_soft_pack_budget_keeps_full_context_singleton(data_module, monkeypatch):
    data_module.mpu.get_context_parallel_world_size = lambda: 2
    data_module.mpu.get_tensor_model_parallel_world_size = lambda: 1
    monkeypatch.setattr(data_module.dist, "all_reduce", lambda *a, **kw: None)
    args = SimpleNamespace(
        global_batch_size=4,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=16384,
        qwen38_sft_mok_packing=False,
        sft_packing_strategy="balanced",
        qkv_format="thd",
        dynamic_context_parallel=False,
        partial_rollout=False,
        balance_data=False,
        allgather_cp=False,
        enable_mtp_training=False,
        num_steps_per_rollout=None,
        use_dynamic_global_batch_size=False,
        is_vl_model=True,
    )
    lengths = [65536, 8193, 16383, 1]
    tokens = [torch.arange(n) for n in lengths]
    rollout = {"total_lengths": lengths, "tokens": tokens}
    iterators, counts = data_module.get_data_iterator(args, [], rollout)
    packs = iterators[0].micro_batch_indices
    assert counts == [2]
    assert [0] in packs
    assert sorted(i for pack in packs for i in pack) == [0, 1, 2, 3]
    for pack in packs:
        if pack != [0]:
            assert sum(((lengths[i] + 3) // 4) * 4 for i in pack) <= 32768
    assert rollout["total_lengths"] is lengths
    assert lengths == [65536, 8193, 16383, 1]
    assert rollout["tokens"] is tokens
    for row, n in zip(tokens, lengths, strict=True):
        assert torch.equal(row, torch.arange(n))
