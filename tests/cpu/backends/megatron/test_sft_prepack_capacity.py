# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the CPU planning used for background packing and DP repacking."""

from types import SimpleNamespace

import pytest
import torch

from tests.cpu.backends.megatron.test_data_vpp import _load_data_module


@pytest.fixture
def partitioning(monkeypatch):
    module = _load_data_module(monkeypatch)
    module.mpu.get_tensor_model_parallel_world_size = lambda: 2
    module.mpu.get_context_parallel_world_size = lambda: 1
    return module


@pytest.mark.parametrize("strategy", ["balanced", "binpack"])
def test_lpt_prepack_pads_a_single_row_rank(partitioning, strategy):
    args = SimpleNamespace(max_tokens_per_gpu=16, allgather_cp=False, sft_packing_strategy=strategy)
    assert partitioning.plan_sft_prepack(args, [15]) == ([[0]], set())
    groups, dummy = partitioning.plan_sft_prepack(args, [15], 3)
    assert groups == [[0], [0], [0]]
    assert dummy == {1, 2}


@pytest.mark.parametrize("repack", [False, True])
@pytest.mark.parametrize("allgather_cp", [False, True])
def test_prepack_partitions_respect_token_capacity(partitioning, repack, allgather_cp):
    # The original KK-only partition produces [11, 10, 9, 9, 9] with K=5.
    lengths = [3, 9, 7, 6, 2, 5, 2, 5, 9]
    args = SimpleNamespace(
        max_tokens_per_gpu=10, allgather_cp=allgather_cp, data_pad_size_multiplier=2, sft_packing_strategy="balanced"
    )
    capacity = 8 if allgather_cp else 10
    local_k = partitioning.get_minimum_num_micro_batch_size(lengths, capacity)
    partitions, dummy = partitioning.plan_sft_prepack(args, lengths, local_k + 1 if repack else None)
    assert not dummy
    assert len(partitions) == local_k + int(repack)
    assert sorted(index for partition in partitions for index in partition) == list(range(len(lengths)))
    assert all(
        sum(lengths[index] for index in partition) <= capacity or len(partition) == 1 for partition in partitions
    )
    if allgather_cp:
        # An indivisible oversized sample must remain alone.
        assert all(
            len(partition) == 1 for partition in partitions if any(lengths[index] > capacity for index in partition)
        )


def test_allgather_capacity_rejects_budget_smaller_than_padding(partitioning):
    args = SimpleNamespace(allgather_cp=True, data_pad_size_multiplier=8)
    with pytest.raises(ValueError, match="padding must fit"):
        partitioning._get_micro_batch_token_capacity(args, 10, 1)


@pytest.mark.parametrize("strategy", ["balanced", "binpack"])
def test_lpt_moe_splits_real_rows_before_padding(partitioning, strategy):
    args = SimpleNamespace(
        max_tokens_per_gpu=16,
        allgather_cp=False,
        sft_packing_strategy=strategy,
        sft_dp_balance_strategy="lpt",
        num_experts=8,
    )
    groups, dummy = partitioning.plan_sft_prepack(args, [10, 3, 2], 2)
    assert not dummy and len(groups) == 2 and all(groups)
    assert sorted(i for group in groups for i in group) == [0, 1, 2]
    groups, dummy = partitioning.plan_sft_prepack(args, [15], 2)
    assert len(groups) == 2 and dummy == {1}


@pytest.mark.parametrize("cp", [1, 2])
def test_lpt_dummy_replaces_long_multimodal_payload_before_packing(partitioning, monkeypatch, cp):
    d = partitioning
    args = SimpleNamespace(
        sft_dp_balance_strategy="lpt",
        loss_type="sft",
        qwen38_sft_mok_packing=False,
        enable_mtp_training=True,
        sft_chunked_logits=False,
        is_vl_model=cp > 1,
    )
    monkeypatch.setattr(d, "get_args", lambda: args)
    monkeypatch.setattr(d, "PackedSeqParams", SimpleNamespace)
    d.mpu.get_context_parallel_world_size = lambda: cp
    d.mpu.get_context_parallel_rank = lambda: 0
    original = torch.arange(254 * 1024)
    raw = dict(
        tokens=[original],
        total_lengths=[len(original)],
        response_lengths=[len(original)],
        loss_masks=[torch.ones_like(original)],
        dataset_ids=[7],
        multimodal_train_inputs=[{"pixel_values": torch.ones(2, 3)}],
    )
    if cp == 1:
        iterator = iter([({**raw, "__is_dummy__": True}, None)])
    else:
        iterator = d.DataIterator(raw, micro_batch_indices=[[0]], dummy_micro_batch_offsets={0})
    packed = d.get_batch(iterator, list(raw), pad_multiplier=4, is_vl_model=cp > 1, pack_device=torch.device("cpu"))
    assert packed["total_lengths"] == packed["response_lengths"] == [2]
    assert packed["dataset_ids"] == [7]
    assert packed["tokens"].shape == (1, 8)
    assert not packed["tokens"].any() and not packed["full_loss_masks"].any()
    assert not packed.get("multimodal_train_inputs")
    assert packed["packed_seq_params"].relax_moe_dummy
    if cp > 1:
        assert packed["vlm_packed_seq_params"].relax_moe_dummy
        assert not packed["unsplit_mtp_loss_mask"].any()
    assert raw["total_lengths"] == [254 * 1024] and original[-1] == 254 * 1024 - 1
