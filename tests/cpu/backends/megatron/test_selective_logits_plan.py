# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

import pytest
import torch

from relax.backends.megatron.selective_logits import prepare_selective_logits, prepare_selective_logits_zigzag


def test_main_selection_preserves_weights_and_empty_rows():
    masks = [torch.tensor([0.0, 0.5, 0.0, 1.0]), torch.zeros(2)]
    batch = {"loss_masks": masks, "full_loss_masks": torch.cat(masks)[None]}
    prepare_selective_logits(batch, Namespace(enable_mtp_training=False))
    assert [n for n, _ in batch["selective_logit_rows"]] == [4, 2]
    assert batch["selective_logit_rows"][0][1].tolist() == [1, 3]
    assert batch["selective_logit_rows"][1][1].numel() == 0
    assert masks[0][1] == 0.5


def test_mtp_plan_respects_document_and_physical_padding():
    pytest.importorskip("megatron.core")
    from megatron.core.packed_seq_params import PackedSeqParams

    from relax.backends.megatron.data import move_tensors_to_device

    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=torch.tensor([0, 3, 7], dtype=torch.int32),
        cu_seqlens_q_padded=torch.tensor([0, 4, 10], dtype=torch.int32),
    )
    batch = {
        "loss_masks": [torch.tensor([0.0, 1.0, 1.0]), torch.tensor([1.0, 0.0, 1.0, 1.0])],
        "full_loss_masks": torch.tensor([[0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]]),
        "packed_seq_params": packed,
    }
    prepare_selective_logits(batch, Namespace(enable_mtp_training=True, mtp_num_layers=2))
    assert [x.tolist() for x in packed.relax_sft_selective_mtp_rows] == [[0, 1, 5, 6], [0, 4, 5]]
    mapped = move_tensors_to_device(batch, torch.device("cpu"))["packed_seq_params"]
    assert mapped is not packed
    assert mapped.relax_sft_selective_full_rows == 10
    assert [x.tolist() for x in mapped.relax_sft_selective_mtp_rows] == [[0, 1, 5, 6], [0, 4, 5]]


@pytest.mark.parametrize("quad", [False, True])
@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("bridge", [False, True])
@pytest.mark.parametrize("packed_on_cpu", [False, True])
def test_zigzag_selection_keeps_supervision_across_rank_boundaries(rank, bridge, packed_on_cpu, quad, monkeypatch):
    monkeypatch.setenv("RELAX_QWEN38_CP_QUAD_ZIGZAG", str(int(quad)))
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.multi_token_prediction import roll_tensor

    from relax.backends.megatron.loss import get_responses

    cp_size = 4
    widths = [24, 16] if bridge else [16, 8]
    offsets = [0, widths[0], sum(widths)]
    if not bridge:
        offsets.append(offsets[-1] + 8)
    boundaries = torch.tensor(offsets, dtype=torch.int32)
    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=boundaries, cu_seqlens_q_padded=boundaries)
    packed.qsa_select_offsets_cpu = tuple(offsets)
    masks = [torch.tensor([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1]), torch.tensor([1, 0, 1])]
    aligned = torch.tensor([0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0])
    batch = {
        "total_lengths": [11, 7],
        "response_lengths": [11, 3],
        "loss_masks": [aligned, masks[1]],
        "selective_loss_masks_cpu": masks,
        "packed_seq_params": object() if bridge else packed,
    }
    if bridge:
        batch.update(vlm_packed_seq_params=packed, padded_total_lengths=widths)
    args = Namespace(
        qwen38_sft_mok_packing=False,
        sft_async_prepack=False,
        sft_train_data_prefetch=False,
        sft_logits_chunk_size=1024,
        enable_mtp_training=True,
        mtp_num_layers=2,
        qkv_format="thd",
        sft_chunked_logits=True,
        allgather_cp=False,
        advantage_estimator=None,
    )
    prepare_selective_logits_zigzag(batch, args, cp_size, rank, packed_on_cpu=packed_on_cpu)

    # Dense reference: roll packed masks before taking the mirrored chunks,
    # including a native padding-only segment when present.
    def local_view(full):
        local_parts = []
        for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
            # These short documents fit at most three mirrored CP groups, one per nonempty quarter.
            parts = full[start:stop].split(2 * cp_size) if quad else (full[start:stop],)
            for part in parts:
                chunks = part.chunk(2 * cp_size)
                local_parts.extend((chunks[rank], chunks[-rank - 1]))
        return torch.cat(local_parts)

    dense_masks = torch.zeros(offsets[-1])
    dense_masks[:11] = aligned
    dense_masks[widths[0] + 3 : widths[0] + 6] = masks[1]
    dense_roll = dense_masks[None]
    for rows in packed.relax_sft_selective_mtp_rows:
        [dense_roll] = roll_tensor([dense_roll], shifts=-1, dims=-1, cp_group=None, packed_seq_params=packed)
        torch.testing.assert_close(rows, local_view(dense_roll[0]).nonzero(as_tuple=True)[0])
    assert packed.relax_sft_selective_full_rows == offsets[-1] // cp_size

    # Global predictor indices in the hidden states let us check the targets
    # as well as the masks selected by the CP loss path.
    hidden = local_view(torch.arange(offsets[-1], dtype=torch.float32))[None, :, None]
    tokens = [torch.arange(100, 111), torch.arange(200, 207)]
    responses = get_responses(
        hidden,
        args=args,
        unconcat_tokens=tokens,
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        padded_total_lengths=batch.get("padded_total_lengths"),
        apply_temperature=False,
        dynamic_cp_size=cp_size,
        dynamic_cp_rank=rank,
    )
    for start, document, (hidden_rows, target), (size, rows) in zip(
        offsets, tokens, responses, batch["selective_logit_rows"], strict=False
    ):
        assert size == target.numel()
        predictors = hidden_rows[:, 0].long()
        torch.testing.assert_close(rows, dense_masks[predictors].nonzero(as_tuple=True)[0])
        torch.testing.assert_close(target[rows], document[predictors[rows] - start + 1])


@pytest.mark.parametrize(
    "has_image,select_mm,allgather_cp",
    [(False, False, False), (False, False, True), (True, False, False), (True, True, False), (True, True, True)],
)
def test_zigzag_batch_with_multimodal_slots(monkeypatch, has_image, select_mm, allgather_cp):
    from relax.backends.megatron import data

    args = Namespace(
        loss_type="sft",
        sft_chunked_logits=True,
        enable_mtp_training=True,
        mtp_num_layers=1,
        qwen38_sft_mok_packing=False,
    )
    monkeypatch.setenv("RELAX_SFT_SELECTIVE_LOGITS", "1")
    monkeypatch.setenv("RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS", str(int(select_mm)))
    monkeypatch.setenv("RELAX_QWEN38_CP_QUAD_ZIGZAG", "0")
    monkeypatch.setattr(data, "get_args", lambda: args)
    monkeypatch.setattr(data.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(data.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(data.mpu, "is_pipeline_last_stage", lambda: False)
    image = {"pixel_values": torch.zeros(1, 3, 4, 4)} if has_image else None
    rollout = {
        "tokens": [torch.arange(9), torch.arange(7)],
        "loss_masks": [torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 1]), torch.zeros(7)],
        "total_lengths": [9, 7],
        "response_lengths": [9, 7],
        "multimodal_train_inputs": [image, None],
    }
    batch = data.get_batch(
        data.DataIterator(rollout, micro_batch_size=2),
        tuple(rollout),
        pad_multiplier=8,
        is_vl_model=True,
        allgather_cp=allgather_cp,
    )
    packed = batch["vlm_packed_seq_params"]
    if has_image and not select_mm:
        assert "selective_logit_rows" not in batch
        assert not hasattr(packed, "relax_sft_selective_mtp_rows")
        return

    # CP rank 0 owns predictors 0..2 of the first document. Target 3 is
    # across the shard boundary, and target 8 belongs to the other rank.
    assert [rows.tolist() for _, rows in batch["selective_logit_rows"]] == [[2], []]
    assert packed.relax_sft_selective_full_rows == (12 + 8) // 2
    assert packed.relax_sft_selective_mtp_rows[0].tolist() == [1]


@pytest.mark.parametrize("allgather_cp", [False, True])
@pytest.mark.parametrize(
    "case", ["packed", "response", "dummy", "repeated_dummy", "vl_text_only", "vl_with_images", "vl_images_opt_out"]
)
def test_ordinary_pp_iterator_preserves_selection_plans(monkeypatch, allgather_cp, case):
    """Exercise ingestion -> ordinary DataIterator -> get_batch without async
    prepack.

    Device transfer is mocked to CPU; rebuild the normal GPU-batch plan from
    its retained CPU masks and compare with the full packed-mask reference. The
    microbatch deliberately reorders samples and has odd document lengths/tail
    padding, which exposes off-by-one and global-roll mistakes.
    """
    from copy import copy

    from megatron.core.transformer.multi_token_prediction import roll_tensor

    from relax.backends.megatron import data
    from relax.utils.data import stream_dataloader

    monkeypatch.setenv("RELAX_SFT_SELECTIVE_LOGITS", "1")
    monkeypatch.setenv("RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS", "1" if case == "vl_with_images" else "0")
    args = Namespace(
        qwen38_sft_mok_packing=False,
        sft_async_prepack=False,
        sft_train_data_prefetch=False,
        sft_logits_chunk_size=1024,
        loss_type="sft",
        task_type="causal_lm",
        qkv_format="thd",
        sft_chunked_logits=True,
        enable_mtp_training=True,
        mtp_num_layers=2,
        allgather_cp=allgather_cp,
        pipeline_model_parallel_size=8 if case in ("vl_with_images", "vl_images_opt_out") else 4,
        is_vl_model=case.startswith("vl_"),
        use_opd=False,
        train_backend="megatron",
        use_rollout_indexer_replay=False,
        opd_fkl_entropy_gate=False,
    )
    monkeypatch.setattr(data, "get_args", lambda: args)
    monkeypatch.setattr(data.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(data.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(data.mpu, "is_pipeline_last_stage", lambda: True)
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(stream_dataloader.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    response_lengths = [3, 5] if case != "response" else [2, 3]
    masks = [[0, 1, 1], [1, 0, 1, 1, 1]] if case != "response" else [[1, 1], [0, 1, 1]]
    if case == "dummy":
        masks = [[0] * len(mask) for mask in masks]
    rollout = {
        "tokens": [[1, 2, 3], [4, 5, 6, 7, 8]],
        "loss_masks": masks,
        "total_lengths": [3, 5],
        "response_lengths": response_lengths,
    }
    keys = ["tokens", "loss_masks", "total_lengths", "response_lengths"]
    if case in ("vl_with_images", "vl_images_opt_out"):
        rollout["multimodal_train_inputs"] = [{"pixel_values": torch.zeros((1, 3, 4, 4))}, None]
        keys.append("multimodal_train_inputs")
    elif case == "vl_text_only":
        # Text-only VLM batches retain empty multimodal slots after ingestion.
        rollout["multimodal_train_inputs"] = [None, {}]
        keys.append("multimodal_train_inputs")
    stream_dataloader.post_process_rollout_data(args, rollout)
    assert "selective_loss_masks_cpu" in rollout
    assert all(mask.device.type == "cpu" for mask in rollout["selective_loss_masks_cpu"])
    iterator = data.DataIterator(
        rollout,
        micro_batch_indices=[[1, 0]],
        dummy_micro_batch_offsets={0} if case in ("dummy", "repeated_dummy") else None,
    )
    # get_batch must request the optional CPU field itself, as current callers do
    # not include the feature's metadata key in their standard field list.
    seen = []
    get_next = iterator.get_next

    def capture_next(keys):
        selected = get_next(keys)
        seen.extend(selected["selective_loss_masks_cpu"])
        return selected

    monkeypatch.setattr(iterator, "get_next", capture_next)
    batch = data.get_batch(
        iterator,
        keys,
        pad_multiplier=8,
        allgather_cp=allgather_cp,
        is_vl_model=args.is_vl_model,
    )
    assert "selective_loss_masks_cpu" not in batch  # Do not copy original CPU masks to GPU.
    assert batch["total_lengths"] == [5, 3]
    assert torch.equal(seen[0], rollout["selective_loss_masks_cpu"][1])
    assert batch["tokens"].shape == (1, 16)
    assert "unsplit_tokens" not in batch
    assert "vlm_packed_seq_params" not in batch
    assert batch.get("__is_dummy__", False) == (case in ("dummy", "repeated_dummy"))
    if case == "vl_images_opt_out":
        assert "selective_logit_rows" not in batch
        assert not hasattr(batch["packed_seq_params"], "relax_sft_selective_mtp_rows")
        return

    expected_main = [(mask.numel(), mask.nonzero().flatten()) for mask in batch["loss_masks"]]
    packed = batch["packed_seq_params"]
    expected_mtp = []
    full_mask = batch["full_loss_masks"]
    for _ in range(2):
        [full_mask] = roll_tensor([full_mask], cp_group=None, packed_seq_params=packed)
        expected_mtp.append(full_mask[0].nonzero().flatten())

    # Rebuild the same plan from the CPU masks retained during device packing.
    rebuilt = dict(batch, selective_loss_masks_cpu=seen)
    rebuilt["packed_seq_params"] = copy(packed)
    rebuilt.pop("selective_logit_rows")
    del rebuilt["packed_seq_params"].relax_sft_selective_mtp_rows
    prepare_selective_logits(rebuilt, args, packed_on_cpu=False)
    for planned_batch in (batch, rebuilt):
        for (actual_length, actual_rows), (length, rows) in zip(
            planned_batch["selective_logit_rows"], expected_main, strict=True
        ):
            assert actual_length == length
            torch.testing.assert_close(actual_rows, rows)
        metadata = planned_batch["packed_seq_params"]
        assert metadata.relax_sft_selective_full_rows == 16
        for actual, expected in zip(metadata.relax_sft_selective_mtp_rows, expected_mtp, strict=True):
            torch.testing.assert_close(actual, expected)
        if case != "dummy":
            assert 0 < sum(rows.numel() for _, rows in planned_batch["selective_logit_rows"]) < 8
            assert 0 < metadata.relax_sft_selective_mtp_rows[0].numel() < 16
        else:
            assert all(rows.numel() == 0 for _, rows in planned_batch["selective_logit_rows"])
            assert all(rows.numel() == 0 for rows in metadata.relax_sft_selective_mtp_rows)


def test_contiguous_selection_tracks_predictors_across_cp_and_document_boundaries(monkeypatch):
    from relax.backends.megatron import data
    from relax.backends.megatron.loss import get_responses
    from relax.backends.megatron.selective_logits import prepare_selective_logits_contiguous

    args = Namespace(
        loss_type="sft",
        qkv_format="thd",
        sft_chunked_logits=True,
        enable_mtp_training=False,
        allgather_cp=True,
        cp_partition_mode="contiguous",
        advantage_estimator=None,
        multimodal_input_packer_path="relax.models.deepseekv41.thd.images.pack_image_inputs",
    )
    monkeypatch.setenv("RELAX_SFT_SELECTIVE_LOGITS", "1")
    monkeypatch.setenv("RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS", "1")
    monkeypatch.setattr(data, "get_args", lambda: args)
    monkeypatch.setattr(data.mpu, "get_context_parallel_world_size", lambda: 4)
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(data.mpu, "is_pipeline_first_stage", lambda: False)
    monkeypatch.setattr(data.mpu, "is_pipeline_last_stage", lambda: True)
    image = {"image_grid_hws": torch.tensor([[1, 1]]), "image_spans": torch.tensor([[0, 4]])}
    rollout = {
        "tokens": [torch.arange(10, 16), torch.arange(20, 24), torch.arange(30, 34)],
        "total_lengths": [6, 4, 4],
        "response_lengths": [6, 4, 2],
        "loss_masks": [torch.tensor([0, 0, 0, 0, 0.5, 0]), torch.tensor([1, 1, 0, 1]), torch.tensor([1, 0])],
        "multimodal_train_inputs": [image, None, None],
    }
    # Hand-counted (global predictor, target) pairs. Row 3 predicts across
    # a CP cut, row 5 must not predict the next document's BOS even with
    # mask[0]=1, and rank 3 owns only a masked target and tail padding.
    expected = [[(3, 14)], [(6, 21)], [(8, 23), (11, 32)], []]
    for rank, pairs in enumerate(expected):
        monkeypatch.setattr(data.mpu, "get_context_parallel_rank", lambda rank=rank: rank)
        batch = data.get_batch(
            data.DataIterator(rollout, micro_batch_size=3), tuple(rollout), pad_multiplier=4, allgather_cp=True
        )
        # Device packing retains the original response masks on the CPU.
        rebuilt = dict(batch)
        rebuilt.pop("selective_logit_rows")
        prepare_selective_logits_contiguous(rebuilt, rank, rollout["loss_masks"])
        hidden = torch.arange(16, dtype=torch.float32).chunk(4)[rank][None, :, None]
        responses = list(
            get_responses(
                hidden,
                args=args,
                unconcat_tokens=rollout["tokens"],
                total_lengths=rollout["total_lengths"],
                response_lengths=rollout["response_lengths"],
                apply_temperature=False,
            )
        )
        for plan in (batch, rebuilt):
            selected = []
            for (rows, targets), (size, indices) in zip(responses, plan["selective_logit_rows"], strict=True):
                assert size == targets.numel()
                selected.extend(zip(rows[indices, 0].long().tolist(), targets[indices].tolist(), strict=True))
            assert selected == pairs
