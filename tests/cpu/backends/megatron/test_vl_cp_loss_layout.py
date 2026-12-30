# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bridge's per-document zigzag output must retain next-token loss
alignment."""

from argparse import Namespace
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from relax.backends.megatron import cp_utils, data
from relax.backends.megatron import loss as loss_module
from relax.backends.megatron.selective_logits import prepare_selective_logits_zigzag
from relax.engine.sft.eval.ppl import compute_sft_eval_step
from relax.utils.sft_utils import align_loss_mask_for_sft


def _local_hidden(hidden, lengths, padded, cp_size, rank):
    if cp_size == 1:
        return hidden.unsqueeze(0)
    result = []
    for values, physical in zip(hidden.split(lengths), padded, strict=True):
        values = F.pad(values, (0, 0, 0, physical - len(values)))
        chunks = values.chunk(2 * cp_size)
        result.extend((chunks[rank], chunks[2 * cp_size - rank - 1]))
    return torch.cat(result).unsqueeze(0)


@pytest.mark.parametrize(
    "cp_size,chunked,recompute,selective",
    [(cp, c, r, False) for cp in (1, 2, 4, 8) for c, r in [(False, False), (True, False), (True, True)]]
    + [(4, True, False, True), (4, True, True, True)],
)
@pytest.mark.parametrize("dynamic", [False, True])
def test_vl_cp_sft_loss_gradients_and_eval_match_unpartitioned(
    monkeypatch, cp_size, chunked, recompute, selective, dynamic
):
    """Include padding, empty supervision, a one-token document and span
    ends."""
    monkeypatch.setattr(loss_module.mpu, "get_context_parallel_world_size", lambda: cp_size)
    monkeypatch.setattr(loss_module.mpu, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(loss_module, "validate_opd_topk_gather", lambda *_: None)
    monkeypatch.setenv("RELAX_SELECTIVE_LOGITS", str(int(selective)))
    monkeypatch.setenv("RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS", str(int(selective)))

    def fail_redistribution(*_, **__):
        raise AssertionError("Bridge output is already zigzag; no contiguous redistribution is valid")

    monkeypatch.setattr(loss_module, "_allgather_cp_redistribute", fail_redistribution)

    def log_probs(logits, tokens, *_, **__):
        return -F.cross_entropy(logits, tokens, reduction="none").unsqueeze(-1), None

    monkeypatch.setattr(loss_module, "calculate_log_probs_and_entropy", log_probs)
    torch.manual_seed(17)
    lengths = [7, 10, 1]
    padded = [((length + 4 * cp_size - 1) // (4 * cp_size)) * (4 * cp_size) for length in lengths]
    tokens = [torch.randint(0, 19, (length,)) for length in lengths]
    masks = [torch.tensor([0, 0, 1, 1, 0, 1, 1]), torch.zeros(10, dtype=torch.long), torch.zeros(1)]
    aligned = [align_loss_mask_for_sft(mask) for mask in masks]
    hidden = torch.randn(sum(lengths), 5, requires_grad=True)
    weight = torch.randn(19, 5, requires_grad=True)
    ref = sum(
        (F.cross_entropy((values[:-1] @ weight.T), labels[1:], reduction="none") * mask[1:]).sum()
        for values, labels, mask in zip(hidden.split(lengths), tokens, masks, strict=True)
    )
    expected_grads = torch.autograd.grad(ref, (hidden, weight), retain_graph=True)
    args = Namespace(
        opd_norm_mode="tail",
        opd_log_prob_min_clamp=None,
        opd_loss_coef=0.0,
        opd_kl_coef=1.0,
        opd_fkl_entropy_threshold=0.8,
        opd_teacher_key=None,
        opd_log_prob_top_k=0,
        recompute_loss_function_use_reentrant=True,
        qkv_format="thd",
        loss_type="sft",
        advantage_estimator=None,
        allgather_cp=True,
        rollout_temperature=1.0,
        sft_chunked_logits=chunked,
        enable_mtp_training=False,
        recompute_loss_function=recompute,
        log_probs_chunk_size=3,
    )
    actual = hidden.sum() * 0
    eval_loss, eval_count = 0.0, 0
    for rank in range(cp_size):
        monkeypatch.setattr(loss_module.mpu, "get_context_parallel_rank", lambda r=rank: r)
        metadata = dict(
            total_lengths=lengths,
            response_lengths=lengths,
            loss_masks=aligned,
            padded_total_lengths=padded if cp_size > 1 else None,
            dynamic_cp_size=cp_size if dynamic else None,
            dynamic_cp_rank=rank if dynamic else None,
        )
        batch = dict(unconcat_tokens=tokens, cp_output_is_zigzag=cp_size > 1, **metadata)
        reducer = cp_utils.get_sum_of_sample_mean(**metadata, calculate_per_token_loss=True)
        local_hidden = _local_hidden(hidden, lengths, padded, cp_size, rank)
        local_logits = local_hidden @ weight.T
        if cp_size > 1:
            response_source = local_hidden if chunked else local_logits
            response_chunks = loss_module.get_responses(
                response_source,
                args=args,
                unconcat_tokens=tokens,
                total_lengths=lengths,
                response_lengths=lengths,
                padded_total_lengths=padded,
                cp_output_is_zigzag=True,
                dynamic_cp_size=cp_size if dynamic else None,
                dynamic_cp_rank=rank if dynamic else None,
            )
            for response_rows, _ in response_chunks:
                if response_rows.numel():
                    assert response_rows.untyped_storage().data_ptr() == response_source.untyped_storage().data_ptr()
        _, result = compute_sft_eval_step(local_logits, args=args, **batch)
        eval_loss += result["sum_neg_log_prob"][0].item()
        eval_count += result["num_tokens"][0].item()
        if chunked:
            projected_rows = []

            def project(h):
                projected_rows.append(h.size(0))
                return h @ weight.T, None

            if selective:
                prepare_selective_logits_zigzag(batch, args, cp_size, rank, packed_on_cpu=True)
            value, _ = loss_module.sft_loss_function_chunked(
                args, batch, local_hidden, reducer, lm_head_forward=project
            )
            if selective:
                rows = batch["selective_logit_rows"]
                assert sum(projected_rows) == sum(max(1, idx.numel()) for full, idx in rows if full)
        else:
            value, _ = loss_module.sft_loss_function(args, batch, local_logits, reducer)
        actual = actual + value
    if recompute:
        actual.backward()
        actual_grads = (hidden.grad, weight.grad)
    else:
        actual_grads = torch.autograd.grad(actual, (hidden, weight))
    torch.testing.assert_close(actual, ref)
    for got, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, expected)
    assert eval_loss == pytest.approx(ref.item(), rel=1e-6)
    assert eval_count == sum(mask[1:].sum().item() for mask in masks)


@pytest.mark.parametrize("mxfp8", [False, True], ids=["standard-head", "mxfp8-head"])
def test_cp_chunked_sft_projects_only_supported_row_shapes(monkeypatch, mxfp8):
    from relax.backends.megatron.model import _bypass_output_layer

    base = torch.nn.Module
    if mxfp8:
        te = pytest.importorskip("megatron.core.extensions.transformer_engine")
        if not hasattr(te, "TELMHeadColumnParallelLinear"):
            pytest.skip("Megatron does not provide an MXFP8 output head")
        base = te.TELMHeadColumnParallelLinear

    class Head(base):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.weight = torch.nn.Parameter(torch.randn(19, 5))
            self.sequence_parallel = False
            self.tp_group = object()
            self.rows = []

        def forward(self, hidden, weight=None, runtime_gather_output=None):
            self.rows.append(hidden.size(0))
            if mxfp8:
                assert hidden.size(0) % 8 == 0
            return F.linear(hidden, self.weight), None

    monkeypatch.setenv("RELAX_SELECTIVE_LOGITS", "1")
    monkeypatch.setattr(loss_module.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(loss_module.mpu, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(loss_module, "validate_opd_topk_gather", lambda *_: None)
    monkeypatch.setattr(
        loss_module,
        "calculate_log_probs_and_entropy",
        lambda logits, tokens, *_, **__: (-F.cross_entropy(logits, tokens, reduction="none").unsqueeze(-1), None),
    )
    torch.manual_seed(17)
    # Rank 0 owns positions 0:32 and padding. Predictor row 0 has no
    # supervision, so compaction would send 31 rows to the aligned head.
    tokens = torch.arange(97) % 19
    mask = torch.ones(97)
    mask[[0, 96]] = 0
    hidden = torch.randn(97, 5, requires_grad=True)
    model = torch.nn.Module()
    model.output_layer = head = Head()
    args = Namespace(
        opd_norm_mode="tail",
        opd_log_prob_min_clamp=None,
        opd_loss_coef=0.0,
        opd_kl_coef=1.0,
        opd_fkl_entropy_threshold=0.8,
        opd_teacher_key=None,
        opd_log_prob_top_k=0,
        qkv_format="thd",
        loss_type="sft",
        advantage_estimator=None,
        allgather_cp=False,
        rollout_temperature=1.0,
        sft_chunked_logits=True,
        recompute_loss_function=False,
        log_probs_chunk_size=64,
        enable_mtp_training=False,
    )
    ref = F.cross_entropy(F.linear(hidden[1:96], head.weight), tokens[2:], reduction="sum")
    expected_grads = torch.autograd.grad(ref, (hidden, head.weight))
    actual = 0
    for rank in range(2):
        monkeypatch.setattr(loss_module.mpu, "get_context_parallel_rank", lambda r=rank: r)
        metadata = dict(total_lengths=[97], response_lengths=[97], loss_masks=[mask], padded_total_lengths=[128])
        batch = dict(
            unconcat_tokens=[tokens], packed_seq_params=Namespace(qsa_select_offsets_cpu=(0, 128)), **metadata
        )
        prepare_selective_logits_zigzag(batch, args, 2, rank, packed_on_cpu=True)
        reducer = cp_utils.get_sum_of_sample_mean(**metadata, calculate_per_token_loss=True)
        with _bypass_output_layer(model) as lm_head_forward:
            local_hidden, _ = head(_local_hidden(hidden, [97], [128], 2, rank))
            local_loss, _ = loss_module.sft_loss_function_chunked(
                args, batch, local_hidden, reducer, lm_head_forward=lm_head_forward
            )
        actual = actual + local_loss

    assert head.rows == [32 if mxfp8 else 31, 64]
    torch.testing.assert_close(actual, ref)
    for got, expected in zip(torch.autograd.grad(actual, (hidden, head.weight)), expected_grads, strict=True):
        torch.testing.assert_close(got, expected)


def test_contiguous_allgather_layout_is_preserved_without_bridge_metadata(monkeypatch):
    monkeypatch.setattr(loss_module.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(loss_module.mpu, "get_context_parallel_rank", lambda: 1)
    args = Namespace(
        opd_norm_mode="tail",
        opd_log_prob_min_clamp=None,
        opd_loss_coef=0.0,
        opd_kl_coef=1.0,
        opd_fkl_entropy_threshold=0.8,
        opd_teacher_key=None,
        opd_log_prob_top_k=0,
        recompute_loss_function_use_reentrant=True,
        qkv_format="thd",
        loss_type="sft",
        advantage_estimator=None,
        allgather_cp=True,
        rollout_temperature=1.0,
        sft_chunked_logits=False,
    )
    chunks = list(
        loss_module.get_responses(
            torch.arange(8, 16, dtype=torch.float32).reshape(1, 8, 1),
            args=args,
            unconcat_tokens=[torch.arange(8), torch.arange(8, 16)],
            total_lengths=[8, 8],
            response_lengths=[4, 4],
        )
    )
    assert chunks[0][0].numel() == 0
    assert chunks[1][0].flatten().tolist() == [11, 12, 13, 14]
    assert chunks[1][1].tolist() == [12, 13, 14, 15]


def test_global_thd_fp8_attention_matches_rollout_response_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    from relax.utils.data import stream_dataloader

    args = Namespace(
        train_backend="megatron",
        qkv_format="thd",
        loss_type="policy_loss",
        advantage_estimator="grpo",
        rollout_temperature=1.0,
        allgather_cp=False,
        global_packed_thd_cp=True,
        uses_unsplit_forward=True,
        fp8_target_modules=["attention"],
        qwen38_sft_mok_packing=False,
        use_opd=False,
        use_rollout_indexer_replay=False,
    )
    monkeypatch.setattr(data, "get_args", lambda: args)
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(data.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(stream_dataloader.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))

    # With 48 physical rows, rank 1 owns [12, 36), including every predictor in [28, 36).
    for rank in range(2):
        monkeypatch.setattr(data.mpu, "get_context_parallel_rank", lambda r=rank: r)
        batch = {
            "tokens": [torch.arange(37), torch.arange(100, 137)],
            "total_lengths": [37, 37],
            "response_lengths": [8, 8],
            "loss_masks": [[1] * 8, [1] * 8],
            "rollout_log_probs": [list(range(-28, -36, -1)), list(range(-128, -136, -1))],
        }
        stream_dataloader.post_process_rollout_data(args, batch)
        packed = data.get_batch(iter([(batch, None)]), list(batch))
        responses = loss_module.get_responses(
            packed["tokens"].float().unsqueeze(-1),
            args=args,
            unconcat_tokens=packed["unconcat_tokens"],
            total_lengths=packed["total_lengths"],
            response_lengths=packed["response_lengths"],
            padded_total_lengths=packed["padded_total_lengths"],
            cp_output_is_zigzag=packed["cp_output_is_zigzag"],
        )
        for i, ((predictors, labels), old) in enumerate(zip(responses, packed["rollout_log_probs"], strict=True)):
            torch.testing.assert_close(predictors.flatten(), -old)
            assert labels.tolist() == (list(range(100 * i + 29, 100 * i + 37)) if rank else [])


@pytest.mark.parametrize("cp_size,linear_cp_mode", [(1, "chunkwise"), (2, "headwise"), (4, "chunkwise")])
def test_glm_packed_batch_matches_unsplit_next_token_loss(monkeypatch, cp_size, linear_cp_mode):
    monkeypatch.setenv("RELAX_SELECTIVE_LOGITS", "1")
    args = Namespace(
        qkv_format="thd",
        loss_type="sft",
        allgather_cp=False,
        advantage_estimator="grpo",
        rollout_temperature=1.0,
        global_packed_thd_cp=True,
        qwen38_sft_mok_packing=False,
        enable_mtp_training=False,
        sft_chunked_logits=True,
        linear_cp_mode=linear_cp_mode,
        recompute_loss_function=False,
        log_probs_chunk_size=1024,
        opd_log_prob_top_k=0,
    )
    monkeypatch.setattr(data, "get_args", lambda: args)
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(data.mpu, "get_context_parallel_world_size", lambda: cp_size)
    documents = [torch.arange(1, 6), torch.arange(11, 28)]
    lengths = [doc.numel() for doc in documents]
    masks = [torch.tensor([0, 0, 1, 0, 1]), torch.zeros(17, dtype=torch.int)]
    expected = [(3, 2), (5, 4)]
    supervised = []
    if cp_size == 2:
        monkeypatch.setenv("RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS", "1")
        monkeypatch.setattr(loss_module.mpu, "get_tensor_model_parallel_group", lambda: None)
        monkeypatch.setattr(loss_module, "validate_opd_topk_gather", lambda *_: None)

        def log_probs(logits, tokens, *_, **__):
            return -F.cross_entropy(logits, tokens, reduction="none").unsqueeze(-1), None

        monkeypatch.setattr(loss_module, "calculate_log_probs_and_entropy", log_probs)
        weight = torch.linspace(-1, 1, 32).unsqueeze(1)
        chunked_loss = 0
    for rank in range(cp_size):
        monkeypatch.setattr(data.mpu, "get_context_parallel_rank", lambda r=rank: r)
        batch = dict(
            tokens=documents,
            total_lengths=lengths,
            response_lengths=lengths,
            loss_masks=masks,
            multimodal_train_inputs=[{"pixel_values": torch.ones(2, 3)}, None],
        )
        packed = data.get_batch(
            iter([(batch, None)]), list(batch), pad_multiplier=8, is_vl_model=True, pack_device=torch.device("cpu")
        )
        local_ids = packed["tokens"]
        if cp_size > 1:
            padded = packed["padded_total_lengths"]
            padded_documents = [F.pad(doc, (0, size - len(doc))) for doc, size in zip(documents, padded, strict=True)]
            assert packed["unsplit_tokens"].tolist() == [torch.cat(padded_documents).tolist()]
            for key in ("packed_seq_params", "vlm_packed_seq_params"):
                assert packed[key].cu_seqlens_q.tolist() == [0, padded[0], sum(padded)]
            if linear_cp_mode == "chunkwise":
                from megatron.core.context_parallel_layout.routes import get_thd_cp_partition_route

                route = get_thd_cp_partition_route(packed["vlm_packed_seq_params"], "zigzag", "contiguous")
                assert route is not None
                assert sum(route.zigzag_split_sizes) == local_ids.numel()
                assert sum(route.contiguous_split_sizes) == local_ids.numel()
            torch.testing.assert_close(
                local_ids.squeeze(0),
                _local_hidden(torch.cat(documents).unsqueeze(-1), lengths, padded, cp_size, rank).flatten(),
            )
        else:
            assert "unsplit_tokens" not in packed
        assert "unsplit_attention_mask" not in packed
        assert packed["multimodal_train_inputs"]["pixel_values"].shape == (2, 3)
        metadata = dict(
            total_lengths=lengths,
            response_lengths=lengths,
            padded_total_lengths=packed.get("padded_total_lengths"),
        )
        local_masks = cp_utils.get_cp_local_loss_masks(loss_masks=packed["loss_masks"], **metadata)
        responses = loss_module.get_responses(
            local_ids.float().unsqueeze(-1),
            args=args,
            unconcat_tokens=packed["unconcat_tokens"],
            cp_output_is_zigzag=packed.get("cp_output_is_zigzag", False),
            **metadata,
        )
        for (predictors, labels), mask in zip(responses, local_masks, strict=True):
            supervised.extend(
                zip(labels[mask.bool()].tolist(), predictors[mask.bool()].flatten().tolist(), strict=True)
            )
        assert packed["full_loss_masks"].sum() == sum(mask.sum() for mask in local_masks)
        if cp_size == 2:
            projected_rows = []

            def project(hidden):
                projected_rows.extend(hidden.flatten().tolist())
                return hidden @ weight.T, None

            reducer = cp_utils.get_sum_of_sample_mean(
                loss_masks=packed["loss_masks"], qkv_format=args.qkv_format, calculate_per_token_loss=True, **metadata
            )
            value, _ = loss_module.sft_loss_function_chunked(
                args, packed, local_ids.float().unsqueeze(-1), reducer, lm_head_forward=project
            )
            chunked_loss = chunked_loss + value
            # Each rank owns one supervised predictor from the first document
            # and projects one dummy row for the unsupervised second document.
            assert len(projected_rows) == 2
            assert projected_rows[0] == expected[rank][1]
    assert sorted(supervised) == expected
    if cp_size == 2:
        targets, predictors = zip(*expected, strict=True)
        reference = F.cross_entropy(
            torch.tensor(predictors).float().unsqueeze(1) @ weight.T, torch.tensor(targets), reduction="sum"
        )
        torch.testing.assert_close(chunked_loss, reference)


def test_glm_cp_vision_matches_full_insertion_and_gradients():
    try:
        from megatron.bridge.models.glm5next.glm53flash_bridge import GLM53FlashModel
        from transformers.models.glm5_next.modeling_glm5_next import Glm5NextModel
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"Requires the pinned GLM Bridge runtime: {exc}")

    class Vision(torch.nn.Module):
        dtype = torch.float32

        def forward(self, pixels, grid_thw):
            return SimpleNamespace(pooler_output=pixels * 2)

    model = GLM53FlashModel.__new__(GLM53FlashModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(image_token_id=28, video_start_token_id=29, video_end_token_id=30)
    model.get_placeholder_mask = MethodType(Glm5NextModel.get_placeholder_mask, model)
    model.visual = Vision()
    model.get_image_features = lambda pixels, grid: SimpleNamespace(pooler_output=(pixels * 2,))
    model.get_video_features = lambda pixels, grid: SimpleNamespace(pooler_output=(pixels * 3,))

    # GLM uses the same placeholder ID in both modalities. The image straddles
    # two zigzag shards and the video is entirely on rank 1.
    tokens = torch.tensor([[1, 2, 3, 28, 28, 28, 29, 28, 28, 30, 4, 5, 6, 0, 0, 0]])
    embeds = torch.randn(1, 16, 5, requires_grad=True)
    images = torch.randn(3, 5, requires_grad=True)
    video = torch.randn(2, 5, requires_grad=True)
    inputs = dict(pixel_values=images, pixel_values_videos=video, image_grid_thw=None, video_grid_thw=None)
    reference = model._insert_vision_features(tokens, embeds, **inputs)
    variables = (embeds, images, video)
    expected_grads = torch.autograd.grad(reference.square().sum(), variables)
    local_loss = 0
    for indices in ([0, 1, 2, 3, 12, 13, 14, 15], [4, 5, 6, 7, 8, 9, 10, 11]):
        index = torch.tensor(indices)
        local = model._insert_cp_vision_features(tokens, embeds.index_select(1, index), index, **inputs)
        torch.testing.assert_close(local, reference.index_select(1, index))
        local_loss += local.square().sum()
    for grad, expected in zip(torch.autograd.grad(local_loss, variables), expected_grads, strict=True):
        torch.testing.assert_close(grad, expected)


def test_glm_packed_cp_excludes_alignment_padding_from_moe_aux_loss(monkeypatch):
    try:
        from megatron.bridge.models.glm5next.glm53flash_bridge import GLM53FlashModel
        from megatron.core.transformer.moe.moe_utils import (
            compute_routing_scores_for_aux_loss,
            get_tokens_per_expert_and_token_count,
            switch_load_balancing_loss_func,
        )
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"Requires the pinned GLM Bridge runtime: {exc}")

    args = Namespace(global_packed_thd_cp=True, qwen38_sft_mok_packing=False, qkv_format="thd", loss_type="sft")
    monkeypatch.setattr(data, "get_args", lambda: args)
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(data.mpu, "get_context_parallel_world_size", lambda: 2)
    # Real token ID zero and unsupervised prompt tokens must both reach the router.
    documents = [torch.arange(5), torch.arange(11, 28)]
    valid_indices = torch.cat((torch.arange(5), torch.arange(16, 33)))
    logits = torch.randn(48, 4, generator=torch.Generator().manual_seed(13), requires_grad=True)

    def aux_loss(logits, padding_mask=None):
        routing, scores = compute_routing_scores_for_aux_loss(logits, 2, "sigmoid", padding_mask=padding_mask)
        counts, _, total = get_tokens_per_expert_and_token_count(
            routing, reduce_group=(), topk=2, with_padding_mask=padding_mask is not None
        )
        assert total == 22
        return switch_load_balancing_loss_func(scores, counts, total, 2, 4, 0.1)

    model = GLM53FlashModel.__new__(GLM53FlashModel)
    torch.nn.Module.__init__(model)
    model.pre_process = False
    model.language_model = SimpleNamespace(forward=lambda input_ids, padding_mask, **_: (input_ids, padding_mask))
    rank_indices = (
        torch.cat((torch.arange(4), torch.arange(12, 24), torch.arange(40, 48))),
        torch.cat((torch.arange(4, 12), torch.arange(24, 40))),
    )
    local_logits, local_masks = [], []
    for rank, indices in enumerate(rank_indices):
        monkeypatch.setattr(data.mpu, "get_context_parallel_rank", lambda r=rank: r)
        monkeypatch.setattr(model, "_packed_cp_index", lambda *_: indices)
        batch = dict(
            tokens=documents,
            total_lengths=[5, 17],
            response_lengths=[5, 17],
            loss_masks=[torch.tensor([0, 0, 1, 1, 1]), torch.zeros(17, dtype=torch.int)],
        )
        packed = data.get_batch(iter([(batch, None)]), list(batch), pack_device=torch.device("cpu"))
        input_ids, padding_mask = model(
            input_ids=packed["unsplit_tokens"],
            packed_seq_params=packed["vlm_packed_seq_params"],
            padding_mask=packed["padding_mask"],
        )
        torch.testing.assert_close(input_ids, packed["tokens"])
        torch.testing.assert_close(padding_mask.squeeze(0), ~torch.isin(indices, valid_indices))
        local_logits.append(logits.index_select(0, indices))
        local_masks.append(padding_mask.squeeze(0))

    actual = aux_loss(torch.cat(local_logits), torch.cat(local_masks))
    expected = aux_loss(logits.index_select(0, valid_indices))
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual, logits)[0]
    expected_grad = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert actual_grad[0].abs().sum() > 0


@pytest.mark.parametrize("freeze_tower,freeze_projection", [(True, False), (False, True), (True, True)])
def test_glm_flash_vision_freeze_controls_gradients(freeze_tower, freeze_projection):
    try:
        from megatron.bridge.models.glm5next.glm53flash_bridge import GLM53FlashModel
        from transformers import Glm5NextVisionConfig
        from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"Requires the pinned GLM Bridge runtime: {exc}")

    vision_config = Glm5NextVisionConfig(
        depth=1,
        hidden_size=16,
        num_heads=2,
        intermediate_size=24,
        out_hidden_size=8,
        projection_intermediate_size=16,
        patch_size=2,
        temporal_patch_size=1,
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )
    model = GLM53FlashModel.__new__(GLM53FlashModel)
    torch.nn.Module.__init__(model)
    model.visual = Glm5NextVisionModel._from_config(vision_config, attn_implementation="eager")
    model.language_model = torch.nn.Linear(8, 1)
    model.freeze(
        freeze_language_model=False, freeze_vision_model=freeze_tower, freeze_vision_projection=freeze_projection
    )

    pixels = torch.randn(4, 12)
    features = model.visual(pixels, grid_thw=torch.tensor([[1, 2, 2]])).pooler_output
    model.language_model(features).sum().backward()
    assert model.language_model.weight.grad is not None
    for name, param in model.visual.named_parameters():
        frozen = freeze_projection if name.startswith(("downsample.", "merger.")) else freeze_tower
        assert param.requires_grad == (not frozen), name
        assert (param.grad is None) == frozen, name


def test_glm_frozen_tp_vision_shards_complete_images_and_keeps_order(monkeypatch):
    try:
        from megatron.bridge.models.glm5next.glm53flash_bridge import GLM53FlashModel
        from transformers import Glm5NextVisionConfig
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"Requires the pinned GLM Bridge runtime: {exc}")

    class Vision(torch.nn.Module):
        dtype = torch.float32
        spatial_merge_size = 2
        config = Glm5NextVisionConfig(out_hidden_size=2)

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()), requires_grad=False)
            self.rows = []

        def forward(self, pixels, grid_thw, **kwargs):
            self.rows.append(pixels.size(0))
            return SimpleNamespace(pooler_output=pixels.view(-1, 4, 2).mean(dim=1) * self.scale)

    model = GLM53FlashModel.__new__(GLM53FlashModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(vision_dp_when_tp=True)
    model.visual = Vision()
    grid = torch.tensor([[1, 2, 2], [1, 4, 2], [1, 2, 2]])
    pixels = torch.arange(32, dtype=torch.float32).reshape(16, 2)
    expected = model.visual(pixels, grid).pooler_output
    model.visual.rows.clear()
    contributions = []
    for rank in range(4):
        group = SimpleNamespace(rank=lambda rank=rank: rank, size=lambda: 4)
        model.language_model = SimpleNamespace(tp_group=group)

        def all_reduce(features, *, group):
            assert group is model.language_model.tp_group
            contributions.append(features.clone())

        monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
        model._encode_images(pixels, grid, grid.tolist())

    assert sorted(model.visual.rows) == [4, 4, 8]
    assert len(contributions) == 4
    torch.testing.assert_close(torch.stack(contributions).sum(dim=0), expected)

    model.visual.scale.requires_grad_(True)
    actual = model._encode_images(pixels.clone(), grid, grid.tolist())
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert len(contributions) == 4 and model.visual.scale.grad is not None
