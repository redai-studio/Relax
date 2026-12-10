# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bridge's per-document zigzag output must retain next-token loss
alignment."""

from argparse import Namespace

import pytest
import torch
import torch.nn.functional as F

from relax.backends.megatron.selective_logits import prepare_selective_logits_zigzag


try:
    from relax.backends.megatron import cp_utils
    from relax.backends.megatron import loss as loss_module
    from relax.engine.sft.eval.ppl import compute_sft_eval_step
    from relax.utils.sft_utils import align_loss_mask_for_sft
except (ImportError, AttributeError) as exc:
    pytest.skip(f"Requires the pinned Megatron runtime: {exc}", allow_module_level=True)


def _local_hidden(hidden, lengths, padded, cp_size, rank):
    if cp_size == 1:
        return hidden.unsqueeze(0)
    result = []
    for values, physical in zip(hidden.split(lengths), padded, strict=True):
        values = F.pad(values, (0, 0, 0, physical - len(values)))
        chunks = values.chunk(2 * cp_size)
        result.extend((chunks[rank], chunks[2 * cp_size - rank - 1]))
    return torch.cat(result).unsqueeze(0)


@pytest.mark.parametrize("cp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("chunked,recompute", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("dynamic", [False, True])
def test_vl_cp_sft_loss_gradients_and_eval_match_unpartitioned(monkeypatch, cp_size, chunked, recompute, dynamic):
    """Include padding, empty supervision, a one-token document and span
    ends."""
    monkeypatch.setattr(loss_module.mpu, "get_context_parallel_world_size", lambda: cp_size)
    monkeypatch.setattr(loss_module.mpu, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(loss_module, "validate_opd_topk_gather", lambda *_: None)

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
        recompute_loss_function=recompute,
        sft_logits_chunk_size=3,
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
        if chunked:
            value, _ = loss_module.sft_loss_function_chunked(
                args, batch, local_hidden, reducer, lm_head_forward=lambda h: (h @ weight.T, None)
            )
        else:
            value, _ = loss_module.sft_loss_function(args, batch, local_logits, reducer)
        actual = actual + value
        _, result = compute_sft_eval_step(local_logits, args=args, **batch)
        eval_loss += result["sum_neg_log_prob"][0].item()
        eval_count += result["num_tokens"][0].item()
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
            torch.nn.Module.register_parameter(self, "weight", torch.nn.Parameter(torch.randn(19, 5)))
            self.sequence_parallel = False
            self.tp_group = object()
            self.rows = []

        def forward(self, hidden, weight=None, runtime_gather_output=None):
            self.rows.append(hidden.size(0))
            if mxfp8:
                assert hidden.size(0) % 8 == 0
            return F.linear(hidden, self.weight), None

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
        sft_selective_logits=True,
        recompute_loss_function=False,
        sft_logits_chunk_size=64,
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
        prepare_selective_logits_zigzag(batch, args, 2, rank, masks_aligned=True)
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
