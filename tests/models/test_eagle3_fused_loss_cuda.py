# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-GPU CUDA Triton parity tests for the fused EAGLE-3 loss."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F

import relax.models.eagle3.loss as eagle3_loss
from relax.models.eagle3.config import Eagle3DraftConfig
from relax.models.eagle3.fused_loss import fused_eagle3_loss_token_stats
from relax.models.eagle3.loss import Eagle3TTTModel, loss_token_stats
from relax.models.eagle3.model import Eagle3DraftModel


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for Triton EAGLE-3 loss verification"
)


def _reference_stats(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor | None,
    *,
    target_log_probs: torch.Tensor | None,
    loss_type: str,
    lk_eta: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if target_log_probs is not None:
        target_log_probs_f32 = target_log_probs.float()
        target_probs = torch.exp(target_log_probs_f32)
        target_argmax = target_log_probs_f32.argmax(-1)
    else:
        assert target_logits is not None
        target_logits_f32 = target_logits.float()
        target_log_probs_f32 = target_logits_f32 - torch.logsumexp(target_logits_f32, dim=-1, keepdim=True)
        target_probs = torch.exp(target_log_probs_f32)
        target_argmax = target_logits_f32.argmax(-1)
    draft_f32 = draft_logits.float()
    correct = (draft_f32.argmax(-1) == target_argmax).to(torch.float32).sum()
    count = torch.tensor(float(draft_logits.shape[0]), dtype=torch.float32, device=draft_logits.device)
    if loss_type == "forward_kl":
        token_loss = torch.logsumexp(draft_f32, dim=-1) - (target_probs * draft_f32).sum(-1)
        alpha_sum = count.new_zeros(())
    elif loss_type == "lk_alpha":
        draft_probs = torch.softmax(draft_f32, dim=-1)
        alpha = torch.min(target_probs, draft_probs).sum(-1)
        token_loss = -torch.log(alpha.clamp_min(1e-8))
        alpha_sum = alpha.sum()
    else:
        draft_probs = torch.softmax(draft_f32, dim=-1)
        log_draft_probs = F.log_softmax(draft_f32, dim=-1)
        alpha = torch.min(target_probs, draft_probs).sum(-1)
        lam = torch.exp(-lk_eta * alpha.detach().mean())
        kl = F.kl_div(log_draft_probs, target_probs, reduction="none").sum(-1)
        tv = 0.5 * (target_probs - draft_probs).abs().sum(-1)
        token_loss = lam * kl + (1.0 - lam) * tv
        alpha_sum = alpha.sum()
    return token_loss.sum(), correct, count, alpha_sum


@pytest.mark.parametrize("vocab", [17, 4097])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("loss_type", ["forward_kl", "lk_alpha", "lk_lambda"])
@pytest.mark.parametrize("target_mode", ["logits", "logprobs"])
def test_fused_eagle3_loss_matches_reference(vocab: int, dtype: torch.dtype, loss_type: str, target_mode: str) -> None:
    torch.manual_seed(11)
    rows = 2 if vocab > 1024 else 4
    device = torch.device("cuda")
    draft_base = torch.randn(rows, vocab, device=device, dtype=dtype)
    target_logits = torch.randn(rows, vocab, device=device, dtype=torch.float32)
    if target_mode == "logprobs":
        target = torch.log_softmax(target_logits, dim=-1)
        is_logprobs = True
    else:
        target = target_logits
        is_logprobs = False

    ref_draft = draft_base.float().detach().requires_grad_()
    ref_target = target.detach()
    ref_loss, ref_correct, ref_count, ref_alpha = _reference_stats(
        ref_draft,
        None if is_logprobs else ref_target,
        target_log_probs=ref_target if is_logprobs else None,
        loss_type=loss_type,
    )
    if loss_type == "forward_kl":
        ref_loss.backward()
    else:
        (ref_loss + 0.25 * ref_alpha).backward()
    ref_grad = ref_draft.grad.clone()

    actual_draft = draft_base.detach().clone().requires_grad_()
    actual_loss, actual_correct, actual_count, actual_alpha = fused_eagle3_loss_token_stats(
        actual_draft,
        target,
        loss_type=loss_type,
        lk_eta=3.0,
        target_is_logprobs=is_logprobs,
    )
    if loss_type == "forward_kl":
        actual_loss.backward()
    else:
        (actual_loss + 0.25 * actual_alpha).backward()
    actual_grad = actual_draft.grad

    tol = 5e-2 if dtype == torch.bfloat16 else 2e-4
    torch.testing.assert_close(actual_loss, ref_loss, atol=tol, rtol=tol)
    torch.testing.assert_close(actual_correct, ref_correct, atol=0, rtol=0)
    torch.testing.assert_close(actual_count, ref_count, atol=0, rtol=0)
    torch.testing.assert_close(actual_alpha, ref_alpha, atol=tol, rtol=tol)
    torch.testing.assert_close(actual_grad.float(), ref_grad.float(), atol=tol, rtol=tol)


def test_fused_eagle3_loss_indexes_strided_target_slices() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    batch, seq, vocab = 3, 4, 300
    draft = torch.randn(batch, seq, vocab, device=device)
    target_logits = torch.randn(batch, seq + 2, vocab, device=device)
    mask = torch.tensor([[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1]], dtype=torch.float32, device=device)
    valid = mask.reshape(-1).bool().nonzero(as_tuple=True)[0]

    for depth in range(2):
        slice_target = target_logits[:, depth : depth + seq, :]
        selected_draft = draft.reshape(-1, vocab).index_select(0, valid).requires_grad_()
        selected_target = slice_target.reshape(-1, vocab).index_select(0, valid)
        ref_loss, ref_correct, ref_count, ref_alpha = _reference_stats(
            selected_draft, selected_target, target_log_probs=None, loss_type="forward_kl"
        )
        ref_loss.backward()
        actual_draft = selected_draft.detach().clone().requires_grad_()
        actual_loss, actual_correct, actual_count, actual_alpha = fused_eagle3_loss_token_stats(
            actual_draft,
            slice_target,
            loss_type="forward_kl",
            lk_eta=3.0,
            valid_idx=valid,
            mask_shape=(batch, seq),
            target_is_logprobs=False,
        )
        actual_loss.backward()
        torch.testing.assert_close(actual_loss, ref_loss, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(actual_correct, ref_correct)
        torch.testing.assert_close(actual_count, ref_count)
        torch.testing.assert_close(actual_alpha, ref_alpha)
        torch.testing.assert_close(actual_draft.grad, selected_draft.grad, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("target_cache", ["logits", "lazy"])
@pytest.mark.parametrize("loss_type", ["forward_kl", "lk_alpha", "lk_lambda"])
def test_eagle3_ttt_fused_loss_matches_eager(
    target_cache: str, loss_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(3)
    device = torch.device("cuda")
    config = Eagle3DraftConfig(
        hidden_size=16,
        target_hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=17,
        target_layer_ids=(1, 3, 5),
        num_aux_hidden_states=3,
        target_num_hidden_layers=8,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        pad_token_id=0,
    )
    base = Eagle3DraftModel(config).to(device)
    fused_model = Eagle3TTTModel(
        copy.deepcopy(base),
        ttt_length=3,
        ploss_weights=(1.0, 0.5, 0.25),
        loss_type=loss_type,
        target_cache=target_cache,
    ).to(device)
    eager_model = Eagle3TTTModel(
        copy.deepcopy(base),
        ttt_length=3,
        ploss_weights=(1.0, 0.5, 0.25),
        loss_type=loss_type,
        target_cache=target_cache,
    ).to(device)

    inputs = (
        torch.randint(0, 17, (2, 6), device=device),
        torch.randn(2, 6, 48, device=device),
        torch.randn(2, 6, 16, device=device),
        torch.tensor([[1, 1, 1, 0, 1, 1], [0, 1, 1, 1, 0, 1]], dtype=torch.float32, device=device),
        torch.randn(17, 16, device=device),
        torch.ones(2, 6, device=device, dtype=torch.bool),
    )
    monkeypatch.setattr(eagle3_loss, "is_fused_eagle3_loss_available", lambda *args: False)
    eager_model.zero_grad(set_to_none=True)
    eager_out = eager_model(*inputs)
    eager_out["loss"].backward()
    eager_grads = {name: p.grad.clone() for name, p in eager_model.named_parameters()}

    monkeypatch.undo()
    fused_model.zero_grad(set_to_none=True)
    fused_out = fused_model(*inputs)
    fused_out["loss"].backward()
    fused_grads = {name: p.grad.clone() for name, p in fused_model.named_parameters()}

    for key in ("loss", "acc", "alpha"):
        torch.testing.assert_close(fused_out[key], eager_out[key], atol=2e-4, rtol=2e-4)
    for name, expected in eager_grads.items():
        torch.testing.assert_close(fused_grads[name], expected, atol=2e-4, rtol=2e-4)


def test_loss_token_stats_fused_path_matches_eager_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(5)
    device = torch.device("cuda")
    hidden = torch.randn(2, 3, 8, device=device, requires_grad=True)
    teacher = torch.randn(2, 3, 8, device=device)
    target_head = torch.randn(5, 8, device=device)
    norm_weight = torch.rand(8, device=device) + 0.5
    lm_head = torch.randn(5, 8, device=device)
    mask = torch.tensor([[1, 0, 1], [0, 1, 1]], dtype=torch.float32, device=device)

    eager_hidden = hidden.detach().clone().requires_grad_(True)
    monkeypatch.setattr(eagle3_loss, "is_fused_eagle3_loss_available", lambda *args: False)
    eager_out = loss_token_stats(
        eager_hidden,
        mask,
        norm_weight=norm_weight,
        lm_head_weight=lm_head,
        norm_eps=1e-6,
        teacher_hidden_states=teacher,
        target_lm_head_weight=target_head,
    )
    eager_out[0].backward()

    monkeypatch.undo()
    fused_out = loss_token_stats(
        hidden,
        mask,
        norm_weight=norm_weight,
        lm_head_weight=lm_head,
        norm_eps=1e-6,
        teacher_hidden_states=teacher,
        target_lm_head_weight=target_head,
    )
    fused_out[0].backward()
    for actual, expected in zip(fused_out, eager_out, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(hidden.grad, eager_hidden.grad, atol=2e-4, rtol=2e-4)


def test_fused_eagle3_loss_rejects_mismatched_inputs_and_handles_empty_rows() -> None:
    device = torch.device("cuda")
    draft = torch.randn(2, 8, device=device, requires_grad=True)
    with pytest.raises(ValueError, match="vocab size"):
        fused_eagle3_loss_token_stats(draft, torch.randn(2, 7, device=device), loss_type="forward_kl", lk_eta=3.0)
    with pytest.raises(ValueError, match="target_argmax"):
        fused_eagle3_loss_token_stats(
            draft,
            torch.randn(2, 8, device=device),
            loss_type="forward_kl",
            lk_eta=3.0,
            target_argmax=torch.zeros(1, dtype=torch.int64, device=device),
        )
    empty = torch.zeros(0, 8, device=device, requires_grad=True)
    loss_sum, correct_sum, count, alpha_sum = fused_eagle3_loss_token_stats(
        empty, torch.zeros(0, 8, device=device), loss_type="lk_lambda", lk_eta=3.0
    )
    assert loss_sum.item() == 0.0
    assert correct_sum.item() == 0.0
    assert count.item() == 0.0
    assert alpha_sum.item() == 0.0
    loss_sum.backward()
    assert empty.grad is not None
    assert empty.grad.abs().sum().item() == 0.0
