# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import copy
import json

import pytest
import torch
import torch.nn.functional as F

import relax.models.eagle3.loss as eagle3_loss
from relax.models.eagle3.config import Eagle3DraftConfig, default_eagle3_aux_layer_ids
from relax.models.eagle3.loss import (
    Eagle3TTTModel,
    forward_kl_token_stats,
    left_shift_sequences,
    loss_token_stats,
)
from relax.models.eagle3.model import Eagle3DraftModel


_HIDDEN = 16
_VOCAB = 17
_AUX_LAYERS = 3
_SEQ = 6


def _tiny_config(**overrides):
    values = {
        "hidden_size": _HIDDEN,
        "target_hidden_size": _HIDDEN,
        "intermediate_size": 32,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "vocab_size": _VOCAB,
        "target_layer_ids": (1, 3, 5),
        "num_aux_hidden_states": _AUX_LAYERS,
        "target_num_hidden_layers": 8,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "pad_token_id": 0,
    }
    values.update(overrides)
    return Eagle3DraftConfig(**values)


def _write_target_config(directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")


def test_default_eagle3_aux_layer_ids_matches_reference_heuristic():
    assert default_eagle3_aux_layer_ids(36) == (1, 17, 32)
    assert default_eagle3_aux_layer_ids(8) == (1, 3, 4)
    with pytest.raises(ValueError, match="unique"):
        default_eagle3_aux_layer_ids(4)


def test_eagle3_config_from_target_checkpoint_and_roundtrip(tmp_path):
    target_config = {
        "hidden_size": _HIDDEN,
        "num_hidden_layers": 8,
        "vocab_size": _VOCAB,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "intermediate_size": 32,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    _write_target_config(tmp_path / "target", target_config)
    config = Eagle3DraftConfig.from_target_checkpoint(tmp_path / "target")
    assert config.target_layer_ids == (1, 3, 4)
    assert config.num_aux_hidden_states == 3
    assert config.target_hidden_size == _HIDDEN
    assert config.target_num_hidden_layers == 8
    exported = config.to_dict()
    assert exported["architectures"] == ["LlamaForCausalLMEagle3"]
    assert exported["target_layer_ids"] == [1, 3, 4]
    assert exported["eagle_config"] == {
        "use_aux_hidden_state": True,
        "eagle_aux_hidden_state_layer_ids": [1, 3, 4],
    }
    assert Eagle3DraftConfig.from_dict(exported) == config

    explicit = Eagle3DraftConfig.from_target_checkpoint(tmp_path / "target", target_layer_ids=(1, 2, 3))
    assert explicit.target_layer_ids == (1, 2, 3)

    nested = tmp_path / "nested"
    _write_target_config(nested, {"text_config": target_config, "pad_token_id": 7})
    nested_config = Eagle3DraftConfig.from_target_checkpoint(nested)
    assert nested_config.pad_token_id == 7

    rope_nested = tmp_path / "rope-nested"
    rope_config = dict(target_config)
    rope_config.pop("rope_theta")
    rope_config["rope_parameters"] = {"rope_type": "default", "rope_theta": 500000.0}
    _write_target_config(rope_nested, rope_config)
    assert Eagle3DraftConfig.from_target_checkpoint(rope_nested).rope_theta == 500000.0

    with pytest.raises(FileNotFoundError):
        Eagle3DraftConfig.from_target_checkpoint(tmp_path / "missing")


def test_eagle3_config_rejects_unsupported_variants():
    base = {
        "hidden_size": _HIDDEN,
        "vocab_size": _VOCAB,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "target_layer_ids": [1, 3, 5],
        "num_aux_hidden_states": 3,
    }
    with pytest.raises(NotImplementedError, match="Pruned EAGLE-3 draft vocabulary"):
        Eagle3DraftConfig.from_dict({**base, "draft_vocab_size": 10})
    with pytest.raises(NotImplementedError, match="tied embeddings"):
        Eagle3DraftConfig.from_dict({**base, "tie_word_embeddings": True})
    with pytest.raises(ValueError, match="exactly one physical layer"):
        Eagle3DraftConfig.from_dict({**base, "num_hidden_layers": 2})
    with pytest.raises(ValueError, match="num_aux_hidden_states"):
        Eagle3DraftConfig.from_dict({**base, "num_aux_hidden_states": 2})
    with pytest.raises(ValueError, match="intermediate capture layers"):
        Eagle3DraftConfig.from_dict({**base, "target_layer_ids": [1, 3, 7], "target_num_hidden_layers": 8})
    with pytest.raises(ValueError, match="strictly increasing"):
        Eagle3DraftConfig.from_dict({**base, "target_layer_ids": [5, 3, 1]})
    with pytest.raises(NotImplementedError, match="auxiliary feature width"):
        Eagle3DraftConfig.from_dict(
            {
                **base,
                "hidden_size": _HIDDEN,
                "target_hidden_size": _HIDDEN,
                "target_layer_ids": [1],
                "num_aux_hidden_states": 1,
            }
        )


def test_left_shift_sequences_shifts_and_zero_fills_tail():
    tensor = torch.tensor([[1, 2, 3], [4, 5, 6]])
    assert left_shift_sequences(tensor).tolist() == [[2, 3, 0], [5, 6, 0]]


def test_forward_kl_token_stats_matches_manual_reference():
    torch.manual_seed(0)
    hidden = torch.randn(2, 3, 8, requires_grad=True)
    teacher = torch.randn(2, 3, 8)
    target_head = torch.randn(5, 8)
    norm_weight = torch.rand(8) + 0.5
    lm_head = torch.randn(5, 8)
    mask = torch.tensor([[1, 0, 1], [0, 1, 1]], dtype=torch.float32)

    loss_sum, correct_sum, count = forward_kl_token_stats(
        hidden,
        mask,
        norm_weight=norm_weight,
        lm_head_weight=lm_head,
        norm_eps=1e-6,
        teacher_hidden_states=teacher,
        target_lm_head_weight=target_head,
    )
    cached = forward_kl_token_stats(
        hidden,
        mask,
        norm_weight=norm_weight,
        lm_head_weight=lm_head,
        norm_eps=1e-6,
        target_logits=F.linear(teacher, target_head),
    )
    for actual, expected in zip((loss_sum, correct_sum, count), cached, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    valid = mask.reshape(-1).bool()
    hidden_f32 = hidden.reshape(-1, 8)[valid].to(torch.float32)
    rstd = torch.rsqrt(hidden_f32.pow(2).mean(-1, keepdim=True) + 1e-6)
    manual_norm = (hidden_f32 * rstd).to(hidden.dtype) * norm_weight
    manual_logits = F.linear(manual_norm, lm_head).to(torch.float32)
    manual_target_logits = F.linear(teacher.reshape(-1, 8)[valid], target_head).to(torch.float32)
    target_probs = torch.softmax(manual_target_logits, dim=-1)
    manual_loss = -(target_probs * F.log_softmax(manual_logits, dim=-1)).sum(dim=-1)
    manual_correct = (manual_logits.argmax(-1) == manual_target_logits.argmax(-1)).float().sum()
    torch.testing.assert_close(loss_sum, manual_loss.sum(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(correct_sum, manual_correct, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(count, torch.tensor(4.0), atol=1e-6, rtol=1e-6)

    loss_sum.backward()
    assert hidden.grad is not None

    empty_loss, empty_correct, empty_count = forward_kl_token_stats(
        hidden.detach().clone().requires_grad_(True),
        torch.zeros_like(mask),
        norm_weight=norm_weight,
        lm_head_weight=lm_head,
        norm_eps=1e-6,
        teacher_hidden_states=teacher,
        target_lm_head_weight=target_head,
    )
    assert empty_loss.item() == 0.0
    assert empty_correct.item() == 0.0
    assert empty_count.item() == 0.0

    with pytest.raises(ValueError, match="exactly one"):
        forward_kl_token_stats(
            hidden.detach(),
            mask,
            norm_weight=norm_weight,
            lm_head_weight=lm_head,
            norm_eps=1e-6,
            teacher_hidden_states=teacher,
            target_logits=F.linear(teacher, target_head),
            target_lm_head_weight=target_head,
        )


def test_lk_loss_token_stats_match_manual_reference():
    torch.manual_seed(5)
    hidden = torch.randn(2, 3, 8, requires_grad=True)
    teacher = torch.randn(2, 3, 8)
    target_head = torch.randn(5, 8)
    norm_weight = torch.rand(8) + 0.5
    lm_head = torch.randn(5, 8)
    mask = torch.tensor([[1, 0, 1], [0, 1, 1]], dtype=torch.float32)
    valid = mask.reshape(-1).bool()
    selected_hidden = hidden.reshape(-1, 8)[valid]
    selected_teacher = teacher.reshape(-1, 8)[valid]
    target_logits = F.linear(selected_teacher, target_head).to(torch.float32)
    target_probs = torch.softmax(target_logits, dim=-1)
    hidden_f32 = selected_hidden.to(torch.float32)
    rstd = torch.rsqrt(hidden_f32.pow(2).mean(-1, keepdim=True) + 1e-6)
    manual_norm = (hidden_f32 * rstd).to(selected_hidden.dtype) * norm_weight
    draft_logits = F.linear(manual_norm, lm_head).to(torch.float32)
    draft_probs = torch.softmax(draft_logits, dim=-1)
    alpha = torch.min(target_probs, draft_probs).sum(dim=-1)
    manual_alpha_loss = -torch.log(alpha.clamp_min(1e-8))

    loss_sum, _, count, alpha_sum = loss_token_stats(
        hidden,
        mask,
        norm_weight=norm_weight,
        lm_head_weight=lm_head,
        norm_eps=1e-6,
        loss_type="lk_alpha",
        teacher_hidden_states=teacher,
        target_lm_head_weight=target_head,
    )
    torch.testing.assert_close(loss_sum, manual_alpha_loss.sum(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(alpha_sum, alpha.sum(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(count, torch.tensor(4.0), atol=1e-6, rtol=1e-6)

    eta = 2.0
    lam = torch.exp(-eta * alpha.detach().mean())
    kl = F.kl_div(F.log_softmax(draft_logits, dim=-1), target_probs, reduction="none").sum(dim=-1)
    tv = 0.5 * (target_probs - draft_probs).abs().sum(dim=-1)
    manual_lambda_loss = lam * kl + (1.0 - lam) * tv
    lambda_loss, _, _, lambda_alpha = loss_token_stats(
        hidden,
        mask,
        norm_weight=norm_weight,
        lm_head_weight=lm_head,
        norm_eps=1e-6,
        loss_type="lk_lambda",
        lk_eta=eta,
        teacher_hidden_states=teacher,
        target_lm_head_weight=target_head,
    )
    torch.testing.assert_close(lambda_loss, manual_lambda_loss.sum(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(lambda_alpha, alpha.sum(), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("loss_type", ["forward_kl", "lk_alpha", "lk_lambda"])
def test_eagle3_ttt_supports_all_loss_types(loss_type):
    torch.manual_seed(17)
    draft = Eagle3DraftModel(_tiny_config())
    model = Eagle3TTTModel(
        draft,
        ttt_length=2,
        ploss_weights=(1.0, 0.5),
        loss_type=loss_type,
        target_cache="lazy",
    )
    output = model(*_tiny_ttt_inputs())
    assert torch.isfinite(output["loss"])
    assert output["alpha"].shape == (2,)
    if loss_type == "forward_kl":
        torch.testing.assert_close(output["alpha"], torch.zeros(2))
    else:
        assert (output["alpha"] > 0).all()
    output["loss"].backward()
    assert draft.fc.weight.grad is not None


def test_eagle3_ttt_bfloat16_forward_and_backward_are_finite():
    torch.manual_seed(13)
    model = Eagle3DraftModel(_tiny_config()).to(torch.bfloat16)
    ttt = Eagle3TTTModel(model, ttt_length=2, ploss_weights=(1.0, 0.5), target_cache="lazy")
    inputs = list(_tiny_ttt_inputs())
    inputs[1] = inputs[1].to(torch.bfloat16)
    inputs[2] = inputs[2].to(torch.bfloat16)
    inputs[4] = inputs[4].to(torch.bfloat16)
    output = ttt(*inputs)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert model.fc.weight.grad is not None
    assert torch.isfinite(model.fc.weight.grad).all()


def _tiny_ttt_inputs(*, loss_mask=None, attention_mask=None):
    torch.manual_seed(1)
    input_ids = torch.randint(0, _VOCAB, (2, _SEQ))
    aux_hidden_states = torch.randn(2, _SEQ, _HIDDEN * _AUX_LAYERS)
    teacher_hidden_states = torch.randn(2, _SEQ, _HIDDEN)
    if loss_mask is None:
        loss_mask = torch.tensor([[1, 1, 1, 0, 1, 1], [0, 1, 1, 1, 0, 1]], dtype=torch.float32)
    if attention_mask is None:
        attention_mask = torch.ones(2, _SEQ, dtype=torch.bool)
    target_lm_head = torch.randn(_VOCAB, _HIDDEN)
    return input_ids, aux_hidden_states, teacher_hidden_states, loss_mask, target_lm_head, attention_mask


def test_eagle3_ttt_weighted_loss_and_target_cache_equivalence():
    torch.manual_seed(11)
    draft = Eagle3DraftModel(_tiny_config())
    lazy_draft = copy.deepcopy(draft)
    logits_draft = copy.deepcopy(draft)
    weights = (1.0, 0.5, 0.25)
    lazy_model = Eagle3TTTModel(
        lazy_draft,
        ttt_length=3,
        ploss_weights=weights,
        target_cache="lazy",
    )
    logits_model = Eagle3TTTModel(
        logits_draft,
        ttt_length=3,
        ploss_weights=weights,
        target_cache="logits",
    )
    inputs = _tiny_ttt_inputs()

    lazy_output = lazy_model(*inputs)
    logits_output = logits_model(*inputs)
    assert len(lazy_output["plosses"]) == 3
    expected_weighted = sum(weight * loss for weight, loss in zip(weights, lazy_output["plosses"], strict=True))
    torch.testing.assert_close(lazy_output["loss"], expected_weighted, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(lazy_output["loss"], logits_output["loss"], atol=1e-5, rtol=1e-4)
    assert torch.isfinite(lazy_output["loss"])

    lazy_output["loss"].backward()
    logits_output["loss"].backward()
    for name, lazy_param in lazy_draft.named_parameters():
        logits_param = dict(logits_draft.named_parameters())[name]
        assert lazy_param.grad is not None, name
        assert logits_param.grad is not None, name
        torch.testing.assert_close(lazy_param.grad, logits_param.grad, atol=1e-5, rtol=1e-4)
    assert lazy_draft.fc.weight.grad is not None
    assert lazy_draft.fc.weight.grad.abs().sum() > 0


def test_eagle3_ttt_shifts_token_mask_by_two_plus_depth(monkeypatch):
    torch.manual_seed(0)
    draft = Eagle3DraftModel(_tiny_config())
    model = Eagle3TTTModel(draft, ttt_length=3, ploss_weights=(1.0, 1.0, 1.0), target_cache="lazy")
    recorded_masks = []
    real_loss_token_stats = eagle3_loss.loss_token_stats

    def spy_loss_token_stats(hidden_states, mask, **kwargs):
        recorded_masks.append(mask.detach().clone())
        return real_loss_token_stats(hidden_states, mask, **kwargs)

    monkeypatch.setattr(eagle3_loss, "loss_token_stats", spy_loss_token_stats)
    inputs = list(_tiny_ttt_inputs())
    token_mask = torch.zeros(2, _SEQ)
    token_mask[0, 0] = 1
    token_mask[0, 3] = 1
    token_mask[1, 2] = 1
    token_mask[1, 5] = 1
    inputs[3] = token_mask
    model(*inputs)
    assert len(recorded_masks) == 3
    expected = left_shift_sequences(left_shift_sequences(token_mask))
    for depth, recorded in enumerate(recorded_masks):
        if depth > 0:
            expected = left_shift_sequences(expected)
        torch.testing.assert_close(recorded, expected, atol=0, rtol=0)


def test_eagle3_ttt_handles_left_padded_attention_mask_without_nan():
    torch.manual_seed(7)
    draft = Eagle3DraftModel(_tiny_config())
    model = Eagle3TTTModel(draft, ttt_length=2, ploss_weights=(1.0, 0.5), target_cache="lazy")
    inputs = list(_tiny_ttt_inputs())
    inputs[5] = torch.tensor(
        [
            [False, False, True, True, True, True],
            [False, False, False, True, True, True],
        ]
    )
    output = model(*inputs)
    assert torch.isfinite(output["loss"])
    assert all(torch.isfinite(ploss) for ploss in output["plosses"])
    output["loss"].backward()
    assert torch.isfinite(draft.fc.weight.grad).all()


def test_eagle3_attention_zeroes_fully_masked_queries():
    torch.manual_seed(4)
    model = Eagle3DraftModel(_tiny_config())
    attn = model.midlayer.self_attn
    seq_len = 4
    hidden = torch.randn(1, seq_len, 2 * _HIDDEN)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    additive = torch.zeros(seq_len, seq_len)
    additive[torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()] = torch.finfo(torch.float32).min
    additive[0, :] = torch.finfo(torch.float32).min
    out, _, _ = attn(hidden, position_ids, additive[None, None])
    torch.testing.assert_close(out[:, 0], torch.zeros_like(out[:, 0]), atol=0, rtol=0)


def test_eagle3_ttt_left_padding_matches_unpadded_real_tokens():
    torch.manual_seed(9)
    base = Eagle3DraftModel(_tiny_config())
    unpadded = Eagle3TTTModel(
        copy.deepcopy(base),
        ttt_length=3,
        ploss_weights=(1.0, 0.8, 0.64),
        loss_type="forward_kl",
        target_cache="lazy",
    )
    padded = Eagle3TTTModel(
        copy.deepcopy(base),
        ttt_length=3,
        ploss_weights=(1.0, 0.8, 0.64),
        loss_type="forward_kl",
        target_cache="lazy",
    )
    real_len = 6
    pad = 2
    input_ids = torch.randint(1, _VOCAB, (1, real_len))
    aux = torch.randn(1, real_len, _HIDDEN * _AUX_LAYERS)
    teacher = torch.randn(1, real_len, _HIDDEN)
    loss_mask = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0]])
    target_head = torch.randn(_VOCAB, _HIDDEN)
    unpadded_inputs = (input_ids, aux, teacher, loss_mask, target_head, torch.ones(1, real_len, dtype=torch.bool))
    padded_inputs = (
        torch.cat([torch.zeros(1, pad, dtype=torch.long), input_ids], dim=1),
        torch.cat([torch.zeros(1, pad, _HIDDEN * _AUX_LAYERS), aux], dim=1),
        torch.cat([torch.zeros(1, pad, _HIDDEN), teacher], dim=1),
        torch.cat([torch.zeros(1, pad), loss_mask], dim=1),
        target_head,
        torch.cat([torch.zeros(1, pad, dtype=torch.bool), torch.ones(1, real_len, dtype=torch.bool)], dim=1),
    )
    out_unpadded = unpadded(*unpadded_inputs)
    out_unpadded["loss"].backward()
    out_padded = padded(*padded_inputs)
    out_padded["loss"].backward()
    torch.testing.assert_close(out_padded["loss"], out_unpadded["loss"], atol=1e-4, rtol=1e-4)
    for padded_loss, unpadded_loss in zip(out_padded["plosses"], out_unpadded["plosses"], strict=True):
        torch.testing.assert_close(padded_loss, unpadded_loss, atol=1e-4, rtol=1e-4)
    for key in ("acc", "counts", "alpha"):
        torch.testing.assert_close(out_padded[key], out_unpadded[key], atol=1e-5, rtol=1e-5)
    unpadded_params = dict(unpadded.named_parameters())
    for name, parameter in padded.named_parameters():
        expected = unpadded_params[name].grad
        assert parameter.grad is not None and expected is not None, name
        torch.testing.assert_close(parameter.grad, expected, atol=2e-4, rtol=2e-4)


def test_eagle3_ttt_zero_mask_is_connected_zero_and_invalid_inputs_fail():
    draft = Eagle3DraftModel(_tiny_config())
    model = Eagle3TTTModel(draft, ttt_length=2, ploss_weights=(1.0, 0.5), target_cache="logits")
    inputs = list(_tiny_ttt_inputs())
    inputs[3] = torch.zeros_like(inputs[3])
    output = model(*inputs)
    assert output["loss"].item() == 0.0
    output["loss"].backward()
    assert draft.fc.weight.grad is not None
    assert draft.fc.weight.grad.abs().sum() == 0

    short_space = Eagle3TTTModel(
        Eagle3DraftModel(_tiny_config(max_position_embeddings=4)),
        ttt_length=2,
    )
    with pytest.raises(ValueError, match="max_position_embeddings"):
        short_space(*_tiny_ttt_inputs())
    with pytest.raises(ValueError, match="loss_mask shape"):
        bad = list(_tiny_ttt_inputs())
        bad[3] = bad[3][:, :-1]
        model(*bad)
    with pytest.raises(ValueError, match="Unknown EAGLE3 loss_type"):
        Eagle3TTTModel(Eagle3DraftModel(_tiny_config()), loss_type="cosine")
    with pytest.raises(ValueError, match="ploss_weights"):
        Eagle3TTTModel(Eagle3DraftModel(_tiny_config()), ttt_length=3, ploss_weights=(1.0, 0.5))
    with pytest.raises(ValueError, match="target_cache"):
        Eagle3TTTModel(Eagle3DraftModel(_tiny_config()), target_cache="probs")


@pytest.mark.parametrize("loss_type", ["forward_kl", "lk_alpha", "lk_lambda"])
def test_loss_token_stats_accepts_precomputed_target_log_probs(loss_type):
    torch.manual_seed(21)
    hidden = torch.randn(2, 3, 8, requires_grad=True)
    teacher = torch.randn(2, 3, 8)
    target_head = torch.randn(5, 8)
    norm_weight = torch.rand(8) + 0.5
    lm_head = torch.randn(5, 8)
    mask = torch.tensor([[1, 0, 1], [0, 1, 1]], dtype=torch.float32)
    target_logits = F.linear(teacher, target_head)

    ref_hidden = hidden.detach().clone().requires_grad_(True)
    ref = loss_token_stats(
        ref_hidden,
        mask,
        norm_weight=norm_weight,
        lm_head_weight=lm_head,
        norm_eps=1e-6,
        loss_type=loss_type,
        teacher_hidden_states=teacher,
        target_lm_head_weight=target_head,
    )
    ref[0].backward()

    target_log_probs = F.log_softmax(target_logits, dim=-1)
    actual = loss_token_stats(
        hidden,
        mask,
        norm_weight=norm_weight,
        lm_head_weight=lm_head,
        norm_eps=1e-6,
        loss_type=loss_type,
        target_log_probs=target_log_probs,
        target_argmax=target_logits.argmax(dim=-1),
    )
    actual[0].backward()
    for actual_value, expected_value in zip(actual, ref, strict=True):
        torch.testing.assert_close(actual_value, expected_value, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="exactly one"):
        loss_token_stats(
            hidden.detach(),
            mask,
            norm_weight=norm_weight,
            lm_head_weight=lm_head,
            norm_eps=1e-6,
            target_logits=target_logits,
            target_log_probs=target_log_probs,
        )
