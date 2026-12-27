# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import copy
import importlib
import math
import pickle
import sys
import warnings
from types import ModuleType, SimpleNamespace

import numpy as np
import pybase64
import pytest

from relax.utils.score_centering import (
    append_score_centering_candidates,
    configure_score_centering_request,
    parse_score_centering_response,
    resolve_score_centering_vocab_size,
    validate_score_centering_sample,
)
from relax.utils.types import Sample


def _args(**overrides):
    values = dict(
        use_opd=False,
        advantage_estimator="score_centering",
        rollout_temperature=0.7,
        rollout_top_logprobs_num=2,
        sglang_speculative_algorithm=None,
        score_centering_vocab_size=8,
        use_rollout_indexer_replay=False,
        lora_rank=0,
        lora_adapter_mode=False,
        custom_convert_samples_to_train_data_path=None,
        rollout_external=False,
        debug_train_only=False,
        train_backend="megatron",
        sglang_config=None,
        prefill_num_servers=None,
        rollout_engine_class_path=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _metadata():
    return {
        "output_token_logprobs": [[math.log(0.2), 4, None], [math.log(0.6), 2, None]],
        "output_top_logprobs": [
            [[math.log(0.5), 1, None], [math.log(0.3), 2, None]],
            [[math.log(0.6), 2, None], [math.log(0.3), 3, None]],
        ],
        "finish_reason": {"type": "abort"},
    }


def _packed_metadata(meta):
    meta = copy.deepcopy(meta)
    for prefix in ("output_token_logprobs", "output_top_logprobs"):
        rows = meta.pop(prefix)
        if prefix == "output_top_logprobs":
            meta[f"{prefix}_k"] = [len(row) for row in rows]
            rows = [entry for row in rows for entry in row]
        for column, field, dtype in ((0, "val", np.float32), (1, "idx", np.int32)):
            values = np.asarray([entry[column] for entry in rows], dtype=dtype)
            meta[f"{prefix}_{field}_b64"] = pybase64.b64encode(values.tobytes()).decode("ascii")
    return meta


def test_score_centering_capture_decodes_base64_head_and_tail_sample():
    expected = parse_score_centering_response(_metadata(), 2, vocab_size=8)
    actual = parse_score_centering_response(_packed_metadata(_metadata()), 2, expected_tokens=[4, 2], vocab_size=8)
    assert actual[0] == expected[0]
    np.testing.assert_allclose(actual[1], expected[1])
    np.testing.assert_array_equal(actual[2], expected[2])
    np.testing.assert_allclose(actual[3], expected[3])


@pytest.mark.parametrize("packed", [False, True])
def test_score_centering_capture_preserves_padding_and_signed_zero(packed):
    meta = {
        "output_token_logprobs": [[-0.0, 2]],
        "output_top_logprobs": [[[-np.inf, 4, None], [-0.0, 2]]],
    }
    response = _packed_metadata(meta) if packed else meta
    tokens, sampled, ids, logprobs, complete = parse_score_centering_response(
        response, 2, return_support_complete=True
    )
    assert tokens == [2] and len(sampled) == 1 and np.signbit(sampled[0])
    assert ids.tolist() == [[-1, 2]] and complete.tolist() == [False]
    assert logprobs.tobytes() == np.array([[-np.inf, -0.0]], dtype=np.float32).tobytes()

    meta["output_top_logprobs"][0][0][1] = -1
    with pytest.raises(ValueError, match="position 0: invalid candidate token ID"):
        parse_score_centering_response(_packed_metadata(meta) if packed else meta, 2)


@pytest.mark.parametrize("token_id", [1.5, "1", 2**32])
def test_score_centering_capture_rejects_json_ids_before_numpy_conversion(token_id):
    meta = _metadata()
    meta["output_top_logprobs"][1][0][1] = token_id
    with pytest.raises(ValueError, match="position 1: invalid candidate token ID"):
        parse_score_centering_response(meta, 2)


@pytest.mark.parametrize("change", ["missing_ids", "short_values", "row_lengths", "sample_alignment"])
def test_score_centering_capture_rejects_misaligned_base64(change):
    meta = _packed_metadata(_metadata())
    if change == "missing_ids":
        del meta["output_token_logprobs_idx_b64"]
    elif change == "short_values":
        meta["output_top_logprobs_val_b64"] = pybase64.b64encode(np.zeros(3, dtype=np.float32).tobytes()).decode()
    elif change == "row_lengths":
        meta["output_top_logprobs_k"] = [1, 3]
    else:
        meta["output_token_logprobs_idx_b64"] = pybase64.b64encode(np.array([2, 4], dtype=np.int32).tobytes()).decode()
    with pytest.raises(ValueError, match="Score Centering"):
        parse_score_centering_response(meta, 2, expected_tokens=[4, 2], vocab_size=8)


def _sample():
    tokens, sampled, ids, logprobs = parse_score_centering_response(_metadata(), 2, vocab_size=8)
    return Sample(
        index=7,
        tokens=[0, *tokens],
        response_length=2,
        rollout_log_probs=sampled,
        rollout_topk_token_ids=ids,
        rollout_topk_log_probs=logprobs,
    )


def test_score_centering_capture_uses_head_q_without_renormalizing_and_keeps_tail_sample():
    sample = _sample()
    np.testing.assert_allclose(np.exp(sample.rollout_topk_log_probs).sum(-1), [0.8, 0.9])
    assert sample.rollout_log_probs[0] == pytest.approx(math.log(0.2))
    assert 4 not in sample.rollout_topk_token_ids[0]
    validate_score_centering_sample(sample, 2, vocab_size=8)
    restored = Sample.from_dict(pickle.loads(pickle.dumps(sample.to_dict())))
    np.testing.assert_array_equal(restored.rollout_topk_token_ids, sample.rollout_topk_token_ids)
    np.testing.assert_array_equal(restored.rollout_topk_log_probs, sample.rollout_topk_log_probs)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("support_logprobs", [False, True])
def test_score_centering_capture_filtered_support_uses_actual_sampled_probability(packed, support_logprobs):
    meta = {
        "output_token_logprobs": [[math.log(0.14), 4, None]],
        "output_token_sampling_mask": [[4, 1, 2]],
        "output_token_sampling_logprobs": [math.log(0.2)],
        "output_top_logprobs": [[[math.log(0.35), 1], [math.log(0.21), 2]]],
    }
    if support_logprobs:
        meta["output_token_sampling_logprobs"] = [[math.log(0.2), math.log(0.5), math.log(0.3)]]
    response = _packed_metadata(meta) if packed else meta
    tokens, sampled, ids, logprobs, coverage = parse_score_centering_response(
        response, 2, sampling_mode="support", vocab_size=8, return_support_complete=True
    )
    np.testing.assert_array_equal(coverage, [False])
    assert tokens == [4]
    assert sampled == pytest.approx([math.log(0.2)])
    np.testing.assert_array_equal(ids, [[1, 2]])
    np.testing.assert_allclose(np.exp(logprobs), [[0.5, 0.3]])
    meta["output_top_logprobs"][0].extend([[math.log(0.14), 4], [math.log(0.1), 5]])
    response = _packed_metadata(meta) if packed else meta
    _, _, ids, logprobs, coverage = parse_score_centering_response(
        response, 4, sampling_mode="support", vocab_size=8, return_support_complete=True
    )
    np.testing.assert_array_equal(coverage, [support_logprobs])
    np.testing.assert_array_equal(ids, [[1, 2, 4, -1]])
    assert np.isneginf(logprobs[0, 3])


@pytest.mark.parametrize("change", ["missing", "short", "duplicate", "nan", "mass", "mismatch", "vocab"])
def test_score_centering_capture_rejects_corrupt_probability_metadata(change):
    meta = _metadata()
    if change == "missing":
        del meta["output_top_logprobs"]
    elif change == "short":
        meta["output_top_logprobs"][0].pop()
    elif change == "duplicate":
        meta["output_top_logprobs"][0][1][1] = 1
    elif change == "nan":
        meta["output_top_logprobs"][0][0][0] = float("nan")
    elif change == "mass":
        meta["output_top_logprobs"][0][0][0] = math.log(0.9)
    elif change == "mismatch":
        meta["output_token_logprobs"][1][0] = math.log(0.5)
    elif change == "vocab":
        meta["output_top_logprobs"][0][0][1] = 8
    with pytest.raises(ValueError, match="Score Centering"):
        parse_score_centering_response(meta, 2, vocab_size=8)


def test_score_centering_capture_uses_real_support_at_tied_top_k_boundary():
    meta = {
        "output_token_logprobs": [[math.log(0.4), 0]],
        "output_top_logprobs": [[[math.log(0.4), 0], [math.log(0.2), 2]]],
        "output_token_sampling_mask": [[0, 2]],
        "output_token_sampling_logprobs": [math.log(2 / 3)],
    }
    _, _, ids, logprobs, coverage = parse_score_centering_response(
        meta, 2, sampling_mode="support", return_support_complete=True
    )
    np.testing.assert_array_equal(ids, [[0, 2]])
    np.testing.assert_allclose(np.exp(logprobs), [[2 / 3, 1 / 3]])
    np.testing.assert_array_equal(coverage, [False])

    meta["output_token_sampling_mask"] = [[0, 1]]
    meta["output_token_sampling_logprobs"] = [[math.log(2 / 3), math.log(1 / 3)]]
    _, sampled, ids, logprobs, coverage = parse_score_centering_response(
        meta, 2, sampling_mode="support", return_support_complete=True
    )
    assert sampled == pytest.approx([math.log(2 / 3)])
    np.testing.assert_array_equal(ids, [[0, -1]])
    np.testing.assert_allclose(np.exp(logprobs), [[2 / 3, 0]])
    np.testing.assert_array_equal(coverage, [False])

    del meta["output_top_logprobs"]
    _, sampled, ids, logprobs, coverage = parse_score_centering_response(
        meta, 2, sampling_mode="native_support", return_support_complete=True
    )
    np.testing.assert_array_equal(ids, [[0, 1]])
    np.testing.assert_allclose(logprobs, [[math.log(2 / 3), math.log(1 / 3)]])
    assert sampled == pytest.approx([math.log(2 / 3)])
    np.testing.assert_array_equal(coverage, [True])


def test_score_centering_capture_near_unit_mass_does_not_prove_complete_support():
    meta = {
        "output_token_logprobs": [[math.log(0.7999992), 1]],
        "output_top_logprobs": [[[math.log(0.7999992), 1]]],
        "output_token_sampling_mask": [[1, 2]],
        "output_token_sampling_logprobs": [[math.log(0.999999), math.log(0.000001)]],
    }
    _, _, _, head, coverage = parse_score_centering_response(
        meta, 1, sampling_mode="support", return_support_complete=True
    )
    assert np.isclose(np.exp(head).sum(), 1.0)
    np.testing.assert_array_equal(coverage, [False])


def test_score_centering_capture_requires_complete_actual_support_metadata():
    with pytest.raises(ValueError, match="actual behavior q"):
        parse_score_centering_response(_metadata(), 2, sampling_mode="support")
    meta = {
        "output_token_logprobs": [[-1.0, 2]],
        "output_token_sampling_mask": [[1, 2]],
        "output_token_sampling_logprobs": [-0.9],
        "output_top_logprobs": [[[-1.0, 2], [-1.1, 1]]],
    }
    with pytest.raises(ValueError, match="complete sampling support must sum to 1"):
        parse_score_centering_response(meta, 2, sampling_mode="support")


def test_score_centering_capture_singleton_support_handles_argmax_topk_ties():
    meta = {
        "output_token_logprobs": [[math.log(0.5), 1]],
        "output_top_logprobs": [[[math.log(0.5), 2]]],
        "output_token_sampling_mask": [[1]],
        "output_token_sampling_logprobs": [[0.0]],
    }
    _, sampled, ids, logprobs, coverage = parse_score_centering_response(
        meta, 1, sampling_mode="support", return_support_complete=True
    )
    np.testing.assert_array_equal(coverage, [True])
    assert sampled == [0.0]
    np.testing.assert_array_equal(ids, [[1]])
    np.testing.assert_array_equal(logprobs, [[0.0]])


def test_score_centering_capture_empty_abort_and_token_alignment():
    _, sampled, ids, logprobs = parse_score_centering_response({}, 3, expected_tokens=[])
    assert sampled == [] and ids.shape == logprobs.shape == (0, 3)
    with pytest.raises(ValueError, match="do not match"):
        parse_score_centering_response(_metadata(), 2, expected_tokens=[2, 4])


def test_score_centering_capture_observation_rows_and_partial_append():
    sample = _sample()
    sample.tokens.append(6)
    sample.response_length += 1
    sample.rollout_log_probs.append(0.0)
    sample.loss_mask = [1, 1, 0]
    append_score_centering_candidates(
        sample, np.full((1, 2), -1, dtype=np.int32), np.full((1, 2), -np.inf, dtype=np.float32)
    )
    tokens, sampled, ids, logprobs = parse_score_centering_response(_metadata(), 2)
    sample.tokens.extend(tokens)
    sample.response_length += len(tokens)
    sample.rollout_log_probs.extend(sampled)
    sample.loss_mask.extend([1, 1])
    append_score_centering_candidates(sample, ids, logprobs)
    validate_score_centering_sample(sample, 2, vocab_size=8)
    np.testing.assert_array_equal(sample.rollout_topk_token_ids, [[1, 2], [2, 3], [-1, -1], [1, 2], [2, 3]])
    sample.loss_mask[2] = 1
    with pytest.raises(ValueError, match="sample 7, position 2"):
        validate_score_centering_sample(sample, 2, vocab_size=8)


@pytest.mark.parametrize("overrides", [{"top_p": 0.9, "top_k": 4}, {"top_k": 3}, {"min_p": 0.1, "top_k": 4}])
def test_score_centering_capture_request_selects_behavior_support_for_filters(overrides):
    payload = {"sampling_params": overrides.copy()}
    assert configure_score_centering_request(_args(sglang_sampling_backend="pytorch"), payload) == "support"
    assert payload["return_sampling_mask"] and payload["sampling_logprobs_mode"] == "support"
    assert payload["top_logprobs_num"] == 2
    assert all(payload["sampling_params"][key] == value for key, value in overrides.items())


@pytest.mark.parametrize("backend", [None, "flashinfer"])
@pytest.mark.parametrize("min_p", [0.0, 0.1])
def test_score_centering_capture_rejects_top_p_with_batch_dependent_support(backend, min_p):
    # For [0.4, 0.3, 0.2, 0.1], top_k=2 then renormalized top_p=0.5
    # keeps only token 0. The reported joint support instead keeps 0 and 1.
    # min_p=0 is also unsafe: another request can enable the batch min-p path.
    payload = {"sampling_params": {"top_k": 2, "top_p": 0.5, "min_p": min_p}}
    with pytest.raises(ValueError, match="batch.*min-p"):
        configure_score_centering_request(_args(sglang_sampling_backend=backend), payload)
    assert "return_sampling_mask" not in payload


@pytest.mark.parametrize("backend", [None, "flashinfer", "pytorch"])
@pytest.mark.parametrize("min_p", [0.0, 0.1])
def test_score_centering_capture_top_k_min_p_without_top_p_is_batch_independent(backend, min_p):
    payload = {"sampling_params": {"top_k": 2, "top_p": 1.0, "min_p": min_p}}
    configure_score_centering_request(_args(sglang_sampling_backend=backend), payload)
    if backend == "pytorch":
        assert "top_logprobs_num" not in payload
    else:
        assert payload["top_logprobs_num"] == 2
    assert payload.get("sampling_logprobs_mode") == ("support" if backend == "pytorch" else None)


def _native_response():
    return {
        "output_token_logprobs": [[math.log(0.4), 3], [math.log(0.7), 2]],
        "output_token_sampling_mask": [[1, 3], [2]],
        "output_token_sampling_logprobs": [[math.log(0.45), math.log(0.55)], [0.0]],
    }


@pytest.mark.parametrize("dtype_name,tolerance", [("float32", 1e-6), ("float64", 1e-14)])
def test_native_candidates_preserve_complete_head_loss_and_logits_gradient(dtype_name, tolerance):
    import torch

    from relax.algorithms.score_centering import compute_score_centering_loss

    meta = _native_response()
    payload = {"sampling_params": {"top_p": 0.95, "top_k": 3}, "top_logprobs_num": 128}
    mode = configure_score_centering_request(
        _args(sglang_sampling_backend="pytorch", rollout_top_logprobs_num=128), payload
    )
    assert mode == "native_support" and "top_logprobs_num" not in payload
    assert payload["return_sampling_mask"] and payload["sampling_logprobs_mode"] == "support"
    actual = parse_score_centering_response(
        meta, 128, sampling_mode=mode, expected_tokens=[3, 2], return_support_complete=True
    )
    # Complete legacy head, with the native pair in reverse order and a tied singleton outside the head.
    filler = [[math.log(0.0001), i] for i in range(4, 132)]
    old = dict(meta, output_top_logprobs=[[[math.log(0.4), 3], [math.log(0.3), 1], *filler[:126]], filler])
    reference = parse_score_centering_response(old, 128, sampling_mode="support", return_support_complete=True)
    np.testing.assert_array_equal(actual[2][:, :2], [[1, 3], [2, -1]])
    np.testing.assert_array_equal(actual[4], [True, True])
    assert actual[1] == pytest.approx([math.log(0.55), 0.0])
    dtype = getattr(torch, dtype_name)

    def score(parsed):
        tokens, selected, ids, q, complete = parsed
        logits = torch.linspace(-1, 1, 264, dtype=dtype).reshape(2, 132).requires_grad_()
        logp = logits.log_softmax(-1)
        loss, _ = compute_score_centering_loss(
            log_probs=logp[torch.arange(2), tokens],
            advantages=torch.tensor([0.8, -1.2], dtype=dtype),
            rollout_log_probs=torch.tensor(selected, dtype=dtype),
            train_topk_log_probs=logp.gather(1, torch.from_numpy(ids).long().clamp_min(0)),
            rollout_topk_log_probs=torch.from_numpy(q).to(dtype),
            support_complete=torch.from_numpy(complete),
            loss_mask=torch.ones(2, dtype=dtype),
        )
        return loss, torch.autograd.grad(loss.sum(), logits)[0]

    for got, expected in zip(score(actual), score(reference), strict=True):
        torch.testing.assert_close(got, expected, atol=tolerance, rtol=0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("output_token_sampling_logprobs", None),
        ("output_token_sampling_logprobs", [[0.0], [0.0]]),
        ("output_token_sampling_logprobs", [[-1.0, -1.0], [0.0]]),
        ("output_token_sampling_mask", [[3, 3], [2]]),
        ("output_token_sampling_mask", [[1, 4], [2]]),
    ],
)
def test_native_candidates_reject_incomplete_response(field, value):
    meta = _native_response()
    if value is None:
        del meta[field]
    else:
        meta[field] = value
    with pytest.raises(ValueError, match="Score Centering"):
        parse_score_centering_response(meta, 128, sampling_mode="native_support")


@pytest.mark.parametrize(
    "override",
    [{"rollout_external": True}, {"sglang_config": "engine.yaml"}, {"rollout_engine_class_path": "custom.Engine"}],
)
def test_score_centering_capture_keeps_legacy_request_for_unverified_backend(override):
    payload = {"sampling_params": {"top_k": 2}}
    assert (
        configure_score_centering_request(_args(sglang_sampling_backend="pytorch", **override), payload) == "support"
    )
    assert "sampling_logprobs_mode" not in payload


def test_score_centering_capture_request_preserves_penalties_and_checks_temperature(monkeypatch):
    monkeypatch.delenv("SGLANG_RETURN_ORIGINAL_LOGPROB", raising=False)
    sampling = {"repetition_penalty": 1.1, "regex": "[a-z]+"}
    payload = {"sampling_params": sampling}
    assert configure_score_centering_request(_args(), payload) == "selected"
    assert payload["top_logprobs_num"] == 2 and payload["return_logprob"]
    assert payload["sampling_params"]["repetition_penalty"] == 1.1
    assert payload["sampling_params"]["regex"] == "[a-z]+"
    assert "temperature" not in sampling
    with pytest.raises(ValueError, match="same positive"):
        configure_score_centering_request(_args(), {"sampling_params": {"temperature": 1.0}})
    monkeypatch.setenv("SGLANG_RETURN_ORIGINAL_LOGPROB", "1")
    with pytest.raises(ValueError, match="pre-temperature"):
        configure_score_centering_request(_args(), {"sampling_params": {}})
    disabled = {"sampling_params": {"temperature": 0}}
    assert configure_score_centering_request(_args(advantage_estimator="grpo"), disabled) is None
    assert disabled == {"sampling_params": {"temperature": 0}}


@pytest.mark.parametrize(
    "args,sampling,message",
    [
        (_args(rollout_temperature=1e-7), {}, "greedy"),
        (_args(sglang_speculative_algorithm="EAGLE"), {}, "per-accepted-token"),
        (_args(sglang_rl_on_policy_target="fsdp"), {}, "rounded BF16"),
        (_args(), {"top_p": 0.9}, "finite top_k"),
        (_args(sglang_sampling_backend="pytorch"), {"top_p": 0.95, "top_k": -1}, "finite top_k"),
        (_args(sglang_sampling_backend="ascend"), {"top_k": 2}, "ascend"),
    ],
)
def test_score_centering_capture_reports_specific_backend_probability_gaps(args, sampling, message):
    with pytest.raises(ValueError, match=message):
        configure_score_centering_request(args, {"sampling_params": sampling})


def test_score_centering_requires_matching_raw_images_and_training_features():
    sample = _sample()
    sample.multimodal_inputs = {"images": [object()]}
    with pytest.raises(ValueError, match="pixel_values"):
        validate_score_centering_sample(sample, 2, vocab_size=8)
    sample.multimodal_inputs = {"images": []}
    for features in (
        {"pixel_values": np.zeros((1, 3, 2, 2))},
        {"image_grid_thw": [[1, 2, 2]]},
        {"pixel_values": [], "other": [1]},
    ):
        sample.multimodal_train_inputs = features
        with pytest.raises(ValueError, match="matching rollout images"):
            validate_score_centering_sample(sample, 2, vocab_size=8)


def test_score_centering_capture_resolves_real_model_vocab_once(monkeypatch):
    from relax.utils import misc

    args = _args(hf_checkpoint="model", score_centering_vocab_size=None, vocab_size=128)
    calls = []
    monkeypatch.setattr(
        misc,
        "get_hf_config",
        lambda path: calls.append(path) or SimpleNamespace(text_config=SimpleNamespace(vocab_size=7)),
    )
    assert resolve_score_centering_vocab_size(args) == resolve_score_centering_vocab_size(args) == 7
    assert calls == ["model"]


@pytest.mark.parametrize("packed", [False, True])
def test_score_centering_native_generation_appends_resume_without_rescoring(monkeypatch, packed):
    """Run the real generate function with only its HTTP/processor boundary
    mocked."""
    from relax.engine.rollout import sglang_rollout

    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [0])
    state = SimpleNamespace(tokenizer=tokenizer, processor=None, opd_manager=None)
    calls = []

    async def post_generation(args, state, url, payload, headers, evaluation):
        calls.append(copy.deepcopy(payload))
        meta = _metadata()
        meta["output_token_sampling_mask"] = [[4, 1, 2], [2, 3]]
        assert payload["sampling_logprobs_mode"] == "support"
        meta["output_token_sampling_logprobs"] = [
            [math.log(0.2), math.log(0.5), math.log(0.3)],
            [math.log(0.6 / 0.9), math.log(0.3 / 0.9)],
        ]
        return {"text": "answer", "output_ids": [4, 2], "meta_info": _packed_metadata(meta) if packed else meta}

    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(sglang_rollout, "_post_generation", post_generation)
    args = _args(
        ci_test=False,
        sglang_router_ip="localhost",
        sglang_router_port=1,
        use_rollout_routing_replay=False,
        sglang_router_policy="round_robin",
        sglang_sampling_backend="pytorch",
        partial_rollout=True,
        mask_offpolicy_in_partial_rollout=True,
    )
    sample = Sample(prompt="prompt")
    sampling = {"max_new_tokens": 8, "temperature": 0.7, "top_k": 3}
    asyncio.run(sglang_rollout.generate(args, sample, sampling))
    sample.loss_mask = [0, 0]
    first_head = sample.rollout_topk_log_probs.copy()
    asyncio.run(sglang_rollout.generate(args, sample, sampling))
    assert calls[0]["top_logprobs_num"] == 2
    assert calls[1]["input_ids"] == [0, 4, 2]
    assert sample.tokens == [0, 4, 2, 4, 2] and sample.loss_mask == [0, 0, 1, 1]
    np.testing.assert_array_equal(sample.rollout_topk_log_probs[:2], first_head)
    np.testing.assert_array_equal(sample.rollout_topk_support_complete, [False, True, False, True])
    restored = Sample.from_dict(pickle.loads(pickle.dumps(sample.to_dict())))
    np.testing.assert_array_equal(restored.rollout_topk_support_complete, sample.rollout_topk_support_complete)
    validate_score_centering_sample(sample, 2, vocab_size=8)


def test_score_centering_converter_flattens_candidates_and_rejects_missing_fields(monkeypatch):
    tensordict = ModuleType("tensordict")
    tensordict.TensorDict = dict
    tensordict.TensorDictBase = dict
    monkeypatch.setitem(sys.modules, "tensordict", tensordict)
    monkeypatch.setattr(importlib.import_module("relax.utils"), "utils", None, raising=False)
    previous = sys.modules.pop("relax.utils.utils", None)
    try:
        module = importlib.import_module("relax.utils.utils")
        monkeypatch.setattr(module, "post_process_rewards", lambda args, samples: [0.0] * len(samples))
        args = _args(debug_train_only=True, multimodal_keys=None, use_opd=False)
        sample = _sample()
        data = module.convert_samples_to_train_data(args, [sample])
        assert data["rollout_topk_token_ids"][0].tolist() == [1, 2, 2, 3]
        assert data["rollout_topk_support_complete"][0].tolist() == [False, False]
        np.testing.assert_allclose(
            data["rollout_topk_log_probs"][0].reshape(2, 2).numpy(), sample.rollout_topk_log_probs
        )
        monkeypatch.setattr(module, "post_process_rewards", lambda args, samples: [[0.3, -0.2]] * len(samples))
        assert module.convert_samples_to_train_data(args, [sample])["rewards"] == [[0.3, -0.2]]
        args.custom_convert_samples_to_train_data_path = "custom.converter"
        monkeypatch.setattr(module, "load_function", lambda path: lambda args, samples: {"tokens": [[0, 4, 2]]})
        with pytest.raises(ValueError, match="custom converter omitted"):
            module.convert_samples_to_train_data(args, [sample])
        del data["rollout_topk_support_complete"]
        monkeypatch.setattr(module, "load_function", lambda path: lambda args, samples: data)
        # Custom converters own their input layout, including grouped samples.
        assert module.convert_samples_to_train_data(args, [[sample]]) is data
        assert data["rollout_topk_support_complete"][0].tolist() == [False, False]
        args.custom_convert_samples_to_train_data_path = None
        sample.rollout_topk_log_probs = None
        with pytest.raises(ValueError, match="rollout_topk_log_probs"):
            module.convert_samples_to_train_data(args, [sample])
    finally:
        sys.modules.pop("relax.utils.utils", None)
        if previous is not None:
            sys.modules["relax.utils.utils"] = previous


@pytest.mark.parametrize("layout", ["contiguous", "strided", "reversed", "read_only"])
def test_sc_tensordict_preserves_candidate_bytes_and_dtype(layout):
    import torch

    from relax.utils.utils import convert_samples_to_train_data

    sample = _sample()
    sample.rollout_topk_log_probs[1, 1] = math.log(0.4)
    sample.rollout_topk_support_complete = np.array([False, True])
    sample.reward = 0.5
    fields = {
        "rollout_topk_token_ids": torch.int32,
        "rollout_topk_log_probs": torch.float32,
        "rollout_topk_support_complete": torch.bool,
    }
    for field in fields:
        array = getattr(sample, field)
        if layout == "strided":
            array = np.repeat(array, 2, axis=0)[::2]
        elif layout == "reversed":
            array = array[::-1].copy()[::-1]
        elif layout == "read_only":
            array.setflags(write=False)
        setattr(sample, field, array)
    args = _args(
        debug_train_only=False,
        multimodal_keys=None,
        use_opd=False,
        reward_key=None,
        agentic_custom_advantage_path=None,
        custom_reward_post_process_path=None,
        rewards_normalization=False,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*not writable.*|.*not writeable.*")
        batch = convert_samples_to_train_data(args, [sample])
    for field, dtype in fields.items():
        row = batch[field].unbind()[0]
        assert row.dtype == dtype
        assert row.numpy().tobytes() == getattr(sample, field).tobytes()


@pytest.mark.parametrize(("dump_path", "train_only"), [("rollout.pt", False), (None, True)])
def test_sampling_replay_debug_validates_training_without_a_sampler(dump_path, train_only):
    from relax.utils.sampling_replay import validate_sampling_replay_args

    args = _args(
        use_rollout_sampling_replay=True,
        loss_type="policy_loss",
        advantage_estimator="grpo",
        multimodal_keys=None,
        rollout_function_path="relax.engine.rollout.sglang_rollout.generate_rollout",
        rollout_top_k=-1,
        rollout_top_p=1.0,
        custom_generate_function_path=None,
        use_agentic_rollout=False,
        rollout_engine_class_path=None,
        load_debug_rollout_data=dump_path,
        debug_train_only=train_only,
    )
    validate_sampling_replay_args(args)
    for override, error in (
        (
            {"use_rollout_sampling_replay": False, "sampling_replay_compact_logprobs": True},
            "requires --use-rollout-sampling-replay",
        ),
        ({"rollout_temperature": 0.0}, "rollout_temperature"),
        ({"advantage_estimator": "score_centering"}, "Score Centering or OPD"),
        ({"use_opd": True}, "Score Centering or OPD"),
    ):
        with pytest.raises(ValueError, match=error):
            validate_sampling_replay_args(SimpleNamespace(**(vars(args) | override)))


def test_sampling_replay_packs_empty_and_generated_rows_without_losing_boundaries():
    import torch

    from relax.utils.sampling_mask import RolloutSamplingMask
    from relax.utils.utils import convert_samples_to_train_data

    args = _args(
        advantage_estimator="grpo",
        use_rollout_sampling_replay=True,
        reward_key=None,
        rewards_normalization=False,
        agentic_custom_advantage_path=None,
        custom_reward_post_process_path=None,
        multimodal_keys=None,
    )
    samples = [
        Sample(
            index=i,
            prompt="p",
            tokens=[1, *tokens],
            response_length=len(tokens),
            reward=0.0,
            rollout_sampling_mask=RolloutSamplingMask.from_rows(rows),
            rollout_log_probs=q,
        )
        for i, (tokens, rows, q) in enumerate([([], [], []), ([2, 3], [[2], [1, 3]], [0.0, math.log(0.5)])])
    ]
    batch = convert_samples_to_train_data(args, samples)
    for field, dtype, expected in (
        ("rollout_sampling_mask_ids", torch.int32, [[], [2, 1, 3]]),
        ("rollout_sampling_mask_offsets", torch.int64, [[0], [0, 1, 3]]),
    ):
        assert batch[field].dtype == dtype
        assert [row.tolist() for row in batch[field].unbind()] == expected
    assert [len(q) for q in batch["rollout_log_probs"].unbind()] == [0, 2]
