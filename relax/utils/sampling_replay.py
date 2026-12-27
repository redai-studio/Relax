# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Capture SGLang sampling support and behavior log-probabilities."""

import math
from argparse import Namespace
from typing import Any

import numpy as np

from relax.utils.sampling_mask import RolloutSamplingMask
from relax.utils.types import Sample


def validate_sampling_replay_args(args: Namespace) -> None:
    if not getattr(args, "use_rollout_sampling_replay", False):
        if getattr(args, "sampling_replay_compact_logprobs", False):
            raise ValueError("--sampling-replay-compact-logprobs requires --use-rollout-sampling-replay")
        return
    if args.train_backend != "megatron" or args.loss_type != "policy_loss":
        raise ValueError("sampling replay requires Megatron policy_loss")
    if args.advantage_estimator == "score_centering" or args.use_opd:
        raise ValueError("sampling replay requires standard policy scoring without Score Centering or OPD")
    if args.multimodal_keys and set(args.multimodal_keys) != {"image"}:
        raise ValueError("sampling replay supports text and standard image inputs only")
    if args.custom_convert_samples_to_train_data_path:
        raise ValueError("sampling replay does not support custom_convert_samples_to_train_data_path")
    if args.custom_generate_function_path:
        raise ValueError("sampling replay does not support custom_generate_function_path")
    if args.use_agentic_rollout:
        raise ValueError("sampling replay does not support use_agentic_rollout")
    if args.rollout_external:
        raise ValueError("sampling replay does not support rollout_external")
    if args.rollout_engine_class_path:
        raise ValueError("sampling replay does not support rollout_engine_class_path")
    if args.rollout_function_path != "relax.engine.rollout.sglang_rollout.generate_rollout":
        raise ValueError("sampling replay requires the standard SGLang rollout")
    temperature = args.rollout_temperature
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 1e-6
    ):
        raise ValueError("sampling replay requires finite rollout_temperature >= 1e-6")

    if args.debug_train_only or args.load_debug_rollout_data is not None:
        return

    if args.sglang_config:
        raise ValueError("sampling replay does not support sglang_config")
    if args.sglang_speculative_algorithm:
        raise ValueError("sampling replay does not support speculative decoding")
    if args.sglang_sampling_backend != "pytorch":
        raise ValueError("sampling replay requires --sglang-sampling-backend pytorch for native support capture")
    if not isinstance(args.rollout_top_k, int) or args.rollout_top_k < 1:
        raise ValueError("sampling replay requires finite positive rollout_top_k (SGLang support capture limit)")
    if not 0 < args.rollout_top_p <= 1:
        raise ValueError("sampling replay requires 0 < rollout_top_p <= 1")


def configure_sampling_replay_request(args: Namespace, payload: dict[str, Any]) -> None:
    """Request native support for the configured sampling distribution."""
    sampling = {
        "temperature": args.rollout_temperature,
        "top_p": args.rollout_top_p,
        "top_k": args.rollout_top_k,
        **payload["sampling_params"],
    }
    if sampling["temperature"] != args.rollout_temperature:
        raise ValueError("sampling replay requires the same rollout_temperature on every request")
    if sampling["top_k"] != args.rollout_top_k or sampling["top_p"] != args.rollout_top_p:
        raise ValueError("sampling replay request top-p/top-k must match rollout configuration")
    if sampling.get("no_stop_trim", True) is not True:
        raise ValueError("sampling replay requires no_stop_trim to preserve token/support alignment")
    for key, default in (("frequency_penalty", 0), ("presence_penalty", 0), ("repetition_penalty", 1)):
        if sampling.get(key, default) != default:
            raise ValueError(f"sampling replay does not support {key}: actor logits would differ")
        sampling[key] = default
    if payload.get("custom_logit_processor") or sampling.get("logit_bias"):
        raise ValueError("sampling replay does not support custom logits processors or logit_bias")
    payload["return_logprob"] = True
    payload["return_sampling_mask"] = True
    payload["sampling_logprobs_mode"] = "support"
    sampling["no_stop_trim"] = True
    payload["sampling_params"] = sampling


def sampling_replay_prefix(sample: Sample) -> RolloutSamplingMask:
    mask = sample.rollout_sampling_mask
    if mask is None:
        if sample.response_length:
            raise ValueError("sampling replay continuation is missing its prefix support")
        mask = RolloutSamplingMask.from_rows([])
    if len(mask) != sample.response_length or len(sample.rollout_log_probs or []) != sample.response_length:
        raise ValueError("sampling replay prefix support/logprobs must match response_length")
    return mask


def parse_sampling_replay_response(
    output: dict[str, Any], *, top_k: int
) -> tuple[list[int], list[float], RolloutSamplingMask]:
    """Return sampled IDs, behavior log-probabilities, and CSR support."""
    meta = output["meta_info"]
    pairs = meta.get("output_token_logprobs")
    rows = meta.get("output_token_sampling_mask")
    support_log_probs = meta.get("output_token_sampling_logprobs")
    if not all(isinstance(values, list) for values in (pairs, rows, support_log_probs)):
        raise ValueError(
            f"sampling replay requires native support/logprobs for every token: {meta.get('finish_reason')}"
        )
    if any(not isinstance(pair, (list, tuple)) or len(pair) < 2 for pair in pairs):
        raise ValueError("sampling replay received malformed output_token_logprobs")
    tokens = [pair[1] for pair in pairs]
    n = len(tokens)
    if output.get("output_ids", tokens) != tokens or meta.get("completion_tokens", n) != n:
        raise ValueError("sampling replay output tokens and completion count disagree")
    if len(rows) != n or len(support_log_probs) != n or meta.get("output_token_sampling_mask_length", n) != n:
        raise ValueError("sampling replay support rows must match generated tokens")
    sampled_logprobs = []
    for token, row, values in zip(tokens, rows, support_log_probs, strict=True):
        ids, logprobs = np.asarray(row), np.asarray(values, dtype=np.float64)
        if ids.ndim != 1 or not 0 < len(ids) <= top_k or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("sampling replay requires nonempty integer support bounded by top_k")
        if (ids < 0).any() or (ids > np.iinfo(np.int32).max).any() or len(np.unique(ids)) != len(ids):
            raise ValueError("sampling replay support IDs must be unique nonnegative int32")
        if type(token) is not int or (matches := np.flatnonzero(ids == token)).size != 1:
            raise ValueError("sampling replay sampled token is absent from support")
        if logprobs.shape != ids.shape or not np.isfinite(logprobs).all() or (logprobs > 1e-6).any():
            raise ValueError("sampling replay requires per-support finite behavior logprobs")
        if not np.isclose(np.exp(logprobs).sum(), 1.0, atol=1e-5, rtol=1e-5):
            raise ValueError("sampling replay behavior probabilities must normalize on saved support")
        sampled_logprobs.append(float(logprobs[matches[0]]))
    return tokens, sampled_logprobs, RolloutSamplingMask.from_rows(rows)
