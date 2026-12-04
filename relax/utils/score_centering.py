# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Capture and validate Score Centering behavior probabilities on the CPU."""

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pybase64

from relax.utils.types import Sample


SCORE_CENTERING_FIELDS = ("rollout_topk_token_ids", "rollout_topk_log_probs")
SCORE_CENTERING_TRAIN_FIELDS = (*SCORE_CENTERING_FIELDS, "rollout_topk_support_complete")
_PROBABILITY_TOLERANCE = 1e-5


def score_centering_enabled(args: Any) -> bool:
    return getattr(args, "advantage_estimator", None) == "score_centering"


def resolve_score_centering_vocab_size(args: Any) -> int:
    """Cache the model's real output vocabulary, excluding Megatron padding."""
    vocab_size = getattr(args, "score_centering_vocab_size", None)
    if vocab_size is None:
        # Rollout and queue workers may not have registered a local composite model with AutoConfig.
        config_path = Path(args.hf_checkpoint) / "config.json"
        if config_path.is_file():
            with config_path.open() as source:
                config = json.load(source)
            vocab_size = (config.get("text_config") or config).get("vocab_size")
    if vocab_size is None:
        from relax.utils.misc import get_hf_config

        config = get_hf_config(args.hf_checkpoint)
        config = getattr(config, "text_config", config)
        vocab_size = int(config.vocab_size)
    if vocab_size <= 0:
        raise ValueError("Score Centering requires a positive model vocabulary size")
    args.score_centering_vocab_size = int(vocab_size)
    return args.score_centering_vocab_size


def configure_score_centering_request(args: Any, payload: dict[str, Any]) -> str | None:
    """Request probabilities of the actual per-call sampler, without changing
    it.

    Use native candidates when the complete support fits the training head.
    """
    if not score_centering_enabled(args):
        return None
    k = int(args.rollout_top_logprobs_num)
    if k <= 0:
        raise ValueError("Score Centering requires --rollout-top-logprobs-num > 0")
    temperature = float(args.rollout_temperature)
    sampling = dict(payload["sampling_params"])
    for key, default in (("temperature", temperature), ("top_p", 1.0), ("top_k", -1), ("min_p", 0.0)):
        if sampling.get(key) is None:
            sampling[key] = default
    if not math.isfinite(temperature) or temperature <= 0 or float(sampling["temperature"]) != temperature:
        raise ValueError("Score Centering requires the same positive rollout_temperature on every generation call")
    if temperature < 1e-6:
        raise ValueError(
            "SGLang maps temperature < 1e-6 to greedy sampling; returned softmax logprobs are not behavior q"
        )
    if temperature != 1.0 and os.environ.get("SGLANG_RETURN_ORIGINAL_LOGPROB", "0").lower() in {"1", "true"}:
        raise ValueError(
            "Score Centering requires SGLANG_RETURN_ORIGINAL_LOGPROB=0: pre-temperature logprobs are not behavior q"
        )
    if getattr(args, "sglang_rl_on_policy_target", None):
        raise ValueError(
            "SGLang rl_on_policy_target returns rounded BF16 logprobs without the sampling normalization; "
            "Score Centering requires normalized behavior q"
        )
    if getattr(args, "sglang_speculative_algorithm", None):
        raise ValueError(
            "SGLang v0.5.17 does not return per-accepted-token sampling support probabilities for speculative "
            "decoding; Score Centering requires aligned behavior q"
        )
    top_k = int(sampling["top_k"])
    filtered = float(sampling["top_p"]) < 1 or top_k > 0 or float(sampling["min_p"]) > 0
    if filtered and top_k <= 0:
        raise ValueError(
            "SGLang return_sampling_mask requires finite top_k to return behavior q for top-p/min-p filtering"
        )
    if filtered and getattr(args, "sglang_sampling_backend", None) == "ascend":
        raise ValueError("SGLang ascend sampling does not return the sampling support required to recover behavior q")
    if float(sampling["top_p"]) < 1 and getattr(args, "sglang_sampling_backend", None) != "pytorch":
        # FlashInfer switches to sequential top-k/top-p renormalization when
        # ANY request enables min-p, but SGLang reports joint-filter support.
        # Checking only this request's min_p cannot ensure truthful behavior q.
        raise ValueError(
            "Score Centering top-p filtering requires --sglang-sampling-backend pytorch: "
            "SGLang's batch-level min-p path can return incorrect behavior support with FlashInfer, "
            "even for a request with min_p=0; alternatively set top_p=1"
        )
    payload["sampling_params"] = sampling
    payload["return_logprob"] = True
    payload.pop("sampling_logprobs_mode", None)
    if filtered:
        payload["return_sampling_mask"] = True
        # The PyTorch sampler captures its actual support. The fused FlashInfer
        # path can reconstruct it, and engine overrides can change the backend.
        if getattr(args, "sglang_sampling_backend", None) == "pytorch" and not (
            args.rollout_external or args.sglang_config or getattr(args, "rollout_engine_class_path", None)
        ):
            payload["sampling_logprobs_mode"] = "support"
            if 0 < top_k <= k:
                payload.pop("top_logprobs_num", None)
                return "native_support"
    payload["top_logprobs_num"] = k
    return "support" if filtered else "selected"


def _decode_logprob_arrays(meta_info: Mapping[str, Any], prefix: str) -> tuple[np.ndarray, np.ndarray]:
    values = np.frombuffer(pybase64.b64decode(meta_info[f"{prefix}_val_b64"], validate=True), dtype=np.float32)
    encoded_ids = meta_info.get(f"{prefix}_idx_b64")
    if encoded_ids is None:
        raise ValueError(f"Score Centering requires {prefix}_idx_b64 alongside encoded probabilities")
    ids = np.frombuffer(pybase64.b64decode(encoded_ids, validate=True), dtype=np.int32)
    if values.size != ids.size:
        raise ValueError(f"Score Centering {prefix} encoded values and token IDs differ in length")
    return values, ids


def _top_logprob_arrays(meta_info: Mapping[str, Any], n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    rows = meta_info.get("output_top_logprobs")
    if rows is None and "output_top_logprobs_val_b64" in meta_info:
        values, ids = _decode_logprob_arrays(meta_info, "output_top_logprobs")
        if values.size != n * k or meta_info.get("output_top_logprobs_k") != [k] * n:
            raise ValueError("Score Centering encoded output_top_logprobs must contain exactly K entries per token")
        ids = ids.reshape(n, k).copy()
        invalid_rows = np.flatnonzero((ids < 0).any(axis=1))
        if invalid_rows.size:
            raise ValueError(f"Score Centering position {invalid_rows[0]}: invalid candidate token ID")
        logprobs = values.reshape(n, k).copy()
        ids[np.isneginf(logprobs)] = -1
        return ids, logprobs

    if n and (rows is None or len(rows) != n):
        raise ValueError("Score Centering requires output_top_logprobs for every generated token")
    if rows is not None and len(rows) != n:
        raise ValueError("Score Centering output_top_logprobs row count differs from generated token count")
    ids = np.empty((n, k), dtype=np.int32)
    logprobs = np.empty((n, k), dtype=np.float32)
    max_id = int(np.iinfo(np.int32).max)
    for position, row in enumerate(rows or []):
        if row is None or len(row) != k:
            raise ValueError(
                f"Score Centering position {position}: output_top_logprobs must contain exactly K entries"
            )
        row_ids, row_values = [], []
        for entry in row:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                raise ValueError(f"Score Centering position {position}: malformed output_top_logprobs entry")
            token_id, value = entry[1], float(entry[0])
            if (
                type(token_id) is not int and not isinstance(token_id, (int, np.integer))
            ) or not 0 <= token_id <= max_id:
                raise ValueError(f"Score Centering position {position}: invalid candidate token ID")
            # Test the wire value before rounding to float32: only actual -inf is padding.
            row_ids.append(-1 if value == -math.inf else token_id)
            row_values.append(value)
        ids[position] = row_ids
        logprobs[position] = row_values
    return ids, logprobs


def _validate_rows(
    token_ids: np.ndarray,
    sampled_logprobs: np.ndarray,
    ids: np.ndarray,
    logprobs: np.ndarray,
    active: np.ndarray,
    *,
    context: str,
    vocab_size: int | None,
    support_complete: np.ndarray | None = None,
) -> None:
    """Validate on the CPU before queue writes or accepting a generation
    chunk."""

    def reject(mask: np.ndarray, message: str) -> None:
        locations = np.argwhere(mask)
        if locations.size:
            raise ValueError(f"{context}, position {int(locations[0, 0])}: {message}")

    reject((ids < -1).any(-1), "rollout_topk_token_ids contains an invalid negative ID")
    if vocab_size is not None:
        reject((ids >= vocab_size).any(-1), "rollout_topk_token_ids exceeds the real vocabulary")
        reject(active & ((token_ids < 0) | (token_ids >= vocab_size)), "sampled token exceeds the real vocabulary")
    valid = ids >= 0
    reject((~valid & ~np.isneginf(logprobs)).any(-1), "candidate padding must have ID=-1 and logprob=-inf")
    reject(active & ~valid.any(-1), "rollout_topk_token_ids is empty at a trained position")
    reject(
        active & (valid & (~np.isfinite(logprobs) | (logprobs > _PROBABILITY_TOLERANCE))).any(-1),
        "rollout_topk_log_probs must be finite and <= 0 at valid candidates",
    )
    reject(
        active & (~np.isfinite(sampled_logprobs) | (sampled_logprobs > _PROBABILITY_TOLERANCE)),
        "rollout_log_probs must be finite and <= 0 at trained positions",
    )
    sorted_ids = np.sort(ids, axis=-1)
    reject(
        active & ((sorted_ids[:, 1:] >= 0) & (sorted_ids[:, 1:] == sorted_ids[:, :-1])).any(-1),
        "rollout_topk_token_ids contains duplicate candidates",
    )
    safe_logprobs = np.where(active[:, None] & valid, logprobs, -np.inf)
    head_mass = np.exp(safe_logprobs.astype(np.float64)).sum(-1)
    reject(active & (head_mass > 1 + _PROBABILITY_TOLERANCE), "rollout_topk_log_probs head probability exceeds 1")
    matches = valid & (ids == token_ids[:, None]) & active[:, None]
    reject(
        (matches & ~np.isclose(logprobs, sampled_logprobs[:, None], rtol=1e-5, atol=1e-5)).any(-1),
        "sampled and candidate log-q disagree",
    )
    if support_complete is not None:
        complete = active & support_complete
        reject(complete & ~matches.any(-1), "complete sampling support must include the sampled token")
        reject(
            complete & ~np.isclose(head_mass, 1.0, rtol=1e-5, atol=1e-5),
            "complete sampling support must sum to 1",
        )


def _native_candidates(
    meta_info: Mapping[str, Any], tokens: list[int], k: int, vocab_size: int | None
) -> tuple[list[float], np.ndarray, np.ndarray, np.ndarray]:
    """Fill the existing fixed-width training head directly from SGLang's JSON
    rows."""
    n = len(tokens)
    supports = meta_info.get("output_token_sampling_mask", [])
    probabilities = meta_info.get("output_token_sampling_logprobs", [])
    if (
        not isinstance(supports, list)
        or not isinstance(probabilities, list)
        or len(supports) != n
        or len(probabilities) != n
    ):
        raise ValueError("Score Centering requires one native support and probability row per generated token")
    ids = np.full((n, k), -1, dtype=np.int32)
    logprobs = np.full((n, k), -np.inf, dtype=np.float32)
    sampled = []
    for position, (token, support, q) in enumerate(zip(tokens, supports, probabilities, strict=True)):
        if (
            not isinstance(support, list)
            or not 0 < len(support) <= k
            or any(type(i) is not int or not 0 <= i <= 0x7FFFFFFF for i in support)
        ):
            raise ValueError(f"Score Centering position {position}: invalid native support IDs")
        if not isinstance(q, list) or len(q) != len(support) or any(type(v) not in (int, float) for v in q):
            raise ValueError(f"Score Centering position {position}: expected one behavior log-q per support ID")
        try:
            selected = q[support.index(token)]
        except ValueError as error:
            raise ValueError(
                f"Score Centering position {position}: sampled token is absent from sampling support"
            ) from error
        if len(support) == 1 and not math.isclose(selected, 0.0, abs_tol=_PROBABILITY_TOLERANCE):
            raise ValueError(f"Score Centering position {position}: singleton support must have probability 1")
        sampled.append(float(selected))
        ids[position, : len(support)] = support
        logprobs[position, : len(support)] = q
    complete = np.ones(n, dtype=bool)
    _validate_rows(
        np.asarray(tokens),
        np.asarray(sampled),
        ids,
        logprobs,
        complete,
        context="Score Centering native support",
        vocab_size=vocab_size,
        support_complete=complete,
    )
    return sampled, ids, logprobs, complete


def parse_score_centering_response(
    meta_info: Mapping[str, Any],
    k: int,
    *,
    sampling_mode: str = "selected",
    expected_tokens: Sequence[int] | None = None,
    vocab_size: int | None = None,
    return_support_complete: bool = False,
) -> (
    tuple[list[int], list[float], np.ndarray, np.ndarray]
    | tuple[list[int], list[float], np.ndarray, np.ndarray, np.ndarray]
):
    """Parse same-call sampled/head q, optionally returning verified support
    coverage."""
    if k <= 0 or (vocab_size is not None and k > vocab_size):
        raise ValueError("Score Centering candidate count must lie in [1, real vocabulary size]")
    sampled_rows = meta_info.get("output_token_logprobs")
    if sampled_rows is None and "output_token_logprobs_val_b64" in meta_info:
        values, sampled_ids = _decode_logprob_arrays(meta_info, "output_token_logprobs")
        sampled_rows = zip(values.tolist(), sampled_ids.tolist(), strict=True)
    if sampled_rows is None:
        if expected_tokens is not None and len(expected_tokens) == 0:
            sampled_rows = []
        else:
            raise ValueError("Score Centering requires SGLang output_token_logprobs from the generation call")
    tokens, sampled = [], []
    for position, row in enumerate(sampled_rows):
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            raise ValueError(f"Score Centering position {position}: malformed output_token_logprobs")
        if not isinstance(row[1], (int, np.integer)) or row[1] < 0:
            raise ValueError(f"Score Centering position {position}: invalid sampled token ID")
        tokens.append(int(row[1]))
        sampled.append(float(row[0]))
    if expected_tokens is not None and tokens != list(expected_tokens):
        raise ValueError("Score Centering output_token_logprobs token IDs do not match generated output IDs")
    if sampling_mode == "native_support":
        sampled, ids, logprobs, complete = _native_candidates(meta_info, tokens, k, vocab_size)
        result = tokens, sampled, ids, logprobs
        return (*result, complete) if return_support_complete else result
    n = len(tokens)
    ids, logprobs = _top_logprob_arrays(meta_info, n, k)
    _validate_rows(
        np.asarray(tokens, dtype=np.int64),
        np.asarray(sampled, dtype=np.float32),
        ids,
        logprobs,
        np.ones(n, dtype=bool),
        context="Score Centering generation before filtering",
        vocab_size=vocab_size,
    )
    support_complete = np.zeros(n, dtype=bool)
    if sampling_mode == "support":
        covers_reported_support = np.zeros(n, dtype=bool)
        supports = meta_info.get("output_token_sampling_mask")
        probabilities = meta_info.get("output_token_sampling_logprobs")
        if n and (supports is None or probabilities is None):
            raise ValueError(
                "Score Centering requires actual behavior q in output_token_sampling_mask and "
                "output_token_sampling_logprobs; this SGLang response lacks support probabilities"
            )
        if len(supports or []) != n or len(probabilities or []) != n:
            raise ValueError("Score Centering sampling support rows must match generated token count")
        for position, (support_ids, behavior_logprobs) in enumerate(
            zip(supports or [], probabilities or [], strict=True)
        ):
            row_ids = np.asarray(support_ids)
            if row_ids.ndim != 1 or not len(row_ids):
                raise ValueError(f"Score Centering position {position}: malformed sampling support IDs")
            if not np.issubdtype(row_ids.dtype, np.integer) or (row_ids < 0).any():
                raise ValueError(f"Score Centering position {position}: invalid sampling support IDs")
            if (row_ids > np.iinfo(np.int32).max).any() or (vocab_size is not None and (row_ids >= vocab_size).any()):
                raise ValueError(f"Score Centering position {position}: sampling support ID exceeds vocabulary")
            if len(np.unique(row_ids)) != len(row_ids):
                raise ValueError(f"Score Centering position {position}: duplicate sampling support IDs")
            match = np.flatnonzero(row_ids == tokens[position])
            if len(match) != 1:
                raise ValueError(f"Score Centering position {position}: sampled token is absent from sampling support")

            row_logprobs = np.asarray(behavior_logprobs, dtype=np.float64)
            native_support = row_logprobs.ndim != 0
            if native_support:
                if (
                    row_logprobs.shape != row_ids.shape
                    or not np.isfinite(row_logprobs).all()
                    or (row_logprobs > _PROBABILITY_TOLERANCE).any()
                    or not np.isclose(np.exp(row_logprobs).sum(), 1.0, rtol=1e-5, atol=1e-5)
                ):
                    raise ValueError(f"Score Centering position {position}: invalid per-candidate behavior log-q")
                sampled_logprob = float(row_logprobs[match[0]])
            else:
                sampled_logprob = float(row_logprobs)
                if not math.isfinite(sampled_logprob) or sampled_logprob > _PROBABILITY_TOLERANCE:
                    raise ValueError(f"Score Centering position {position}: invalid sampled behavior log-q")

            if len(row_ids) == 1:
                if not math.isclose(sampled_logprob, 0.0, abs_tol=_PROBABILITY_TOLERANCE):
                    raise ValueError(f"Score Centering position {position}: singleton support must have probability 1")
                # Argmax and topk may pick different IDs at a tied maximum.
                ids[position] = -1
                logprobs[position] = -np.inf
                ids[position, 0] = tokens[position]
                logprobs[position, 0] = sampled_logprob
                covers_reported_support[position] = True
            else:
                _, candidate_indices, support_indices = np.intersect1d(ids[position], row_ids, return_indices=True)
                if native_support:
                    logprobs[position, candidate_indices] = row_logprobs[support_indices]
                else:
                    # Legacy selected-logprob metadata may rebuild the mask
                    # independently. Preserve the approximate scoring path.
                    log_normalizer_shift = sampled_logprob - sampled[position]
                    if log_normalizer_shift < -_PROBABILITY_TOLERANCE:
                        raise ValueError(
                            f"Score Centering position {position}: filtering increased the normalization mass"
                        )
                    logprobs[position, candidate_indices] += log_normalizer_shift
                padding = np.ones(k, dtype=bool)
                padding[candidate_indices] = False
                ids[position, padding] = -1
                logprobs[position, padding] = -np.inf
                covers_reported_support[position] = len(candidate_indices) == len(row_ids)
            sampled[position] = sampled_logprob
            support_complete[position] = native_support and covers_reported_support[position]
        _validate_rows(
            np.asarray(tokens, dtype=np.int64),
            np.asarray(sampled, dtype=np.float32),
            ids,
            logprobs,
            np.ones(n, dtype=bool),
            context="Score Centering generation",
            vocab_size=vocab_size,
            support_complete=covers_reported_support,
        )
    elif sampling_mode != "selected":
        raise ValueError(f"Unknown Score Centering sampling mode: {sampling_mode}")
    result = tokens, sampled, ids, logprobs
    return (*result, support_complete) if return_support_complete else result


def append_score_centering_candidates(
    sample: Sample, ids: np.ndarray, logprobs: np.ndarray, support_complete: np.ndarray | None = None
) -> None:
    """Append only the newly generated segment, retaining old behavior q."""
    previous_ids = sample.rollout_topk_token_ids
    previous = sample.rollout_topk_support_complete
    if previous is not None or support_complete is not None:
        if support_complete is None:
            support_complete = np.zeros(len(ids), dtype=bool)
        if previous is None and previous_ids is not None:
            previous = np.zeros(len(previous_ids), dtype=bool)
        sample.rollout_topk_support_complete = (
            support_complete if previous is None else np.concatenate((previous, support_complete))
        )
    for field, values in zip(SCORE_CENTERING_FIELDS, (ids, logprobs), strict=True):
        previous = getattr(sample, field)
        setattr(sample, field, values if previous is None else np.concatenate((previous, values), axis=0))


def validate_score_centering_sample(sample: Sample, k: int, *, vocab_size: int | None = None) -> None:
    context = f"Score Centering sample {sample.index}"

    def has_content(value: Any) -> bool:
        if value is None:
            return False
        if hasattr(value, "numel"):
            return value.numel() > 0
        if hasattr(value, "__len__"):
            return len(value) > 0
        return True

    media = sample.multimodal_inputs or {}
    train_inputs = sample.multimodal_train_inputs or {}
    if any(has_content(media.get(key)) for key in ("videos", "audio", "audios")) or any(
        has_content(train_inputs.get(key))
        for key in ("pixel_values_videos", "video_grid_thw", "input_features", "input_audio_features", "audio_values")
    ):
        raise ValueError(f"{context}: Score Centering supports text and image prompts only")
    if has_content(media.get("images")) and not any(has_content(value) for value in train_inputs.values()):
        raise ValueError(f"{context}: image prompt is missing processed training inputs")
    # The processor may expand the prompt, but both sequences must end in the same sampled response.
    if train_inputs and sample.response_length and sample.rollout_tokens:
        if sample.tokens[-sample.response_length :] != sample.rollout_tokens[-sample.response_length :]:
            raise ValueError(f"{context}: generated response IDs differ between training and rollout")
    if k <= 0 or (vocab_size is not None and k > vocab_size):
        raise ValueError(f"{context}: candidate count must lie in [1, real vocabulary size]")
    ids, logprobs = (getattr(sample, field, None) for field in SCORE_CENTERING_FIELDS)
    expected_shape = (sample.response_length, k)
    if not isinstance(ids, np.ndarray) or ids.shape != expected_shape or ids.dtype != np.int32:
        raise ValueError(f"{context}: rollout_topk_token_ids must be int32 {expected_shape}")
    if not isinstance(logprobs, np.ndarray) or logprobs.shape != expected_shape or logprobs.dtype != np.float32:
        raise ValueError(f"{context}: rollout_topk_log_probs must be float32 {expected_shape}")
    sampled = np.asarray(sample.rollout_log_probs, dtype=np.float32)
    if sampled.shape != (sample.response_length,):
        raise ValueError(f"{context}: rollout_log_probs must match response_length")
    if sample.response_length > len(sample.tokens):
        raise ValueError(f"{context}: response_length exceeds token count")
    tokens = np.asarray(sample.tokens[-sample.response_length :] if sample.response_length else [], dtype=np.int64)
    active = np.asarray(
        sample.loss_mask if sample.loss_mask is not None else np.ones(sample.response_length), dtype=bool
    )
    if active.shape != (sample.response_length,):
        raise ValueError(f"{context}: loss_mask must match response_length")
    support_complete = sample.rollout_topk_support_complete
    if support_complete is not None and (
        not isinstance(support_complete, np.ndarray)
        or support_complete.shape != active.shape
        or support_complete.dtype != np.bool_
    ):
        raise ValueError(f"{context}: rollout_topk_support_complete must be bool and match response_length")
    _validate_rows(
        tokens,
        sampled,
        ids,
        logprobs,
        active,
        context=context,
        vocab_size=vocab_size,
        support_complete=support_complete,
    )
