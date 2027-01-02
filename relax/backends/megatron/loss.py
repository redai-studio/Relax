# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import math
from argparse import Namespace
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import mpu
from torch.utils.checkpoint import checkpoint

from relax.algorithms import get_algorithm
from relax.algorithms.advantages import compute_advantages_and_returns as compute_advantages_and_returns_impl
from relax.algorithms.policy import compute_policy_loss_for
from relax.algorithms.spec import ALGORITHM_SPECS
from relax.backends.megatron.tracing_utils import prepare_advantage_results
from relax.engine.sft.runtime import (
    is_embedding_sft_mode,
    is_sft_mode,
    should_use_sft_chunked,
)
from relax.utils import tracing
from relax.utils.distributed_utils import distributed_masked_normalize, distributed_masked_whiten
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.misc import load_function
from relax.utils.opd.opd_utils import (
    apply_opd_to_advantages,
    compute_opd_topk_log_probs,
    compute_policy_opd_loss,
    resolve_opd_gather_topk_token_ids,
    validate_opd_topk_gather,
)
from relax.utils.replay import capture_hooks
from relax.utils.tracing.advantage import record_deferred_advantage_results
from relax.utils.training import projection_chunk_size
from relax.utils.training.dataset_metrics import dataset_loss_sums, finalize_dataset_loss_metrics
from relax.utils.training.fused_ce import ce_implementation, te_cross_entropy
from relax.utils.training.metadata_metrics import (
    METADATA_GROUP_FIELD,
    finalize_metadata_loss_metrics,
    metadata_loss_sums,
)
from relax.utils.training.packing_metrics import record_head_rows
from relax.utils.training.ppo_utils import (
    calculate_log_probs_and_entropy,
    compute_approx_kl,
    compute_gspo_kl,
    compute_opsm_mask,
    vanilla_tis_function,
)
from relax.utils.training.preference_utils import (
    build_preference_pair_indices,
    dpo_pair_loss,
    dpo_rewards,
    masked_sequence_sums,
    preference_accuracy,
    reward_model_pair_loss,
    select_packed_sequence_scores,
)
from relax.utils.types import RolloutBatch

from .cp_utils import (
    all_gather_with_cp,
    contiguous_response_slices,
    get_cp_local_loss_masks,
    get_cp_local_num_tokens,
    get_logits_and_tokens_offset_with_cp,
    get_sum_of_sample_mean,
    maybe_padded_total_lengths,
    needs_unsplit_forward,
    slice_log_prob_with_cp,
)
from .sampling_replay import sampling_replay_keep_mask, sampling_replay_response_indices
from .score_centering import (
    align_score_centering_candidate_ids,
    build_score_centering_context,
    get_score_centering_batch,
    score_centering_logits,
)


logger = get_logger(__name__)


def use_response_only_fp32_logits(args: Namespace) -> bool:
    """Use model-precision GRPO logits and upcast response slices for
    scoring."""
    return (
        getattr(args, "loss_type", None) == "policy_loss"
        and getattr(args, "advantage_estimator", None) == "grpo"
        and getattr(args, "task_type", None) == "causal_lm"
        and not getattr(args, "use_opd", False)
        and not getattr(args, "mtp_only_training", False)
        and (getattr(args, "bf16", False) or getattr(args, "fp16", False))
    )


def prepare_response_indices(args: Namespace, batch: RolloutBatch, *, device: torch.device) -> None:
    """Plan masked GRPO scoring from host masks before uploading the batch."""
    if (
        not use_response_only_fp32_logits(args)
        or args.context_parallel_size != 1
        or args.allgather_cp
        or getattr(args, "dynamic_context_parallel", False)
        or args.use_rollout_sampling_replay
        or args.use_rollout_logprobs
        or args.use_rollout_entropy
        or args.get_mismatch_metrics
        or args.use_opsm
        or args.custom_tis_function_path
        or args.custom_pg_loss_reducer_function_path
        or args.kl_coef
        or getattr(args, "rl_selective_logits", False)
    ):
        return
    # Keep one slot per sample when hybrid training concatenates sparse and dense minis.
    indices = [None] * len(batch["response_lengths"])
    batch["response_indices"] = indices
    masks = batch.get("loss_masks")
    if not masks or any(isinstance(mask, torch.Tensor) and mask.device.type != "cpu" for mask in masks):
        return

    rows = []
    samples = []
    for i, (mask, length, total) in enumerate(
        zip(masks, batch["response_lengths"], batch["total_lengths"], strict=True)
    ):
        mask = torch.as_tensor(mask, dtype=torch.int, device="cpu").reshape(-1)
        if mask.numel() != length or length >= total:
            return
        row = mask.nonzero().flatten()
        if 0 < row.numel() < length:
            rows.append(row)
            samples.append(i)
    if rows:
        # The split views retain only the sparse rows, even if other responses are very long.
        packed = torch.cat(rows).to(device=device, non_blocking=True)
        for i, row in zip(samples, packed.split([r.numel() for r in rows]), strict=True):
            indices[i] = row


def normalize_reduced_loss_metrics(keys: list[str], values: list[float]) -> dict[str, float]:
    """Normalize all-reduced metric numerators without dividing by zero.

    Per-token training can legitimately produce a batch with no effective loss
    tokens (for example, all responses are empty or fully masked). Such a batch
    has zero metric numerators and represents a no-signal step, so report
    zeros. A nonzero numerator with a zero denominator indicates an
    inconsistent reducer and must fail loudly.
    """
    if len(keys) + 1 != len(values):
        raise ValueError(f"Expected one denominator plus {len(keys)} metric values, got {len(values)} values.")

    denominator = values[0]
    metrics = dict(zip(keys, values[1:], strict=True))
    dataset_metrics = finalize_dataset_loss_metrics(metrics)
    dataset_metrics.update(finalize_metadata_loss_metrics(metrics))
    keys = list(metrics)
    numerators = list(metrics.values())
    if denominator == 0:
        nonzero_keys = [key for key, value in zip(keys, numerators, strict=True) if value != 0]
        if nonzero_keys:
            raise RuntimeError(f"Zero loss-metric denominator with nonzero numerator(s): {nonzero_keys}.")
        return {**dict.fromkeys(keys, 0.0), **dataset_metrics}

    return {**{key: value / denominator for key, value in metrics.items()}, **dataset_metrics}


def get_responses(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    pre_shifted_labels: list[torch.Tensor] | None = None,
    max_seq_lens: list[int] | None = None,
    padded_total_lengths: list[int] | None = None,
    cp_output_is_zigzag: bool = False,
    apply_temperature: bool = True,
    response_hidden_states: bool = False,
    response_indices: list[torch.Tensor | None] | None = None,
    dynamic_cp_size: int | None = None,
    dynamic_cp_rank: int | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield response-aligned `(logits_chunk, tokens_chunk)` pairs per sample.

    After squeezing batch dimension and applying temperature scaling, this
    function extracts the logits and tokens corresponding to response segments
    for each sample. When context parallelism is disabled, it slices directly
    from the concatenated sequence. With context parallelism enabled, it
    handles split sequences across ranks.

    Args:
        logits: Model outputs with shape `[1, T, V]` (policy), `[1, T, 1]`
            (value), or `[1, T, H]` (deferred LM head).
        args: Configuration containing `rollout_temperature` for scaling.
        unconcat_tokens: List of token tensors (prompt+response) per sample.
        total_lengths: Total sequence lengths (prompt+response) per sample.
        response_lengths: Response segment lengths per sample.
        pre_shifted_labels: Full-sequence SFT targets already aligned with the output rows.
            Requires a CP size of one.
        max_seq_lens: Padded row widths used to locate samples in BSHD output.
        padded_total_lengths: Physical lengths of padded THD documents used to locate zigzag CP shards.
        cp_output_is_zigzag: Treat the output as zigzag shards even when allgather CP is enabled.
        apply_temperature: Divide response logits by the rollout temperature here.
            Chunked SFT defers scaling until after the LM head projection.
        response_hidden_states: Preserve model precision when slicing hidden states for a deferred LM head.
        response_indices: Optional response rows to score per sample. A None entry keeps every row.
        dynamic_cp_size: Size of the CP group selected for this microbatch.
        dynamic_cp_rank: Rank within that group used to identify local response rows.

    Yields:
        Tuple of `(logits_chunk, tokens_chunk)` where `logits_chunk` is shape
        `[R, V]`, `[R, 1]`, or `[R, H]` and `tokens_chunk` is shape `[R]`
        (1D int64), both aligned to response tokens for one sample.
    """
    qkv_format = args.qkv_format

    # Deferred heads and response-only scoring keep the full sequence in model precision.
    algorithm = ALGORITHM_SPECS.get(args.advantage_estimator)
    raw_score_centering = (
        not apply_temperature and algorithm is not None and algorithm.policy_loss_fn == "score_centering"
    )
    sft_chunking_enabled = should_use_sft_chunked(args)
    response_only_fp32 = (
        not response_hidden_states and logits.dtype != torch.float32 and use_response_only_fp32_logits(args)
    )
    if response_hidden_states or response_only_fp32 or raw_score_centering or sft_chunking_enabled:
        assert logits.dtype in (torch.float32, torch.bfloat16, torch.float16), f"{logits.dtype}"
    else:
        assert logits.dtype == torch.float32, f"{logits.dtype}"
    assert len(logits.shape) == 3, f"{logits.shape}"
    bshd_local_length = logits.size(1) if qkv_format == "bshd" else None

    if qkv_format == "thd":
        assert logits.size(0) == 1, f"{logits.shape}"
        logits = logits.squeeze(0)
    else:
        assert max_seq_lens is not None
        logits = logits.view(-1, logits.size(-1))

    cp_size = dynamic_cp_size if dynamic_cp_size is not None else mpu.get_context_parallel_world_size()
    end = 0
    seq_start = 0
    if pre_shifted_labels is not None and cp_size != 1:
        raise ValueError("pre-shifted SFT labels currently require context_parallel_size=1")
    if pre_shifted_labels is not None and len(pre_shifted_labels) != len(unconcat_tokens):
        raise ValueError("pre-shifted labels must contain one tensor per sample")
    for i, (tokens, total_length, response_length) in enumerate(
        zip(unconcat_tokens, total_lengths, response_lengths, strict=False)
    ):
        max_seq_len = max_seq_lens[i] if max_seq_lens is not None else None
        padded_total_length = padded_total_lengths[i] if padded_total_lengths is not None else None

        if cp_size == 1:
            if qkv_format == "bshd":
                end = max_seq_len * i + total_length
            else:
                end += total_length
            start = end - response_length
            if response_length == total_length and response_length > 0:
                if pre_shifted_labels is not None:
                    labels = pre_shifted_labels[i]
                    if labels.numel() != total_length:
                        raise ValueError("pre-shifted labels must match total_length")
                    logits_chunk = logits[start:end]
                    tokens_chunk = labels.masked_fill(labels.eq(-100), 0)
                else:
                    # SFT branch; see relax.utils.sft_utils.compute_sft_response_chunk.
                    from relax.utils.sft_utils import compute_sft_response_chunk

                    logits_chunk, tokens_chunk = compute_sft_response_chunk(logits, tokens, start, end)
            else:
                logits_chunk = logits[start - 1 : end - 1]
                tokens_chunk = tokens[total_length - response_length : total_length]
        elif args.allgather_cp and not cp_output_is_zigzag:
            # THD owns one global concatenation; BSHD owns the same contiguous
            # position range independently in every batch row.
            logits_local_len = bshd_local_length if qkv_format == "bshd" else logits.size(0)
            sample_logits = (
                logits[i * logits_local_len : (i + 1) * logits_local_len] if qkv_format == "bshd" else logits
            )
            cp_rank = dynamic_cp_rank if dynamic_cp_rank is not None else mpu.get_context_parallel_rank()
            local_rows, response_rows = contiguous_response_slices(
                seq_start + total_length, response_length, cp_rank, logits_local_len
            )
            logits_chunk = sample_logits[local_rows]
            tokens_chunk = tokens[total_length - response_length : total_length][response_rows]
            assert logits_chunk.size(0) == tokens_chunk.size(0), f"{logits_chunk.size(0)} vs {tokens_chunk.size(0)}"
        else:
            # TODO: this is super ugly... do better abstraction.
            _, chunks_offset, logits_offset, tokens_offset = get_logits_and_tokens_offset_with_cp(
                total_length,
                response_length,
                qkv_format,
                max_seq_len,
                padded_total_length,
                dynamic_cp_size=dynamic_cp_size,
                dynamic_cp_rank=dynamic_cp_rank,
            )

            # Intersecting a contiguous response with ordered shards gives one local view.
            first = last = end
            token_parts = []
            for (lo, hi), (start, stop), (t0, t1) in zip(chunks_offset, logits_offset, tokens_offset, strict=True):
                if start < stop:
                    if not token_parts:
                        first = end + start - lo
                    last = end + stop - lo
                    token_parts.append(tokens[t0:t1])
                end += hi - lo
            logits_chunk = logits[first:last]
            tokens_chunk = torch.cat(token_parts) if token_parts else tokens[:0]

        if qkv_format == "thd":
            seq_start += total_length

        # Keep the model's vocabulary projection unchanged. Gather before FP32 conversion.
        if response_indices is not None and (idx := response_indices[i]) is not None:
            logits_chunk = logits_chunk.index_select(0, idx)
            tokens_chunk = tokens_chunk.index_select(0, idx)

        if response_only_fp32:
            # Cast after CP alignment so prompt and padding rows need no FP32 buffer.
            logits_chunk = logits_chunk.float()

        # Chunked SFT passes hidden states here and applies temperature after projection.
        if apply_temperature and args.rollout_temperature != 1.0 and not sft_chunking_enabled:
            logits_chunk = logits_chunk / args.rollout_temperature

        yield logits_chunk, tokens_chunk


def _allgather_cp_redistribute(
    res: dict[str, list[torch.Tensor]],
    *,
    logits: torch.Tensor,
    args: Namespace,
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None = None,
    padded_total_lengths: list[int] | None = None,
    dynamic_cp_size: int | None = None,
    dynamic_cp_rank: int | None = None,
) -> None:
    """Redistribute response tensors from allgather-CP layout to zigzag ring-
    attn layout.

    After allgather context parallelism, each rank holds a contiguous chunk of
    the global sequence.  This helper reconstructs per-sample full response
    tensors via a differentiable all-reduce and re-slices them into the zigzag
    CP pattern expected by downstream code.

    The *res* dict is modified **in-place**.

    Args:
        res: Dict mapping metric names to lists of per-sample tensors.
        logits: Model output used only to determine the local sequence length
            (``logits.size(1)``).
        args: Configuration (needs ``qkv_format``).
        total_lengths: Total sequence lengths (prompt + response) per sample.
        response_lengths: Response segment lengths per sample.
        max_seq_lens: Optional padded max sequence lengths per sample.
        padded_total_lengths: Physical lengths of padded THD documents used to locate zigzag CP shards.
        dynamic_cp_size: Size of the microbatch's CP group for the response all-reduce and slicing.
        dynamic_cp_rank: Rank in that group determining the source and destination slices.
    """
    cp_size = dynamic_cp_size if dynamic_cp_size is not None else mpu.get_context_parallel_world_size()
    if args.qkv_format == "bshd" and cp_size == 1:
        return
    cp_group = (
        mpu.get_dynamic_data_context_parallel_groups(group_size=dynamic_cp_size)
        if dynamic_cp_size is not None
        else mpu.get_context_parallel_group()
    )
    cp_rank = dynamic_cp_rank if dynamic_cp_rank is not None else mpu.get_context_parallel_rank()

    logits_local_len = logits.size(1)  # logits shape: [1, T_local, ...]
    for key, values in res.items():
        # Reconstruct full response tensors with each rank's contiguous contribution
        full_resps = []
        seq_start = 0
        for value, total_length, response_length in zip(values, total_lengths, response_lengths, strict=False):
            _, rows = contiguous_response_slices(seq_start + total_length, response_length, cp_rank, logits_local_len)
            # Pad the original value even when empty to keep this rank in collective backward.
            padding = (0, 0) * (value.ndim - 1) + (rows.start, response_length - rows.stop)
            full_resp = F.pad(value, padding)
            assert full_resp.size(0) == response_length, f"Expected {response_length}, got {full_resp.size(0)}"
            full_resps.append(full_resp)
            if args.qkv_format == "thd":
                seq_start += total_length

        # Single differentiable all-reduce to gather full response from all CP ranks
        all_cat = torch.cat(full_resps, dim=0)
        all_cat = dist.nn.all_reduce(all_cat, group=cp_group)

        # Re-slice each sample into zigzag CP pattern
        new_values = []
        for idx, (full_resp, total_length, response_length) in enumerate(
            zip(all_cat.split(response_lengths, dim=0), total_lengths, response_lengths, strict=False)
        ):
            max_seq_len = max_seq_lens[idx] if max_seq_lens is not None else None
            padded_total_length = padded_total_lengths[idx] if padded_total_lengths is not None else None
            new_values.append(
                slice_log_prob_with_cp(
                    full_resp,
                    total_length,
                    response_length,
                    args.qkv_format,
                    max_seq_len,
                    padded_total_length,
                    dynamic_cp_size=dynamic_cp_size,
                    dynamic_cp_rank=dynamic_cp_rank,
                )
            )

        res[key] = new_values


def _chunked_log_probs(
    hidden_states: torch.Tensor,
    targets: torch.Tensor,
    *,
    args: Namespace,
    lm_head_forward: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    tp_group: dist.ProcessGroup | None,
    chunk_size: int,
    recompute: bool,
    unfused_wgrad: bool = False,
    with_entropy: bool = False,
    with_entropy_grad: bool = False,
    rl_algorithm: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project bounded blocks. SFT and GRPO pass one target per row.

    Score Centering passes [sampled, *candidates] even when only the sampled
    token is requested, since its normalization excludes vocabulary padding.
    """
    allow_fused_ce = rl_algorithm is None and not with_entropy
    head = getattr(lm_head_forward, "_relax_output_layer", None) if allow_fused_ce else None
    runtime_ce = getattr(head, "_sft_runtime_ce", None)

    def project_and_score(hidden: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        chunk_logits, _ = lm_head_forward(hidden)
        if rl_algorithm == "score_centering":
            values, entropy, _ = score_centering_logits(
                chunk_logits[:, 0], targets, [(0, targets.size(0))], tp_group, args=args, with_entropy=with_entropy
            )
            return values, entropy
        if runtime_ce is not None:
            return -runtime_ce(chunk_logits, targets, tp_group), None
        if allow_fused_ce and ce_implementation("LOGPROB") == "te":
            if args.rollout_temperature != 1.0:
                raise ValueError("TE logprob CE requires rollout_temperature=1")
            return -te_cross_entropy(chunk_logits, targets.unsqueeze(1), tp_group).squeeze(1), None
        chunk_logits = chunk_logits.squeeze(1).float()
        if args.rollout_temperature != 1.0:
            chunk_logits = chunk_logits / args.rollout_temperature
        chunk_log_prob, entropy = calculate_log_probs_and_entropy(
            chunk_logits,
            targets,
            tp_group,
            with_entropy=with_entropy,
            with_entropy_grad=with_entropy_grad,
        )
        return chunk_log_prob.squeeze(-1), entropy

    # Keep empty shards connected for CP collective backward, in fp32
    # to match the non-empty log-probabilities.
    if hidden_states.size(0) == 0:
        empty = hidden_states.sum(dim=-1, dtype=torch.float32)
        if torch.is_grad_enabled() and not empty.requires_grad:
            empty.requires_grad_()
        entropy = empty if with_entropy_grad else empty.detach()
        return empty.view_as(targets), entropy if with_entropy else None

    runtime_linear_ce = getattr(head, "_sft_runtime_linear_ce", None)
    chunk_size = getattr(runtime_linear_ce, "_relax_chunk_rows", chunk_size)
    log_probs = []
    entropies = []
    for start in range(0, hidden_states.size(0), chunk_size):
        stop = min(start + chunk_size, hidden_states.size(0))
        hidden = hidden_states[start:stop].unsqueeze(1)

        fused_ce = getattr(lm_head_forward, "_relax_fused_linear_ce", None)
        if (
            allow_fused_ce
            and fused_ce is not None
            and (runtime_linear_ce is not None or (runtime_ce is None and Envs.RELAX_SFT_FUSED_LINEAR_CE))
        ):
            fused_losses = fused_ce(hidden, targets[start:stop], args.rollout_temperature)
            if fused_losses is not None:
                # The fused Function retains no vocab activations and already
                # recomputes GEMM in backward. An outer checkpoint would
                # redundantly run another projection before that backward.
                log_probs.append(-fused_losses.squeeze(-1))
                continue

        labels = targets[start:stop]
        if recompute and torch.is_grad_enabled():
            # Checkpoint the head and CE together. Chunking only the forward
            # would still retain every chunk's full-vocabulary softmax until
            # backward, using O(sequence * vocabulary / TP) activation memory.
            use_reentrant = not unfused_wgrad
            if use_reentrant and not hidden.requires_grad:
                hidden = hidden.detach().requires_grad_(True)
            log_prob, entropy = checkpoint(
                project_and_score,
                hidden,
                labels,
                use_reentrant=use_reentrant,
                preserve_rng_state=rl_algorithm != "grpo",
            )
        else:
            log_prob, entropy = project_and_score(hidden, labels)
        log_probs.append(log_prob)
        if entropy is not None:
            entropies.append(entropy if with_entropy_grad else entropy.detach())
    return torch.cat(log_probs, dim=0), torch.cat(entropies, dim=0) if with_entropy else None


def _score_policy_responses(
    hidden_states: torch.Tensor,
    responses: Iterator[tuple[torch.Tensor, torch.Tensor]],
    args: Namespace,
    lm_head_forward: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    tp_group: Any,
    *,
    with_entropy: bool,
    with_entropy_grad: bool,
    is_score_centering: bool,
    candidate_ids: list[torch.Tensor] | None,
) -> dict[str, list[torch.Tensor]]:
    """Score the response slices already assigned to this CP rank."""
    if (
        torch.is_grad_enabled()
        and getattr(args, "overlap_grad_reduce", False)
        and not getattr(lm_head_forward, "_relax_chunked_grad_overlap_safe", False)
    ):
        raise RuntimeError("Selective RL logits require deferred DDP head-bucket gradient sync")

    score = partial(
        _chunked_log_probs,
        args=args,
        lm_head_forward=lm_head_forward,
        tp_group=tp_group,
        chunk_size=projection_chunk_size(args.log_probs_chunk_size),
        recompute=True,
        with_entropy=with_entropy,
        with_entropy_grad=with_entropy_grad,
        rl_algorithm=args.advantage_estimator,
    )

    result: dict[str, list[torch.Tensor]] = {"log_probs": []}
    if with_entropy:
        result["entropy"] = []
    if candidate_ids is not None:
        result["topk_log_probs"] = []
    has_response = False
    for i, (hidden, tokens) in enumerate(responses):
        has_response |= hidden.size(0) > 0
        labels = tokens[:, None] if is_score_centering else tokens
        if candidate_ids is not None:
            labels = torch.cat((labels, candidate_ids[i].to(tokens)), dim=1)
        values, entropy = score(hidden, labels)
        result["log_probs"].append(values[:, 0] if is_score_centering else values)
        if candidate_ids is not None:
            result["topk_log_probs"].append(values[:, 1:])
        if with_entropy:
            result["entropy"].append(entropy)

    if not is_score_centering and not has_response and torch.is_grad_enabled() and result["log_probs"]:
        # GRPO requires the head gradient hook even on an empty CP shard.
        hidden = hidden_states.reshape(-1, hidden_states.shape[-1])[:1]
        if hidden.shape[0]:
            label = hidden.new_zeros((1,), dtype=torch.long)
            scores, _ = score(hidden, label)
            result["log_probs"][0] = result["log_probs"][0] + 0.0 * scores.sum()
    return result


def _score_sft_responses(
    responses: Iterator[tuple[torch.Tensor, torch.Tensor]],
    args: Namespace,
    lm_head_forward: Callable,
    tp_group: dist.ProcessGroup | None,
    selective_logit_rows: list[tuple[int, torch.Tensor]] | None,
    gather_topk_token_ids: list[torch.Tensor] | None,
) -> dict[str, list[torch.Tensor]]:
    """Project supervised rows, then return log probabilities in the original
    sample layout."""
    unfused_wgrad = getattr(lm_head_forward, "_relax_unfused_head_wgrad", False)
    if args.recompute_loss_function and not unfused_wgrad:
        if not args.recompute_loss_function_use_reentrant:
            raise ValueError("Chunked SFT recomputation requires reentrant checkpointing to preserve main_grad")
        if getattr(args, "overlap_grad_reduce", False) and not getattr(
            lm_head_forward, "_relax_chunked_grad_overlap_safe", False
        ):
            raise ValueError("Chunked SFT recomputation requires deferred head-bucket sync for gradient overlap")
        if getattr(args, "defer_embedding_wgrad_compute", False):
            raise ValueError("Chunked SFT recomputation requires deferred embedding wgrad off")
    sft_chunk_size = projection_chunk_size(args.log_probs_chunk_size)

    res = {"log_probs": []}
    if gather_topk_token_ids is not None:
        res["topk_log_probs"] = []
    if not Envs.RELAX_SELECTIVE_LOGITS:
        selective_logit_rows = None
    sizes = []
    if (
        getattr(args, "pack_sft_head", False)
        and is_sft_mode(args)
        and gather_topk_token_ids is None
        and selective_logit_rows is None
    ):
        # The shift and CP slicing are document-local. Only concatenate pointwise CE work.
        pairs = list(responses)
        sizes = [hidden.size(0) for hidden, _ in pairs]
        if any(size != target.numel() for size, (_, target) in zip(sizes, pairs, strict=True)):
            raise ValueError("Misaligned targets in packed SFT head")
        if pairs:
            hidden_rows, labels = zip(*pairs, strict=True)
            responses = iter([(torch.cat(hidden_rows), torch.cat(labels))])
        else:
            responses = iter(())
    for sample_idx, (hidden, tokens) in enumerate(responses):
        full_rows = hidden.size(0)
        selected_rows = None
        dummy_row = False
        if selective_logit_rows is not None:
            expected_rows, indices = selective_logit_rows[sample_idx]
            if expected_rows != full_rows:
                raise ValueError("Selective logits metadata does not match response length")
            dummy_row = indices.numel() == 0 and full_rows > 0 and gather_topk_token_ids is None
            if dummy_row:
                # Keep TP collectives and weight-gradient hooks active on fully masked shards.
                hidden, tokens = hidden[:1], tokens.new_zeros(1)
            elif 0 < indices.numel() < full_rows:
                selected_rows = indices
                hidden = hidden.index_select(0, indices)
                tokens = tokens.index_select(0, indices)

        record_head_rows("lm", hidden.size(0))
        log_prob, _ = _chunked_log_probs(
            hidden,
            tokens,
            args=args,
            lm_head_forward=lm_head_forward,
            tp_group=tp_group,
            chunk_size=sft_chunk_size,
            recompute=args.recompute_loss_function,
            unfused_wgrad=unfused_wgrad,
        )
        if dummy_row:
            log_prob = log_prob.new_zeros(full_rows) + log_prob.sum() * 0
        elif selected_rows is not None:
            log_prob = log_prob.new_zeros(full_rows).index_copy(0, selected_rows, log_prob)
        res["log_probs"].append(log_prob)
        if gather_topk_token_ids is not None:
            res["topk_log_probs"].append(compute_opd_topk_log_probs(hidden, gather_topk_token_ids, sample_idx))
    if sizes:
        res["log_probs"] = list(res["log_probs"][0].split(sizes))
    return res


def get_log_probs_and_entropy(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    pre_shifted_labels: list[torch.Tensor] | None = None,
    with_entropy: bool = False,
    with_topk: bool = False,
    topk_k: int | None = None,
    gather_topk_token_ids: list[torch.Tensor] | None = None,
    non_loss_data: bool = True,
    max_seq_lens: list[int] | None = None,
    padded_total_lengths: list[int] | None = None,
    cp_output_is_zigzag: bool = False,
    dynamic_cp_size: int | None = None,
    dynamic_cp_rank: int | None = None,
    lm_head_forward: Callable[..., tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    selective_logit_rows: list[tuple[int, torch.Tensor]] | None = None,
    use_rollout_sampling_replay: bool = False,
    rollout_sampling_mask_ids: list[torch.Tensor] | None = None,
    rollout_sampling_mask_offsets: list[torch.Tensor] | None = None,
    response_indices: list[torch.Tensor | None] | None = None,
    **_,
) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
    """Compute per-token log-probabilities (and optionally entropy) on
    responses.

    For each sample, extracts response-aligned logits and tokens, then computes
    log-probabilities via softmax across the tensor-parallel group. Log-probs
    are squeezed from `[R, 1]` to `[R]`. When entropy is requested only as a
    metric (`entropy_coef == 0`), its backward activations are not retained.

    Args:
        logits: Policy logits with shape `[1, T, V]`. When ``lm_head_forward``
            is provided this is instead per-sample hidden_states
            `[B, S, H]` — see ``lm_head_forward`` below.
        args: Configuration (temperature applied in `get_responses`).
        unconcat_tokens: List of token tensors per sample.
        total_lengths: Total sequence lengths per sample.
        response_lengths: Response segment lengths per sample.
        pre_shifted_labels: Full-sequence SFT targets already aligned with the output rows at CP size one.
        with_entropy: If True, include "entropy" key in result.
        with_topk: If True, include per-sample student-side top-K *indices*
            (selected from current logits via ``torch.topk``) in result key
            ``"topk_token_ids"``. Used for diagnostic / membership metrics.
        topk_k: Override for the K used by ``with_topk``; defaults to
            ``args.opd_log_prob_top_k``.
        gather_topk_token_ids: Optional list of per-sample ``[R, K]`` long
            tensors (already CP-sliced by ``post_process_rollout_data``).
            When provided, compute student's *current-step* log-probabilities
            at exactly these K token ids per position via
            :func:`compute_log_probs_on_topk_token_ids` (vocab-parallel
            gather + cross-rank logsumexp, differentiable). The returned dict
            gains key ``"topk_log_probs"`` mapping to list of ``[R, K]``
            tensors with gradient flowing back to the policy.
            Used by OPD-as-loss and score centering; IDs come from the saved
            rollout candidates. SC also aligns candidate rows to contiguous
            allgather-CP logits before scoring.
        non_loss_data: Unused; kept for API compatibility.
        max_seq_lens: Padded row widths used to locate samples in BSHD output.
        padded_total_lengths: Physical lengths of padded THD documents used to locate zigzag CP shards.
        cp_output_is_zigzag: Treat the output as zigzag CP shards and skip allgather-CP redistribution
            even when allgather CP is enabled.
        dynamic_cp_size: Size of the CP group selected for this microbatch.
        dynamic_cp_rank: Rank within that group used to identify local response rows.
        lm_head_forward: If set, project hidden states in chunks of
            ``args.log_probs_chunk_size`` rows. Score Centering can also score
            saved candidate IDs. SFT does not collect entropy or top-k IDs.
        selective_logit_rows: Per-sample pairs of local response length and row indices
            to project through the deferred SFT head.
        use_rollout_sampling_replay: Normalize log-probabilities over the candidates retained during rollout.
        rollout_sampling_mask_ids: Per-sample 1D CPU integer tensors of allowed token IDs in response order.
        rollout_sampling_mask_offsets: Per-sample 1D CPU integer CSR offset tensors delimiting each response
            position's candidates in ``rollout_sampling_mask_ids``, with one final offset past the last ID.
        response_indices: Optional per-sample response rows for masked GRPO. Unscored rows are returned as zeros.

    Returns:
        Tuple of:
        - empty tensor (placeholder for loss-compatible API)
        - Dict with key "log_probs" mapping to a list of `[R]` tensors per
        sample. If `with_entropy` is True, also includes "entropy" key with
        a list of `[R]` tensors. If `with_topk` is True, also includes
        "topk_token_ids" key. If `gather_topk_token_ids` is provided, also
        includes "topk_log_probs" key with list of `[R, K]` tensors.
    """
    assert non_loss_data

    algorithm = ALGORITHM_SPECS.get(args.advantage_estimator)
    policy_fn = algorithm.policy_loss_fn if algorithm is not None else None
    is_score_centering = policy_fn == "score_centering"
    use_batch_cp = is_score_centering or use_rollout_sampling_replay or policy_fn == "fipo"
    policy_head = lm_head_forward is not None and getattr(args, "loss_type", None) == "policy_loss"
    if not is_score_centering:
        validate_opd_topk_gather(args, gather_topk_token_ids)
    if use_rollout_sampling_replay:
        if lm_head_forward is not None or is_score_centering:
            raise ValueError("sampling replay requires materialized logits and standard policy scoring")
        if rollout_sampling_mask_ids is None or rollout_sampling_mask_offsets is None:
            raise ValueError("sampling replay requires both CSR fields in every actor microbatch")
        if len(rollout_sampling_mask_ids) != len(response_lengths) or len(rollout_sampling_mask_offsets) != len(
            response_lengths
        ):
            raise ValueError("sampling replay CSR fields must match the microbatch sample count")
        if any(
            offsets.numel() != length + 1
            for offsets, length in zip(rollout_sampling_mask_offsets, response_lengths, strict=True)
        ):
            raise ValueError("sampling replay offsets must match response_length")
    scoring_cp_size = dynamic_cp_size
    if use_batch_cp and scoring_cp_size is None:
        scoring_cp_size = mpu.get_context_parallel_world_size()
    if is_score_centering and not cp_output_is_zigzag:
        gather_topk_token_ids = align_score_centering_candidate_ids(
            gather_topk_token_ids,
            logits=logits,
            args=args,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=max_seq_lens,
            padded_total_lengths=padded_total_lengths,
            dynamic_cp_size=dynamic_cp_size,
            dynamic_cp_rank=dynamic_cp_rank,
        )
    deferred_sft_head = lm_head_forward is not None and not policy_head
    if deferred_sft_head:
        assert not with_entropy and not with_topk, (
            "lm_head_forward chunked path doesn't materialize full vocab — entropy/topk unavailable."
        )
    elif topk_k is None and (with_topk or is_score_centering):
        topk_k = args.opd_log_prob_top_k

    tp_group = mpu.get_tensor_model_parallel_group()
    # Entropy used only for metrics needs no backward activations.
    with_entropy_grad = with_entropy and args.entropy_coef != 0
    if response_indices is not None and (
        not use_response_only_fp32_logits(args)
        or lm_head_forward is not None
        or with_topk
        or gather_topk_token_ids is not None
        or use_rollout_sampling_replay
        or dynamic_cp_size is not None
        or mpu.get_context_parallel_world_size() != 1
        or len(response_indices) != len(response_lengths)
    ):
        response_indices = None
    responses = get_responses(
        logits,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        pre_shifted_labels=pre_shifted_labels,
        max_seq_lens=max_seq_lens,
        padded_total_lengths=padded_total_lengths,
        cp_output_is_zigzag=cp_output_is_zigzag,
        apply_temperature=not (is_score_centering or policy_head),
        response_hidden_states=policy_head,
        response_indices=response_indices,
        dynamic_cp_size=dynamic_cp_size,
        dynamic_cp_rank=dynamic_cp_rank,
    )
    if policy_head:
        if with_topk or (not is_score_centering and gather_topk_token_ids is not None):
            raise ValueError("Selective RL logits only support scoring saved Score Centering top-k IDs")
        res = _score_policy_responses(
            logits,
            responses,
            args,
            lm_head_forward,
            tp_group,
            with_entropy=with_entropy,
            with_entropy_grad=with_entropy_grad,
            is_score_centering=is_score_centering,
            candidate_ids=gather_topk_token_ids,
        )
    elif is_score_centering:
        with torch.no_grad():
            response_views = list(responses)
        res = get_score_centering_batch(
            logits,
            response_views,
            tp_group,
            args=args,
            candidate_ids=gather_topk_token_ids,
            with_entropy=with_entropy,
            with_topk=with_topk,
            topk_k=topk_k,
        )
    elif deferred_sft_head:
        res = _score_sft_responses(
            responses, args, lm_head_forward, tp_group, selective_logit_rows, gather_topk_token_ids
        )
    else:
        res = {"log_probs": []}
        if with_entropy:
            res["entropy"] = []
        if with_topk:
            res["topk_token_ids"] = []
        if gather_topk_token_ids is not None:
            res["topk_log_probs"] = []
        for sample_idx, (logits_chunk, tokens_chunk) in enumerate(responses):
            keep_mask = None
            if use_rollout_sampling_replay:
                indices = sampling_replay_response_indices(
                    sample_index=sample_idx,
                    total_lengths=total_lengths,
                    response_lengths=response_lengths,
                    local_seq_length=logits.size(1),
                    cp_size=scoring_cp_size,
                    cp_rank=dynamic_cp_rank if dynamic_cp_rank is not None else mpu.get_context_parallel_rank(),
                    allgather_cp=args.allgather_cp,
                    cp_output_is_zigzag=cp_output_is_zigzag,
                    qkv_format=args.qkv_format,
                    max_seq_len=max_seq_lens[sample_idx] if max_seq_lens is not None else None,
                    padded_total_length=padded_total_lengths[sample_idx] if padded_total_lengths is not None else None,
                )
                local_vocab = logits_chunk.size(-1)
                keep_mask = sampling_replay_keep_mask(
                    rollout_sampling_mask_ids[sample_idx],
                    rollout_sampling_mask_offsets[sample_idx],
                    indices,
                    tokens_chunk,
                    vocab_start=mpu.get_tensor_model_parallel_rank() * local_vocab,
                    local_vocab_size=local_vocab,
                    vocab_size=args.sampling_replay_vocab_size,
                )
            log_prob, entropy = calculate_log_probs_and_entropy(
                logits_chunk,
                tokens_chunk,
                tp_group,
                with_entropy=with_entropy,
                with_entropy_grad=with_entropy_grad,
                chunk_size=args.log_probs_chunk_size,
                log_prob_keep_mask=keep_mask,
            )
            if response_indices is not None and (idx := response_indices[sample_idx]) is not None:
                # Restore the response layout for masked KL, TIS and entropy reductions.
                size = response_lengths[sample_idx]
                log_prob = log_prob.new_zeros(size).index_copy(0, idx, log_prob.reshape(-1)).unsqueeze(-1)
                if with_entropy:
                    entropy = entropy.new_zeros(size).index_copy(0, idx, entropy.reshape(-1))
            res["log_probs"].append(log_prob.squeeze(-1))
            if with_entropy:
                res["entropy"].append(entropy)
            if with_topk:
                k = min(max(int(topk_k), 1), int(logits_chunk.size(-1)))
                res["topk_token_ids"].append(torch.topk(logits_chunk, k=k, dim=-1).indices)
            if gather_topk_token_ids is not None:
                res["topk_log_probs"].append(
                    compute_opd_topk_log_probs(logits_chunk, gather_topk_token_ids, sample_idx)
                )

    # Only contiguous CP shards need redistribution. At CP1 each response is
    # already complete, including the first position of full-document SFT.
    if (
        args.allgather_cp
        and not cp_output_is_zigzag
        and (scoring_cp_size if use_batch_cp else mpu.get_context_parallel_world_size()) > 1
    ):
        _allgather_cp_redistribute(
            res,
            logits=logits,
            args=args,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=max_seq_lens,
            padded_total_lengths=padded_total_lengths,
            dynamic_cp_size=dynamic_cp_size if use_batch_cp else None,
            dynamic_cp_rank=dynamic_cp_rank if use_batch_cp else None,
        )

    return torch.empty((0,), device=logits.device), res


def get_values(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool = False,
    non_loss_data: bool = True,
    max_seq_lens: list[int] | None = None,
    padded_total_lengths: list[int] | None = None,
    cp_output_is_zigzag: bool = False,
    **_,
) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
    """Extract per-token value predictions over response tokens.

    For each sample, extracts response-aligned chunks from the value head
    output and squeezes the final dimension from `[R, 1]` to `[R]`.

    Args:
        logits: Value head output with shape `[1, T, 1]`.
        args: Configuration passed to `get_responses`; temperature scaling is
            disabled for value outputs.
        unconcat_tokens: List of token tensors per sample.
        total_lengths: Total sequence lengths per sample.
        response_lengths: Response segment lengths per sample.
        with_entropy: Unused; kept for signature compatibility.
        non_loss_data: Unused; kept for signature compatibility.
        max_seq_lens: Padded row widths used to locate samples in BSHD output.
        padded_total_lengths: Physical lengths of padded THD documents used to locate zigzag CP shards.
        cp_output_is_zigzag: Slice the value head output as zigzag CP shards and skip redistribution
            even when allgather CP is enabled.

    Returns:
        Tuple of:
        - empty tensor (placeholder for loss-compatible API)
        - Dict with key "values" mapping to a list of `[R]` value tensors
        per sample.
    """
    value_list = []
    for logits_chunk, _ in get_responses(
        logits,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=max_seq_lens,
        padded_total_lengths=padded_total_lengths,
        cp_output_is_zigzag=cp_output_is_zigzag,
        apply_temperature=False,
    ):
        assert logits_chunk.size(-1) == 1, f"{logits_chunk.shape}"
        value_list.append(logits_chunk.squeeze(-1))

    res = {
        "values": value_list,
    }

    if args.allgather_cp and not cp_output_is_zigzag and mpu.get_context_parallel_world_size() > 1:
        _allgather_cp_redistribute(
            res,
            logits=logits,
            args=args,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=max_seq_lens,
            padded_total_lengths=padded_total_lengths,
        )

    return torch.empty((0,), device=logits.device), res


def compute_advantages_and_returns(
    args: Namespace, rollout_data: RolloutBatch, *, inline_log_probs: bool = False
) -> None:
    """Compute final advantages and observe their results off-thread."""
    if not mpu.is_pipeline_last_stage():
        return
    with tracing.stages.advantage_compute(estimator=args.advantage_estimator, end_on_exit=False) as span:
        try:
            # return padded_total_lengths for cp slicing
            padded_total_lengths = _compute_advantages_and_returns(
                args, rollout_data, inline_log_probs=inline_log_probs
            )
        except BaseException as error:
            span.end(error)
            raise
        span.freeze_end()
    record_deferred_advantage_results(
        span, partial(prepare_advantage_results, args, rollout_data, padded_total_lengths)
    )


def _compute_advantages_and_returns(
    args: Namespace, rollout_data: RolloutBatch, *, inline_log_probs: bool = False
) -> list[int] | None:
    """Compute advantages and returns in-place based on
    `args.advantage_estimator`.

    This function extracts rewards, log-probs, values, and masks from
    `rollout_data`, computes KL divergences, then dispatches to the estimator
    named by `relax.algorithms.spec.ALGORITHM_SPECS[...].advantage_fn`. The
    supported methods are whatever that registry holds -- deliberately not
    listed here, because keeping algorithm names in prose is the duplication
    the registry exists to remove. When `args.normalize_advantages` is True,
    advantages are whitened across the data-parallel group using masked
    statistics.

    Early returns if both `log_probs` and `values` are None (intermediate
    pipeline stages).

    Args:
        args: Configuration specifying estimator type, KL coefficient,
            normalization settings, and other hyperparameters.
        rollout_data: Dict containing input lists ("log_probs", "ref_log_probs",
            "rewards", "values", "response_lengths", "loss_masks",
            "total_lengths"). Modified in-place to add "advantages" and
            "returns" keys, each mapping to lists of tensors per sample.
        inline_log_probs: When policy log-probabilities are computed later and KL is disabled,
            allow reference or rollout log-probabilities to supply the shape and device for zero KL tensors.
    """
    log_probs: list[torch.Tensor] = rollout_data.get("rollout_log_probs" if args.use_rollout_logprobs else "log_probs")
    ref_log_probs: list[torch.Tensor] = rollout_data.get("ref_log_probs")
    rewards: list[float] | list[torch.Tensor] = rollout_data.get("rewards")
    values: list[torch.Tensor] | None = rollout_data.get("values")
    response_lengths: list[int] = rollout_data.get("response_lengths")
    loss_masks: list[torch.Tensor] = rollout_data.get("loss_masks")
    total_lengths: list[int] = rollout_data.get("total_lengths")
    max_seq_lens: list[int] | None = rollout_data.get("max_seq_lens", None)
    padded_total_lengths: list[int] | None = maybe_padded_total_lengths(
        total_lengths,
        args.qkv_format,
        needs_unsplit_forward(args, rollout_data.get("multimodal_train_inputs") is not None),
        args=args,
    )

    # return when not the last pp stage.
    if not mpu.is_pipeline_last_stage():
        return

    if args.kl_coef == 0 or not log_probs:
        # when kl_coef is 0, we won't compute ref_log_prob
        xs = log_probs if log_probs is not None else values
        if xs is None and inline_log_probs and args.kl_coef == 0:
            # Only shape/device are used. Reference/sampling probabilities are never PPO old log-probs.
            xs = ref_log_probs if ref_log_probs is not None else rollout_data.get("rollout_log_probs")
            if xs is None:
                raise ValueError("Colocate true-on-policy GRPO requires ref or rollout log-probs for zero-KL shapes.")
        kl = [torch.zeros_like(x, dtype=torch.float32, device=x.device) for x in xs]
    else:
        kl = [
            compute_approx_kl(
                log_probs[i],
                ref_log_probs[i],
                kl_loss_type=args.kl_loss_type,
            )
            for i in range(len(log_probs))
        ]

    advantages, returns = compute_advantages_and_returns_impl(
        args,
        rewards=rewards,
        kl=kl,
        loss_masks=loss_masks,
        response_lengths=response_lengths,
        total_lengths=total_lengths,
        values=values,
        # Only this path can compute it: `maybe_padded_total_lengths` reads
        # args.qkv_format plus the VL / unsplit-forward flags, which the
        # Advantages deployment does not have. GAE needs it to slice CP shards
        # at the padded offsets; omitting it does not raise, it reads the wrong
        # token positions.
        padded_total_lengths=padded_total_lengths,
    )

    # Optional pure OPD mode: remove all non-OPD reward contribution.
    # This keeps only the OPD KL term injected below.
    if args.use_opd and args.opd_only_reward:
        assert isinstance(advantages, list), f"Expected list advantages, got {type(advantages)}"
        assert isinstance(returns, list), f"Expected list returns, got {type(returns)}"
        advantages = [torch.zeros_like(a) for a in advantages]
        returns = [torch.zeros_like(r) for r in returns]

    # Apply on-policy distillation KL penalty to advantages (orthogonal to advantage estimator)
    if args.use_opd:
        apply_opd_to_advantages(args, rollout_data, advantages)

    # TODO: OpenRLHF always does advantages normalization but veRL doesn't seem to do it.
    if args.normalize_advantages:
        all_advs = torch.cat(advantages)
        # Under dynamic CP, rollout_data was merged back to full-length responses
        # (dynamic_cp_merge_output), so advantages/masks are already full — use cp=1
        # (no zig-zag chunking). The whitening stats are unchanged by the CP-group
        # replication (uniform duplication doesn't move mean/std).
        cp_size = 1 if getattr(args, "dynamic_context_parallel", False) else mpu.get_context_parallel_world_size()
        if cp_size == 1:
            all_masks = torch.cat(loss_masks)
        else:
            mask_chunks = []
            for i in range(len(advantages)):
                total_len = total_lengths[i]
                response_len = response_lengths[i]
                max_seq_len = max_seq_lens[i] if max_seq_lens is not None else None
                padded_total_length = padded_total_lengths[i] if padded_total_lengths is not None else None

                mask_chunks.append(
                    slice_log_prob_with_cp(
                        loss_masks[i], total_len, response_len, args.qkv_format, max_seq_len, padded_total_length
                    )
                )

            all_masks = torch.cat(mask_chunks)

        assert all_advs.size() == all_masks.size(), (
            f"Shape mismatch before whitening: advantages {all_advs.size()}, masks {all_masks.size()}"
        )
        # Which normalisation to apply is declared by the algorithm registry.
        # This used to be a set of estimator names maintained here and a second
        # identical set in `policy_loss_function` below, which is exactly the
        # kind of pair that drifts: the two have to stay in step because
        # token-global normalisation is only correct together with the
        # mask-safe reducer.
        is_token_global = get_algorithm(args.advantage_estimator).advantage_normalization == "token_global"
        if is_token_global or all_masks.numel() > 0:
            dp_group = mpu.get_data_parallel_group()

            if is_token_global:
                whitened_advs_flat, raw_mean, raw_variance, valid_count = distributed_masked_normalize(
                    all_advs,
                    all_masks,
                    process_group=dp_group,
                )
                variance_floor = torch.tensor(1e-8, device=raw_variance.device, dtype=raw_variance.dtype)
                normalized_variance = raw_variance / torch.maximum(raw_variance, variance_floor)
                num_samples = len(advantages)
                raw_mean = raw_mean.detach()
                raw_std = raw_variance.sqrt().detach()
                normalized_mean = torch.zeros_like(raw_mean)
                normalized_std = normalized_variance.sqrt().detach()
                valid_count = valid_count.detach()
                zero_variance = (raw_variance == 0).to(dtype=raw_variance.dtype).detach()
                rollout_data["reinforce_pp_advantage_raw_mean"] = [raw_mean] * num_samples
                rollout_data["reinforce_pp_advantage_raw_std"] = [raw_std] * num_samples
                rollout_data["reinforce_pp_advantage_normalized_mean"] = [normalized_mean] * num_samples
                rollout_data["reinforce_pp_advantage_normalized_std"] = [normalized_std] * num_samples
                rollout_data["reinforce_pp_valid_token_count"] = [valid_count] * num_samples
                rollout_data["reinforce_pp_zero_variance"] = [zero_variance] * num_samples
            else:
                whitened_advs_flat = distributed_masked_whiten(
                    all_advs,
                    all_masks,
                    process_group=dp_group,
                    shift_mean=True,
                )
            chunk_lengths = [chunk.size(0) for chunk in advantages]
            advantages = list(torch.split(whitened_advs_flat, chunk_lengths))

    rollout_data["advantages"] = advantages
    rollout_data["returns"] = returns
    return padded_total_lengths


def icepop_function(
    args,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor],
    rollout_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    **kwargs: Any,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
    rollout_log_probs = torch.cat(rollout_log_probs, dim=0)
    old_log_probs = torch.cat(train_log_probs, dim=0)

    log_ratio = old_log_probs - rollout_log_probs
    ice_ratio = torch.exp(log_ratio)
    ice_abs = (ice_ratio - 1).abs()
    ice_weight = torch.where(
        (ice_ratio >= args.tis_clip_low) & (ice_ratio <= args.tis_clip), ice_ratio, torch.zeros_like(ice_ratio)
    )
    ice_clipfrac = (ice_weight != ice_ratio).float()
    mismatch_k3_kl = ice_ratio - log_ratio - 1
    mismatch_kl = -log_ratio
    metrics = {
        "tis": ice_ratio.clone().detach(),
        "tis_clipfrac": ice_clipfrac.clone().detach(),
        "tis_abs": ice_abs.clone().detach(),
        "mismatch_kl": mismatch_kl.clone().detach(),
        "mismatch_k3_kl": mismatch_k3_kl.clone().detach(),
    }
    pg_loss = pg_loss * ice_weight
    return pg_loss, loss_masks, metrics


def _get_reinforce_plus_plus_mask_safe_reducer(
    reducer: Callable[[torch.Tensor], torch.Tensor],
    loss_masks: list[torch.Tensor],
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Exclude masked non-finite values before a REINFORCE++ reduction."""
    flat_valid_mask = torch.cat([mask.reshape(-1) != 0 for mask in loss_masks], dim=0)

    def reduce_valid_tokens(values: torch.Tensor) -> torch.Tensor:
        valid_mask = flat_valid_mask.to(device=values.device)
        if values.shape[0] != valid_mask.numel():
            raise ValueError(
                "REINFORCE++ reducer expected one value per response token, "
                f"got {values.shape[0]} values for {valid_mask.numel()} mask elements."
            )
        safe_values = torch.where(valid_mask, values, torch.zeros_like(values))
        return reducer(safe_values)

    return reduce_valid_tokens


def _reference_kl_loss(
    args: Namespace,
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    # A zero coefficient makes KL diagnostic-only. Attaching its graph
    # can still produce NaN gradients through 0 * exp(large_log_ratio).
    with torch.set_grad_enabled(torch.is_grad_enabled() and args.kl_loss_coef != 0):
        importance_ratio = torch.exp(log_probs - old_log_probs) if args.use_unbiased_kl else None
        kl = compute_approx_kl(
            log_probs, ref_log_probs, kl_loss_type=args.kl_loss_type, importance_ratio=importance_ratio
        )
        return sum_of_sample_mean(kl)


def _build_fipo_context(
    args: Namespace,
    batch: RolloutBatch,
    log_probs: torch.Tensor,
    full_log_probs: list[torch.Tensor] | None,
    full_old_log_probs: list[torch.Tensor] | None,
) -> dict[str, Any]:
    """Keep CP layout knowledge here and scan complete responses in the algorithm."""
    dynamic_cp_size = batch.get("dynamic_cp_size")
    dynamic_cp_rank = batch.get("dynamic_cp_rank")
    cp_size = dynamic_cp_size if dynamic_cp_size is not None else mpu.get_context_parallel_world_size()
    full_loss_masks = [mask.to(device=log_probs.device) for mask in batch["loss_masks"]]
    if cp_size == 1:
        return {"loss_masks": full_loss_masks}
    if full_log_probs is None or full_old_log_probs is None:
        raise ValueError("FIPO with CP > 1 requires gathered full_log_probs and full_old_log_probs")

    max_seq_lens = batch.get("max_seq_lens")
    padded_total_lengths = batch.get("padded_total_lengths")

    def slice_to_local(per_sample: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        return [
            slice_log_prob_with_cp(
                row,
                total_length,
                response_length,
                qkv_format=args.qkv_format,
                max_token_len=max_seq_lens[i] if max_seq_lens is not None else None,
                padded_total_length=padded_total_lengths[i] if padded_total_lengths is not None else None,
                dynamic_cp_size=dynamic_cp_size,
                dynamic_cp_rank=dynamic_cp_rank,
            )
            for i, (row, total_length, response_length) in enumerate(
                zip(per_sample, batch["total_lengths"], batch["response_lengths"], strict=True)
            )
        ]

    return {
        "loss_masks": slice_to_local(full_loss_masks),
        "full_ppo_kl": [old - new for old, new in zip(full_old_log_probs, full_log_probs, strict=True)],
        "full_loss_masks": full_loss_masks,
        "slice_to_local": slice_to_local,
    }


def policy_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    *,
    reentrant_checkpoint: bool = False,
    lm_head_forward: Callable[..., tuple[torch.Tensor, torch.Tensor | None]] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute policy loss (PPO/GSPO/SAPO) and metrics.

    Computes current log-probabilities and entropy from model logits, then
    calculates policy gradient loss. For GSPO, gathers full sequences via
    context-parallel all-gather before computing per-sample KL. For SAPO,
    uses soft gating instead of hard clipping. Optionally applies TIS
    (Truncated Importance Sampling) correction and adds KL loss term if configured.

    Args:
        args: Configuration controlling advantage estimator, clipping thresholds,
            entropy/KL coefficients, and TIS settings.
        batch: Mini-batch containing "advantages", "log_probs" (old policy),
            "unconcat_tokens", "response_lengths", "total_lengths", "loss_masks",
            and optionally "ref_log_probs" and "rollout_log_probs".
        logits: Policy logits with shape `[1, T, V]` or hidden states when the LM head is deferred.
        sum_of_sample_mean: Reduction function that averages per-sample values.
        reentrant_checkpoint: Skip metric-only entropy during backward recomputation
            under reentrant activation checkpointing.
        lm_head_forward: Deferred LM head that projects response hidden states to logits in chunks.

    Returns:
        Tuple of `(loss, metrics)` where `loss` is a scalar tensor and `metrics`
        is a dict containing detached scalars: "loss", "pg_loss",
        "entropy_loss", "pg_clipfrac", "ppo_kl". Additional keys "kl_loss",
        "tis", "ois", "tis_clipfrac" are included when the respective features
        are enabled.
    """
    # OPD uses the original batch masks, even when TIS replaces the policy reducer below.
    opd_metric_reducer = sum_of_sample_mean

    # Same registry field as `compute_advantages_and_returns` reads: the
    # mask-safe reducer is the other half of token-global normalisation, not an
    # independent choice.
    algorithm = get_algorithm(args.advantage_estimator)
    is_token_global = algorithm.advantage_normalization == "token_global"
    is_score_centering = algorithm.policy_loss_fn == "score_centering"
    is_fipo = algorithm.policy_loss_fn == "fipo"
    if is_fipo and not batch["loss_masks"] and not batch["response_lengths"]:
        # No responses at all. A rank with empty shards of real responses must
        # still join the CP collectives below.
        empty = logits[:0].reshape(-1).float()
        loss = empty.sum()
        if reentrant_checkpoint and torch.is_grad_enabled() and args.entropy_coef == 0:
            return loss, {}
        _, _, metrics = compute_policy_loss_for(
            args, log_probs=empty, ppo_kl=empty, advantages=empty, fipo_context={"loss_masks": []}
        )
        keys = ("loss", "pg_loss", "entropy_loss", "pg_clipfrac", "ppo_kl")
        return loss, {**dict.fromkeys(keys, loss.detach()), **metrics}

    if isinstance(batch["advantages"], list):
        advantages = torch.cat(batch["advantages"], dim=0)
    else:
        advantages = batch["advantages"]

    if is_score_centering:
        # Checkpoint replay must not mutate the CPU-resident batch or retain GPU tables.
        batch = batch.copy()
        for key in ("rollout_topk_token_ids", "rollout_topk_log_probs"):
            batch[key] = [row.to(logits.device) for row in batch[key]]

    if is_token_global:
        sum_of_sample_mean = _get_reinforce_plus_plus_mask_safe_reducer(sum_of_sample_mean, batch["loss_masks"])

    true_on_policy = args.true_on_policy_mode
    # In true on-policy mode, actor_fwd is absent so batch["log_probs"] is missing;
    # old_log_probs is derived inline from this forward (assigned after the pass below).
    if not true_on_policy:
        old_log_probs = batch["rollout_log_probs"] if args.use_rollout_logprobs else batch["log_probs"]

    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]
    max_seq_lens = batch.get("max_seq_lens", None)
    padded_total_lengths = batch.get("padded_total_lengths", None)

    # A reentrant checkpoint enables grad only on its backward replay.
    with_entropy = args.entropy_coef != 0 or not (reentrant_checkpoint and torch.is_grad_enabled())
    _, log_probs_and_entropy = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        response_indices=batch.get("response_indices"),
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        use_rollout_sampling_replay=getattr(args, "use_rollout_sampling_replay", False),
        rollout_sampling_mask_ids=batch.get("rollout_sampling_mask_ids"),
        rollout_sampling_mask_offsets=batch.get("rollout_sampling_mask_offsets"),
        with_entropy=with_entropy,
        gather_topk_token_ids=(
            batch["rollout_topk_token_ids"] if is_score_centering else resolve_opd_gather_topk_token_ids(args, batch)
        ),
        max_seq_lens=max_seq_lens,
        padded_total_lengths=padded_total_lengths,
        cp_output_is_zigzag=batch.get("cp_output_is_zigzag", False),
        dynamic_cp_size=batch.get("dynamic_cp_size", None),
        dynamic_cp_rank=batch.get("dynamic_cp_rank", None),
        lm_head_forward=lm_head_forward,
    )

    log_probs = log_probs_and_entropy["log_probs"]
    if true_on_policy:
        # Same weights + deterministic Megatron forward ⇒ old_log_probs == log_probs.
        # Detaching makes ratio = exp(log_probs - log_probs.detach()) ≡ 1 with the
        # gradient of log_probs flowing through pg_loss, recovering vanilla PG.
        # TIS (which compares train-engine vs rollout-engine log_probs) still works
        # because train_log_probs is numerically identical to what actor_fwd produced.
        old_log_probs = [lp.detach() for lp in log_probs]

    full_log_probs = None
    full_old_log_probs = None
    needs_gather = algorithm.needs_full_log_probs
    if is_fipo and needs_gather:
        cp_size = batch.get("dynamic_cp_size")
        needs_gather = (cp_size if cp_size is not None else mpu.get_context_parallel_world_size()) > 1
    if args.use_opsm or needs_gather:
        padded_iter = padded_total_lengths if padded_total_lengths is not None else [None] * len(log_probs)
        widths = max_seq_lens if max_seq_lens is not None else [None] * len(log_probs)
        # Reconstruct each response from this microbatch's zigzag CP shards.
        dynamic_cp_size = batch.get("dynamic_cp_size", None)
        dynamic_cp_rank = batch.get("dynamic_cp_rank", None)
        dynamic_cp_group = (
            mpu.get_dynamic_data_context_parallel_groups(group_size=dynamic_cp_size)
            if dynamic_cp_size is not None
            else None
        )

        def gather_responses(rows: list[torch.Tensor]) -> list[torch.Tensor]:
            return [
                all_gather_with_cp(
                    row,
                    total,
                    length,
                    padded_total_length=padded,
                    qkv_format=args.qkv_format,
                    max_seq_len=width,
                    dynamic_cp_size=dynamic_cp_size,
                    dynamic_cp_rank=dynamic_cp_rank,
                    dynamic_cp_group=dynamic_cp_group,
                )
                for row, total, length, padded, width in zip(
                    rows, total_lengths, response_lengths, padded_iter, widths, strict=is_fipo
                )
            ]

        if is_fipo:
            # Both the influence weights and OPSM's rejection decision are detached.
            with torch.no_grad():
                full_log_probs = gather_responses([row.detach() for row in log_probs])
                full_old_log_probs = gather_responses([row.detach() for row in old_log_probs])
        else:
            full_log_probs = gather_responses(log_probs)
            full_old_log_probs = gather_responses(old_log_probs)

    # Compute OPSM mask if enabled
    if args.use_opsm:
        if is_fipo:
            # OPSM multiplies by the mask after subtraction. Clear nonfinite
            # placeholders first so a masked token cannot veto sequence rejection.
            for i, mask in enumerate(batch["loss_masks"]):
                active = mask > 0
                full_log_probs[i] = torch.where(active, full_log_probs[i], 0.0)
                full_old_log_probs[i] = torch.where(active, full_old_log_probs[i], 0.0)
        opsm_mask, opsm_clipfrac = compute_opsm_mask(
            args=args,
            full_log_probs=full_log_probs,
            full_old_log_probs=full_old_log_probs,
            advantages=batch["advantages"],
            loss_masks=batch["loss_masks"],
        )

    # Compute KL divergence (GSPO uses sequence-level KL, others use per-token KL)
    if algorithm.kl_level == "sequence":
        ppo_kl = compute_gspo_kl(
            full_log_probs=full_log_probs,
            full_old_log_probs=full_old_log_probs,
            local_log_probs=log_probs,
            loss_masks=batch["loss_masks"],
        )
    old_log_probs = torch.cat(old_log_probs, dim=0)
    log_probs = torch.cat(log_probs, dim=0)

    policy_kwargs: dict[str, dict[str, Any]] = {}
    policy_active = None
    if is_fipo:
        policy_kwargs["fipo_context"] = _build_fipo_context(args, batch, log_probs, full_log_probs, full_old_log_probs)
        local_masks = policy_kwargs["fipo_context"]["loss_masks"]
        policy_active = torch.cat(local_masks) > 0 if local_masks else torch.zeros_like(log_probs, dtype=torch.bool)
        if policy_active.shape != log_probs.shape:
            raise ValueError("FIPO loss_masks must cover exactly the local ppo_kl tokens")
    elif is_score_centering:
        sc_context = build_score_centering_context(args, batch, log_probs_and_entropy)
        policy_active = sc_context["loss_mask"] != 0
        policy_kwargs["score_centering_context"] = sc_context
    if policy_active is not None:
        # Observation and padding rows may contain -inf behavior placeholders.
        # Sanitize before both the objective and ordinary diagnostic/reward math.
        log_probs = torch.where(policy_active, log_probs, 0)
        old_log_probs = torch.where(policy_active, old_log_probs, 0)
    if algorithm.kl_level == "token":
        ppo_kl = old_log_probs - log_probs

    pg_loss, pg_clipfrac, policy_scalar_metrics = compute_policy_loss_for(
        args,
        log_probs=log_probs,
        ppo_kl=ppo_kl,
        advantages=advantages,
        **policy_kwargs,
    )

    if args.use_opsm:
        pg_loss = pg_loss * opsm_mask

    pg_loss_masks = batch["loss_masks"]
    behavior_log_probs = batch.get("rollout_log_probs")
    if (
        batch.get("response_indices") is not None or (is_fipo and (args.get_mismatch_metrics or args.use_tis))
    ) and behavior_log_probs is not None:
        # Clear placeholders before TIS exponentiation. FIPO rows may be CP-local.
        behavior_masks = local_masks if is_fipo else pg_loss_masks
        behavior_log_probs = [
            torch.where(mask != 0, row, 0) for mask, row in zip(behavior_masks, behavior_log_probs, strict=True)
        ]
    if not is_score_centering and (args.get_mismatch_metrics or args.use_tis):
        # Rejection rates must count rejected tokens, so aggregate diagnostics with the original masks.
        sum_of_sample_mean_for_mismatch_metrics = sum_of_sample_mean

        assert "rollout_log_probs" in batch, "rollout_log_probs must be provided for TIS"

        ois = (-ppo_kl.detach()).exp()
        # In true on-policy mode batch["log_probs"] is absent; old_log_probs (detached
        # list of this-step forward) is numerically identical to what actor_fwd produced,
        # so TIS measures the same train-engine vs rollout-engine mismatch.
        tis_train_log_probs = (
            [lp.detach() for lp in log_probs_and_entropy["log_probs"]] if true_on_policy else batch["log_probs"]
        )
        if is_fipo:
            tis_train_log_probs = [
                torch.where(mask > 0, row, 0) for mask, row in zip(local_masks, tis_train_log_probs, strict=True)
            ]
        tis_kwargs = {
            "args": args,
            "pg_loss": pg_loss,
            "train_log_probs": tis_train_log_probs,
            "rollout_log_probs": behavior_log_probs,
            "loss_masks": batch["loss_masks"],
            "total_lengths": total_lengths,
            "response_lengths": response_lengths,
        }

        if args.custom_tis_function_path is not None:
            tis_func = load_function(args.custom_tis_function_path)
        else:
            tis_func = vanilla_tis_function
        if args.use_tis:
            pg_loss, pg_loss_masks, tis_metrics = tis_func(**tis_kwargs)
        else:
            # A custom TIS/RS callback may reweight or mask its inputs in place.
            with torch.no_grad():
                if args.custom_tis_function_path is not None:
                    tis_kwargs["pg_loss"] = pg_loss.clone()
                    for key in ("train_log_probs", "rollout_log_probs", "loss_masks"):
                        tis_kwargs[key] = [row.clone() for row in tis_kwargs[key]]
                    tis_kwargs["total_lengths"] = list(total_lengths)
                    tis_kwargs["response_lengths"] = list(response_lengths)
                _, _, tis_metrics = tis_func(**tis_kwargs)

    if not is_score_centering and args.use_tis:
        # Rebuild with the modified numerator mask while preserving the original
        # logical-sample denominator. The masks are sliced with CP in the reducer.
        sum_of_sample_mean = get_sum_of_sample_mean(
            total_lengths,
            response_lengths,
            pg_loss_masks,
            args.calculate_per_token_loss,
            args.qkv_format,
            max_seq_lens,
            padded_total_lengths,
            dynamic_cp_size=batch.get("dynamic_cp_size", None),
            dynamic_cp_rank=batch.get("dynamic_cp_rank", None),
            sample_denoms=batch.get("sample_index_mask_sums", None),
        )
        if is_token_global:
            sum_of_sample_mean = _get_reinforce_plus_plus_mask_safe_reducer(sum_of_sample_mean, pg_loss_masks)

    # Determine pg_loss reducer: use custom if specified, otherwise default
    if args.custom_pg_loss_reducer_function_path is not None:
        custom_pg_loss_reducer_func = load_function(args.custom_pg_loss_reducer_function_path)
        pg_loss_reducer = custom_pg_loss_reducer_func(
            total_lengths, response_lengths, pg_loss_masks, args.calculate_per_token_loss
        )
        if is_token_global:
            pg_loss_reducer = _get_reinforce_plus_plus_mask_safe_reducer(pg_loss_reducer, pg_loss_masks)
    else:
        pg_loss_reducer = sum_of_sample_mean

    pg_loss = pg_loss_reducer(pg_loss)

    loss = pg_loss
    if with_entropy:
        entropy = torch.cat(log_probs_and_entropy["entropy"], dim=0)
        if policy_active is not None:
            entropy = torch.where(policy_active, entropy, 0)
        entropy_loss = sum_of_sample_mean(entropy)
        loss = pg_loss - args.entropy_coef * entropy_loss

    if args.use_kl_loss:
        ref_log_probs = torch.cat(batch["ref_log_probs"], dim=0)
        if policy_active is not None:
            ref_log_probs = torch.where(policy_active, ref_log_probs, 0)
        kl_loss = _reference_kl_loss(args, log_probs, old_log_probs, ref_log_probs, sum_of_sample_mean)
        if args.kl_loss_coef != 0:
            loss = loss + args.kl_loss_coef * kl_loss

    opd_loss, opd_reported_loss = compute_policy_opd_loss(
        args=args,
        batch=batch,
        metric_reducer=opd_metric_reducer,
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        log_probs_and_entropy=log_probs_and_entropy,
    )
    if opd_loss is not None:
        loss = loss + opd_loss

    if log_probs.numel() == 0:
        loss = loss + 0 * logits.sum(dtype=torch.float32)

    if not with_entropy:
        return loss, {}  # The checkpoint forward already returned the metrics.

    pg_clipfrac = sum_of_sample_mean(pg_clipfrac)
    ppo_kl = sum_of_sample_mean(ppo_kl)

    train_rollout_logprob_abs_diff = None
    if behavior_log_probs is not None:
        rollout_log_probs = torch.cat(behavior_log_probs, dim=0)
        # Train/inference mismatch = |train-engine logprob - rollout-engine logprob| for
        # the SAME tokens+weights. old_log_probs is the wrong reference under
        # --use-rollout-logprobs: there old_log_probs IS rollout_log_probs (see the
        # assignment above), so the diff would collapse to 0. Use the actor-fwd
        # train-side recompute (batch["log_probs"], populated when --get-mismatch-metrics
        # forces the extra forward) and fall back to this step's fresh forward log_probs
        # otherwise (colocate on-policy: rollout weights == current weights).
        if not args.use_rollout_logprobs:
            train_side_log_probs = old_log_probs
        elif batch.get("log_probs"):
            train_side_log_probs = torch.cat(batch["log_probs"], dim=0)
        else:
            train_side_log_probs = log_probs.detach()
        if policy_active is not None:
            rollout_log_probs = torch.where(policy_active, rollout_log_probs, 0)
            train_side_log_probs = torch.where(policy_active, train_side_log_probs, 0)
        train_rollout_logprob_abs_diff = sum_of_sample_mean((train_side_log_probs - rollout_log_probs).abs())
        train_rollout_prob_abs_diff = sum_of_sample_mean(
            (torch.exp(train_side_log_probs) - torch.exp(rollout_log_probs)).abs()
        )

    reported_loss = {
        "loss": loss.clone().detach(),
        "pg_loss": pg_loss.clone().detach(),
        "entropy_loss": entropy_loss.clone().detach(),
        "pg_clipfrac": pg_clipfrac.clone().detach(),
        "ppo_kl": ppo_kl.clone().detach(),
    }

    # Trajectory-replay capture: record the loss.policy stage. No-op unless
    # capture is enabled and this step is selected (single global read).
    capture_hooks.capture_policy_loss(
        old_log_probs=old_log_probs,
        log_probs=log_probs,
        entropy=entropy,
        advantages=advantages,
        loss_masks=batch["loss_masks"],
        response_lengths=response_lengths,
        total_lengths=total_lengths,
        reported_loss=reported_loss,
        micro_batch_index=batch.get("micro_batch_index"),
    )

    if train_rollout_logprob_abs_diff is not None:
        reported_loss["train_rollout_logprob_abs_diff"] = train_rollout_logprob_abs_diff.clone().detach()
        reported_loss["train_rollout_prob_abs_diff"] = train_rollout_prob_abs_diff.clone().detach()

    if args.use_kl_loss:
        reported_loss["kl_loss"] = kl_loss.clone().detach()

    reported_loss.update(opd_reported_loss)

    if is_score_centering and args.get_mismatch_metrics:
        # Diagnostics only: the old TIS helper also multiplies pg_loss, which
        # would incorrectly apply a sampled-token weight to the SC correction.
        log_ratio = (train_side_log_probs - rollout_log_probs).detach()
        reported_loss["mismatch_kl"] = sum_of_sample_mean(-log_ratio)
        reported_loss["mismatch_k3_kl"] = sum_of_sample_mean(log_ratio.exp() - log_ratio - 1)
    elif not is_score_centering and (args.get_mismatch_metrics or args.use_tis):
        # Aggregate mismatch/TIS/RS related metrics with the *pre-RS* masks.
        # See comment above where `sum_of_sample_mean_for_mismatch_metrics` is defined.
        reported_loss["ois"] = sum_of_sample_mean_for_mismatch_metrics(ois).clone().detach()
        # Assume all metrics are already cloned and detached
        for metric_key, metric_value in tis_metrics.items():
            key_name = f"{metric_key}"
            reported_loss[key_name] = sum_of_sample_mean_for_mismatch_metrics(metric_value)

    if args.use_opsm:
        reported_loss["opsm_clipfrac"] = opsm_clipfrac

    duplicate_policy_metrics = reported_loss.keys() & policy_scalar_metrics.keys()
    if duplicate_policy_metrics:
        raise ValueError(f"Policy scalar metrics would overwrite existing metrics: {sorted(duplicate_policy_metrics)}")
    reported_loss.update(policy_scalar_metrics)

    return loss, reported_loss


def value_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute clipped value loss and metrics.

    Extracts current value predictions from `logits`, compares them against
    stored old values with clipping, and computes the maximum of clipped and
    unclipped squared errors (PPO-style value clipping).

    Args:
        args: Configuration containing `value_clip` threshold.
        batch: Mini-batch with "values" (old predictions), "returns",
            "unconcat_tokens", "total_lengths", and "response_lengths".
        logits: Value head output with shape `[1, T, 1]`.
        sum_of_sample_mean: Reduction function that averages per-sample values.

    Returns:
        Tuple of `(loss, metrics)` where `loss` is a scalar tensor and
        `metrics` contains detached scalars "value_loss" and "value_clipfrac".
    """
    old_values = torch.cat(batch["values"], dim=0)

    _, values = get_values(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        max_seq_lens=batch.get("max_seq_lens", None),
        padded_total_lengths=batch.get("padded_total_lengths", None),
        cp_output_is_zigzag=batch.get("cp_output_is_zigzag", False),
    )
    values = torch.cat([value.flatten() for value in values["values"]], dim=0)

    returns = torch.cat(batch["returns"], dim=0)

    values_clipfrac = torch.abs(values - old_values) > args.value_clip
    values_clipped = old_values + (values - old_values).clamp(-args.value_clip, args.value_clip)
    surr1 = (values_clipped - returns) ** 2
    surr2 = (values - returns) ** 2
    loss = torch.max(surr1, surr2)

    loss = sum_of_sample_mean(loss)
    values_clipfrac = sum_of_sample_mean(values_clipfrac.float())

    # make sure the gradient could backprop correctly.
    if values.numel() == 0:
        loss += 0 * values.sum()

    reported_loss = {
        "value_loss": loss.clone().detach(),
        "value_clipfrac": values_clipfrac.clone().detach(),
    }

    return loss, reported_loss


def _sft_loss_metrics(
    args: Namespace,
    batch: RolloutBatch,
    loss: torch.Tensor,
    token_losses: torch.Tensor,
    *,
    negate: bool = False,
) -> dict[str, torch.Tensor]:
    """Reuse computed token NLL for source diagnostics without changing
    loss."""
    metrics = {"loss": loss.clone().detach()}
    names = getattr(args, "_sft_dataset_names", ())
    groups = batch.get(METADATA_GROUP_FIELD)
    if not names and groups is None:
        return metrics
    if negate:
        token_losses = -token_losses.detach()
    masks = get_cp_local_loss_masks(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
        args.qkv_format,
        batch.get("max_seq_lens"),
        batch.get("padded_total_lengths"),
        batch.get("dynamic_cp_size"),
        batch.get("dynamic_cp_rank"),
    )
    cp_rank = batch.get("dynamic_cp_rank")
    if cp_rank is None:
        cp_rank = mpu.get_context_parallel_rank()
    if names:
        dataset_ids = batch.get("dataset_ids")
        if dataset_ids is None:
            raise ValueError("YAML mixture training requires dataset_ids in every microbatch")
        metrics.update(dataset_loss_sums(names, dataset_ids, token_losses, masks, count_samples=cp_rank == 0))
    if groups is not None:
        metrics.update(metadata_loss_sums(groups, token_losses, masks, count_samples=cp_rank == 0))
    return metrics


def sft_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute supervised NLL from full logits over the response tokens."""
    return _sft_response_loss(args, batch, logits, sum_of_sample_mean)


def _sft_response_loss(
    args: Namespace,
    batch: RolloutBatch,
    model_output: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    *,
    lm_head_forward: Callable[..., tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    selective_logit_rows: list[tuple[int, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    _, scores = get_log_probs_and_entropy(
        model_output,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        pre_shifted_labels=batch.get("unconcat_pre_shifted_labels"),
        with_entropy=False,
        max_seq_lens=batch.get("max_seq_lens"),
        padded_total_lengths=batch.get("padded_total_lengths"),
        cp_output_is_zigzag=batch.get("cp_output_is_zigzag", False),
        dynamic_cp_size=batch.get("dynamic_cp_size"),
        dynamic_cp_rank=batch.get("dynamic_cp_rank"),
        lm_head_forward=lm_head_forward,
        selective_logit_rows=selective_logit_rows,
    )
    log_probs = torch.cat(scores["log_probs"], dim=0)
    loss = -sum_of_sample_mean(log_probs)
    # Keep empty response shards connected to the model output for backward.
    if log_probs.numel() == 0:
        loss += 0 * model_output.sum()
    return loss, _sft_loss_metrics(args, batch, loss, log_probs, negate=True)


def dpo_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute a pair-summed DPO objective using explicit pair identity."""
    if len(batch["response_lengths"]) % 2 != 0:
        raise ValueError("DPO micro-batch must contain an even number of chosen/rejected branches")
    _, values = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        with_entropy=False,
        max_seq_lens=batch.get("max_seq_lens", None),
        padded_total_lengths=batch.get("padded_total_lengths", None),
        dynamic_cp_size=batch.get("dynamic_cp_size", None),
        dynamic_cp_rank=batch.get("dynamic_cp_rank", None),
    )
    policy_token_log_probs = values["log_probs"]

    pair_ids = batch.get("preference_branch_pair_ids")
    branch_is_chosen = batch.get("preference_is_chosen")
    if pair_ids is None or branch_is_chosen is None:
        raise ValueError("DPO batch is missing preference pair identity fields")
    chosen_indices, rejected_indices = build_preference_pair_indices(pair_ids, branch_is_chosen)
    chosen_index = torch.as_tensor(chosen_indices, dtype=torch.long, device=logits.device)
    rejected_index = torch.as_tensor(rejected_indices, dtype=torch.long, device=logits.device)

    policy_sums = masked_sequence_sums(policy_token_log_probs, batch["loss_masks"], logits.device)
    policy_chosen = policy_sums.index_select(0, chosen_index)
    policy_rejected = policy_sums.index_select(0, rejected_index)
    reference_free = bool(args.dpo_reference_free)
    if reference_free:
        reference_chosen = reference_rejected = None
    else:
        reference_values = batch.get("ref_log_probs")
        if reference_values is None:
            raise ValueError("standard DPO batch is missing frozen-reference log-probabilities")
        reference_sums = masked_sequence_sums(reference_values, batch["loss_masks"], logits.device)
        reference_chosen = reference_sums.index_select(0, chosen_index)
        reference_rejected = reference_sums.index_select(0, rejected_index)
    pair_losses = dpo_pair_loss(
        policy_chosen,
        policy_rejected,
        reference_chosen=reference_chosen,
        reference_rejected=reference_rejected,
        beta=args.dpo_beta,
        reference_free=reference_free,
    )
    chosen_rewards = dpo_rewards(policy_chosen, reference_chosen, beta=args.dpo_beta)
    rejected_rewards = dpo_rewards(policy_rejected, reference_rejected, beta=args.dpo_beta)
    # pair_losses is never empty: build_preference_pair_indices raises on an
    # empty micro-batch, so no gradient-safety fallback is needed here.
    loss = pair_losses.sum()
    reward_margin = chosen_rewards - rejected_rewards
    strict, tie, tie_aware = preference_accuracy(reward_margin)
    metrics = {
        "dpo/loss": pair_losses.detach().sum(),
        "dpo/logps_chosen": policy_chosen.detach().sum(),
        "dpo/logps_rejected": policy_rejected.detach().sum(),
        "dpo/reward_chosen": chosen_rewards.detach().sum(),
        "dpo/reward_rejected": rejected_rewards.detach().sum(),
        "dpo/reward_margin": reward_margin.detach().sum(),
        "dpo/strict_accuracy": strict.to(torch.float32).detach().sum(),
        "dpo/tie_rate": tie.to(torch.float32).detach().sum(),
        "dpo/tie_aware_accuracy": tie_aware.detach().sum(),
    }
    metrics["dpo/pair_accuracy"] = metrics["dpo/strict_accuracy"]
    if not reference_free:
        metrics["dpo/ref_logps_chosen"] = reference_chosen.detach().sum()
        metrics["dpo/ref_logps_rejected"] = reference_rejected.detach().sum()
    return loss, metrics


def reward_model_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute pair-summed Bradley-Terry loss over adjacent chosen/rejected
    branches."""
    if len(batch["total_lengths"]) % 2 != 0:
        raise ValueError("reward-model micro-batch must contain an even number of chosen/rejected branches")
    scores = select_packed_sequence_scores(logits, batch["total_lengths"])
    pair_ids = batch.get("preference_branch_pair_ids")
    branch_is_chosen = batch.get("preference_is_chosen")
    if pair_ids is None or branch_is_chosen is None:
        raise ValueError("reward-model batch is missing preference pair identity fields")
    chosen_indices, rejected_indices = build_preference_pair_indices(pair_ids, branch_is_chosen)
    chosen_index = torch.as_tensor(chosen_indices, dtype=torch.long, device=logits.device)
    rejected_index = torch.as_tensor(rejected_indices, dtype=torch.long, device=logits.device)
    chosen_scores = scores.index_select(0, chosen_index)
    rejected_scores = scores.index_select(0, rejected_index)
    pair_losses = reward_model_pair_loss(chosen_scores, rejected_scores)
    margins = chosen_scores - rejected_scores
    loss = pair_losses.sum()
    return loss, {
        "rm/loss": pair_losses.detach().sum(),
        "rm/score_chosen_mean": chosen_scores.detach().sum(),
        "rm/score_rejected_mean": rejected_scores.detach().sum(),
        "rm/score_margin_mean": margins.detach().sum(),
        "rm/accuracy": (margins > 0).to(torch.float32).detach().sum(),
        "rm/_score_chosen_second_moment": chosen_scores.detach().square().sum(),
        "rm/_score_rejected_second_moment": rejected_scores.detach().square().sum(),
    }


def get_sequence_classification_outputs(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
) -> tuple[torch.Tensor, list[int]]:
    """Pool one classification logit vector per sample on the owning CP
    rank."""
    local_logits: list[torch.Tensor] = []
    local_indices: list[int] = []
    for sample_idx, (logits_chunk, _) in enumerate(
        get_responses(
            logits,
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            max_seq_lens=batch.get("max_seq_lens", None),
            padded_total_lengths=batch.get("padded_total_lengths", None),
            cp_output_is_zigzag=batch.get("cp_output_is_zigzag", False),
            apply_temperature=False,
            dynamic_cp_size=batch.get("dynamic_cp_size", None),
            dynamic_cp_rank=batch.get("dynamic_cp_rank", None),
        )
    ):
        if logits_chunk.shape[0] == 0:
            continue
        if logits_chunk.shape != (1, int(args.num_labels)):
            raise ValueError(
                "sequence classification pooling expected one logit vector with shape "
                f"(1, {args.num_labels}), got {tuple(logits_chunk.shape)} for sample {sample_idx}"
            )
        local_logits.append(logits_chunk.squeeze(0))
        local_indices.append(sample_idx)

    if not local_logits:
        return logits.new_empty((0, int(args.num_labels))), local_indices
    return torch.stack(local_logits, dim=0), local_indices


def gather_with_local_grad(features: torch.Tensor, process_group: dist.ProcessGroup) -> torch.Tensor:
    """Gather detached remote features, preserving only this rank's graph."""
    world_size = dist.get_world_size(process_group)
    if world_size == 1:
        return features
    # Shape agreement is checked collectively before all_gather, so one rank's
    # partial batch cannot leave its peers hanging in a tensor collective.
    shape = torch.tensor(features.shape, device=features.device, dtype=torch.long)
    shapes = [torch.empty_like(shape) for _ in range(world_size)]
    dist.all_gather(shapes, shape, group=process_group)
    torch._assert_async(torch.stack(shapes).eq(shape).all(), "InfoNCE ranks must have equal complete feature batches")
    gathered = [torch.empty_like(features) for _ in range(world_size)]
    dist.all_gather(gathered, features.contiguous(), group=process_group)
    gathered[dist.get_rank(process_group)] = features
    return torch.cat(gathered, dim=0)


def infonce_loss(
    query: torch.Tensor,
    positive: torch.Tensor,
    *,
    temperature: float = 0.05,
    process_group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Native mean one-way InfoNCE, before the backend's gradient reduction.

    Every DP rank evaluates the global objective with only its own feature
    graph attached. Summing those rank-local gradients gives the gradient of
    the full objective.
    """
    if query.ndim != 2 or query.shape != positive.shape or query.shape[0] == 0:
        raise ValueError("InfoNCE features must have matching nonempty [pairs, hidden] shapes")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("InfoNCE temperature must be finite and positive")
    if process_group is None and dist.is_initialized():
        raise ValueError("Distributed InfoNCE requires an explicit data-parallel process group")
    if process_group is not None:
        query = gather_with_local_grad(query, process_group)
        positive = gather_with_local_grad(positive, process_group)
    if query.shape[0] < 2:
        raise ValueError("InfoNCE requires at least two pairs per global batch")
    if query.dtype in (torch.float16, torch.bfloat16):
        query, positive = query.float(), positive.float()
    # Apply the cosine epsilon per row after feature normalization, without
    # constructing a [pairs, pairs, hidden] tensor.
    query = F.normalize(F.normalize(query, dim=-1), dim=-1, eps=1e-8)
    positive = F.normalize(F.normalize(positive, dim=-1), dim=-1, eps=1e-8)
    scores = (query @ positive.transpose(0, 1)) / temperature
    return F.cross_entropy(scores, torch.arange(scores.shape[0], device=scores.device))


infonce_loss.requires_dp_gradient_sum = True


def embedding_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    hidden_states: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Apply InfoNCE or a custom embedding loss, then scale it."""
    from relax.utils.training.embedding import pool_packed_embeddings, scale_for_megatron_sample_mean

    features = pool_packed_embeddings(
        hidden_states,
        batch["total_lengths"],
        positions=batch.get("embedding_positions"),
        padded_lengths=batch.get("padded_total_lengths"),
    )
    group = mpu.get_data_parallel_group(with_context_parallel=False)
    loss_path = args.custom_loss_function_path
    compute_loss = load_function(loss_path) if loss_path else infonce_loss
    mean_loss = compute_loss(
        features[::2], features[1::2], temperature=args.contrastive_temperature, process_group=group
    )
    global_pairs = int(batch.get("dynamic_global_batch_size", args.global_batch_size))
    dp_size = dist.get_world_size(group)
    loss = scale_for_megatron_sample_mean(mean_loss, global_pairs=global_pairs, dp_size=dp_size)
    metric_loss = loss.detach()
    if getattr(compute_loss, "requires_dp_gradient_sum", False):
        # Each rank owns a disjoint part of the global gradient; compensate
        # for DDP averaging while keeping the forward value and metric intact.
        loss = metric_loss + (loss - metric_loss) * dp_size
    return loss, {"loss": metric_loss}


def sequence_classification_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute single-label CE or multi-label BCE on last-valid-token
    logits."""
    labels = batch.get("classification_labels")
    if labels is None:
        raise ValueError("sequence classification batch is missing classification_labels")

    metric_name = "accuracy" if args.problem_type == "single_label_classification" else "subset_accuracy"
    local_logits, local_indices = get_sequence_classification_outputs(args, batch, logits)
    if local_indices:
        local_labels = [labels[i] for i in local_indices]
        if args.problem_type == "single_label_classification":
            label_tensor = torch.stack([torch.as_tensor(label).reshape(()) for label in local_labels]).to(
                device=local_logits.device, dtype=torch.long
            )
            per_sample_loss = F.cross_entropy(local_logits, label_tensor, reduction="none")
            per_sample_correct = (local_logits.argmax(dim=-1) == label_tensor).float()
        else:
            label_tensor = torch.stack([torch.as_tensor(label).reshape(-1) for label in local_labels]).to(
                device=local_logits.device, dtype=torch.float32
            )
            if label_tensor.shape != local_logits.shape:
                raise ValueError(
                    f"multi-label targets must have shape {tuple(local_logits.shape)}, got {tuple(label_tensor.shape)}"
                )
            per_sample_loss = F.binary_cross_entropy_with_logits(
                local_logits,
                label_tensor,
                reduction="none",
            ).mean(dim=-1)
            predictions = torch.sigmoid(local_logits) >= args.classification_threshold
            per_sample_correct = predictions.eq(label_tensor.bool()).all(dim=-1).float()

        loss = sum_of_sample_mean(per_sample_loss)
        accuracy = sum_of_sample_mean(per_sample_correct)
    else:
        loss = logits.sum() * 0.0
        accuracy = logits.detach().sum() * 0.0

    return loss, {"loss": loss.detach(), metric_name: accuracy.detach()}


def sft_loss_function_chunked(
    args: Namespace,
    batch: RolloutBatch,
    hidden_states: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    *,
    lm_head_forward: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute SFT loss without materializing full [B, S, V/TP] logits.

    With sequence parallelism, forward_step gathers the full sequence before
    passing [B, S, H] hidden states and the original output_layer.forward.
    """
    supports_selection = getattr(lm_head_forward, "_relax_supports_selective_rows", True)
    plans = batch.get("selective_logit_rows") if supports_selection else None

    if not getattr(args, "_qwen_fused_head", False) or not getattr(
        lm_head_forward, "_relax_supports_fused_head", True
    ):
        return _sft_response_loss(
            args, batch, hidden_states, sum_of_sample_mean, lm_head_forward=lm_head_forward, selective_logit_rows=plans
        )

    assert args.cross_entropy_loss_fusion and args.cross_entropy_fusion_impl == "linear"
    assert args.context_parallel_size == 1 and args.rollout_temperature == 1.0
    assert batch.get("dynamic_cp_size", 1) in (None, 1)
    pairs = list(
        get_responses(
            hidden_states,
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            pre_shifted_labels=batch.get("unconcat_pre_shifted_labels"),
            max_seq_lens=batch.get("max_seq_lens"),
            padded_total_lengths=batch.get("padded_total_lengths"),
            cp_output_is_zigzag=batch.get("cp_output_is_zigzag", False),
            apply_temperature=False,
        )
    )
    if not any(hidden.size(0) for hidden, _ in pairs):
        loss = hidden_states.sum() * 0
        return loss, _sft_loss_metrics(args, batch, loss, hidden_states.new_empty(0))

    if plans is not None:
        from relax.models.qwen3_5.selective_loss import selected_linear_loss

        per_row_loss = selected_linear_loss(pairs, plans, lm_head_forward)
    else:
        hidden = torch.cat([hidden for hidden, _ in pairs], dim=0)
        targets = torch.cat([target for _, target in pairs], dim=0)
        per_row_loss = lm_head_forward(hidden, labels=targets)
    loss = sum_of_sample_mean(per_row_loss)
    return loss, _sft_loss_metrics(args, batch, loss, per_row_loss)


def mtp_only_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    hidden_states: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Trigger the attached MTP auxiliary loss without a main language loss."""
    del args, batch, sum_of_sample_mean
    loss = 0.0 * hidden_states.sum()
    return loss, {"loss": loss.detach()}


def _compute_loss_and_metrics(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    *,
    is_embedding: bool,
    lm_head_forward: Callable[..., tuple[torch.Tensor, torch.Tensor | None]] | None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if args.mtp_only_training:
        func = mtp_only_loss_function
    else:
        match args.loss_type:
            case "policy_loss":
                if lm_head_forward is not None:
                    # Each bounded head projection and score calculation share a checkpoint.
                    return policy_loss_function(
                        args, batch, logits, sum_of_sample_mean, lm_head_forward=lm_head_forward
                    )
                func = policy_loss_function
            case "value_loss":
                func = value_loss_function
            case "dpo":
                func = dpo_loss_function
            case "rm":
                func = reward_model_loss_function
            case "sft" if is_embedding:
                func = embedding_loss_function
            case "sft" if args.task_type == "seq_cls":
                func = sequence_classification_loss_function
            case "sft" if args.sft_chunked_logits and lm_head_forward is not None:
                # Chunked SFT checkpoints each head+CE block, so backward never rebuilds
                # a whole sequence of full-vocabulary softmax buffers at once.
                return sft_loss_function_chunked(
                    args, batch, logits, sum_of_sample_mean, lm_head_forward=lm_head_forward
                )
            case "sft":
                func = sft_loss_function
            case "custom_loss":
                func = load_function(args.custom_loss_function_path)
            case _:
                raise ValueError(f"Unknown loss type: {args.loss_type}")

    if args.recompute_loss_function:
        use_reentrant = args.recompute_loss_function_use_reentrant
        if use_reentrant and func is policy_loss_function:
            func = partial(func, reentrant_checkpoint=True)
        return checkpoint(
            func,
            args,
            batch,
            logits,
            sum_of_sample_mean,
            use_reentrant=use_reentrant,
        )
    return func(args, batch, logits, sum_of_sample_mean)


def loss_function(
    args: Namespace,
    batch: RolloutBatch,
    num_microbatches: int,
    logits: torch.Tensor,
    *,
    lm_head_forward: Callable[..., tuple[torch.Tensor, torch.Tensor | None]] | None = None,
) -> tuple[torch.Tensor, int | torch.Tensor, dict[str, list[str] | torch.Tensor]]:
    """Dispatch to the configured loss and rescale for Megatron integration.

    Args:
        args: Configuration specifying `loss_type`, `calculate_per_token_loss`,
            `global_batch_size`, and optionally `custom_loss_function_path`.
        batch: Mini-batch with "loss_masks", "response_lengths", and other
            keys required by the selected loss function.
        num_microbatches: Number of gradient accumulation steps.
        logits: Model outputs (policy or value head). For SFT chunked path,
            this is actually hidden_states `[B, S, H]` (model() bypassed the
            output_layer); ``lm_head_forward`` must be supplied so the loss
            function can run lm_head per sub-chunk.
        lm_head_forward: Captured original output_layer.forward callable from
            ``_bypass_output_layer``; only meaningful when SFT chunked path is
            active. Forward_step always partials this in (None when not chunked).

    Returns:
        Tuple of `(scaled_loss, normalizer, logging_dict)` where:
        - `scaled_loss` is the loss tensor (scalar) rescaled for Megatron.
        - `normalizer` is `num_tokens` (scalar tensor) if
          `args.calculate_per_token_loss` is True, else a scalar one.
        - `logging_dict` has keys "keys" (list of str metric names) and
          "values" (1D tensor: [denominator, metric1, metric2, ...]). The
          denominator is the effective count for per-token loss or sequence
          classification, and zero otherwise. "num_tokens" separately carries
          the effective signal count used to detect no-signal steps
          (pairs for embedding, tokens otherwise).
    """
    is_embedding = is_embedding_sft_mode(args)
    empty_fipo = not batch["loss_masks"] and args.loss_type == "policy_loss" and args.advantage_estimator == "fipo"
    if is_embedding:
        if num_microbatches != 1:
            raise ValueError("embedding requires one complete contrastive microbatch per optimizer update")
        # A single-token sequence can yield a useful embedding even when its
        # shifted language-model mask is empty.
        num_tokens = logits.new_tensor(len(batch["total_lengths"]) // 2, dtype=torch.int)
    elif empty_fipo:
        num_tokens = logits.new_zeros((), dtype=torch.int)
    else:
        # Count this rank's contributing tokens so the CP reduction counts
        # each token once, including when the CP degree changes per microbatch.
        num_tokens = get_cp_local_num_tokens(
            batch["total_lengths"],
            batch["response_lengths"],
            batch["loss_masks"],
            args.qkv_format,
            batch.get("max_seq_lens", None),
            batch.get("padded_total_lengths", None),
            dynamic_cp_size=batch.get("dynamic_cp_size", None),
            dynamic_cp_rank=batch.get("dynamic_cp_rank", None),
        )

    sum_of_sample_mean = (
        torch.sum
        if empty_fipo
        else get_sum_of_sample_mean(
            batch["total_lengths"],
            batch["response_lengths"],
            batch["loss_masks"],
            args.calculate_per_token_loss,
            args.qkv_format,
            batch.get("max_seq_lens", None),
            batch.get("padded_total_lengths", None),
            dynamic_cp_size=batch.get("dynamic_cp_size", None),
            dynamic_cp_rank=batch.get("dynamic_cp_rank", None),
            sample_denoms=batch.get("sample_index_mask_sums", None),
        )
    )

    loss, log = _compute_loss_and_metrics(
        args, batch, logits, sum_of_sample_mean, is_embedding=is_embedding, lm_head_forward=lm_head_forward
    )

    # Preserve the pre-registry scalar logging convention: only per-token
    # aggregation compensates for the framework's token denominator.
    if args.calculate_per_token_loss:
        algorithm = ALGORITHM_SPECS.get(args.advantage_estimator)
        if algorithm is not None:
            for key in algorithm.policy_scalar_metric_names:
                if key in log:
                    log[key] = log[key] * num_tokens

    # With allgather-CP, some CP ranks may have no loss-contributing tokens (e.g., all
    # padding or all-masked). Without this, gradient doesn't flow through their attention
    # path, so the CP gather's backward (reduce-scatter) is not called, deadlocking other
    # CP ranks that call it. Adding this zero loss forces autograd to traverse the full
    # graph on every rank without changing gradient values.
    if args.allgather_cp and mpu.get_context_parallel_world_size() > 1:
        loss = loss + 0 * logits.sum(dtype=torch.float32)

    # Fully-async + dynamic-batch path injects per-rollout loss_scale and tags
    # dummy micro-batches (used to align num_microbatches across DPs). Dummy
    # mbs must contribute zero gradient AND zero metric values.
    is_dummy = batch.get("__is_dummy__", False)
    explicit_loss_scale = batch.get("__loss_scale__", None)
    global_batch_size = batch.get("dynamic_global_batch_size", args.global_batch_size)
    if is_dummy:
        # Zero-out gradient contribution but keep the autograd graph
        # connected so PP/CP backward collectives still complete.
        loss = 0.0 * loss
    elif not args.calculate_per_token_loss:
        # The DP(+CP) factor cancels DDP's gradient averaging for sample means.
        # Per-token loss skips this scaling: finalize_model_grads normalizes by
        # the all-reduced CP-local token count. An extra cp_size factor would
        # weight each sample by its CP degree when it varies across microbatches.
        if explicit_loss_scale is not None:
            loss = loss * explicit_loss_scale
        else:
            loss = (
                loss
                * num_microbatches
                / global_batch_size
                * mpu.get_data_parallel_world_size(with_context_parallel=True)
            )

    effective_num_tokens = torch.zeros_like(num_tokens) if is_dummy else num_tokens
    is_sequence_classification = args.task_type == "seq_cls"
    denominator = (
        effective_num_tokens
        if args.calculate_per_token_loss or is_sequence_classification
        else torch.zeros_like(num_tokens)
    )
    metric_values = [
        value.to(logits.device) if isinstance(value, torch.Tensor) else torch.tensor(value, device=logits.device)
        for value in log.values()
    ]
    log_values = torch.stack([denominator, *metric_values])
    if is_dummy:
        # Drop this mb's contribution from logged metric averages.
        log_values = torch.zeros_like(log_values)

    normalizer = effective_num_tokens if args.calculate_per_token_loss else torch.tensor(1, device=logits.device)
    return loss, normalizer, {"keys": list(log.keys()), "values": log_values, "num_tokens": effective_num_tokens}
