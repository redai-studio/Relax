# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared serving normalization with PyTorch's log-softmax VJP for TP1."""

import os
from argparse import Namespace
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from relax.utils.train_infer_bitwise import uses_qwen4_policy_head
from relax.utils.training.ppo_utils import _get_vocab_parallel_rank_size


if os.environ.get("QWEN4_STAGE_EVIDENCE_DIR"):
    import qwen4_score_probe as score_probe
else:
    score_probe = None


class _ServingLogSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: Tensor) -> Tensor:
        from sglang.srt.batch_invariant_ops import log_softmax

        result = log_softmax(logits, dim=-1) if logits.shape[0] else torch.empty_like(logits)
        ctx.input_dtype = logits.dtype
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor]:
        (log_probs,) = ctx.saved_tensors
        # Reuse the native VJP at the visible serving output; no new backward kernel.
        gradient = torch.ops.aten._log_softmax_backward_data(grad_output.contiguous(), log_probs, -1, ctx.input_dtype)
        return (gradient,)


class _ServingSelectedScores(torch.autograd.Function):
    """Recompute the distribution in backward instead of saving it for
    gather."""

    @staticmethod
    def forward(
        ctx, logits: Tensor, targets: Tensor, with_entropy: bool, save_input_view: bool
    ) -> tuple[Tensor, Tensor | None]:
        from sglang.srt.batch_invariant_ops import log_softmax

        log_probs = log_softmax(logits.float(), dim=-1)
        chosen = log_probs.gather(1, targets)
        if score_probe is not None:
            score_probe.observe(logits, log_probs, targets)
        entropy = None
        if with_entropy:
            # This Function has no entropy VJP. Reuse its temporary product buffer.
            terms = log_probs.exp()
            terms.mul_(log_probs)
            entropy = -terms.sum(dim=-1)
            del terms
            ctx.mark_non_differentiable(entropy)
        del log_probs
        ctx.set_materialize_grads(False)
        if ctx.needs_input_grad[0]:
            # Compact-head storage contains only response rows and can be shared.
            # The full-head path must still avoid retaining prompt logits.
            ctx.save_for_backward(logits if save_input_view else logits.clone(), targets)
        return chosen, entropy

    @staticmethod
    def backward(
        ctx, grad_chosen: Tensor | None, _grad_entropy: Tensor | None
    ) -> tuple[Tensor | None, None, None, None]:
        if grad_chosen is None:
            return None, None, None, None
        from sglang.srt.batch_invariant_ops import log_softmax

        logits, targets = ctx.saved_tensors
        log_probs = log_softmax(logits.float(), dim=-1)
        grad_log_probs = torch.ops.aten.gather_backward(grad_chosen, log_probs, 1, targets, False)
        # The native out variant reuses the dense gather-gradient buffer.
        torch.ops.aten._log_softmax_backward_data.out(grad_log_probs, log_probs, -1, torch.float32, out=grad_log_probs)
        del log_probs
        return grad_log_probs.to(logits.dtype), None, None, None


def policy_scores(
    logits: Tensor,
    tokens: Tensor,
    tp_group,
    *,
    with_entropy: bool,
    with_entropy_grad: bool = True,
    log_prob_keep_mask: Tensor | None,
    save_input_view: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Keep native response selection/temperature outside this arithmetic
    boundary."""
    _, world_size = _get_vocab_parallel_rank_size(tp_group)
    if world_size != 1:
        raise NotImplementedError("Qwen4 shared policy scores are qualified only for TP1")

    targets = tokens.reshape(-1, 1).long()
    if (
        logits.shape[0]
        and logits.dtype in (torch.bfloat16, torch.float16)
        and log_prob_keep_mask is None
        and (not with_entropy or not with_entropy_grad)
    ):
        return _ServingSelectedScores.apply(logits, targets, with_entropy, save_input_view)

    logits = logits.float()
    base_log_probs = None
    if log_prob_keep_mask is None or with_entropy:
        base_log_probs = _ServingLogSoftmax.apply(logits)
    if log_prob_keep_mask is None:
        log_probs = base_log_probs
    else:
        # Match native replay semantics: the observed target remains in support.
        masked = logits.masked_fill(~log_prob_keep_mask, float("-inf"))
        masked = masked.scatter(1, targets, logits.gather(1, targets))
        log_probs = _ServingLogSoftmax.apply(masked)
    chosen = log_probs.gather(1, targets)
    if score_probe is not None:
        score_probe.observe(logits, log_probs, targets)

    entropy = None
    if with_entropy:
        entropy_log_probs = base_log_probs if with_entropy_grad else base_log_probs.detach()
        entropy = -(entropy_log_probs.exp() * entropy_log_probs).sum(dim=-1)
    return chosen, entropy


def uses_response_only_head(args: Namespace) -> bool:
    return args.advantage_estimator == "grpo" and args.loss_type in ("policy_loss", "custom_loss")


def uses_chunked_response_head(args: Namespace) -> bool:
    if not uses_qwen4_policy_head(args) or not uses_response_only_head(args):
        return False
    for option in ("use_mup", "overlap_grad_reduce", "defer_embedding_wgrad_compute"):
        if getattr(args, option, False):
            raise ValueError(f"Qwen4 chunked response head requires {option} off")
    if args.log_probs_chunk_size <= 0:
        raise ValueError("Qwen4 chunked response head requires a positive log_probs_chunk_size")
    return True


def project_policy_scores(
    hidden: Tensor,
    targets: Tensor,
    *,
    lm_head_forward: Callable,
    tp_group: Any,
    chunk_size: int,
    temperature: float,
    with_entropy: bool,
    with_entropy_grad: bool,
) -> tuple[Tensor, Tensor | None]:
    """Keep vocabulary activations inside one head-plus-scorer checkpoint."""
    from torch.utils.checkpoint import checkpoint

    from relax.utils.training.ppo_utils import calculate_log_probs_and_entropy

    def project(block: Tensor, labels: Tensor) -> tuple[Tensor, Tensor | None]:
        logits, _ = lm_head_forward(block.unsqueeze(1))
        logits = logits[:, 0]
        if logits.size(0) == 0:
            # The dispatcher bypasses the shared scorer for empty tensors.
            # Preserve its FP32 score contract without detaching the native head.
            logits = logits.float()
        if temperature != 1.0:
            logits = logits.float() / temperature
        if score_probe is not None:
            score_probe.head_input(block)
        scores, entropy = calculate_log_probs_and_entropy(
            logits,
            labels,
            tp_group,
            with_entropy=with_entropy,
            with_entropy_grad=with_entropy_grad,
        )
        return scores.squeeze(-1), entropy

    values, entropies = [], []
    # Run the native empty head as well: its weight-gradient hook and the
    # decoder's CP backward collectives must still participate on empty shards.
    # Match the existing scorer's balanced torch.chunk boundaries, including
    # the native entropy reduction's row geometry. Every block is <= chunk_size.
    chunks = max(1, (hidden.size(0) + chunk_size - 1) // chunk_size)
    for block, labels in zip(hidden.chunk(chunks), targets.chunk(chunks), strict=True):
        if torch.is_grad_enabled():
            if not block.requires_grad:
                block = block.detach().requires_grad_()
            scores, entropy = checkpoint(project, block, labels, use_reentrant=True)
        else:
            scores, entropy = project(block, labels)
        values.append(scores)
        if entropy is not None:
            entropies.append(entropy if with_entropy_grad else entropy.detach())
    return torch.cat(values), torch.cat(entropies) if with_entropy else None


def response_layout(total_lengths, response_lengths, padded_total_lengths, cp_size: int, cp_rank: int):
    """Local prediction-row spans and their global target-token ranges.

    Keep the native THD zigzag convention, including per-document padding. The
    head and the scorer must consume the same ordered response rows.
    """
    from relax.backends.megatron.cp_utils import get_logits_and_tokens_offset_with_cp

    if cp_size not in (1, 2) or not 0 <= cp_rank < cp_size:
        raise ValueError("Qwen4 response layout requires static CP1 or CP2")
    physical_lengths = total_lengths if padded_total_lengths is None else padded_total_lengths
    spans, target_ranges = [], []
    base = 0
    for length, response, physical in zip(total_lengths, response_lengths, physical_lengths, strict=True):
        if not 0 <= response < length or physical < length:
            raise ValueError("Qwen4 GRPO response needs a preceding prompt and valid physical padding")
        if cp_size == 1:
            if response:
                spans.append((base + length - response - 1, base + length - 1))
            target_ranges.append(((length - response, length),))
            base += physical
            continue
        if physical % (2 * cp_size):
            raise ValueError("Qwen4 CP response layout requires complete zigzag chunks")
        chunk, chunks, predictions, targets = get_logits_and_tokens_offset_with_cp(
            length,
            response,
            "thd",
            padded_total_length=physical,
            dynamic_cp_size=cp_size,
            dynamic_cp_rank=cp_rank,
        )
        for half, (start, end) in enumerate(predictions):
            if end > start:
                spans.append(
                    (base + half * chunk + start - chunks[half][0], base + half * chunk + end - chunks[half][0])
                )
        target_ranges.append(tuple(targets))
        base += 2 * chunk
    return tuple(spans), base, tuple(target_ranges)


def attach_response_only_head(args: Namespace, batch: dict, forward_kwargs: dict) -> None:
    """Compact only this Qwen4 GRPO microbatch's head, keeping native
    parameters."""
    from megatron.core import mpu

    batch["_qwen4_response_only_logits"] = False
    if not uses_response_only_head(args):
        return
    if (
        args.qkv_format != "thd"
        or mpu.get_tensor_model_parallel_world_size() != 1
        or mpu.get_context_parallel_world_size() not in (1, 2)
        or mpu.get_pipeline_model_parallel_world_size() != 1
        or getattr(args, "enable_mtp_training", False)
        or batch.get("unconcat_pre_shifted_labels") is not None
        or getattr(args, "dynamic_context_parallel", False)
        or (
            mpu.get_context_parallel_world_size() > 1
            and args.allgather_cp
            and not batch.get("cp_output_is_zigzag", False)
        )
    ):
        raise NotImplementedError("Qwen4 response head requires static THD TP1/CP1-or-2/PP1 without MTP")
    spans, rows, _ = response_layout(
        batch["total_lengths"],
        batch["response_lengths"],
        batch.get("padded_total_lengths"),
        mpu.get_context_parallel_world_size(),
        mpu.get_context_parallel_rank(),
    )
    forward_kwargs["output_processor"] = _response_only_head
    forward_kwargs["output_processor_context"] = (spans, rows)
    batch["_qwen4_response_only_logits"] = True


def _response_only_head(
    *,
    hidden_states: Tensor,
    output_layer: Any,
    output_weight: Tensor | None,
    labels: Tensor | None,
    runtime_gather_output: bool | None,
    context: tuple[tuple[tuple[int, int], ...], int],
    scale_logits: Callable[[Tensor], Tensor],
    **_: Any,
) -> Tensor:
    spans, total = context
    if labels is not None or hidden_states.ndim != 3 or hidden_states.size(1) != 1:
        raise ValueError("Qwen4 response head expects external loss and packed [T, 1, H]")
    if hidden_states.size(0) < total:
        raise ValueError("Qwen4 response rows exceed the packed hidden states")
    # Select the prediction row immediately before each response token.
    selected = torch.cat([hidden_states[start:end] for start, end in spans], dim=0) if spans else hidden_states[:0]
    logits, _ = output_layer(selected, weight=output_weight, runtime_gather_output=runtime_gather_output)
    return scale_logits(logits).transpose(0, 1).contiguous()
