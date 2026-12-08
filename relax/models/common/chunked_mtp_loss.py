# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Sequence-chunked MTP head and loss implementation, selected by the static
MCore entry point."""

import inspect
from collections.abc import Callable

import torch
from megatron.core import parallel_state
from megatron.core.transformer import multi_token_prediction as _mtp_mod
from megatron.core.transformer.multi_token_prediction import (
    MTPLossAutoScaler,
    MTPLossLoggingHelper,
    roll_tensor,
)
from torch.utils.checkpoint import checkpoint

from relax.backends.megatron.selective_logits import supports_selective_head_rows
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.training.fused_ce import ce_implementation, te_cross_entropy
from relax.utils.training.packing_metrics import record_head_rows


logger = get_logger(__name__)

_ROLL_TENSOR_PARAMETERS = set(inspect.signature(roll_tensor).parameters)
_MTP_TRACKER_PARAMETERS = set(inspect.signature(MTPLossLoggingHelper.save_loss_to_tracker).parameters)
_COMPUTE_MTP_ACCEPTANCE_COUNTS = getattr(_mtp_mod, "_compute_mtp_acceptance_counts", None)


def _normalization_counts(num_tokens, original_num_tokens, cp_group):
    helper = getattr(_mtp_mod, "get_mtp_normalization_counts", None)
    if helper is not None:
        return helper(num_tokens, original_num_tokens, cp_group)
    if cp_group is not None and cp_group.size() > 1:
        raise RuntimeError("MTP with CP requires the current docker/patch/latest/megatron.patch")
    return num_tokens, original_num_tokens, 1


def _roll_mtp_labels_and_mask(
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    cp_group=None,
    packed_seq_params=None,
    sequence_roll_context=None,
    roll_depth: int = 0,
    label_field: str = "labels",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preserve packed CP roll metadata while supporting the legacy scalar
    API."""
    if "tensors" in _ROLL_TENSOR_PARAMETERS:
        labels, loss_mask = roll_tensor(
            [labels, loss_mask],
            shifts=-1,
            dims=-1,
            cp_group=cp_group,
            packed_seq_params=packed_seq_params,
            roll_context=sequence_roll_context,
            sequence_fields=[label_field, "loss_mask"],
            roll_depth=roll_depth,
        )
        return labels, loss_mask, loss_mask.sum()

    labels, _ = roll_tensor(labels, shifts=-1, dims=-1, cp_group=cp_group, packed_seq_params=packed_seq_params)
    loss_mask, num_tokens = roll_tensor(
        loss_mask, shifts=-1, dims=-1, cp_group=cp_group, packed_seq_params=packed_seq_params
    )
    return labels, loss_mask, num_tokens


@torch._dynamo.disable
def _chunked_head_ce(
    mtp_hidden,
    mtp_labels,
    output_layer,
    output_weight,
    runtime_gather_output,
    compute_language_model_loss,
    scale_logits_fn,
    chunk_size,
    tp_group=None,
    loss_mask=None,
    selected_rows=None,
):
    """Per-depth head+CE in sequence chunks -> per-token loss [b, s].

    SP alignment (load-bearing): with ``--sequence-parallel`` the hidden
    arrives SP-scattered ``[S/TP, b, H]`` while labels are full-sequence.
    Chunking the scattered input and letting the head all-gather each chunk
    misaligns with the label slice (the ``[2048] vs [1024]`` IndexError), so
    we gather the hidden to full sequence ONCE (cheap — only the logits are
    large and stay chunked), then run the head with ``sequence_parallel=False``
    per chunk, mapping ``[chunk, b, H] -> [chunk, b, V/TP]`` 1:1 with the
    label slice.

    Runs inside ``torch._dynamo.config.patch(disable=True)``, not just the
    decorator: the MTP loss runs nested inside a live torch.compile region
    (the router's ``@torch.compile`` on every MoE layer), and dynamo still
    fake-traces the call boundary and chokes on the logits getitem unless the
    outer trace is globally disabled. Pure memory orchestration; no numeric
    effect.
    """
    head_forward = type(output_layer).forward  # bypass _passthrough (instance-level)
    apply_logit_scaling = scale_logits_fn is not None
    collect_acceptance = _COMPUTE_MTP_ACCEPTANCE_COUNTS is not None and loss_mask is not None

    sp_enabled = bool(getattr(output_layer, "sequence_parallel", False))
    with torch._dynamo.config.patch(disable=True):
        # Gather SP-scattered hidden to full sequence once; head runs with SP
        # disabled per chunk. When SP is off it is already full-sequence.
        if sp_enabled:
            from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

            tp_group = (
                tp_group or getattr(output_layer, "tp_group", None) or parallel_state.get_tensor_model_parallel_group()
            )
            mtp_hidden = gather_from_sequence_parallel_region(
                mtp_hidden, tensor_parallel_output_grad=False, group=tp_group
            )  # [S/TP, b, H] -> [S, b, H]
            output_layer.sequence_parallel = False

        seq_len = mtp_hidden.shape[0]
        per_chunk_losses = []
        correct = None
        total = None
        try:
            expected_shape = (mtp_hidden.shape[1], seq_len)
            if tuple(mtp_labels.shape) != expected_shape:
                raise ValueError(
                    f"MTP labels {tuple(mtp_labels.shape)} do not match CP-local head layout {expected_shape}"
                )
            if loss_mask is not None and tuple(loss_mask.shape) != expected_shape:
                raise ValueError(
                    f"MTP loss mask {tuple(loss_mask.shape)} does not match CP-local head layout {expected_shape}"
                )
            # CPU prepacking supplies identical ordered rows on all TP ranks.
            # Compact only after the existing full-sequence SP gather; its
            # backward must still scatter gradients over the original rows.
            full_seq_len = seq_len
            if selected_rows is not None and mtp_hidden.shape[1] == 1 and 0 < selected_rows.numel() < seq_len:
                mtp_hidden = mtp_hidden.index_select(0, selected_rows)
                mtp_labels = mtp_labels.index_select(1, selected_rows)
                if loss_mask is not None:
                    loss_mask = loss_mask.index_select(1, selected_rows)
                seq_len = mtp_hidden.shape[0]
            else:
                # Keep the original head/collective path for all-zero masks.
                selected_rows = None

            record_head_rows("mtp", seq_len * mtp_hidden.shape[1])

            def loss_for_chunk(rows: slice):
                from relax.backends.megatron.fused_linear_ce import linear_cross_entropy, supported

                hidden = mtp_hidden[rows]
                labels = mtp_labels[:, rows]

                def acceptance(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
                    if not collect_acceptance:
                        return None
                    return _COMPUTE_MTP_ACCEPTANCE_COUNTS(
                        logits, labels, loss_mask[:, rows], output_layer, runtime_gather_output, tp_group
                    )

                weight = output_weight if output_weight is not None else output_layer.weight
                if not apply_logit_scaling and supported(output_layer, hidden, weight, runtime_gather_output):
                    loss, logits = linear_cross_entropy(
                        hidden,
                        weight,
                        labels.T.contiguous(),
                        tp_group or output_layer.tp_group,
                        accumulate=output_layer.gradient_accumulation_fusion,
                        return_logits=collect_acceptance,
                    )
                    loss = loss.T.contiguous()
                    counts = acceptance(logits.view(*hidden.shape[:2], -1)) if collect_acceptance else None
                    return loss, counts

                logits, _ = head_forward(
                    output_layer, hidden, weight=output_weight, runtime_gather_output=runtime_gather_output
                )
                if apply_logit_scaling:
                    logits = scale_logits_fn(logits)
                if ce_implementation("MTP") == "te":
                    # TE overwrites logits, so read the predictions before computing the loss.
                    counts = acceptance(logits)
                    group = tp_group if tp_group is not None else parallel_state.get_tensor_model_parallel_group()
                    return te_cross_entropy(logits, labels.T, group).T.contiguous(), counts

                loss = compute_language_model_loss(labels, logits)
                return loss, acceptance(logits)

            for start in range(0, seq_len, chunk_size):
                loss, counts = loss_for_chunk(slice(start, start + chunk_size))
                per_chunk_losses.append(loss)
                if collect_acceptance:
                    chunk_correct, chunk_total = counts
                    correct = chunk_correct if correct is None else correct + chunk_correct
                    total = chunk_total if total is None else total + chunk_total
        finally:
            if sp_enabled:
                output_layer.sequence_parallel = True
    losses = torch.cat(per_chunk_losses, dim=1)
    if selected_rows is not None:
        losses = losses.new_zeros((1, full_seq_len)).index_copy(1, selected_rows, losses)
    return losses, correct, total


def _save_mtp_loss_to_tracker(
    mtp_loss, num_tokens, layer_number, config, correct=None, total=None, *, global_num_tokens=None, cp_size=1
):
    """Log MTP loss across the legacy and token-aware tracker APIs."""
    avg_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
    denominator = num_tokens if global_num_tokens is None else global_num_tokens
    # Preserve the Qwen3.8 baseline's mean of per-microbatch raw CEs,
    # independently of the new runtime's token-weighted objective tracker.
    if (
        getattr(config, "mhc_variant", None) == "gated_residual"
        and parallel_state.get_context_parallel_world_size() == 1
    ):
        tracker = MTPLossLoggingHelper.tracker
        key = "relax_mtp_microbatch_raw_ce"
        if key not in tracker:
            tracker[key] = mtp_loss.new_zeros(config.mtp_num_layers, dtype=torch.float32)
        raw_mean = mtp_loss.detach().float().sum() / num_tokens.detach().clamp(min=1)
        tracker[key][layer_number - 1].add_(raw_mean)
    if "num_tokens" in _MTP_TRACKER_PARAMETERS:
        mtp_loss_scale = config.mtp_loss_scaling_factor / config.mtp_num_layers
        kwargs = {
            "avg_group": avg_group,
            "calculate_per_token_loss": config.calculate_per_token_loss,
        }
        if "correct" in _MTP_TRACKER_PARAMETERS:
            kwargs.update(correct=correct, total=total)
        MTPLossLoggingHelper.save_loss_to_tracker(
            mtp_loss_scale * torch.sum(mtp_loss) * (1 if config.calculate_per_token_loss else cp_size),
            num_tokens if config.calculate_per_token_loss else denominator,
            layer_number,
            config.mtp_num_layers,
            **kwargs,
        )
        return

    mtp_loss_for_log = (torch.sum(mtp_loss) * cp_size * (denominator > 0).to(mtp_loss.dtype)) / denominator.clamp(
        min=1
    )
    MTPLossLoggingHelper.save_loss_to_tracker(
        mtp_loss_for_log,
        layer_number,
        config.mtp_num_layers,
        avg_group=avg_group,
    )


def _recomputed_mtp_head_ce(
    mtp_hidden: torch.Tensor,
    mtp_labels: torch.Tensor,
    output_layer: torch.nn.Module,
    output_weight: torch.Tensor | None,
    runtime_gather_output: bool | None,
    compute_language_model_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    scale_logits_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    chunk_size: int,
    tp_group: torch.distributed.ProcessGroup | None,
    loss_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Checkpoint bounded head+CE calls, preserving the head's native SP
    collectives."""
    sp_size = 1
    if getattr(output_layer, "sequence_parallel", False):
        if tp_group is None:
            tp_group = getattr(output_layer, "tp_group", None)
        if tp_group is None:
            raise ValueError("Chunked GRPO MTP requires the tensor parallel group for sequence parallelism")
        sp_size = tp_group.size()

    local_rows, batch_size = mtp_hidden.shape[:2]
    expected_shape = (batch_size, sp_size * local_rows)
    if mtp_labels.shape != expected_shape or (loss_mask is not None and loss_mask.shape != expected_shape):
        raise ValueError(f"Chunked GRPO MTP labels and mask must match the head layout {expected_shape}")

    # Each SP rank owns one contiguous stripe of the full sequence. Slice each
    # stripe at the same offsets so the head's all-gather sees matching labels.
    labels_by_rank = mtp_labels.reshape(batch_size, sp_size, local_rows)
    mask_by_rank = None if loss_mask is None else loss_mask.reshape_as(labels_by_rank)
    local_chunk_size = max(1, chunk_size // sp_size)

    def head_and_ce(
        hidden: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        logits, _ = output_layer(hidden, weight=output_weight, runtime_gather_output=runtime_gather_output)
        if scale_logits_fn is not None:
            logits = scale_logits_fn(logits)
        loss = compute_language_model_loss(labels, logits)
        counts = (
            _COMPUTE_MTP_ACCEPTANCE_COUNTS(logits, labels, mask, output_layer, runtime_gather_output, tp_group)
            if mask is not None
            else None
        )
        return loss, counts

    chunk_losses = []
    correct = total = None
    for start in range(0, local_rows, local_chunk_size):
        rows = slice(start, start + local_chunk_size)
        labels = labels_by_rank[:, :, rows].reshape(batch_size, -1)
        mask = None if mask_by_rank is None else mask_by_rank[:, :, rows].reshape(batch_size, -1)
        loss, counts = checkpoint(head_and_ce, mtp_hidden[rows], labels, mask, use_reentrant=False)
        chunk_losses.append(loss.reshape(batch_size, sp_size, -1))
        if counts is not None:
            chunk_correct, chunk_total = counts
            correct = chunk_correct if correct is None else correct + chunk_correct
            total = chunk_total if total is None else total + chunk_total
    return torch.cat(chunk_losses, dim=-1).reshape_as(mtp_labels), correct, total


def _grpo_chunked_mtp_enabled() -> bool:
    if not Envs.RELAX_GRPO_CHUNKED_MTP_LOSS:
        return False
    try:
        from megatron.training.global_vars import get_args

        args = get_args()
    except (ImportError, AssertionError):
        return False
    return (
        getattr(args, "enable_mtp_training", False)
        and getattr(args, "loss_type", None) == "policy_loss"
        and getattr(args, "advantage_estimator", None) == "grpo"
        and getattr(args, "task_type", None) == "causal_lm"
        and not getattr(args, "use_opd", False)
        and not getattr(args, "mtp_only_training", False)
        and not getattr(args, "cross_entropy_loss_fusion", False)
        and not getattr(args, "sft_chunked_logits", False)
        and "lm-head" in (getattr(args, "mtp_detach_paths", None) or ())
    )


def _resolve_chunk_size() -> int:
    """MTP head chunk size = --sft-logits-chunk-size (default 1024)."""
    try:
        from megatron.training.global_vars import get_args

        args = get_args()
    except Exception:
        args = None
    cs = int(args.sft_logits_chunk_size or 1024) if args is not None else 1024
    return cs if cs > 0 else 1024


def _chunked_mtp_enabled() -> bool:
    """Select chunked MTP loss through the Megatron entry point.

    The SFT branch must match the mtp_output_layer_calls==0 gate in model.py.
    GRPO keeps the main head in the model forward.
    """
    if _grpo_chunked_mtp_enabled():
        return True
    try:
        from megatron.training.global_vars import get_args

        args = get_args()
    except Exception:
        return False
    if args is None:
        return False
    return bool(getattr(args, "enable_mtp_training", False)) and bool(args.sft_chunked_logits)


def _main_update_token_normalization_enabled() -> bool:
    """Opt in to the AutoModel SFT MTP denominator for precision alignment."""
    try:
        from megatron.training.global_vars import get_args

        args = get_args()
    except (ImportError, AssertionError):
        return False
    mode = getattr(args, "mtp_loss_normalization", None) if args is not None else None
    if mode is None:
        return False
    if mode != "main_update_tokens":
        raise ValueError(f"Unsupported mtp_loss_normalization: {mode!r}")
    if (
        getattr(args, "loss_type", None) != "sft"
        or not args.enable_mtp_training
        or not args.sft_chunked_logits
        or not getattr(args, "calculate_per_token_loss", False)
        or getattr(args, "mtp_num_layers", None) != 1
    ):
        raise ValueError("main_update_tokens MTP normalization requires chunked one-layer per-token SFT")
    return True


@torch._dynamo.disable
def process_mtp_loss(
    hidden_states,
    labels,
    loss_mask,
    output_layer,
    output_weight,
    runtime_gather_output,
    is_training,
    compute_language_model_loss,
    config,
    cp_group=None,
    tp_group=None,
    packed_seq_params=None,
    scale_logits_fn=None,
    input_ids=None,
    sequence_roll_context=None,
    mtp_input_mask=None,
    metric_avg_group=None,
    main_hidden_states=None,
):
    """Compute the chunked native-CE path selected by MCore's static entry
    point.

    The caller retains the native implementation for gate-off and fused-linear
    CE.
    """
    main_update_tokens = _main_update_token_normalization_enabled()
    recompute_grpo_head = Envs.RELAX_GRPO_CHUNKED_MTP_LOSS and _grpo_chunked_mtp_enabled()
    # ---- chunked native path ----
    hidden_states_list = torch.chunk(hidden_states, 1 + config.mtp_num_layers, dim=0)
    hidden_states = hidden_states_list[0] if main_hidden_states is None else main_hidden_states

    derived_labels_from_input_ids = labels is None
    if derived_labels_from_input_ids:
        if input_ids is None:
            return hidden_states
        if loss_mask is None:
            loss_mask = torch.ones_like(input_ids)
        labels, loss_mask = roll_tensor(
            [input_ids, loss_mask],
            cp_group=cp_group,
            packed_seq_params=packed_seq_params,
            roll_context=sequence_roll_context,
            sequence_fields=["input_ids", "loss_mask"],
            roll_depth=0,
        )
    mtp_labels = labels.clone()
    if loss_mask is None:
        loss_mask = torch.ones_like(mtp_labels)
    elif loss_mask.shape != mtp_labels.shape:
        raise ValueError(
            f"MTP labels {tuple(mtp_labels.shape)} and loss mask {tuple(loss_mask.shape)} "
            "must share the same CP-local layout before rolling"
        )

    # Chunked projections bypass Module.__call__. Gather once before any
    # detach or projection: unsharding can rebind the raw parameter's storage.
    head_weight = output_weight if output_weight is not None else output_layer.weight
    for param in (head_weight, getattr(output_layer, "bias", None)):
        owner = getattr(param, "_megatron_fsdp_model", None)
        if owner is not None:
            owner.all_gather_and_wait_parameters_ready([param], prefetch=False)
    if getattr(config, "mtp_detach_lm_head", True):
        output_weight = head_weight.detach()

    # per-token count BEFORE rolling (used by the per-token-loss normalization).
    original_num_tokens = loss_mask.sum()

    chunk_size = _resolve_chunk_size()
    if recompute_grpo_head and not getattr(process_mtp_loss, "_grpo_chunking_logged", False):
        logger.info("GRPO checkpointed MTP head active: chunk_rows=%s", chunk_size)
        process_mtp_loss._grpo_chunking_logged = True
    collect_acceptance = (
        is_training
        and _COMPUTE_MTP_ACCEPTANCE_COUNTS is not None
        and (recompute_grpo_head or Envs.RELAX_SFT_MTP_ACCEPTANCE_METRICS)
        and getattr(MTPLossLoggingHelper, "should_collect_acceptance", lambda: True)()
    )

    cumulative_mtp_input_mask = None
    if mtp_input_mask is not None:
        assert mtp_input_mask.shape == loss_mask.shape, (
            f"mtp_input_mask shape {mtp_input_mask.shape} must match loss_mask shape {loss_mask.shape}"
        )
        mtp_input_mask = mtp_input_mask.to(dtype=torch.bool)

    # CPU plans follow the rolled loss mask. A teacher input mask only removes
    # valid rows, so these plans remain a safe superset at every MTP depth.
    # Keep the runtime layer mask for loss weighting and acceptance counts.
    selected_rows_by_depth = None
    if (
        Envs.RELAX_SFT_SELECTIVE_LOGITS
        and not derived_labels_from_input_ids
        and is_training
        and labels.ndim == 2
        and labels.shape[0] == 1
        and packed_seq_params is not None
        and getattr(packed_seq_params, "qkv_format", None) == "thd"
        and getattr(packed_seq_params, "relax_sft_selective_mtp_cp_size", 1)
        == (cp_group.size() if cp_group is not None else 1)
    ):
        rows = getattr(packed_seq_params, "relax_sft_selective_mtp_rows", None)
        full_rows = getattr(packed_seq_params, "relax_sft_selective_full_rows", None)
        if (
            isinstance(rows, tuple)
            and len(rows) == config.mtp_num_layers
            and full_rows == labels.shape[1]
            and loss_mask.shape == labels.shape
            and all(
                isinstance(row, torch.Tensor)
                and row.ndim == 1
                and row.dtype == torch.long
                and row.device == labels.device
                and row.numel() <= full_rows
                for row in rows
            )
            and supports_selective_head_rows(output_layer)
        ):
            selected_rows_by_depth = rows
            if not getattr(process_mtp_loss, "_selective_logged", False):
                logger.info(
                    "Selective MTP head active: candidate rows=%s, full rows=%s, teacher mask=%s",
                    tuple(row.numel() for row in rows),
                    full_rows,
                    mtp_input_mask is not None,
                )
                process_mtp_loss._selective_logged = True

    for mtp_layer_number in range(config.mtp_num_layers):
        mtp_labels, loss_mask, num_tokens = _roll_mtp_labels_and_mask(
            mtp_labels,
            loss_mask,
            cp_group=cp_group,
            packed_seq_params=packed_seq_params,
            sequence_roll_context=sequence_roll_context,
            roll_depth=mtp_layer_number + int(derived_labels_from_input_ids),
            label_field="input_ids" if recompute_grpo_head and derived_labels_from_input_ids else "labels",
        )

        layer_loss_mask = loss_mask
        if mtp_input_mask is not None:
            [mtp_input_mask] = roll_tensor(
                [mtp_input_mask],
                cp_group=cp_group,
                packed_seq_params=packed_seq_params,
                fill_values=[False],
                roll_context=sequence_roll_context,
                sequence_fields=["mtp_input_mask"],
                roll_depth=mtp_layer_number,
            )
            cumulative_mtp_input_mask = (
                mtp_input_mask if cumulative_mtp_input_mask is None else cumulative_mtp_input_mask & mtp_input_mask
            )
            layer_loss_mask = loss_mask * cumulative_mtp_input_mask
            num_tokens = layer_loss_mask.sum()

        selected_rows = selected_rows_by_depth[mtp_layer_number] if selected_rows_by_depth is not None else None
        if selected_rows is not None and Envs.RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS:
            kept = torch.zeros_like(layer_loss_mask, dtype=torch.bool).index_fill_(1, selected_rows, True)
            torch._assert_async(((layer_loss_mask == 0) | kept).all(), "Selective MTP logits omit supervised rows")

        head_ce = _recomputed_mtp_head_ce if recompute_grpo_head else _chunked_head_ce
        extra = {} if recompute_grpo_head else {"selected_rows": selected_rows}
        mtp_loss, correct, total = head_ce(
            hidden_states_list[mtp_layer_number + 1],
            mtp_labels,
            output_layer,
            output_weight,
            runtime_gather_output,
            compute_language_model_loss,
            scale_logits_fn,
            chunk_size,
            tp_group=tp_group,
            loss_mask=layer_loss_mask if collect_acceptance else None,
            **extra,
        )

        # ---- identical to upstream from here (operates on [b, s], no vocab dim) ----
        mtp_loss = layer_loss_mask * mtp_loss
        global_num_tokens, global_original_num_tokens, cp_size = _normalization_counts(
            num_tokens, original_num_tokens, cp_group
        )
        # Preserve the scaled logging contract of Relax's Docker Megatron patch.
        if is_training:
            _save_mtp_loss_to_tracker(
                mtp_loss,
                num_tokens,
                mtp_layer_number,
                config,
                correct,
                total,
                global_num_tokens=global_num_tokens,
                cp_size=cp_size,
            )
        mtp_loss_scale = config.mtp_loss_scaling_factor / config.mtp_num_layers
        if config.calculate_per_token_loss:
            num_tokens_safe = torch.clamp(global_num_tokens, min=1)
            mtp_loss_normalized = mtp_loss_scale * mtp_loss
            if not main_update_tokens:
                mtp_loss_normalized = mtp_loss_normalized * (global_original_num_tokens / num_tokens_safe)
            hidden_states = MTPLossAutoScaler.apply(hidden_states, mtp_loss_normalized)
        else:
            safe_num_tokens = global_num_tokens.clamp(min=1)
            hidden_states = MTPLossAutoScaler.apply(
                hidden_states, mtp_loss_scale * mtp_loss * cp_size / safe_num_tokens
            )

    return hidden_states
