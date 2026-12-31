# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import dataclasses
import inspect
import itertools
import json
import math
import os
import string
import time
import uuid
from argparse import Namespace
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from megatron.core import mpu
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import finalize_model_grads
from megatron.core.enums import ModelType
from megatron.core.models.gpt import GPTModel
from megatron.core.optimizer import (
    OptimizerConfig,
    ParamKey,
    ParamWithNamePredicate,
    get_megatron_optimizer,
    get_standard_config_overrides,
)
from megatron.core.optimizer.optimizer import MegatronOptimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.utils import get_model_config, unwrap_model
from megatron.training.global_vars import get_args
from megatron.training.training import get_model

from relax.backends.megatron.async_checkpoint import (
    checkpoint_source,
    validate_checkpoint_model,
    wait_for_checkpoint_copy,
)
from relax.backends.megatron.aten_scope import scoped_aten_no_fill
from relax.backends.megatron.checkpoint import _save_lora_to_checkpoint
from relax.backends.megatron.telemetry import observe_step, span
from relax.engine.sft.runtime import is_rm_mode, resident_sft_param_overlap_enabled, should_bypass_main_output_layer
from relax.hot_tune.megatron.optimizer import optimizer_init_context, training_model_provider
from relax.hot_tune.operators import hybrid_trials_enabled
from relax.hot_tune.trial import TrialRejected
from relax.models.common.lora import finalize_lora_models
from relax.models.common.mtp_metrics import mtp_metric_scales
from relax.utils import tracking_utils
from relax.utils.agentic_obs import observation_data_fields
from relax.utils.data.stream_dataloader import MicroBatchListIterator, StreamingTQIterator
from relax.utils.device import device_module
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.megatron_bridge_utils import patch_megatron_model
from relax.utils.megatron_peft_utils import is_lora_enabled
from relax.utils.memory_utils import available_memory, clear_memory, collect_manual_gc, log_step_peak_memory
from relax.utils.opd.opd_utils import consume_opd_train_data
from relax.utils.replay import capture_hooks
from relax.utils.sampling_mask import SAMPLING_MASK_FIELDS
from relax.utils.straggler import note_microbatch_tokens, straggler_timers
from relax.utils.timer import Timer, timer
from relax.utils.tracing.train import record_optimizer_result as record_rl_optimizer_result
from relax.utils.tracing.train import trace_model_train
from relax.utils.training.metadata_metrics import (
    METADATA_GROUP_FIELD,
    align_metadata_step_metrics,
    metadata_metrics_enabled,
)
from relax.utils.training.nonfinite_grad import (
    NonFiniteGradientNormError,
    configure_nonfinite_guard,
    install_nonfinite_guard,
)
from relax.utils.training.packing_metrics import PackingMetrics
from relax.utils.training.ppo_utils import (
    install_critic_value_head_runtime_check,
    maybe_verify_critic_value_head_movement,
    release_critic_lm_heads,
    release_sequence_classification_lm_heads,
    validate_critic_value_head_registration,
    validate_reward_model_head_registration,
    validate_sequence_classification_head_registration,
)

from .checkpoint import (
    REWARD_MODEL_HEAD_TYPE,
    load_checkpoint,
    save_checkpoint,
)
from .compat import get_post_model_hooks
from .conditional_branch_sync import disable_frozen_conditional_branch_sync
from .cp_utils import needs_unsplit_forward
from .data import ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY, DataIterator, get_batch
from .loss import (
    loss_function,
    normalize_reduced_loss_metrics,
    use_response_only_fp32_logits,
)
from .model_provider import (
    get_bridge_distributed_model,
    get_model_provider_func,
    synchronize_model_setup,
    validate_mtp_only_trainable_params,
    wrap_model_provider_with_freeze,
)
from .selective_logits import supports_selective_head_rows
from .train_trace_ranges import microbatch_trace_ranges, train_range


if TYPE_CHECKING:
    from relax.hot_tune.megatron.parallel.snapshot import InitialWeights
    from relax.hot_tune.megatron.trial_step import StepObservation


logger = get_logger(__name__)


def _finalize_model_grads_with_memory_release(
    *args: Any, finalize_grads_func: Callable | None = None, **kwargs: Any
) -> None:
    # Finalization itself can lazily initialize NCCL communicators (e.g. MoE
    # router bias reduction), before forward_backward_func returns to the
    # optimizer. Make unused activation cache available at that boundary too.
    memory_before = available_memory()
    device_module.empty_cache()
    logger.info("Gradient finalization cache release: before=%s after=%s", memory_before, available_memory())
    (finalize_grads_func or finalize_model_grads)(*args, **kwargs)


def _find_lm_output_layer_owner(model: torch.nn.Module) -> torch.nn.Module | None:
    """Walk DDP / bridge-VL wrappers to the model that owns the lm_head.

    Return None on non-last PP stages.

    ``unwrap_model`` strips Megatron's known wrapper classes (DDP, FP16, ...)
    in one shot. The bounded ``.module``/``.language_model`` walk that follows
    handles VL bridges and non-Megatron DDP shapes used by tests.
    """
    module = unwrap_model(model)
    for _ in range(4):  # bounded; bridge depth is at most 2
        ol = getattr(module, "output_layer", None)
        # Megatron sets `output_layer = nn.Identity()` on non-last PP stages
        # (placeholder); we must return None there so `_bypass_output_layer`
        # is a no-op and the loss never gets called on these ranks.
        if ol is not None and not isinstance(ol, torch.nn.Identity):
            return module
        # `.module`: any residual DDP / FP16 / FP32 wrapper not stripped by
        # `unwrap_model` (e.g. test fakes, non-Megatron DDP shapes).
        # `.language_model`: Megatron-Bridge multimodal convention — every
        # known VL/Omni bridge (Qwen3-VL, Qwen3.5-VL, Qwen2.5-VL, Gemma3-VL,
        # Nemotron-VL, Qwen3-Omni) wraps the inner GPTModel under
        # `self.language_model`. If a future bridge breaks this convention,
        # this walk returns None → bypass becomes no-op → SFT chunked path
        # silently falls back to legacy (safe).
        module = getattr(module, "module", None) or getattr(module, "language_model", None)
        if module is None:
            return None
    return None


def _find_lm_output_layer(model: torch.nn.Module) -> torch.nn.Module | None:
    owner = _find_lm_output_layer_owner(model)
    return owner.output_layer if owner is not None else None


def _native_mtp_output_calls(args: Namespace, model: torch.nn.Module) -> int:
    from relax.models.common.chunked_mtp_loss import should_chunk_mtp_loss

    if not args.enable_mtp_training:
        return 0
    owner = _find_lm_output_layer_owner(model)
    if owner is None:
        return 0
    # GPT computes MTP loss at the output stage even when an earlier
    # pipeline stage produced the draft hidden states.
    owns_mtp_loss = owner.post_process if isinstance(owner, GPTModel) else getattr(owner, "mtp_process", True)
    if not owns_mtp_loss:
        return 0

    config = get_model_config(owner)
    depth = int(getattr(config, "mtp_num_layers", args.mtp_num_layers) or 0)
    if not depth:
        return 0
    if getattr(config, "mtp_loss_type", "ce") == "e2e_tv":
        return depth + 1  # The native TV loss also projects the teacher.
    if should_chunk_mtp_loss(config, args=args):
        return 0
    return depth


@contextmanager
def _bypass_output_layer(
    model: torch.nn.Module,
    *,
    mtp_output_layer_calls: int = 0,
    gather_passthrough: bool = True,
    unfused_head_wgrad: bool = False,
    fused_linear_ce: bool = False,
    grpo_response_head: bool = False,
) -> Iterator[Callable | None]:
    """Defer the main output_layer so model() returns hidden_states.

    With ``--sequence-parallel`` the decoder emits ``[S/TP, B, H]`` and the
    original lm_head would AG before the matmul; we do that AG here so
    downstream SFT slicing sees the full sequence. The yielded callable runs
    the *original* lm_head forward with ``sequence_parallel=False`` (input
    already gathered) so it emits ``[chunk, 1, V/TP]`` per call.

    MTP invokes the same output layer once per prediction depth before the
    main head. ``mtp_output_layer_calls`` lets those calls use the real head;
    only the following main-head call becomes a passthrough. This preserves
    MTP loss computation while still deferring the main SFT logits.

    ``gather_passthrough=False`` keeps sequence-parallel hidden states local;
    MTP-only needs only a zero-valued autograd anchor and does not consume the
    gathered sequence. ``fused_linear_ce=True`` leaves the TP input-gradient
    reduction to the fused CE backward, which all-reduces ``dx`` itself. No-op
    on PP stages with no output layer.
    """
    assert mtp_output_layer_calls >= 0, f"{mtp_output_layer_calls=}"
    output_layer = _find_lm_output_layer(model)
    if output_layer is None:
        yield None
        return

    base_head = getattr(output_layer, "to_wrap", output_layer)
    original_forward = output_layer.forward
    sp_enabled = bool(getattr(base_head, "sequence_parallel", False))
    tp_group = getattr(base_head, "tp_group", None) or mpu.get_tensor_model_parallel_group()
    remaining_mtp_calls = mtp_output_layer_calls
    deferred_weight = None
    main_head_deferred = False

    chunk_dgrad_via_gather = False
    if sp_enabled and gather_passthrough:
        from megatron.core.tensor_parallel.layers import ColumnParallelLinear
        from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

        # Only the native MCore head honors both switches in _chunked_call.
        # TE MXFP8 heads, adapters and fused CE reduce dx themselves. The gather
        # must only split their gradient or it will be summed a second time.
        chunk_dgrad_via_gather = (
            base_head is output_layer
            and not fused_linear_ce
            and type(output_layer) is ColumnParallelLinear
            and hasattr(output_layer, "disable_grad_reduce")
            and hasattr(output_layer, "allreduce_dgrad")
        )

    def _passthrough(input_, weight=None, runtime_gather_output=None, **kwargs):
        nonlocal deferred_weight, main_head_deferred, remaining_mtp_calls
        detached_mtp_call = grpo_response_head and weight is not None and not weight.requires_grad
        if detached_mtp_call or remaining_mtp_calls > 0:
            if not detached_mtp_call:
                remaining_mtp_calls -= 1
            return original_forward(
                input_,
                weight=weight,
                runtime_gather_output=runtime_gather_output,
                **kwargs,
            )
        if main_head_deferred:
            raise RuntimeError("output_layer was called more than once after all MTP head calls")
        if grpo_response_head and (weight is not None or runtime_gather_output):
            raise ValueError("Chunked GRPO head requires its own weight and TP-sharded logits")
        if getattr(output_layer, "_relax_chunked_grad_overlap_safe", False) and weight is not None:
            if weight is not base_head.weight:
                raise ValueError("Chunked gradient overlap does not support an external head weight")
        main_head_deferred = True
        deferred_weight = weight
        if sp_enabled and gather_passthrough:
            input_ = gather_from_sequence_parallel_region(
                input_, tensor_parallel_output_grad=chunk_dgrad_via_gather, group=tp_group
            )
        return input_, None

    def _chunked_call(input_, weight=None, runtime_gather_output=None, *, labels=None):
        # ColumnParallelLinear's cuBLAS matmul requires input.dtype == weight.dtype.
        # The VL bridge upcasts hidden_states to fp32 before output_layer; downcast
        # here so matmul stays bf16/bf16. The caller upcasts logits back to fp32.
        call_weight = weight if weight is not None else deferred_weight
        w = call_weight if call_weight is not None else output_layer.weight
        if w is None:
            raise RuntimeError("Unable to resolve the LM head weight for chunked projection")
        if input_.dtype != w.dtype:
            input_ = input_.to(w.dtype)
        if labels is not None:
            from megatron.core.fusions.fused_linear_cross_entropy import linear_cross_entropy

            return linear_cross_entropy(
                input_.contiguous(),
                w,
                labels.contiguous(),
                tp_group=tp_group,
                sequence_parallel=False,
                reduction="none",
                ignore_index=-100,
            )
        prev_sp = output_layer.sequence_parallel
        prev_fusion = getattr(output_layer, "gradient_accumulation_fusion", None)
        if unfused_head_wgrad:
            if prev_fusion is None:
                raise RuntimeError("Checkpointed head requires a configurable gradient_accumulation_fusion")
            # Non-reentrant checkpoint detaches saved weights, losing the DDP
            # grad_added_to_main_grad attribute. Without the MTP head branch,
            # fused wgrad can therefore return None to the DDP hook. Return an
            # ordinary head dW instead; DDP owns its main_grad accumulation.
            output_layer.gradient_accumulation_fusion = False
            if not getattr(output_layer, "_relax_chunked_head_wgrad_logged", False):
                logger.info("[chunked-head] checkpointed MTP0 head uses unfused wgrad; other layers unchanged")
                output_layer._relax_chunked_head_wgrad_logged = True
        output_layer.sequence_parallel = False
        prev_disable_grad_reduce = prev_allreduce_dgrad = None
        if chunk_dgrad_via_gather:
            # Input is the full sequence already gathered on every TP rank, and
            # every rank owns just its vocab shard: the per-chunk dgrad all-reduce
            # is redundant. Suppress it; the gather's backward reduce-scatter sums
            # the partial (vocab-shard) gradients once per microbatch.
            prev_disable_grad_reduce = output_layer.disable_grad_reduce
            prev_allreduce_dgrad = output_layer.allreduce_dgrad
            output_layer.disable_grad_reduce = True
            output_layer.allreduce_dgrad = False
        try:
            return original_forward(input_, weight=call_weight, runtime_gather_output=runtime_gather_output)
        finally:
            output_layer.sequence_parallel = prev_sp
            if chunk_dgrad_via_gather:
                output_layer.disable_grad_reduce = prev_disable_grad_reduce
                output_layer.allreduce_dgrad = prev_allreduce_dgrad
            if unfused_head_wgrad:
                output_layer.gradient_accumulation_fusion = prev_fusion

    def _fused_ce(input_: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor | None:
        from .fused_linear_ce import linear_cross_entropy, supported

        weight = deferred_weight if deferred_weight is not None else output_layer.weight
        runtime = getattr(output_layer, "_sft_runtime_linear_ce", None)
        if runtime is not None:
            if not supported(output_layer, input_, weight, enabled=True, check_backend=False):
                return None
            return runtime(
                input_,
                weight,
                labels,
                tp_group,
                temperature=temperature,
                accumulate=output_layer.gradient_accumulation_fusion,
            )
        if not supported(output_layer, input_, weight):
            return None
        loss, _ = linear_cross_entropy(
            input_,
            weight,
            labels,
            tp_group,
            temperature=temperature,
            accumulate=output_layer.gradient_accumulation_fusion,
        )
        return loss

    if base_head is not output_layer:
        # Bridge adapters own a second parallel projection. Replay the original
        # head on sequence-local chunks so both branches keep their TP dgrad
        # reductions. Reading LoRALinear.weight would merge the full vocabulary.
        def _adapter_chunk(input_, weight=None, runtime_gather_output=None):
            call_weight = weight if weight is not None else deferred_weight
            dtype = (base_head.weight if call_weight is None else call_weight).dtype
            hidden = input_.to(dtype=dtype)
            rows = hidden.size(0)
            if sp_enabled:
                from megatron.core.tensor_parallel.mappings import scatter_to_sequence_parallel_region

                padding = -rows % tp_group.size()
                if padding:
                    hidden = torch.cat((hidden, hidden.new_zeros((padding, *hidden.shape[1:]))))
                hidden = scatter_to_sequence_parallel_region(hidden, group=tp_group)
            logits, bias = original_forward(hidden, weight=call_weight, runtime_gather_output=runtime_gather_output)
            return logits[:rows], bias

        _chunked_call = _adapter_chunk
        _chunked_call._relax_supports_fused_head = False
        # Fused adapter linears need reentrant recomputation to preserve main_grad.
        unfused_head_wgrad = unfused_head_wgrad and not any(
            getattr(module, "gradient_accumulation_fusion", False) for module in output_layer.modules()
        )
    else:
        _chunked_call._relax_fused_linear_ce = _fused_ce
    _chunked_call._relax_output_layer = output_layer
    _chunked_call._relax_unfused_head_wgrad = unfused_head_wgrad
    _chunked_call._relax_chunked_grad_overlap_safe = getattr(output_layer, "_relax_chunked_grad_overlap_safe", False)
    _chunked_call._relax_supports_selective_rows = supports_selective_head_rows(base_head)
    output_layer.forward = _passthrough
    try:
        yield _chunked_call
        if not main_head_deferred:
            observed_mtp_calls = mtp_output_layer_calls - remaining_mtp_calls
            raise RuntimeError(
                "The main output_layer was not reached after the configured MTP head calls: "
                f"{mtp_output_layer_calls=}, {observed_mtp_calls=}"
            )
    finally:
        try:
            del output_layer.forward
        except AttributeError:
            output_layer.forward = original_forward


def _attach_mtp_forward_kwargs(args: Namespace, batch: dict, forward_kwargs: dict) -> None:
    """Attach Megatron MTP kwargs for training forwards."""
    if not args.enable_mtp_training:
        return

    # VL+THD+CP unsplit path: bridge's preprocess_packed_seqs repacks
    # hidden_states with per-sample align=tp*cp*2, which does not match the
    # legacy `batch["tokens"]` / `batch["full_loss_masks"]` layout (per-sample
    # align=2*cp_size + global pad). data.py builds these bridge-aligned
    # tensors when the unsplit path is taken with MTP enabled; use them so
    # the rolled labels/mask line up with the MTP chunked hidden_states.
    if batch.get("unsplit_mtp_labels") is not None:
        forward_kwargs["mtp_kwargs"] = {"mtp_labels": batch["unsplit_mtp_labels"], "labels_are_shifted": True}
        if forward_kwargs.get("loss_mask") is None:
            # Bridge keeps legacy BSHD supervision CP-local even for B=1.
            # A keep mask without explicit 3D MRoPE selects that legacy path;
            # only a genuinely packed singleton has its full mask CP-sliced.
            position_ids = forward_kwargs.get("position_ids")
            has_mrope = (
                isinstance(position_ids, torch.Tensor) and position_ids.dim() == 3 and position_ids.size(0) == 3
            )
            legacy_bshd = forward_kwargs.get("attention_mask") is not None and not has_mrope
            forward_kwargs["loss_mask"] = (
                batch["unsplit_mtp_loss_mask"]
                if legacy_bshd
                else batch.get("unsplit_full_mtp_loss_mask", batch["unsplit_mtp_loss_mask"])
            )
        if batch.get("__is_dummy__", False):
            forward_kwargs["loss_mask"] = torch.zeros_like(forward_kwargs["loss_mask"])
        return

    # MCore rolls raw text labels once before the depth-specific roll. Its
    # loss mask is already in the next-token frame and is not pre-rolled.
    forward_kwargs["mtp_kwargs"] = {"mtp_labels": batch["tokens"]}
    if forward_kwargs.get("loss_mask") is None:
        forward_kwargs["loss_mask"] = batch["full_loss_masks"]

    if batch.get("__is_dummy__", False):
        # MTPLossAutoScaler injects its gradient independently of the main loss.
        forward_kwargs["loss_mask"] = torch.zeros_like(forward_kwargs["loss_mask"])


def _unwrap_single_sequence_cp_output(
    output: torch.Tensor | tuple[torch.Tensor, torch.Tensor], batch: dict
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Bridge returns its sliced MTP mask alongside packed single-sequence
    output."""
    if "unsplit_full_mtp_loss_mask" not in batch or not isinstance(output, tuple):
        return output
    if len(output) != 2 or not all(isinstance(value, torch.Tensor) for value in output):
        raise ValueError("Expected Bridge single-sequence CP output and sliced loss mask tensors")
    hidden_states, sliced_mask = output
    if sliced_mask.shape != batch["unsplit_mtp_loss_mask"].shape:
        raise ValueError("Bridge sliced loss mask does not match the CP-local MTP layout")
    return hidden_states


def _main_loss_has_tokens(batch: dict) -> bool:
    """Return whether the current CI batch still has any main-loss tokens."""
    loss_mask = batch.get("full_loss_masks")
    if loss_mask is None:
        return True

    num_tokens = loss_mask.detach().sum()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(num_tokens, group=mpu.get_data_parallel_group(with_context_parallel=True))
    return bool(num_tokens.item() > 0)


def get_optimizer_param_scheduler(args: Namespace, optimizer: MegatronOptimizer) -> OptimizerParamScheduler:
    """Create and configure the optimizer learning-rate/weight-decay scheduler.

    This configures iteration-based schedules derived from the global batch size
    and run-time arguments.

    Args:
        args (Namespace): Training/runtime arguments (argparse namespace).
        optimizer (MegatronOptimizer): Megatron optimizer bound to the model.

    Returns:
        OptimizerParamScheduler: Initialized scheduler bound to ``optimizer``.
    """
    # Iteration-based training.
    args.train_iters = args.num_rollout * args.rollout_batch_size * args.n_samples_per_prompt // args.global_batch_size
    if args.lr_decay_iters is None:
        args.lr_decay_iters = args.train_iters
    lr_decay_steps = args.lr_decay_iters * args.global_batch_size
    wd_incr_steps = args.train_iters * args.global_batch_size
    wsd_decay_steps = None
    if args.lr_wsd_decay_iters is not None:
        wsd_decay_steps = args.lr_wsd_decay_iters * args.global_batch_size
    if args.lr_warmup_fraction is not None:
        lr_warmup_steps = args.lr_warmup_fraction * lr_decay_steps
    else:
        lr_warmup_steps = args.lr_warmup_iters * args.global_batch_size

    opt_param_scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=args.lr_warmup_init,
        max_lr=args.lr,
        min_lr=args.min_lr,
        lr_warmup_steps=lr_warmup_steps,
        lr_decay_steps=lr_decay_steps,
        lr_decay_style=args.lr_decay_style,
        start_wd=args.start_weight_decay,
        end_wd=args.end_weight_decay,
        wd_incr_steps=wd_incr_steps,
        wd_incr_style=args.weight_decay_incr_style,
        use_checkpoint_opt_param_scheduler=args.use_checkpoint_opt_param_scheduler,
        override_opt_param_scheduler=args.override_opt_param_scheduler,
        wsd_decay_steps=wsd_decay_steps,
        lr_wsd_decay_style=args.lr_wsd_decay_style,
    )

    return opt_param_scheduler


def _build_optimizer_config_kwargs(args: Namespace) -> dict[str, object]:
    """Build optimizer kwargs from normalized runtime arguments."""
    kwargs = {}
    for field in dataclasses.fields(OptimizerConfig):
        if hasattr(args, field.name):
            kwargs[field.name] = getattr(args, field.name)
    if args.fp16:
        kwargs["bf16"] = False
        kwargs["fp16"] = True
        kwargs["params_dtype"] = torch.float16
        logger.info(f"FP16 mode enabled. Optimizer config: {kwargs}")
    return kwargs


_VIT_PARAMETER_REGIONS = frozenset({"image_encoder", "vision_model", "vision_tower", "visual", "vit"})
_VISION_PROJECTION_REGIONS = frozenset({"merger", "multi_modal_projector", "projector", "projection"})
_VISION_PROJECTION_DESCENDANTS = frozenset({"deepstack_merger_list"})


def _is_vit_parameter_name(name: str) -> bool:
    """Return whether ``name`` belongs to the vision encoder rather than its
    projection head."""
    regions = name.split(".")
    if any(region in _VISION_PROJECTION_DESCENDANTS for region in regions):
        return False
    for index, region in enumerate(regions):
        if region not in _VIT_PARAMETER_REGIONS:
            continue
        next_region = regions[index + 1] if index + 1 < len(regions) else None
        return next_region not in _VISION_PROJECTION_REGIONS
    return False


def _build_optimizer_config_overrides(args: Namespace, config: OptimizerConfig) -> dict:
    """Build Megatron optimizer overrides, including the optional MS-Swift-
    style ViT LR group."""
    if Envs.RELAX_MEGATRON_WEIGHT_DECAY_ALL_PARAMS:
        if args.vit_lr is not None:
            raise ValueError("RELAX_MEGATRON_WEIGHT_DECAY_ALL_PARAMS is incompatible with --vit-lr")
        # The standard Megatron groups set wd_mult=0 for biases and 1-D
        # parameters. The strict AutoModel parity baseline used a single AdamW
        # group, so every trainable parameter received the configured decay.
        return {}

    config_overrides = get_standard_config_overrides(config)
    vit_lr = args.vit_lr
    if vit_lr is None:
        return config_overrides

    if not math.isfinite(vit_lr) or vit_lr <= 0.0:
        raise ValueError(f"--vit-lr must be a finite number greater than 0, got {vit_lr!r}.")
    if config.lr is None or not math.isfinite(config.lr) or config.lr <= 0.0:
        raise ValueError(f"--lr must be a finite number greater than 0 when --vit-lr is set, got {config.lr!r}.")
    if config.min_lr is None or not math.isfinite(config.min_lr) or config.min_lr < 0.0:
        raise ValueError(f"--min-lr must be a finite non-negative number when --vit-lr is set, got {config.min_lr!r}.")
    lr_warmup_init = getattr(args, "lr_warmup_init", 0.0)
    if lr_warmup_init != 0.0:
        raise ValueError(
            "--vit-lr currently requires --lr-warmup-init 0 so the ViT and main learning rates keep the same "
            f"ratio throughout warmup, got {lr_warmup_init!r}."
        )

    lr_mult = vit_lr / config.lr
    vit_parameter = ParamWithNamePredicate(
        name="relax_vit_parameter",
        fn=lambda _param, name: _is_vit_parameter_name(name),
    )
    config_overrides[ParamKey(with_name_predicate=vit_parameter)] = {
        # Megatron also uses lr_mult as part of the stable parameter-group identity when
        # saving and restoring optimizer state; max_lr/min_lr alone are not sufficient.
        "lr_mult": lr_mult,
        "max_lr": vit_lr,
        "min_lr": config.min_lr * lr_mult,
    }
    return config_overrides


def _validate_vit_lr_trainable_params(args: Namespace, model: list[DDP]) -> None:
    """Fail fast when ``--vit-lr`` does not match a trainable parameter on any
    rank."""
    if args.vit_lr is None:
        return

    global_match_count = sum(
        1
        for model_chunk in model
        for name, param in model_chunk.named_parameters()
        if param.requires_grad and _is_vit_parameter_name(name)
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        first_param = next(param for model_chunk in model for param in model_chunk.parameters())
        count = torch.tensor(global_match_count, dtype=torch.long, device=first_param.device)
        torch.distributed.all_reduce(count, group=torch.distributed.group.WORLD)
        global_match_count = int(count.item())

    if global_match_count == 0:
        raise RuntimeError("--vit-lr did not match any trainable vision-encoder parameters in the distributed model.")


def _resolve_rl_selective_logits(args: Namespace, role: str) -> bool:
    """Resolve the policy head once, before building any pipeline stage."""
    if not Envs.RELAX_RL_SELECTIVE_LOGITS or role == "critic" or args.loss_type != "policy_loss":
        return False
    algorithm = args.advantage_estimator
    if algorithm not in ("grpo", "score_centering"):
        return False

    incompatible = (
        "defer_embedding_wgrad_compute",
        "overlap_moe_expert_parallel_comm",
        "use_rollout_sampling_replay",
        "use_megatron_fsdp",
        "use_torch_fsdp2",
        "fp8",
        "fp4",
    )
    if algorithm == "score_centering":
        incompatible += ("overlap_grad_reduce", "enable_mtp_training")
    else:
        incompatible += ("allgather_cp", "dynamic_context_parallel", "use_mup")
        if not use_response_only_fp32_logits(args) or args.qkv_format != "thd":
            raise ValueError("Chunked GRPO head requires packed GRPO with response-only FP32 logits")
        if not args.untie_embeddings_and_output_weights or getattr(args, "cuda_graph_impl", "none") != "none":
            raise ValueError("Chunked GRPO head requires an untied head and CUDA graphs off")
        if getattr(args, "enable_mtp_training", False):
            incompatible += ("sft_chunked_logits",)
            if "lm-head" not in args.mtp_detach_paths:
                raise ValueError("Chunked GRPO head requires MTP to detach the LM head")
    for option in incompatible:
        if getattr(args, option, None):
            raise ValueError(f"Selective RL logits require {option} off")
    return True


def _chunked_head_error(args: Namespace, model: Sequence[torch.nn.Module]) -> str | None:
    """Return the local head error so every pipeline stage can fail together."""
    grpo = args.rl_selective_logits and args.advantage_estimator == "grpo"
    recompute = args.rl_selective_logits or (
        args.recompute_loss_function and not args.mtp_only_training and should_bypass_main_output_layer(args)
    )
    if not (recompute or args.enable_mtp_training):
        return None

    for chunk in model:
        head = _find_lm_output_layer(chunk)
        if head is None:
            if grpo and unwrap_model(chunk).post_process:
                return "Chunked GRPO could not find the main LM head"
            continue

        base = getattr(head, "to_wrap", head)
        config = getattr(base, "config", None)
        if grpo and (base is not head or getattr(base, "gather_output", False) or getattr(config, "use_mup", False)):
            return "Chunked GRPO requires an unscaled vocabulary-parallel LM head without LoRA"
        if recompute and getattr(config, "defer_embedding_wgrad_compute", False):
            return "Chunked head recomputation requires deferred embedding wgrad off in the model config"
        if args.enable_mtp_training and base is not head and getattr(base, "sequence_parallel", False):
            from relax.models.common.chunked_mtp_loss import should_chunk_mtp_loss

            if should_chunk_mtp_loss(get_model_config(chunk), args=args):
                return "Chunked MTP with sequence parallelism requires an output head without LoRA"
    return None


def _configure_chunked_head_grad_sync(args: Namespace, model: Sequence[DDP]) -> None:
    """Install the chunked head's completion policy after DDP builds
    buckets."""
    sft_head = args.loss_type == "sft" and args.sft_chunked_logits and args.recompute_loss_function
    if not (getattr(args, "overlap_grad_reduce", False) and (sft_head or args.rl_selective_logits)):
        return
    if (
        not getattr(args, "untie_embeddings_and_output_weights", False)
        or getattr(args, "cuda_graph_impl", "none") != "none"
        or getattr(args, "dynamic_context_parallel", False)
        or getattr(args, "num_distributed_optimizer_instances", 1) != 1
    ):
        raise ValueError("Chunked gradient overlap requires untied head, no graphs/dynamic CP and one optimizer")
    from .chunked_grad_sync import defer_head_bucket_grad_sync

    for model_chunk in model:
        output_layer = _find_lm_output_layer(model_chunk)
        if output_layer is None:
            continue
        base_head = getattr(output_layer, "to_wrap", output_layer)
        if getattr(base_head, "weight", None) is None:
            raise ValueError("Chunked gradient overlap requires the head's own weight")
        head_params = [param for param in output_layer.parameters() if param.requires_grad]
        mapping = getattr(model_chunk, "param_to_bucket_group", {})
        if any(param not in mapping for param in head_params):
            raise RuntimeError("Trainable chunked head parameter has no DDP bucket")
        groups = {mapping[param] for param in head_params}
        for group in groups:
            defer_head_bucket_grad_sync(group)
        output_layer._relax_chunked_grad_overlap_safe = True
        logger.info("Deferred chunked head gradient reduction for %s bucket group(s)", len(groups))


def setup_model_and_optimizer(
    args: Namespace, role: str = "actor", initial_weights: "InitialWeights | None" = None
) -> tuple[list[DDP], MegatronOptimizer | None, OptimizerParamScheduler | None]:
    """Build the model, optimizer and scheduler without loading a
    checkpoint."""
    trial = getattr(args, "_sft_trial", None)
    started = time.monotonic()
    restore = initial_weights is not None and initial_weights.restore
    with initial_weights.build() if restore else nullcontext():
        model, skip_nonfinite = _build_model_for_training(args, role)
    if trial:
        trial.timings["model_and_ddp"] = time.monotonic() - started
    if restore:
        initial_weights.transfer(model, trial.timings)
    if args.only_load_weight:
        return model, None, None
    return _build_training_optimizer(args, model, skip_nonfinite, initial_weights is not None)


def _build_model_for_training(args: Namespace, role: str) -> tuple[list[DDP], bool]:
    assert not args.moe_use_upcycling
    assert args.load is not None or args.pretrained_checkpoint is not None
    if getattr(args, "moe_enable_ultraep", False):
        if role in ("reference", "actor_fwd"):
            # Forward-only workers inherit the actor's settings but have no DDP main_grad.
            args.moe_enable_ultraep = False
        elif args.use_megatron_fsdp:
            raise ValueError("UltraEP requires Megatron DDP")
        elif args.offload_train and not (
            role == "actor"
            and args.colocate
            and args.selective_offload
            and args.keep_train_process_groups
            and not args.fully_async
            and not args.hybrid
        ):
            raise ValueError(
                "UltraEP train offload requires a synchronous Megatron DDP Actor with "
                "--colocate --selective-offload --keep-train-process-groups"
            )
    args.rl_selective_logits = _resolve_rl_selective_logits(args, role)
    update_settings = getattr(args, "sft_updates", None) or {}
    sft_trials = role == "actor" and bool(
        update_settings.get("trusted_artifact_inbox") or update_settings.get("megatron_fusions")
    )
    skip_nonfinite = configure_nonfinite_guard(args, enabled=sft_trials or hybrid_trials_enabled(args, role))

    if getattr(args, "use_megatron_fsdp", False):
        model = get_bridge_distributed_model(args, role, wrap_with_ddp=role in ["actor", "critic"])
        if (
            role == "actor"
            and args.loss_type == "sft"
            and args.sft_chunked_logits
            and args.untie_embeddings_and_output_weights
        ):
            from .fused_linear_ce import configure_mfsdp_persistent_head

            for chunk in model:
                configure_mfsdp_persistent_head(_find_lm_output_layer(chunk))
    else:
        provider = wrap_model_provider_with_freeze(get_model_provider_func(args, role), args)
        wrap_with_ddp = role in ("actor", "critic")
        model_kwargs = {}
        if wrap_with_ddp and getattr(args, "overlap_dispatch_backward_with_experts_wgrad", False):
            from megatron.training.training import get_megatron_ddp_config

            if getattr(args, "use_torch_fsdp2", False):
                raise ValueError(
                    "--overlap-dispatch-backward-with-experts-wgrad is incompatible with --use-torch-fsdp2."
                )
            # TE defers only the marked expert weights to backward_dw. DDP must
            # wait for those module hooks, while model-level delay stays off.
            ddp_config = get_megatron_ddp_config(args)
            ddp_config.delay_wgrad_compute = True
            model_kwargs["ddp_config"] = ddp_config
        model = get_model(
            training_model_provider(args, role, provider),
            ModelType.encoder_or_decoder,
            wrap_with_ddp=wrap_with_ddp,
            **model_kwargs,
        )
        for hook in get_post_model_hooks():
            hook(model)
    synchronize_model_setup(args, _chunked_head_error(args, model))
    finalize_lora_models([_unwrap_module(chunk) for chunk in model], args)
    validate_mtp_only_trainable_params(args, model)
    if role == "actor" or args.loss_type == "sft":
        _configure_chunked_head_grad_sync(args, model)
    for model_chunk in model:
        disable_frozen_conditional_branch_sync(_unwrap_module(model_chunk))

    # Some model providers (e.g., Qwen3VLGPTModel) rebuild the decoder in __init__,
    # which causes duplicate RoutingReplay registrations. Rebuild the list from
    # the actual model modules to remove stale (orphaned) entries.
    if Envs.ENABLE_ROUTING_REPLAY:
        from relax.distributed.replay_manager.backend.megatron import RoutingReplay

        active_replays = []
        for model_chunk in model:
            for module in model_chunk.modules():
                if hasattr(module, "routing_replay") and module.routing_replay is not None:
                    active_replays.append(module.routing_replay)
        RoutingReplay.all_routing_replays = active_replays

    _patch_gdn_cu_seqlens_validation()
    if getattr(args, "dynamic_context_parallel", False) or getattr(args, "context_parallel_size", 1) > 1:
        # Global, idempotent GatedDeltaNet patch — apply whenever CP is active
        # (dynamic CP, or static context_parallel_size > 1), incl. weight-only
        # roles that still run forward.
        model_config = get_model_config(model[0])
        _patch_gdn_for_dynamic_cp(getattr(model_config, "linear_cp_mode", None))
        if getattr(model_config, "experimental_attention_variant", None) in {"gated_delta_net", "gdn"} and (
            not torch.distributed.is_initialized()
            or torch.distributed.get_rank(group=torch.distributed.group.WORLD) == 0
        ):
            logger.info(
                f"[GDN CP] role={role} linear_cp_mode={getattr(model_config, 'linear_cp_mode', None)} "
                f"TP={model_config.tensor_model_parallel_size} max_CP={model_config.context_parallel_size} "
                f"key_heads={model_config.linear_num_key_heads} value_heads={model_config.linear_num_value_heads}"
            )

    return model, skip_nonfinite


def _build_training_optimizer(
    args: Namespace, model: list[DDP], skip_nonfinite: bool, replay: bool
) -> tuple[list[DDP], MegatronOptimizer, OptimizerParamScheduler]:
    kwargs = _build_optimizer_config_kwargs(args)
    config = OptimizerConfig(**kwargs)
    config.timers = straggler_timers("train")
    _validate_vit_lr_trainable_params(args, model)

    if args.optimizer_cpu_offload:
        from .compat import patch_hdo_gpu_gradient_stream, patch_hdo_group_steps, patch_hdo_native_fp32_gradients

        patch_hdo_group_steps()
        if patch_hdo_gpu_gradient_stream():
            logger.info("Enabled HDO GPU gradient stream dependency.")
        if patch_hdo_native_fp32_gradients():
            logger.info("Enabled HDO native FP32 GPU gradients.")

    started = time.monotonic()
    with optimizer_init_context(args, config, model, replay=replay):
        optimizer = get_megatron_optimizer(
            config=config,
            model_chunks=model,
            config_overrides=_build_optimizer_config_overrides(args, config),
            use_gloo_process_groups=args.use_gloo_process_groups,
        )
    if trial := getattr(args, "_sft_trial", None):
        trial.timings["optimizer"] = time.monotonic() - started
    from relax.utils.training.lora_grad_sync import exclude_replicated_expert_adapter_grads_from_norm

    exclude_replicated_expert_adapter_grads_from_norm(optimizer, ep_rank=mpu.get_expert_model_parallel_rank())
    if skip_nonfinite:
        install_nonfinite_guard(optimizer, model, process_group=torch.distributed.group.WORLD)
    opt_param_scheduler = get_optimizer_param_scheduler(args, optimizer)
    return model, optimizer, opt_param_scheduler


def _resolve_gdn_cp(self, packed_seq_params, pg_collection=None):
    """Resolve (cp_size, cp_group, cp_rank) for a GDN forward.

    Prefers the per-micro-batch dynamic CP group carried on
    ``packed_seq_params`` (set in ``data.py``); falls back to the module's
    static CP group.
    """
    cp_group = pg_collection.cp if pg_collection is not None else self.pg_collection.cp
    if packed_seq_params is not None:
        dynamic_group = getattr(packed_seq_params, "cp_group", None)
        local_cp_size = getattr(packed_seq_params, "local_cp_size", None)
        if (dynamic_group is None) != (local_cp_size is None):
            raise ValueError("PackedSeqParams.cp_group and local_cp_size must both be set or both be None.")
        if dynamic_group is not None:
            if local_cp_size != dynamic_group.size():
                raise ValueError("PackedSeqParams.local_cp_size does not match cp_group.size().")
            cp_group = dynamic_group
    cp_size = cp_group.size() if cp_group is not None else 1
    cp_rank = cp_group.rank() if cp_size > 1 else 0
    return cp_size, cp_group, cp_rank


def _assert_gdn_full_recompute() -> None:
    """Fail loud if GDN CP>1 runs without full activation recompute.

    The all-gather path below runs the recurrent scan on the *full* sequence
    duplicated on every CP rank, so the GDN activation scales with the full
    context length. ``--recompute-granularity full`` (whole-layer checkpointing)
    keeps that a per-layer transient. The fallback bypasses native GDN forward,
    including its selective recompute wrapper.

    Only relevant to training forwards that build a graph (and thus retain
    activations): skipped when grad is disabled (weight-only / inference roles
    that run the GDN forward under ``no_grad``).
    """
    if not torch.is_grad_enabled():
        return
    if getattr(_assert_gdn_full_recompute, "_checked", False):
        return
    args = get_args()
    if getattr(args, "recompute_granularity", None) != "full":
        raise ValueError(
            "GatedDeltaNet all_gather context-parallel (cp>1) requires whole-layer activation recompute: "
            "pass `--recompute-granularity full --recompute-method uniform --recompute-num-layers 1`. "
            f"Got recompute_granularity={getattr(args, 'recompute_granularity', None)!r}. "
            "The Relax all_gather fallback bypasses native GDN selective recompute; "
            "its full-sequence duplicated scan activation would stay resident."
        )
    _assert_gdn_full_recompute._checked = True


def _gdn_cp_gather_full(qkvzba, cu_seqlens_cpu, cp_size, cp_group):
    """Thin wrapper over :func:`cp_utils.gdn_cp_gather_full` (kept for the
    local call site); the collective + reassembly live in cp_utils so they are
    importable/testable without the heavy training deps."""
    from .cp_utils import gdn_cp_gather_full

    return gdn_cp_gather_full(qkvzba, cu_seqlens_cpu, cp_size, cp_group)


def _patch_gdn_for_dynamic_cp(linear_cp_mode: str | None = None) -> None:
    """Patch GDN forward for dynamic CP and Relax's all-gather mode.

    CP=1 and MCore-native headwise/chunkwise modes call the patched MCore
    forward directly. Only static ``linear_cp_mode='all_gather'`` with CP>1
    executes Relax's existing fallback. No shared module/config state is
    modified.
    """
    try:
        from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    except ImportError:
        return

    native_gdn = hasattr(GatedDeltaNet, "_prepare_input_for_gated_delta_rule")
    if native_gdn and linear_cp_mode != "all_gather":
        return

    if getattr(GatedDeltaNet, "_dcp_patched", False):
        return

    _orig_forward = GatedDeltaNet.forward

    def _dcp_gdn_forward(
        self, hidden_states, attention_mask, inference_context=None, packed_seq_params=None, *args, **kwargs
    ):
        import torch._dynamo
        from megatron.core.ssm.gated_delta_net import causal_conv1d

        from .cp_utils import gdn_cp_slice

        cp_size, cp_group, cp_rank = _resolve_gdn_cp(self, packed_seq_params, kwargs.get("pg_collection"))
        if cp_size == 1 or self.config.linear_cp_mode != "all_gather":
            return _orig_forward(
                self, hidden_states, attention_mask, inference_context, packed_seq_params, *args, **kwargs
            )

        is_thd = packed_seq_params is not None and getattr(packed_seq_params, "qkv_format", None) == "thd"
        assert is_thd, (
            "GDN linear_cp_mode='all_gather' with cp_size>1 only supports packed (thd) sequences; "
            "use linear_cp_mode='headwise' or 'chunkwise' for SBHD/static-batch inputs."
        )
        assert inference_context is None, "GDN all-gather CP path does not support inference."
        # Packed (thd) + deterministic is unsupported: a single conv/scan over the
        # concatenated samples would bleed state across cu_seqlens boundaries, and
        # torch_chunk_gated_delta_rule rejects cu_seqlens outright. Mirror upstream
        # GatedDeltaNet.forward, which asserts the same for packed sequences.
        assert not self.config.deterministic_mode, (
            "GDN context-parallel all-gather path does not support deterministic mode with "
            "packed (thd) sequences (cross-sample conv/scan contamination); matches upstream "
            "GatedDeltaNet."
        )
        _assert_gdn_full_recompute()

        cu_seqlens, _ = self._resolve_thd_cu_seqlens(
            packed_seq_params, hidden_states.shape[0] * self.sp_size * cp_size, cp_size
        )
        # Precompute the host-side boundary list once per micro-batch (cached on the
        # shared packed_seq_params object) so the gather/slice below don't force a
        # per-GDN-layer .tolist() device sync — repeated under full recompute.
        cached = getattr(packed_seq_params, "_gdn_cu_seqlens_cpu", None)
        version = None if cu_seqlens.is_inference() else cu_seqlens._version
        if cached is not None and version is not None and cached[0] is cu_seqlens and cached[1] == version:
            cu_seqlens_cpu = cached[2]
        else:
            cu_seqlens_cpu = cu_seqlens.tolist()
            packed_seq_params._gdn_cu_seqlens_cpu = (cu_seqlens, version, cu_seqlens_cpu)
        _, batch, _ = hidden_states.shape

        # Input projection on the CP-sharded (and SP-sharded) sequence.
        qkvzba, _ = self.in_proj(hidden_states)

        # Gather the full sequence across CP (duplicated scan, reduce-scatter grad),
        # sequential order.
        qkvzba = _gdn_cp_gather_full(qkvzba, cu_seqlens_cpu, cp_size, cp_group)

        seq_len = qkvzba.shape[0]
        if native_gdn:
            # The packaged GDN exposes the complete convolution/QKV/gate prep.
            # Run it on the gathered sequence with TP-local heads and no CP
            # context; the recurrent scan is duplicated on every CP rank.
            with torch._dynamo.config.patch(disable=True):
                query, key, value, gate, beta, g = self.pre_gated_delta_rule(
                    qkvzba,
                    batch,
                    seq_len,
                    cp_size_headwise=1,
                    cp_group_headwise=None,
                    cu_seqlens_q=cu_seqlens,
                    chunkwise_cp_context=None,
                    packed_seq_params=packed_seq_params,
                )
            core_attn_out, _ = self.gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=False,
                cu_seqlens=cu_seqlens,
            )
            norm_out = self._apply_gated_norm(core_attn_out, gate)
            norm_out = norm_out.reshape(batch, seq_len, -1).transpose(0, 1).contiguous()
            norm_out = gdn_cp_slice(norm_out, cu_seqlens_cpu, cp_size, cp_rank)
            return self.out_proj(norm_out)

        qkvzba = qkvzba.transpose(0, 1)  # s b x -> b s x

        # Split into q/k/v, gate(z), beta, alpha using TP-local (full, no /cp) sizes.
        qk = self.qk_dim_local_tp
        v = self.v_dim_local_tp
        nvh = self.num_value_heads // self.tp_size
        qkv, gate, beta, alpha = torch.split(qkvzba, [qk * 2 + v, v, nvh, nvh], dim=-1)
        gate = gate.reshape(batch, seq_len, -1, self.value_head_dim)
        beta = beta.reshape(batch, seq_len, -1)
        alpha = alpha.reshape(batch, seq_len, -1)

        # Convolution with the full (TP-local, un-CP-sliced) conv weights. Always the
        # FLA causal path: it resets state at each cu_seqlens boundary, so packed
        # samples don't leak across each other. (Deterministic mode is rejected above.)
        seq_len = qkv.shape[1]
        conv1d_weight = self.conv1d.weight
        conv1d_bias = self.conv1d.bias if self.conv_bias else None
        assert self.activation in ["silu", "swish"]
        qkv, _ = causal_conv1d(
            x=qkv,
            weight=conv1d_weight.squeeze(1),
            bias=conv1d_bias,
            activation=self.activation,
            initial_state=None,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
        )

        # Reuse the module's own prep (split/l2norm/GQA-expand) with CP disabled so
        # its internal `// cp_size_headwise` becomes a no-op. Wrap in the dynamo-disable
        # guard added by docker/patch/megatron/20260506-85bced0ae.patch (Qwen3.6 GDN
        # torch.compile failure); calling _prepare_qkv_for_gated_delta_rule directly
        # would re-trigger that compile failure.
        with torch._dynamo.config.patch(disable=True):
            query, key, value, gate, beta, alpha = self._prepare_qkv_for_gated_delta_rule(
                qkv, gate, beta, alpha, batch, seq_len, cp_size_headwise=1
            )

        # g/beta from the full (un-CP-sliced) A_log / dt_bias.
        g, beta = self._compute_g_and_beta(self.A_log, self.dt_bias, alpha, beta)

        core_attn_out, _ = self.gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            cu_seqlens=cu_seqlens,
        )

        norm_out = self._apply_gated_norm(core_attn_out, gate)
        norm_out = norm_out.reshape(batch, seq_len, -1).transpose(0, 1).contiguous()  # b s x -> s b x

        # Re-slice this rank's zig-zag shard, then output projection (CP-sharded seq).
        norm_out = gdn_cp_slice(norm_out, cu_seqlens_cpu, cp_size, cp_rank)
        out, out_bias = self.out_proj(norm_out)
        return out, out_bias

    GatedDeltaNet.forward = _dcp_gdn_forward
    GatedDeltaNet._dcp_patched = True


def enable_forward_pre_hook(model_chunks: Sequence[DDP]) -> None:
    """Enable forward pre-hooks for provided DDP-wrapped model chunks.

    Args:
        model_chunks (Sequence[DDP]): Sequence of DDP modules to enable hooks on.
    """
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.enable_forward_pre_hook()


def disable_forward_pre_hook(model_chunks: Sequence[DDP], param_sync: bool = True) -> None:
    """Disable forward pre-hooks for provided DDP-wrapped model chunks.

    Args:
        model_chunks (Sequence[DDP]): Sequence of DDP modules to disable hooks on.
        param_sync (bool): Whether to synchronize parameters when disabling.
    """
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.disable_forward_pre_hook(param_sync=param_sync)


def _unwrap_module(module: torch.nn.Module) -> torch.nn.Module:
    """Unwrap common DDP/precision wrappers to inspect model-local flags."""
    seen: set[int] = set()
    while hasattr(module, "module") and id(module) not in seen:
        seen.add(id(module))
        module = module.module
    return module


def _supports_fp32_output(model: Any) -> bool:
    """Return True when the active wrapper stack or model accepts
    ``fp32_output``."""
    seen: set[int] = set()
    current = model
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        target = getattr(current, "forward", current)
        try:
            params = inspect.signature(target).parameters
        except (TypeError, ValueError):
            return False
        if "fp32_output" in params:
            return True
        if not any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()):
            return False
        next_module = getattr(current, "module", None)
        if callable(next_module):
            current = next_module
            continue
        next_module = getattr(current, "_orig_mod", None)
        if callable(next_module):
            current = next_module
            continue
        language_model = getattr(current, "language_model", None)
        if callable(language_model):
            current = language_model
            continue
        return False
    return False


def has_conditional_branch_sync(model_chunks: Sequence[DDP]) -> bool:
    """Return whether any model chunk installed a conditional branch sync
    adapter."""
    return any(
        getattr(_unwrap_module(model_chunk), "_relax_conditional_branch_sync_installed", False)
        and getattr(_unwrap_module(model_chunk), "_relax_conditional_branch_sync_active", True)
        for model_chunk in model_chunks
    )


def force_param_sync(model_chunks: Sequence[DDP]) -> None:
    """Synchronize distributed-optimizer parameters without changing hook
    state."""
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP) or getattr(model_chunk.ddp_config, "use_megatron_fsdp", False)
        model_chunk.start_param_sync(force_sync=True)


@torch.no_grad()
def _sync_loaded_mxfp8_params(optimizer: MegatronOptimizer) -> None:
    from megatron.core.optimizer import ChainedOptimizer, DistributedOptimizer
    from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer

    owners = (
        optimizer.chained_optimizers
        if isinstance(optimizer, ChainedOptimizer) and not isinstance(optimizer, LayerWiseDistributedOptimizer)
        else [optimizer]
    )
    dist_owners = [
        owner for owner in owners if isinstance(owner, DistributedOptimizer) and not owner.is_stub_optimizer
    ]
    # Dense and expert optimizers can share a DDP chunk. Clear it once before
    # filling any shards, and gather it once after all children have staged.
    chunks = list(dict.fromkeys(chunk for owner in dist_owners for chunk in owner.model_chunks))
    for chunk in chunks:
        chunk.zero_grad_buffer()
    for owner in dist_owners:
        owner._copy_main_params_to_param_buffer()
    if chunks:
        DistributedOptimizer.start_param_sync_for_model_chunks(chunks, force_sync=True)
    for owner in owners:
        if isinstance(owner, LayerWiseDistributedOptimizer):
            for child in owner.chained_optimizers:
                if not child.is_stub_optimizer:
                    child._copy_main_params_to_model_params()
            # Compact Muon owns whole parameters, including on ranks that receive
            # them from peers. Its DDP buckets do not implement DistOpt gathering.
            owner.allgather_params()
        elif not isinstance(owner, DistributedOptimizer):
            raise TypeError(f"Unsupported MXFP8 parameter synchronization owner: {type(owner).__name__}")


def _restore_micro_batch_output_order(values: list, micro_batch_indices: list[list[int]]) -> list:
    """Restore per-sample outputs from packed micro-batch order."""
    origin_indices = [idx for indices in micro_batch_indices for idx in indices]
    if len(values) != len(origin_indices):
        return values
    if sorted(origin_indices) != list(range(len(origin_indices))):
        raise RuntimeError("micro-batch indices must be a complete permutation of original sample indices")
    origin_values = [None] * len(values)
    for value, origin_index in zip(values, origin_indices, strict=False):
        origin_values[origin_index] = value
    return origin_values


@contextmanager
def _schedule_timers(config: Any, timers: Any) -> Iterator[None]:
    # Bridge serializes the model config during weight sync. Keep live recorders local to the schedule.
    previous = getattr(config, "timers", None)
    config.timers = timers
    try:
        yield
    finally:
        config.timers = previous


# Selective recompute decisions are cached when Megatron builds each layer.
_RECOMPUTE_FLAGS = {
    "checkpoint_core_attention",
    "mhc_recompute_enabled",
    "moe_layer_recompute",
    "shared_experts_recompute",
    "recompute_input_layernorm",
    "recompute_pre_mlp_layernorm",
    "recompute_mlp",
    "recompute_up_proj",
    "recompute_gdn",
    "recompute_norm_out",
    "recompute_in_proj",
    "recompute_qkv",
}


@contextmanager
def _forward_only_mode(model, config, keep_training):
    # TE checkpoint queues FP8 state that only a backward pass can consume.
    restore = []
    try:
        if keep_training:
            configs = {id(config): config}
            for chunk in model:
                for module in chunk.modules():
                    if (cfg := getattr(module, "config", None)) is not None:
                        configs[id(cfg)] = cfg
                    for flag in _RECOMPUTE_FLAGS.intersection(vars(module)):
                        if enabled := getattr(module, flag):
                            restore.append((module, flag, enabled))
                            setattr(module, flag, False)
            for cfg in configs.values():
                if granularity := getattr(cfg, "recompute_granularity", None):
                    restore.append((cfg, "recompute_granularity", granularity))
                    cfg.recompute_granularity = None
        else:
            for chunk in model:
                chunk.eval()
        yield
    finally:
        for obj, name, value in restore:
            setattr(obj, name, value)
        for chunk in model:
            chunk.train()


@torch.no_grad()
def forward_only(
    f: Callable[..., dict[str, list[torch.Tensor]]],
    args: Namespace,
    model: Sequence[DDP],
    data_iterator: Sequence[DataIterator],
    num_microbatches: Sequence[int],
    store_prefix: str = "",
    per_sample_output: bool = True,
    *,
    policy_log_probs: bool = False,
) -> dict[str, list[torch.Tensor]]:
    """Run a forward-only pipeline pass and aggregate the requested outputs.

    Args:
        f: Callback that scores the model output with batch metadata.
        args (Namespace): Runtime arguments.
        model (Sequence[DDP]): Sequence of DDP-wrapped model chunks.
        data_iterator (Sequence[DataIterator]): Iterable(s) yielding batches for inference.
        num_microbatches (Sequence[int]): Number of microbatches per rollout step.
        store_prefix (str): Prefix to prepend to stored output keys.
        per_sample_output (bool): Whether the callback returns one tensor per
            sample. Dynamic CP reconstructs and reorders only per-sample
            outputs; per-microbatch aggregates remain CP-local and are reduced
            by their caller.
        policy_log_probs: Apply policy scoring rules to old, reference or teacher logprobs.

    Returns:
        dict[str, list[torch.Tensor]]: Aggregated outputs keyed by ``store_prefix + key``.
    """
    # reset data iterator
    for iterator in data_iterator:
        iterator.reset()

    config = get_model_config(model[0])
    old_policy = policy_log_probs and not store_prefix
    score_with_sampling = old_policy and args.use_rollout_sampling_replay
    response_head = policy_log_probs and args.rl_selective_logits
    response_only_fp32 = policy_log_probs and not score_with_sampling and use_response_only_fp32_logits(args)

    def forward_step(
        data_iterator: DataIterator, model: GPTModel, return_schedule_plan: bool = False
    ) -> tuple[torch.Tensor, Callable[[torch.Tensor], dict[str, list[torch.Tensor]]]]:
        """Forward step used by Megatron's pipeline engine.

        Args:
            data_iterator (DataIterator): Input data iterator.
            model (GPTModel): The GPT model chunk to execute.
            return_schedule_plan (bool): Must be False for forward-only execution.

        Returns:
            tuple[torch.Tensor, Callable[[torch.Tensor], dict[str, list[torch.Tensor]]]]:
            Output tensor(s) and a callable that computes and packages results
            to be collected by the engine.
        """
        assert not return_schedule_plan, "forward_only step should never return schedule plan"

        # Get the batch.
        is_vl_model = getattr(args, "is_vl_model", False)
        batch = get_batch(
            data_iterator,
            [
                "tokens",
                "loss_masks",
                "multimodal_train_inputs",
                "total_lengths",
                "response_lengths",
                "max_seq_lens",
                "classification_labels",
                "sample_weights",
                "pre_shifted_labels",
                *(SAMPLING_MASK_FIELDS if score_with_sampling else ()),
            ],
            args.data_pad_size_multiplier,
            args.qkv_format,
            args.allgather_cp,
            is_vl_model,
            model_chunk=model,
        )
        unconcat_tokens = batch["unconcat_tokens"]
        tokens = batch["tokens"]
        packed_seq_params = batch["packed_seq_params"]
        total_lengths = batch["total_lengths"]
        response_lengths = batch["response_lengths"]

        # VL model with text-only batch: is_vl_model=True but no
        # multimodal_train_inputs in batch — keep mm_kwargs empty so bridge
        # takes the image_grid_thw=None branch.
        mm_kwargs = batch.get("multimodal_train_inputs") or {}
        has_mm_inputs = batch.get("multimodal_train_inputs", None) is not None
        needs_unsplit = needs_unsplit_forward(args, has_mm_inputs)

        # Bridge Qwen3VLModel.forward (VL or text-only Qwen3.6) does CP+SP
        # splitting internally, so pass unsplit tokens.
        if needs_unsplit and "unsplit_tokens" in batch:
            forward_input_ids = batch["unsplit_tokens"]
            forward_packed_seq_params = None
        else:
            forward_input_ids = tokens
            forward_packed_seq_params = packed_seq_params

        # The Bridge takes global THD boundaries. Only bridges that pack dense
        # input rows need a keep mask. Relax computes the loss from local logits.
        if needs_unsplit and "vlm_packed_seq_params" in batch:
            forward_attention_mask = batch.get("unsplit_attention_mask")
            forward_packed_seq_params = batch["vlm_packed_seq_params"]
            forward_loss_mask = None
        else:
            forward_attention_mask = None
            forward_loss_mask = batch["full_loss_masks"]

        # Dynamic CP: the VL bridge (Qwen3VLModel.forward) reads pg_collection.cp
        # directly, so point it at this mb's dynamic CP sub-group for the forward and
        # restore afterwards. Swap every mb (incl. cp==1 -> size-1 group): new's base
        # pg is the static max_cp group, so cp==1 mbs must be switched down too, else
        # the bridge would CP-split cp==1 data by max_cp. (TE / GDN read cp from
        # packed_seq_params.)
        _orig_cp_group = None
        dynamic_cp_size = batch.get("dynamic_cp_size")
        if dynamic_cp_size is not None and needs_unsplit:
            inner = model
            while hasattr(inner, "module"):
                inner = inner.module
            _orig_cp_group = inner.pg_collection.cp
            inner.pg_collection.cp = mpu.get_dynamic_data_context_parallel_groups(group_size=dynamic_cp_size)

        forward_kwargs = {
            "input_ids": forward_input_ids,
            "position_ids": None,
            "attention_mask": forward_attention_mask,
            "labels": None,
            "packed_seq_params": forward_packed_seq_params,
            "loss_mask": forward_loss_mask,
            **mm_kwargs,
        }
        if batch.get("padding_mask") is not None:
            forward_kwargs["padding_mask"] = batch["padding_mask"]
        score = f
        if (response_only_fp32 or response_head) and _supports_fp32_output(model):
            forward_kwargs["fp32_output"] = False
        if response_head:
            with _bypass_output_layer(model, grpo_response_head=args.advantage_estimator == "grpo") as lm_head_forward:
                output_tensor = model(**forward_kwargs)
            score = partial(f, lm_head_forward=lm_head_forward)
        else:
            output_tensor = model(**forward_kwargs)

        if _orig_cp_group is not None:
            inner.pg_collection.cp = _orig_cp_group

        f_partial = partial(
            score,
            args=args,
            unconcat_tokens=unconcat_tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            with_entropy=args.use_rollout_entropy,
            rollout_sampling_mask_ids=batch.get("rollout_sampling_mask_ids"),
            rollout_sampling_mask_offsets=batch.get("rollout_sampling_mask_offsets"),
            max_seq_lens=batch.get("max_seq_lens", None),
            padded_total_lengths=batch.get("padded_total_lengths", None),
            cp_output_is_zigzag=batch.get("cp_output_is_zigzag", False),
            pre_shifted_labels=batch.get("unconcat_pre_shifted_labels"),
            loss_masks=batch.get("loss_masks", None),
            response_indices=batch.get("response_indices"),
            dynamic_cp_size=batch.get("dynamic_cp_size", None),
            dynamic_cp_rank=batch.get("dynamic_cp_rank", None),
            classification_labels=batch.get("classification_labels", None),
            sample_weights=batch.get("sample_weights", None),
        )

        if getattr(args, "dynamic_context_parallel", False) and per_sample_output:
            # Carry per-mb dynamic-CP metadata on the result so
            # dynamic_cp_merge_output can reconstruct the full mb (CP
            # all-gather + cross-sub-group gather + reorder) before the write-back.
            dcp_meta = {
                "dynamic_cp_size": batch["dynamic_cp_size"],
                "dynamic_cp_rank": batch["dynamic_cp_rank"],
                "total_lengths": total_lengths,
                "response_lengths": response_lengths,
                "padded_total_lengths": batch.get("padded_total_lengths"),
                "partition_order": batch.get("_dcp_partition_order"),
            }

            def _inject_meta(logits, *, _orig=f_partial, _meta=dcp_meta):
                empty, res = _orig(logits)
                res["_dcp_meta"] = _meta
                return empty, res

            return output_tensor, _inject_meta

        return output_tensor, f_partial

    # TE selects different kernels in eval mode, breaking old/new policy parity.
    keep_training = (
        old_policy
        and config.fp8
        and config.fp8_recipe == "blockwise"
        and not (config.hidden_dropout or config.attention_dropout or args.lora_dropout)
    )
    with _forward_only_mode(model, config, keep_training):
        if args.custom_megatron_before_log_prob_hook_path:
            from relax.utils.misc import load_function

            custom_before_log_prob_hook = load_function(args.custom_megatron_before_log_prob_hook_path)
            custom_before_log_prob_hook(args, model, store_prefix)

        forward_backward_func = get_forward_backward_func()
        timers = straggler_timers("forward_only", model, num_microbatches)
        forward_data_store = []
        num_steps_per_rollout = len(num_microbatches)
        with _schedule_timers(config, timers):
            for step_id in range(num_steps_per_rollout):
                forward_data_store += forward_backward_func(
                    forward_step_func=forward_step,
                    data_iterator=data_iterator,
                    model=model,
                    num_microbatches=num_microbatches[step_id],
                    seq_length=args.seq_length,
                    micro_batch_size=args.micro_batch_size,
                    forward_only=True,
                )
                if getattr(args, "empty_unused_memory_level", 0) >= 1:
                    device_module.empty_cache()

    rollout_data = {}
    # Store the results on the last stage
    if mpu.is_pipeline_last_stage():
        if getattr(args, "dynamic_context_parallel", False) and per_sample_output:
            # Reconstruct each mb's full sample set (CP all-gather + cross-sub-group
            # gather + reorder) so the per-sample outputs line up with the full
            # micro_batch_indices used by the write-back below.
            from .cp_utils import dynamic_cp_merge_output

            forward_data_store = dynamic_cp_merge_output(
                forward_data_store,
                static_cp_size=mpu.get_context_parallel_world_size(),
                static_cp_rank=mpu.get_context_parallel_rank(),
            )

        keys = forward_data_store[0].keys()
        for key in keys:
            values = []
            for value in forward_data_store:
                assert isinstance(value[key], list)
                values += value[key]

            micro_batch_indices = data_iterator[0].micro_batch_indices
            if micro_batch_indices is not None and per_sample_output:
                # TODO: This is ugly... Find a better way to make the data have the same order.
                # TODO: move this out of the loop.
                iterator = data_iterator[0]
                micro_batch_indices = getattr(iterator, "micro_batch_indices", None)
                if micro_batch_indices is not None and len(forward_data_store) == len(micro_batch_indices):
                    dummy_offsets = getattr(iterator, "dummy_micro_batch_offsets", set())
                    origin_values = [None] * len(iterator.rollout_data["total_lengths"])
                    can_restore_order = True
                    for offset, value in enumerate(forward_data_store):
                        if offset in dummy_offsets:
                            continue
                        micro_values = value[key]
                        indices = micro_batch_indices[offset]
                        if len(micro_values) != len(indices):
                            can_restore_order = False
                            break
                        for micro_value, origin_index in zip(micro_values, indices, strict=False):
                            origin_values[origin_index] = micro_value
                    if can_restore_order:
                        if any(value is None for value in origin_values):
                            raise RuntimeError("Dynamic forward output did not cover every local row.")
                        values = origin_values
                else:
                    values = _restore_micro_batch_output_order(values, micro_batch_indices)
            rollout_data[f"{store_prefix}{key}"] = values
    return rollout_data


def _reduce_loss_metrics(
    losses_reduced: list[dict[str, object]],
    args: Namespace,
) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """Sum the per-microbatch metric vectors and reduce them over DP+CP once.

    The vector layout is ``[denominator, *metrics]``; under per-token loss the
    denominator is the CP-local effective token count. The globally reduced
    token count is appended to the same collective so the zero-token check does
    not need a second DP+CP all-reduce.

    Metadata-grouped SFT metrics are sparse across microbatches and ranks, so
    align their key set first (on the Gloo DP+CP group) before the tensor
    reduction below.
    """
    if args.loss_type == "sft" and args.task_type == "causal_lm" and metadata_metrics_enabled(args):
        keys, values = align_metadata_step_metrics(
            losses_reduced,
            process_group=mpu.get_data_parallel_group_gloo(with_context_parallel=True),
            known_keys=getattr(args, "_sft_metadata_metric_keys", ()),
        )
        args._sft_metadata_metric_keys = tuple(keys)
    else:
        keys = losses_reduced[0]["keys"]
        values = losses_reduced[0]["values"]
        for x in losses_reduced[1:]:
            values += x["values"]
    assert len(keys) + 1 == values.numel()
    num_tokens = sum(x["num_tokens"] for x in losses_reduced).reshape(1)
    reduce_buf = torch.cat((values, num_tokens.to(dtype=values.dtype)))
    torch.distributed.all_reduce(reduce_buf, group=mpu.get_data_parallel_group(with_context_parallel=True))
    return keys, reduce_buf[:-1], reduce_buf[-1]


def _is_global_zero_token_step(num_tokens: torch.Tensor | list[dict[str, object]] | None) -> bool:
    """Return True when the whole step has zero effective loss tokens.

    An empty or fully-masked global batch connects a zero loss through
    ``0 * logits.sum()``, so gradients are exactly zero. Running the optimizer
    anyway would still move parameters through Adam momentum / weight decay and
    advance the LR scheduler, despite there being no training signal. This
    broadcasts the already reduced token count from the last pipeline stage to
    every rank so they agree on skipping the optimizer and scheduler updates.
    The decision stays on device until the single host read that the
    Python-side skip branch requires.
    """
    signal = torch.zeros(1, dtype=torch.int64, device=torch.cuda.current_device())
    # ``train_one_step`` now passes the token count reduced alongside the loss
    # metrics. Keep accepting the old list-of-microbatch payload for callers
    # (and CPU tests) that predate that change.
    legacy_losses = isinstance(num_tokens, (list, tuple))
    if mpu.is_pipeline_last_stage(ignore_virtual=True):
        if legacy_losses:
            num_tokens_local = sum(x["num_tokens"] for x in num_tokens)
            torch.distributed.all_reduce(
                num_tokens_local,
                group=mpu.get_data_parallel_group(with_context_parallel=True),
            )
            signal.copy_((num_tokens_local == 0).reshape(1))
        else:
            assert num_tokens is not None
            signal.copy_((num_tokens == 0).reshape(1))
    if mpu.get_pipeline_model_parallel_world_size() > 1:
        # Non-last stages did not join the all-reduce; every pipeline stage
        # enters this broadcast so the last-stage decision reaches all ranks.
        # ``src`` is a global rank, not the pipeline-local stage index.
        torch.distributed.broadcast(
            signal,
            src=mpu.get_pipeline_model_parallel_last_rank(),
            group=mpu.get_pipeline_model_parallel_group(),
        )
    return bool(signal.item())


def _prepare_mtp_training_window(
    args: Namespace,
    data_iterator: Sequence[DataIterator | Iterator],
    num_microbatches: int,
    model: Sequence[DDP],
) -> tuple[Sequence[DataIterator | Iterator], int]:
    """Collect one streaming window so native MTP scaling sees its true
    size."""
    if not (
        args.enable_mtp_training
        and not args.calculate_per_token_loss
        and isinstance(data_iterator[0], StreamingTQIterator)
    ):
        return data_iterator, num_microbatches

    config = get_model_config(model[0])
    if getattr(config, "fine_grained_activation_offloading", False):
        # Preserve the streaming restriction before switching to a fixed list.
        raise ValueError(
            "Streaming schedules do not support fine-grained activation offloading with variable microbatch counts. "
            "Disable --fine-grained-activation-offloading or --use-dynamic-batch-size."
        )

    # Keep the original stream for rollout logging and wait metrics. Its
    # aligned dummy batches must retain their original positions and masks.
    stream = data_iterator[0]
    microbatches = list(stream)
    num_microbatches = len(microbatches)
    if num_microbatches == 0:
        raise RuntimeError("Cannot train MTP on an empty streaming window.")
    # The native schedule divides both losses by this count. Compensate only
    # the explicit main-loss scale so PG keeps its sample weighting while
    # MTP gets its microbatch mean.
    return [MicroBatchListIterator(microbatches, loss_scale=stream.loss_scale * num_microbatches)], num_microbatches


def _loss_sample_count(args: Namespace, step_global_batch_size: int) -> int | None:
    # Sample-mean RL reserves a zero in the token-count slot.
    if args.calculate_per_token_loss or getattr(args, "task_type", "causal_lm") == "seq_cls":
        return None
    return step_global_batch_size


def _maybe_offload_optimizer_state_for_forward(args: Namespace, optimizer: Any) -> None:
    """Offload chunked optimizer state (and FP32 masters when safe) before
    forward."""
    optimizer_config = getattr(optimizer, "config", None)
    if getattr(optimizer_config, "chunked_optimizer_state_offload", False) and (
        getattr(optimizer_config, "optimizer_state_offload_fraction", 1.0) > 0.0
    ):
        # Adam creates master weights on the first update (or checkpoint load).
        # Release them before forward; prepare_grads restores them for the
        # update. Keep masters resident when FP8 parameter staging still
        # consumes them.
        needs_master_for_param_sync = optimizer.optimizer_state_offload_requires_pre_forward_param_sync() or (
            getattr(args, "reuse_grad_buf_for_mxfp8_param_ag", False) and getattr(args, "overlap_param_gather", False)
        )
        optimizer.offload_optimizer_state_for_forward(offload_master=not needs_master_for_param_sync)


def train_one_step(
    args: Namespace,
    rollout_id: int,
    step_id: int,
    data_iterator: Sequence[DataIterator],
    model: Sequence[DDP],
    optimizer: MegatronOptimizer,
    opt_param_scheduler: OptimizerParamScheduler,
    num_microbatches: int,
    step_global_batch_size: int,
    *,
    observation: "StepObservation | None" = None,
    input_capture: Callable[[dict, dict], None] | None = None,
) -> tuple[dict[str, float], float]:
    """Execute a single pipeline-parallel training step.

    Runs forward/backward over ``num_microbatches``, applies optimizer step and
    one scheduler step when gradients are valid.

    Args:
        args (Namespace): Runtime arguments.
        rollout_id (int): Rollout identifier.
        step_id (int): Step index within the current rollout.
        data_iterator (Sequence[DataIterator]): Iterable(s) yielding training batches.
        model (Sequence[DDP]): Sequence of DDP-wrapped model chunks.
        optimizer (MegatronOptimizer): Optimizer instance.
        opt_param_scheduler (OptimizerParamScheduler): LR/WD scheduler.
        num_microbatches (int): Number of microbatches to process.
        step_global_batch_size (int): Number of distinct sample indices in this optimizer step.
        observation: Optional recorder for optimizer updates during a trial.
        input_capture: Optional callback receiving the model inputs and batch before forward.

    Returns:
        tuple[dict[str, float], float]: Reduced loss dictionary (last stage only)
        and gradient norm for logging.
    """
    args = get_args()
    response_head = getattr(args, "rl_selective_logits", False)
    response_only_fp32 = use_response_only_fp32_logits(args)
    from relax.distributed.replay_manager import replay_data_manager, rollout_kinds
    from relax.distributed.replay_manager.backend.megatron import RoutingReplay

    role = getattr(model[0], "role", None)
    train_with_sampling = role == "actor" and getattr(args, "use_rollout_sampling_replay", False)
    bind_routing_replay = None
    if (kinds := rollout_kinds(args) - {"sampling"}) and args.fully_async and not args.hybrid and role == "actor":
        consumer = replay_data_manager.register_consumer(kinds)
        bind_routing_replay = consumer.streaming_binding(args, model, f"train_{rollout_id}")

    if args.use_rollout_indexer_replay:
        from relax.utils.training.indexer_replay import IndexerReplay

        replay_stage = IndexerReplay.forward_stage
    else:
        replay_stage = nullcontext

    # Trajectory-replay capture: open a per-step accumulator (no-op unless
    # capture is enabled and this step is selected).
    capture_hooks.begin_step_for(args, rollout_id, step_id)

    optimizer_config = getattr(optimizer, "config", None)
    _maybe_offload_optimizer_state_for_forward(args, optimizer)

    # Set grad to zero.
    for model_chunk in model:
        model_chunk.zero_grad_buffer()
    optimizer.zero_grad()

    collect_manual_gc(args)

    after_backward = None
    if args.custom_megatron_before_train_step_hook_path:
        from relax.utils.misc import load_function

        custom_before_train_step_hook = load_function(args.custom_megatron_before_train_step_hook_path)
        after_backward = custom_before_train_step_hook(
            args, rollout_id, step_id, model, optimizer, opt_param_scheduler
        )

    # Fetch only after optimizer-state offload and gradient cleanup, before
    # the native schedule needs the fixed accumulation count.
    data_iterator, num_microbatches = _prepare_mtp_training_window(args, data_iterator, num_microbatches, model)

    vision_batches = {}
    if (
        getattr(args, "vision_dp_when_tp", False)
        and args.loss_type == "sft"
        and not getattr(args, "dynamic_context_parallel", False)
        and len(model) == 1
        and isinstance(data_iterator[0], DataIterator)
    ):
        prepare_vision = getattr(unwrap_model(model[0]), "prepare_vision_batches", None)
        if prepare_vision is not None:
            vision_batches = prepare_vision(data_iterator[0], num_microbatches)

    config = getattr(model[0], "config", None)
    use_streaming = (
        args.use_dynamic_batch_size
        and args.fully_async
        and mpu.get_virtual_pipeline_model_parallel_world_size() is None
        and isinstance(data_iterator[0], StreamingTQIterator)
    )
    pipeline_adam = None
    if (
        getattr(config, "_relax_pipeline_adam", False)
        and config.pipeline_model_parallel_size > 1
        and num_microbatches >= 2
        and not use_streaming
        and not config.overlap_moe_expert_parallel_comm
        and args.use_precision_aware_optimizer
        and callable(config.finalize_model_grads_func)
        and getattr(optimizer_config, "chunked_optimizer_state_offload", False)
        and 0 < optimizer_config.optimizer_state_offload_fraction < 1
    ):
        from relax.backends.megatron.pipeline_adam import PipelineAdamState

        pipeline_adam = PipelineAdamState.create(model, optimizer, num_microbatches)

    main_loss_has_tokens = False
    # The batch fetch has one call site. A single trace per update identifies it.
    capture_batch_stack = getattr(args, "timeline_dump_dir", None) is not None
    packing_metrics = PackingMetrics()

    def forward_step(
        data_iterator: DataIterator, model: GPTModel, return_schedule_plan: bool = False
    ) -> tuple[
        torch.Tensor,
        Callable[[torch.Tensor], tuple[torch.Tensor, int, dict[str, torch.Tensor | list[str]]]],
    ]:
        """Forward step used by Megatron's pipeline engine during training.

        Args:
            data_iterator (DataIterator): Input data iterator.
            model (GPTModel): The GPT model chunk to execute.
            return_schedule_plan (bool): Build a combined 1F1B schedule plan for deferred execution.

        Returns:
            tuple[torch.Tensor, Callable[[torch.Tensor], tuple[torch.Tensor, int, dict[str, torch.Tensor | list[str]]]]]:
            Output tensor(s) and the loss function, which returns
            (loss, num_elems, {"keys": list[str], "values": torch.Tensor}).
        """
        nonlocal main_loss_has_tokens, capture_batch_stack
        is_vl_model = getattr(args, "is_vl_model", False)
        mtp_only = args.mtp_only_training
        # Get the batch.
        with (
            train_range(args, "relax/data/get_batch"),
            # Formatting a traceback can stat source files on the shared filesystem on every microbatch.
            timer(
                f"get_data_batch_{uuid.uuid4().hex[:8]}",
                keep=False,
                capture_stack=capture_batch_stack,
            ),
        ):
            capture_batch_stack = False
            _opd_keys: list[str] = []
            if args.use_opd:
                consume_opd_train_data(_opd_keys, args)
            batch = get_batch(
                data_iterator,
                [
                    "tokens",
                    "multimodal_train_inputs",
                    "packed_seq_params",
                    "total_lengths",
                    "response_lengths",
                    "loss_masks",
                    "classification_labels",
                    "dataset_ids",
                    METADATA_GROUP_FIELD,
                    "log_probs",
                    "ref_log_probs",
                    "preference_branch_pair_ids",
                    "preference_is_chosen",
                    "values",
                    "advantages",
                    "returns",
                    "rollout_log_probs",
                    *(SAMPLING_MASK_FIELDS if train_with_sampling else ()),
                    "rollout_topk_token_ids",
                    "rollout_topk_log_probs",
                    "rollout_topk_support_complete",
                    "max_seq_lens",
                    "sample_index_mask_sums",
                    "sample_indices",
                    "pre_shifted_labels",
                    *observation_data_fields(args),
                    *_opd_keys,
                ],
                args.data_pad_size_multiplier,
                args.qkv_format,
                args.allgather_cp,
                is_vl_model,
                model_chunk=model,
            )
        if bind_routing_replay is not None:
            bind_routing_replay(model, batch)
        note_microbatch_tokens(batch.get("total_lengths"))
        if args.ci_test and args.enable_mtp_training:
            main_loss_has_tokens = main_loss_has_tokens or _main_loss_has_tokens(batch)

        lm_head_forward = None
        if return_schedule_plan:
            assert not args.enable_mtp_training, "MTP training should not be enabled when using combined 1f1b"
            # build_schedule_plan path doesn't go through model() so the
            # _bypass_output_layer wrapping can't apply. The combined-1f1b ×
            # chunked-logits incompatibility is enforced as a hard assert in
            # arguments.py.relax_validate_args, so bypass mode is guaranteed
            # False here — no runtime fallback or advisory needed.
            with replay_stage():
                output_tensor = model.build_schedule_plan(
                    input_ids=batch["tokens"],
                    position_ids=None,
                    attention_mask=None,
                    labels=None,
                    packed_seq_params=batch["packed_seq_params"],
                    loss_mask=batch["full_loss_masks"],
                    padding_mask=batch.get("padding_mask"),
                )
        else:
            has_mm_inputs = batch.get("multimodal_train_inputs", None) is not None
            needs_unsplit = needs_unsplit_forward(args, has_mm_inputs)
            use_unsplit = needs_unsplit and "unsplit_tokens" in batch

            forward_kwargs = {
                "input_ids": batch["unsplit_tokens"] if use_unsplit else batch["tokens"],
                "position_ids": None,
                "attention_mask": None,
                "labels": None,
                "packed_seq_params": None if use_unsplit else batch["packed_seq_params"],
                "loss_mask": batch["full_loss_masks"],
            }
            if batch.get("padding_mask") is not None:
                forward_kwargs["padding_mask"] = batch["padding_mask"]

            # The Bridge takes global THD boundaries. Its loss mask would
            # also be global, while Relax uses its rank-local mask externally.
            if needs_unsplit and "vlm_packed_seq_params" in batch:
                forward_kwargs["attention_mask"] = batch.get("unsplit_attention_mask")
                forward_kwargs["packed_seq_params"] = batch["vlm_packed_seq_params"]
                forward_kwargs["loss_mask"] = None

            # VL model with text-only batch has is_vl_model=True but no
            # multimodal_train_inputs in batch — no kwargs to splice in.
            mm_inputs = batch.get("multimodal_train_inputs")
            if is_vl_model and mm_inputs:
                forward_kwargs.update(mm_inputs)
                if vision_batches:
                    forward_kwargs["vision_batch"] = vision_batches.pop(data_iterator.offset - 1, None)

            # Keep the original model precision until response scoring.
            sc_mixed_precision = (
                args.loss_type == "policy_loss"
                and args.advantage_estimator == "score_centering"
                and (args.bf16 or args.fp16)
            )
            if (response_only_fp32 or response_head or sc_mixed_precision) and _supports_fp32_output(model):
                forward_kwargs["fp32_output"] = False

            _attach_mtp_forward_kwargs(args, batch, forward_kwargs)

            # Dynamic CP: point pg_collection.cp at this mb's dynamic CP sub-group for
            # the VL bridge forward. Set every mb (incl. size 1) to avoid a stale group
            # leaking from a previous mb; restored once after forward_backward (below).
            # GDN / TE read cp from packed_seq_params, so 1F1B interleaving stays correct.
            dynamic_cp_size = batch.get("dynamic_cp_size")
            if dynamic_cp_size is not None and needs_unsplit:
                inner = model
                while hasattr(inner, "module"):
                    inner = inner.module
                inner.pg_collection.cp = mpu.get_dynamic_data_context_parallel_groups(group_size=dynamic_cp_size)

            # Choose when to project. The batch's row plan only affects the deferred loss.
            if response_head:
                head = _bypass_output_layer(model, grpo_response_head=args.advantage_estimator == "grpo")
            elif should_bypass_main_output_layer(args):
                head_config = get_model_config(model)
                fused_linear = (
                    head_config.cross_entropy_loss_fusion and head_config.cross_entropy_fusion_impl == "linear"
                )
                recompute_loss = getattr(args, "recompute_loss_function", False)
                if args.sft_chunked_logits and (args.fp16 or args.bf16):
                    forward_kwargs["fp32_output"] = False
                head = _bypass_output_layer(
                    model,
                    mtp_output_layer_calls=_native_mtp_output_calls(args, model),
                    gather_passthrough=not mtp_only,
                    unfused_head_wgrad=not args.enable_mtp_training and recompute_loss,
                    fused_linear_ce=bool(args.sft_chunked_logits and (Envs.RELAX_SFT_FUSED_LINEAR_CE or fused_linear)),
                )
            else:
                head = nullcontext()

            if input_capture is not None:
                input_capture(forward_kwargs, batch)
            with head as lm_head_forward, replay_stage():
                output_tensor = model(**forward_kwargs)

        output_tensor = _unwrap_single_sequence_cp_output(output_tensor, batch)

        # The loss callback projects the selected rows on the last pipeline stage.
        loss_callback = partial(loss_function, args, batch, num_microbatches, lm_head_forward=lm_head_forward)

        def loss_callback_with_packing_metrics(
            logits: torch.Tensor,
        ) -> tuple[torch.Tensor, int | torch.Tensor, dict[str, list[str] | torch.Tensor]]:
            # Megatron invokes the loss callback only on the final physical and
            # virtual pipeline stage, so VPP chunks count each microbatch once.
            packing_metrics.add(batch, mpu.get_context_parallel_world_size())
            loss, num_tokens, metrics = loss_callback(logits)
            if lm_head_forward is not None and getattr(args, "use_megatron_fsdp", False) and loss.requires_grad:
                # The deferred head is outside FSDP.forward. Start the microbatch
                # before its dW hook can mark a gradient bucket ready.
                loss.register_hook(lambda _grad: model.module.pre_backward(skip_backward_hook=False))
            return loss, num_tokens, metrics

        if pipeline_adam is not None and model is pipeline_adam.prefetch_chunk:
            pipeline_adam.attach(output_tensor)
        return output_tensor, loss_callback_with_packing_metrics

    # Dynamic CP: forward_step overwrites pg_collection.cp per micro-batch (VL bridge);
    # save the original static CP group here and restore after forward+backward.
    _dcp_orig_cp_group = None
    if getattr(args, "dynamic_context_parallel", False):
        inner = model[0]
        while hasattr(inner, "module"):
            inner = inner.module
        _dcp_orig_cp_group = inner.pg_collection.cp

    # Forward pass.
    if use_streaming:
        pp_size = mpu.get_pipeline_model_parallel_world_size()
        if pp_size <= 1:
            from relax.backends.megatron.streaming_schedules import (
                streaming_forward_backward_no_pipelining,
            )

            forward_backward_func = streaming_forward_backward_no_pipelining
        else:
            from relax.backends.megatron.streaming_schedules import (
                streaming_forward_backward_pipelining_without_interleaving,
            )

            forward_backward_func = streaming_forward_backward_pipelining_without_interleaving
    else:
        forward_backward_func = get_forward_backward_func()
    timers = straggler_timers("train", model, num_microbatches)
    if Envs.ENABLE_ROUTING_REPLAY:
        forward_step = RoutingReplay.forward_stage()(forward_step)
    pipeline_kwargs = {}
    if (
        getattr(config, "_relax_p2p_shapes", "")
        and config.pipeline_model_parallel_size > 1
        and args.use_dynamic_batch_size
        and isinstance(data_iterator[0], DataIterator)
    ):
        from relax.backends.megatron.packed_p2p import packed_pipeline_kwargs

        pipeline_kwargs = packed_pipeline_kwargs(args, config, data_iterator[0], num_microbatches)
    # Restore the optional ATen settings before optimizer work, including on schedule failure.
    with (
        _schedule_timers(get_model_config(model[0]), timers) if timers is not None else nullcontext(),
        ExitStack() as hooks,
        packing_metrics.collect_head_rows(),
        microbatch_trace_ranges(args, model, forward_backward_func),
        span("forward_backward", "relax.train.forward_backward"),
        scoped_aten_no_fill(),
    ):
        # A step hook may own temporary buffers shared by all microbatches.
        if callable(after_backward):
            hooks.callback(after_backward)
        if pipeline_adam is not None:
            # Start each transfer after the first local recompute group.
            for chunk in model:
                decoder = unwrap_model(chunk).language_model.decoder
                layers = decoder.layers
                trigger = layers[min(config.recompute_num_layers, len(layers)) - 1] if layers else decoder
                hooks.enter_context(trigger.register_forward_hook(pipeline_adam.offload_part))
            if pipeline_adam.prefetch_chunk is None:
                # Drain one part while waiting for the first pipeline input.
                pipeline_adam.offload_part()
                # Downstream stages can use the wait for PP0 after sending their last input gradient.
                finalize = config.finalize_model_grads_func

                def prefetch_and_finalize(*args: Any, **kwargs: Any) -> None:
                    pipeline_adam.prefetch()
                    finalize(*args, **kwargs)

                hooks.callback(setattr, config, "finalize_model_grads_func", finalize)
                config.finalize_model_grads_func = prefetch_and_finalize
        losses_reduced = forward_backward_func(
            forward_step_func=forward_step,
            data_iterator=data_iterator,
            model=model,
            num_microbatches=num_microbatches,
            seq_length=args.seq_length,
            micro_batch_size=args.micro_batch_size,
            decoder_seq_length=args.decoder_seq_length,
            forward_only=False,
            **pipeline_kwargs,
        )
    if pipeline_adam is not None:
        pipeline_adam.wait()
    if bind_routing_replay is not None:
        RoutingReplay.clear_all()

    if _dcp_orig_cp_group is not None:
        inner.pg_collection.cp = _dcp_orig_cp_group

    # Reduce the loss metrics once, immediately after backward, while ranks are
    # still tightly synchronized. The previous flow ran this 2-element DP+CP
    # all-reduce after optimizer.step(): the CPU optimizer has rank-dependent
    # duration, so the collective (and the `.tolist()` that followed it) waited
    # for the slowest rank and showed up as ~1 s stalls at step end. The
    # effective token count rides in the same buffer, so the zero-token check
    # below needs no separate collective.
    metric_keys: list[str] | None = None
    metric_values: torch.Tensor | None = None
    observed_values: list[float] | None = None
    global_num_tokens: torch.Tensor | None = None
    if mpu.is_pipeline_last_stage(ignore_virtual=True):
        metric_keys, metric_values, global_num_tokens = _reduce_loss_metrics(losses_reduced, args)

    # CI check: verify only MTP parameters have non-zero gradients when truncation happens
    # This check must happen before optimizer.step() as gradients may be modified during step
    if args.ci_test and args.enable_mtp_training:
        from relax.backends.megatron.ci_utils import check_mtp_only_grad

        check_mtp_only_grad(model, step_id, require_non_mtp_zero=not main_loss_has_tokens)

    critic_value_head_snapshot = None
    if args.ci_test and rollout_id == 0 and step_id == 0 and role == "critic":
        from relax.backends.megatron.ci_utils import capture_critic_value_head_update

        critic_value_head_snapshot = capture_critic_value_head_update(model)

    # Update parameters. Single optimizer.step() call handles prepare_grads, unscale,
    # clip, and inner step in one shot — avoids the double prepare_grads/unscale and
    # double grad_scaler.update that the previous external prepare_grads() flow caused.
    # In fp16 with dynamic loss scaling, step() returns (False, None, None) on overflow.
    # Match Megatron's memory-level control. Reloaded NCCL groups may allocate
    # their buffers for the first time during gradient-norm reduction; release
    # unused forward/backward cache before those allocations, not after an OOM.
    if getattr(args, "empty_unused_memory_level", 0) >= 1:
        memory_before = available_memory()
        device_module.empty_cache()
        logger.info("Optimizer cache release: before=%s after=%s", memory_before, available_memory())
    from relax.utils.agentic_obs.train_hooks import record_optimizer_result

    valid_step = True
    skipped_nonfinite_grad = False
    wait_for_checkpoint_copy(optimizer)
    if _is_global_zero_token_step(global_num_tokens):
        # No effective loss tokens anywhere in the global batch. Gradients are
        # exactly zero (the loss is zero-connected), so skip both the parameter
        # and LR scheduler updates; momentum / weight decay must not move the
        # model on a no-signal step. Every rank agrees because the decision is
        # reduced over DP+CP and broadcast across the pipeline.
        logger.warning(
            "Training step %d has zero effective loss tokens globally; skipping optimizer and LR scheduler updates.",
            step_id,
        )
        # No parameter update happened, so critic movement checks must not count
        # this step as a successful update.
        update_successful = False
        grad_norm = 0.0
        num_zeros_in_grad = None
        record_optimizer_result(False)
        record_rl_optimizer_result(False, "zero_effective_tokens")
    else:
        try:
            with span("optimizer", "relax.optimizer.step") as optimizer_span:
                with train_range(args, "relax/optimizer/step"):
                    if observation is None:
                        update_successful, grad_norm, num_zeros_in_grad = optimizer.step()
                    else:
                        observed_values = metric_values.tolist() if metric_values is not None else None
                        update_successful, grad_norm, num_zeros_in_grad = observation.optimizer_step(
                            optimizer,
                            metric_keys,
                            observed_values,
                            sample_count=_loss_sample_count(args, step_global_batch_size),
                        )
                if optimizer_span is not None:
                    optimizer_span.set_attribute("relax.optimizer.update_successful", bool(update_successful))
        except NonFiniteGradientNormError as exc:
            if observation is not None and observation.trial is not None:
                raise TrialRejected(str(exc)) from exc
            # Only the synchronized pre-update norm guard can take this path: it runs before
            # clipping or *any* child optimizer update. Do not swallow unrelated
            # optimizer/CUDA exceptions, which may occur after partial updates.
            if not getattr(optimizer, "_relax_nonfinite_guard_installed", False):
                raise
            update_successful, grad_norm, num_zeros_in_grad = False, float("nan"), None
            skipped_nonfinite_grad = True
            valid_step = False
            optimizer._relax_nonfinite_skip_count = getattr(optimizer, "_relax_nonfinite_skip_count", 0) + 1
            logger.error(
                "!!! NONFINITE_GRAD_STEP_SKIPPED !!! NaN/Inf detected BEFORE optimizer update "
                "(rollout_id=%d, step_id=%d, skipped_in_process=%d): %s. "
                "PARAMETERS/ADAM/LR/WD NOT UPDATED. Clearing gradients; discarding this batch; "
                "TRAINING CONTINUES. This is an error workaround, NOT a successful update or a root-cause fix.",
                rollout_id,
                step_id,
                optimizer._relax_nonfinite_skip_count,
                exc,
                exc_info=True,
            )
        record_optimizer_result(bool(update_successful))
        record_rl_optimizer_result(
            bool(update_successful),
            "nonfinite_gradient_norm"
            if skipped_nonfinite_grad
            else ("gradient_overflow" if not update_successful and grad_norm is None else None),
        )

        if not getattr(args, "check_for_nan_in_loss_and_grad", True):
            # fp16 with dynamic loss scaling auto-disables this flag (see Megatron arguments.py).
            # Detect overflow via the documented (False, None, None) return signature.
            found_inf_flag = not update_successful and grad_norm is None and num_zeros_in_grad is None
            if found_inf_flag:
                valid_step = False
                current_scale = optimizer.get_loss_scale().item()
                logger.warning(
                    "Inf found in gradients (step_id=%d, loss_scale=%s), skipping parameter "
                    "update (dynamic loss scaling will reduce scale)",
                    step_id,
                    current_scale,
                )
            else:
                if isinstance(grad_norm, torch.Tensor):
                    valid_step = not (torch.isnan(grad_norm) or torch.isinf(grad_norm))
                else:
                    valid_step = not (math.isnan(grad_norm) or math.isinf(grad_norm))

        if valid_step:
            # Update learning rate.
            assert update_successful
            opt_param_scheduler.step(increment=step_global_batch_size)
        else:
            grad_norm = float("nan")

    if parallel_trial := getattr(args, "_sft_trial", None):
        parallel_trial.record_update(bool(update_successful))

    if critic_value_head_snapshot is not None:
        from relax.backends.megatron.ci_utils import assert_critic_value_head_updated

        assert_critic_value_head_updated(
            critic_value_head_snapshot,
            update_successful=bool(update_successful),
            learning_rates=[param_group.get("lr", 0.0) for param_group in optimizer.param_groups],
        )

    maybe_verify_critic_value_head_movement(model, optimizer, bool(update_successful))

    # release grad
    for model_chunk in model:
        model_chunk.zero_grad_buffer()
    optimizer.zero_grad()

    if getattr(args, "empty_unused_memory_level", 0) >= 2:
        device_module.empty_cache()

    if mpu.is_pipeline_last_stage(ignore_virtual=True):
        # Average loss across microbatches. The DP+CP reduction already ran
        # right after backward; this is now a host read of data that is long
        # since resident, not a blocking collective at step end.
        assert metric_keys is not None and metric_values is not None
        keys = metric_keys
        loss_reduced = packing_metrics.reduce(
            mpu.get_data_parallel_group(with_context_parallel=True), metric_values.device
        )
        values = observed_values if observed_values is not None else metric_values.tolist()
        sample_count = _loss_sample_count(args, step_global_batch_size)
        num_samples_or_tokens = values[0] if sample_count is None else sample_count
        if num_samples_or_tokens == 0:
            logger.warning(
                "Training step %d has zero effective loss tokens; reporting zero loss metrics for this no-signal step.",
                step_id,
            )
        # Per-token and sequence-classification metrics use the all-reduced
        # effective count. RL sample-mean metrics use the step's logical GBS.
        loss_reduced.update(normalize_reduced_loss_metrics(keys, [num_samples_or_tokens, *values[1:]]))
        if getattr(optimizer, "_relax_nonfinite_guard_installed", False):
            loss_reduced["skipped_nonfinite_grad"] = int(skipped_nonfinite_grad)
            loss_reduced["nonfinite_skips_in_process"] = getattr(optimizer, "_relax_nonfinite_skip_count", 0)
        if "rm/_score_chosen_second_moment" in loss_reduced:
            chosen_second = loss_reduced.pop("rm/_score_chosen_second_moment")
            rejected_second = loss_reduced.pop("rm/_score_rejected_second_moment")
            chosen_mean = loss_reduced["rm/score_chosen_mean"]
            rejected_mean = loss_reduced["rm/score_rejected_mean"]
            loss_reduced["rm/score_chosen_std"] = math.sqrt(max(chosen_second - chosen_mean**2, 0.0))
            loss_reduced["rm/score_rejected_std"] = math.sqrt(max(rejected_second - rejected_mean**2, 0.0))

        capture_hooks.end_step_for()
        return loss_reduced, grad_norm
    capture_hooks.end_step_for()
    return {}, grad_norm


def should_disable_forward_pre_hook(args: Namespace) -> bool:
    """Toggle DDP's optimizer gather hooks.

    Megatron FSDP manages its own unshard hooks.
    """
    return (
        args.use_distributed_optimizer and args.overlap_param_gather and not getattr(args, "use_megatron_fsdp", False)
    )


def detach_training_callbacks(model: Sequence[DDP]) -> None:
    """Release bound methods installed by train() before retiring the model."""
    config = get_model_config(model[0])
    config.grad_scale_func = config.no_sync_func = config.grad_sync_func = config.param_sync_func = None


@trace_model_train(step_arg="rollout_id", model_arg="model", get_args=get_args)
def train(
    rollout_id: int,
    model: Sequence[DDP],
    optimizer: MegatronOptimizer,
    opt_param_scheduler: OptimizerParamScheduler,
    data_iterator: Sequence[DataIterator],
    num_microbatches: Sequence[int],
    *,
    observation: "StepObservation | None" = None,
    log_rollout_id: int | None = None,
    input_capture: Callable[[dict, dict], None] | None = None,
    allocated_peaks: list[int] | None = None,
    consumed_weight_version: str | None = None,
) -> None:
    """Run training over a rollout consisting of multiple steps.

    The model is switched to train mode, training hooks are configured, and
    ``train_one_step`` is invoked for each step in the rollout.

    Args:
        rollout_id (int): Rollout identifier.
        model (Sequence[DDP]): Sequence of DDP-wrapped model chunks.
        optimizer (MegatronOptimizer): Optimizer instance.
        opt_param_scheduler (OptimizerParamScheduler): LR/WD scheduler.
        data_iterator (Sequence[DataIterator]): Iterable(s) yielding training batches.
        num_microbatches (Sequence[int]): Microbatches per step in the rollout.
        observation: Optional recorder passed to each optimizer step.
        log_rollout_id: Rollout identifier for logging replayed steps.
        input_capture: Optional callback receiving the model inputs and batch before forward.
        allocated_peaks: Optional list collecting peak allocated bytes for each step.
        consumed_weight_version (str | None): Weight version the actor consumed for this rollout.
    """
    args = get_args()
    Timer().head_projection_tokens = {}
    is_data_iterator = isinstance(data_iterator[0], DataIterator)
    if is_data_iterator:
        for iterator in data_iterator:
            iterator.reset()
    elif len(data_iterator) > 1 and all(loader is data_iterator[0] for loader in data_iterator):
        from itertools import tee

        # The fixed TQ loader has one consuming cursor. VPP chunks must see the
        # same physical rows, and get_batch rewrites each chunk's batch dict.
        def chunk_batches(iterator):
            for batch, meta in iterator:
                yield batch.copy(), meta

        data_iterator = [chunk_batches(it) for it in tee(iter(data_iterator[0]), len(data_iterator))]
    else:
        data_iterator = [iter(loader) for loader in data_iterator]
    # Turn on training mode which enables dropout.
    for model_module in model:
        model_module.train()

    # Setup some training config params.
    config = get_model_config(model[0])
    config.grad_scale_func = optimizer.scale_loss
    config.timers = None
    # train() is invoked once per rollout in Relax (vs. once per run upstream),
    # so guard the sync-func setup to be idempotent — re-assigning would trip
    # Megatron's "no_sync_func must be None" assert on rollout 1+.
    ddp_config = getattr(model[0], "ddp_config", None)
    overlap_grad_reduce = getattr(ddp_config, "overlap_grad_reduce", args.overlap_grad_reduce)
    handles_grad_sync = isinstance(model[0], DDP) or getattr(args, "use_megatron_fsdp", False)
    if handles_grad_sync and overlap_grad_reduce and config.no_sync_func is None:
        config.no_sync_func = [model_chunk.no_sync for model_chunk in model]
        if len(model) == 1:
            config.no_sync_func = config.no_sync_func[0]
        # FSDP needs no_sync to exit BEFORE the last backward to launch DP-Outer reduction;
        # its start_grad_sync() cannot launch that reduction afterward with overlap enabled.
        if args.align_grad_reduce and not getattr(ddp_config, "use_megatron_fsdp", False):
            config.grad_sync_func = [model_chunk.start_grad_sync for model_chunk in model]
            if len(model) == 1:
                config.grad_sync_func = config.grad_sync_func[0]
    if args.overlap_param_gather and args.align_param_gather and config.param_sync_func is None:
        config.param_sync_func = [model_chunk.start_param_sync for model_chunk in model]
        if len(model) == 1:
            config.param_sync_func = config.param_sync_func[0]
    finalize_grads_func = finalize_model_grads
    if any(getattr(param, "expert_parallel_replicated", False) for chunk in model for param in chunk.parameters()):
        from megatron.bridge.peft.utils import (
            enable_expert_parallel_grad_sync_in_finalize,
            finalize_model_grads_with_expert_adapter_sync,
        )

        # Fused accumulation writes main_grad; remove the eager grad hooks before backward.
        enable_expert_parallel_grad_sync_in_finalize(model)
        finalize_grads_func = finalize_model_grads_with_expert_adapter_sync
    config.finalize_model_grads_func = (
        partial(_finalize_model_grads_with_memory_release, finalize_grads_func=finalize_grads_func)
        if getattr(args, "empty_unused_memory_level", 0) >= 1
        else finalize_grads_func
    )

    pre_hook_enabled = False
    param_sync_func = None
    keep_forward_pre_hook_disabled = False
    resident_overlap = resident_sft_param_overlap_enabled(args)
    if resident_overlap:
        if not getattr(args, "_relax_resident_sft_actor_verified", False) or has_conditional_branch_sync(model):
            raise RuntimeError(
                "Resident parameter overlap requires a verified SFT Actor with no active conditional sync"
            )
        pre_hook_enabled = bool(getattr(config, "_relax_resident_sft_hooks_ready", False))
    if args.reset_optimizer_states:
        if (
            mpu.get_data_parallel_rank(with_context_parallel=True) == 0
            and mpu.get_tensor_model_parallel_rank() == 0
            and mpu.get_pipeline_model_parallel_rank() == mpu.get_pipeline_model_parallel_world_size() - 1
        ):
            logger.info("Reset optimizer states")
        for chained_optimizer in optimizer.chained_optimizers:
            for group in chained_optimizer.optimizer.param_groups:
                if "step" in group:
                    group["step"] = 0
            for state in chained_optimizer.optimizer.state.values():
                if "step" in state:
                    if isinstance(state["step"], torch.Tensor):
                        state["step"].zero_()
                    else:
                        state["step"] = 0
                if "exp_avg" in state:
                    state["exp_avg"].zero_()
                if "exp_avg_sq" in state:
                    state["exp_avg_sq"].zero_()
                if "momentum_buffer" in state:
                    state["momentum_buffer"].zero_()

    # Disable forward pre-hook to start training to ensure that errors in checkpoint loading
    # or random initialization don't propagate to all ranks in first all-gather (which is a
    # no-op if things work correctly).
    if should_disable_forward_pre_hook(args) and not pre_hook_enabled:
        disable_forward_pre_hook(model, param_sync=False)
        # Also remove param_sync_func temporarily so that sync calls made in
        # `forward_backward_func` are no-ops.
        param_sync_func = config.param_sync_func
        config.param_sync_func = None
        pre_hook_enabled = False
        keep_forward_pre_hook_disabled = has_conditional_branch_sync(model)
        if keep_forward_pre_hook_disabled:
            logger.info(
                "Keeping forward pre-hook disabled for all training sub-steps because "
                "conditional multimodal branch sync is installed."
            )

    num_steps_per_rollout = len(num_microbatches)
    use_step_iterators = (
        not is_data_iterator and len(data_iterator) > 1 and isinstance(data_iterator[0], StreamingTQIterator)
    )
    if use_step_iterators and len(data_iterator) != num_steps_per_rollout:
        raise ValueError(
            f"streaming data_iterator length ({len(data_iterator)}) must match "
            f"num_steps_per_rollout ({num_steps_per_rollout})"
        )
    first_iterator = data_iterator[0]
    if is_data_iterator:
        global_batch_sizes = first_iterator.rollout_data.get(ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY, None)
    elif use_step_iterators:
        global_batch_sizes = [
            iterator.window_quota if iterator.window_quota is not None else args.global_batch_size
            for iterator in data_iterator
        ]
    else:
        global_batch_sizes = None
    if global_batch_sizes is None:
        global_batch_sizes = [args.global_batch_size for _ in range(num_steps_per_rollout)]
    global_batch_sizes = [int(size) for size in global_batch_sizes]
    if len(global_batch_sizes) != num_steps_per_rollout:
        raise RuntimeError(
            f"global_batch_sizes length {len(global_batch_sizes)} does not match "
            f"num_microbatches length {num_steps_per_rollout}."
        )

    memory_ranks = {
        "global_rank": torch.distributed.get_rank(group=torch.distributed.group.WORLD),
        "tp_rank": mpu.get_tensor_model_parallel_rank(),
        "pp_rank": mpu.get_pipeline_model_parallel_rank(),
        "ep_rank": mpu.get_expert_model_parallel_rank(),
        "dp_rank": mpu.get_data_parallel_rank(with_context_parallel=False),
        "cp_rank": mpu.get_context_parallel_rank(),
    }
    memory_role = getattr(model[0], "role", "actor")

    step_options = {}
    if input_capture is not None:
        step_options["input_capture"] = input_capture
    if observation is not None:
        step_options["observation"] = observation
    # Run training iterations till done.
    for step_id in range(num_steps_per_rollout):
        step_data_iterator = [data_iterator[step_id]] if use_step_iterators else data_iterator
        step_num_microbatches = num_microbatches[step_id]
        from relax.utils.agentic_obs.train_hooks import observe_train_step
        from relax.utils.tracing.train import record_update as record_rl_update

        # Cover all micro-batches, the optimizer, and post-step parameter gather.
        with log_step_peak_memory(
            rollout_id,
            rollout_id * num_steps_per_rollout + step_id,
            memory_ranks,
            memory_role,
            allocated_peaks=allocated_peaks,
        ):
            with (
                train_range(args, "relax/update/rollout={}/step={}", rollout_id, step_id),
                timer(
                    f"train_micro_batch_{step_id}",
                    keep=False,
                    capture_stack=getattr(args, "timeline_dump_dir", None) is not None,
                ),
                observe_train_step(
                    args,
                    rollout_id,
                    step_id,
                    role=getattr(model[0], "role", "actor"),
                    consumed_weight_version=consumed_weight_version,
                ),
                record_rl_update(args, rollout_id, step_id, role=getattr(model[0], "role", "actor")),
                observe_step(rollout_id, step_id, role=getattr(model[0], "role", "actor")),
            ):
                loss_dict, grad_norm = train_one_step(
                    args,
                    rollout_id,
                    step_id,
                    step_data_iterator,
                    model,
                    optimizer,
                    opt_param_scheduler,
                    step_num_microbatches,
                    global_batch_sizes[step_id],
                    **step_options,
                )
                # Streaming schedules start with a placeholder count. Use the consumed window for MTP metrics.
                if (
                    args.enable_mtp_training
                    and isinstance(step_data_iterator[0], StreamingTQIterator)
                    and step_data_iterator[0].mb_count > 0
                ):
                    step_num_microbatches = step_data_iterator[0].mb_count
            if keep_forward_pre_hook_disabled:
                force_param_sync(model)

        for name in ("lm_head_tokens", "mtp_head_tokens"):
            if name in loss_dict:
                counts = Timer().head_projection_tokens
                counts[name] = counts.get(name, 0) + loss_dict[name]

        if step_id == 0:
            # Enable forward pre-hook after training step has successfully run. All subsequent
            # forward passes will use the forward pre-hook / `param_sync_func` in
            # `forward_backward_func`.
            if should_disable_forward_pre_hook(args) and not keep_forward_pre_hook_disabled and not pre_hook_enabled:
                enable_forward_pre_hook(model)
                config.param_sync_func = param_sync_func
                pre_hook_enabled = True
                if resident_overlap:
                    config._relax_resident_sft_hooks_ready = True

        mtp_losses = None
        mtp_raw_ce = None
        mtp_legacy_per_depth = None
        mtp_acceptance = None
        mtp_loss_per_depth: list[float] = []
        mtp_loss_token_weighted_per_depth: list[float] = []
        if args.enable_mtp_training:
            from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

            tracker = MTPLossLoggingHelper.tracker
            legacy_raw_ce = tracker.pop("relax_mtp_microbatch_raw_ce", None)
            if legacy_raw_ce is not None:
                torch.distributed.all_reduce(
                    legacy_raw_ce,
                    group=mpu.get_data_parallel_group(with_context_parallel=True),
                    op=torch.distributed.ReduceOp.AVG,
                )
                mtp_legacy_per_depth = (legacy_raw_ce / step_num_microbatches).tolist()
            # mcore >= 0.19 renamed the tracker payload: the per-microbatch
            # accumulator is now "loss_sums" (plus "num_tokens" in per-token mode)
            # instead of "values", and the cross-rank reduction moved into
            # MTPLossLoggingHelper.reduce_loss_in_tracker(), which repopulates
            # "values" and handles both normalization modes. Older mcore exposes
            # "values" directly with no such helper, so reduce by hand there.
            # Mirrors upstream MTPLossLoggingHelper.track_mtp_metrics.
            mtp_losses = None
            reduce_in_tracker = getattr(MTPLossLoggingHelper, "reduce_loss_in_tracker", None)
            mtp_loss_scale, raw_ce_scale = mtp_metric_scales(
                args, step_num_microbatches, tracker_helper=MTPLossLoggingHelper
            )
            if reduce_in_tracker is not None:
                reduce_in_tracker()
            elif "values" in tracker:
                values = tracker["values"]
                if tracker.get("reduce_group") is not None:
                    torch.distributed.all_reduce(values, group=tracker.get("reduce_group"))
                if tracker.get("avg_group") is not None:
                    torch.distributed.all_reduce(values, group=tracker["avg_group"], op=torch.distributed.ReduceOp.AVG)
            reduce_metrics = getattr(MTPLossLoggingHelper, "reduce_metrics_in_tracker", None)
            if (
                reduce_metrics is not None
                and getattr(MTPLossLoggingHelper, "should_collect_acceptance", lambda: True)()
            ):
                reduce_metrics()
                correct = tracker.get("correct_values")
                total = tracker.get("total_values")
                if correct is not None and total is not None:
                    total_count = float(total.sum())
                    if total_count > 0:
                        mtp_acceptance = float(correct.sum()) / total_count
            # Token-weighted metric, independent of the microbatch/DP/CP
            # partition: sum the raw CE and valid-token counts over every
            # microbatch and rank, then divide once. `train/mtp_loss` remains
            # the reference's mean-of-means.
            loss_sums = tracker.get("_relax_mtp_loss_sum")
            token_counts = tracker.get("_relax_mtp_token_count")
            if loss_sums is not None and token_counts is not None:
                packed = torch.cat((loss_sums, token_counts))
                for group_key in ("reduce_group", "avg_group"):
                    group = tracker.get(group_key)
                    if group is not None:
                        torch.distributed.all_reduce(packed, group=group)
                loss_sums, token_counts = packed.chunk(2)
                token_weighted = loss_sums / token_counts.clamp(min=1)
                mtp_loss_token_weighted_per_depth = token_weighted.flatten().tolist()
                tracker.pop("_relax_mtp_loss_sum", None)
                tracker.pop("_relax_mtp_token_count", None)
            # "values" is the reduced payload on both old and new mcore;
            # "loss_values" is the compatibility slot used by older helpers.
            mtp_values = tracker.get("values")
            if mtp_values is None:
                mtp_values = tracker.get("loss_values")
            if mtp_values is not None:
                scaled = mtp_values * mtp_loss_scale
                if raw_ce_scale is not None:
                    mtp_raw_ce = float((mtp_values * raw_ce_scale).mean())
                mtp_loss_per_depth = scaled.flatten().tolist()
                mtp_losses = sum(mtp_loss_per_depth)
                MTPLossLoggingHelper.clean_loss_in_tracker()

                # CI check: verify MTP loss is within expected bounds
                if args.ci_test:
                    from relax.backends.megatron.ci_utils import check_mtp_loss

                    check_mtp_loss(mtp_losses)

        # per train step log.
        if (
            mpu.get_data_parallel_rank(with_context_parallel=True) == 0
            and mpu.get_tensor_model_parallel_rank() == 0
            and mpu.get_pipeline_model_parallel_rank() == mpu.get_pipeline_model_parallel_world_size() - 1
        ):
            log_id = rollout_id if log_rollout_id is None else log_rollout_id
            accumulated_step_id = log_id * num_steps_per_rollout + step_id
            role = getattr(model[0], "role", "actor")
            role_tag = "" if role == "actor" else f"{role}-"
            log_dict = {
                f"train/{role_tag}{key}": val.mean().item() if isinstance(val, torch.Tensor) else val
                for key, val in loss_dict.items()
            }

            log_dict[f"train/{role_tag}grad_norm"] = (
                grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
            )
            if args.enable_mtp_training and mtp_losses is not None:
                log_dict[f"train/{role_tag}mtp_loss"] = (
                    sum(mtp_legacy_per_depth) if mtp_legacy_per_depth is not None else mtp_losses
                )
                log_dict[f"train/{role_tag}mtp_objective"] = mtp_losses
                # Per-depth losses when >1 MTP depth.
                report_per_depth = mtp_legacy_per_depth if mtp_legacy_per_depth is not None else mtp_loss_per_depth
                if len(report_per_depth) > 1:
                    for _i, _v in enumerate(report_per_depth, start=1):
                        log_dict[f"train/{role_tag}mtp_{_i}_loss"] = _v
            if args.enable_mtp_training and mtp_loss_token_weighted_per_depth:
                log_dict[f"train/{role_tag}mtp_loss_token_weighted"] = sum(mtp_loss_token_weighted_per_depth)
                if len(mtp_loss_token_weighted_per_depth) > 1:
                    for _i, _v in enumerate(mtp_loss_token_weighted_per_depth, start=1):
                        log_dict[f"train/{role_tag}mtp_{_i}_loss_token_weighted"] = _v
            if mtp_raw_ce is not None:
                log_dict[f"train/{role_tag}mtp_raw_ce"] = mtp_raw_ce
            if mtp_acceptance is not None:
                log_dict[f"train/{role_tag}mtp_acceptance"] = mtp_acceptance
            log_dict[f"train/{role_tag}global_batch_size"] = global_batch_sizes[step_id]
            if getattr(args, "_sft_executor_generation", None) is not None:
                args._sft_trial.record(log_dict)

            for param_group_id, param_group in enumerate(optimizer.param_groups):
                log_dict[f"train/{role_tag}lr-pg_{param_group_id}"] = opt_param_scheduler.get_lr(param_group)

            log_dict["train/step"] = accumulated_step_id
            num_per_epoch = getattr(args, "num_rollout_per_epoch_for_metrics", None)
            if num_per_epoch is None:
                num_per_epoch = getattr(args, "num_rollout_per_epoch", None)
            if num_per_epoch:
                log_dict[f"train/{role_tag}cur_epoch"] = (accumulated_step_id + 1) / (
                    num_per_epoch * num_steps_per_rollout
                )
            tracking_utils.log(args, log_dict, step_key="train/step")
            tracking_utils.flush_metrics(args, accumulated_step_id, wait=False)

            if args.ci_test and not args.ci_disable_kl_checker:
                if step_id == 0 and "train/ppo_kl" in log_dict and "train/pg_clipfrac" in log_dict:
                    # TODO: figure out why KL is not exactly zero when using PPO loss with KL clipping, and whether this is expected behavior or a bug.
                    assert log_dict["train/ppo_kl"] < 1e-8, f"{log_dict=}"
                if accumulated_step_id == 0 and "train/kl_loss" in log_dict:
                    assert log_dict["train/kl_loss"] == 0.0, f"{log_dict=}"

            logger.info(f"{role_tag}step {accumulated_step_id}: {log_dict}")

            if args.ci_save_grad_norm is not None:
                ci_save_grad_norm_path = args.ci_save_grad_norm.format(
                    role=role,
                    rollout_id=rollout_id,
                    step_id=step_id,
                )
                torch.save(grad_norm, ci_save_grad_norm_path)
            elif args.ci_load_grad_norm is not None:
                ci_load_grad_norm_path = args.ci_load_grad_norm.format(
                    role=role,
                    rollout_id=rollout_id,
                    step_id=step_id,
                )
                expected_grad_norm = torch.load(ci_load_grad_norm_path)
                assert math.isclose(
                    grad_norm,
                    expected_grad_norm,
                    rel_tol=0.01,
                    abs_tol=0.01,
                ), f"grad norm mismatch: {grad_norm} != {expected_grad_norm}"

    # Close out pre-hooks if using distributed optimizer and overlapped param gather.
    if pre_hook_enabled and (not resident_overlap or rollout_id + 1 >= args.num_rollout):
        # NOTE(wuhuan): Sync the latest distributed-optimizer parameters before exporting weights
        # to rollout engines. this is important for --overlap-grad-reduce --overlap-param-gather
        disable_forward_pre_hook(model, param_sync=True)
        enable_forward_pre_hook(model)
    elif keep_forward_pre_hook_disabled:
        # Forward pre-hooks stayed disabled for the whole rollout to preserve a stable
        # branch/parameter-gather order. Per-step sync above has made weights current.
        enable_forward_pre_hook(model)
        config.param_sync_func = param_sync_func

    # Include final collection in the training timer, before publishing performance metrics.
    if getattr(args, "manual_gc", False) and rollout_id + 1 == args.num_rollout:
        collect_manual_gc(args, final=True)


def save(
    iteration: int,
    model: Sequence[DDP],
    optimizer: MegatronOptimizer,
    opt_param_scheduler: OptimizerParamScheduler,
    *,
    lora_only: bool = False,
    checkpointing_context: dict[str, Any] | None = None,
) -> None:
    """Persist a training checkpoint safely with forward hooks disabled.

    Args:
        iteration (int): Current global iteration number.
        model (Sequence[DDP]): Sequence of DDP-wrapped model chunks.
        optimizer (MegatronOptimizer): Optimizer instance.
        opt_param_scheduler (OptimizerParamScheduler): LR/WD scheduler.
        lora_only (bool): Save a resumable LoRA checkpoint that omits frozen base weights.
        checkpointing_context (dict, optional): State Megatron can reuse across checkpoint saves.
    """
    validate_checkpoint_model(model)
    args = get_args()
    role = getattr(model[0], "role", "actor")
    args.checkpoint_role = role
    if role == "actor" and is_rm_mode(args):
        args.head_type = REWARD_MODEL_HEAD_TYPE
    elif role == "critic":
        args.head_type = "critic_value_terminal_v1"
    elif args.task_type == "seq_cls":
        args.head_type = "sequence_classification_v1"
    elif args.task_type == "embedding":
        args.head_type = "embedding_v1"
    else:
        args.head_type = "causal_lm_v1"
    if should_disable_forward_pre_hook(args):
        disable_forward_pre_hook(model)
    if optimizer is not None and getattr(args, "no_save_optim", False):
        _maybe_offload_optimizer_state_for_forward(args, optimizer)
    # Checkpoint planning can initialize NCCL communicators outside PyTorch's
    # allocator. Return unused training cache before those CUDA allocations.
    memory_before = available_memory()
    clear_memory()
    logger.info("Checkpoint cache release: before=%s after=%s", memory_before, available_memory())
    with checkpoint_source(optimizer):
        save_checkpoint(
            iteration,
            model,
            optimizer,
            opt_param_scheduler,
            num_floating_point_operations_so_far=0,
            checkpointing_context=checkpointing_context,
            train_data_iterator=None,
            preprocess_common_state_dict_fn=None,
            lora_only=lora_only,
        )
    # The native Megatron checkpoint above already contains the LoRA parameters
    # and is the resume artifact. Do not additionally gather a portable HF adapter
    # here: for large MoE LoRA runs the world-size ``gather_object`` retains every
    # rank's adapter copy on rank 0 (>1.4 TiB host RAM on the 128-rank Qwen3.5-397B
    # run). Portable adapters are still written by ``save_hf_model`` under --save-hf.
    if should_disable_forward_pre_hook(args):
        enable_forward_pre_hook(model)


def _install_streaming_fp8_writer(bridge, strategy, block_size):
    """Monkey-patch the bridge source's save_generator with a
    StreamingFP8Writer.

    Returns (writer, restore_fn). Caller MUST invoke restore_fn in a finally
    block so subsequent BF16 exports on the same bridge instance are not
    hijacked.
    """
    from relax.utils.quant_cast.fp8_checkpoint import StreamingFP8Writer

    state = getattr(bridge.hf_pretrained, "state", None)
    source = getattr(state, "source", None) if state is not None else None
    if source is None or not hasattr(source, "key_to_filename_map"):
        raise ValueError("Online FP8 export requires --hf-checkpoint to point to a safetensors-backed HF directory.")

    writer = StreamingFP8Writer(
        source.key_to_filename_map,
        strategy,
        block_size,
        device="cuda",
        source_config=bridge.hf_pretrained.config.to_dict() if hasattr(bridge.hf_pretrained, "config") else None,
    )
    original_save_generator = source.save_generator
    source.save_generator = writer.save_generator

    def restore() -> None:
        source.save_generator = original_save_generator

    return writer, restore


def _reference_vision_tensors(reference_hf_dir, key_to_filename_map, bf16_weight=None):
    """Yield ``(key, tensor)`` for every vision weight the reference declares.

    Rank-gated because only rank 0 writes; the rest just drain the generator.
    """
    if torch.distributed.is_initialized() and torch.distributed.get_rank(group=torch.distributed.group.WORLD) != 0:
        return

    import safetensors

    by_file: dict[str, list[str]] = {}
    for key in sorted(key_to_filename_map):
        if "vision" in key.lower() and not (bf16_weight and key.endswith("_scale_inv")):
            by_file.setdefault(key_to_filename_map[key], []).append(key)

    count = 0
    for filename, keys in sorted(by_file.items()):
        with safetensors.safe_open(os.path.join(reference_hf_dir, filename), framework="pt", device="cpu") as handle:
            for key in keys:
                yield key, bf16_weight(key) if bf16_weight else handle.get_tensor(key)
                count += 1
    logger.info(f"Supplemented {count} vision tensor(s) from {reference_hf_dir}")


def _install_vision_supplement(bridge, reference_hf_dir):
    """Chain the reference's vision weights onto the export generator.

    Bridge shards from the source index, so completing the group there is what
    makes the export come out shaped like the reference. Returns a restore
    callable the caller MUST run in a finally block, or None if there is no
    safetensors source to copy from.
    """
    hf_pretrained = getattr(bridge, "hf_pretrained", None)
    state = getattr(hf_pretrained, "state", None)
    source = getattr(state, "source", None)
    if source is None or not hasattr(source, "key_to_filename_map"):
        logger.warning(
            "Cannot supplement vision weights: --hf-checkpoint is not a safetensors-backed HF directory. "
            "The export will be missing them."
        )
        return None

    from relax.models.qwen3_8.precision import get_bf16_reference_loader

    bf16_weight = get_bf16_reference_loader(bridge)
    original_save_generator = source.save_generator

    def save_generator(generator, *args, **kwargs):
        # *args/**kwargs so Bridge can add keyword arguments without breaking us.
        vision = _reference_vision_tensors(reference_hf_dir, source.key_to_filename_map, bf16_weight)
        return original_save_generator(
            itertools.chain(generator, vision),
            *args,
            **kwargs,
        )

    source.save_generator = save_generator

    def restore() -> None:
        source.save_generator = original_save_generator

    return restore


def _apply_fp8_quantization_config(config_path, strategy, block_size, modules_to_not_convert):
    """Merge FP8 `quantization_config` into an already-written HF
    config.json."""
    import json

    from relax.utils.quant_cast.fp8 import build_quantization_config

    if not os.path.isfile(config_path):
        return
    with open(config_path) as f:
        cfg = json.load(f)
    cfg["quantization_config"] = build_quantization_config(strategy, block_size, modules_to_not_convert)
    if cfg.get("model_type") in ("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"):
        # The Qwen export policy retains the trainable PLE table in BF16.
        cfg.get("text_config", cfg)["ple_embedding_dtype"] = "bfloat16"
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def _invoke_save_hf_post_hook(args, hf_path, rollout_id, *, is_lora, force_sync=False):
    """Invoke the user-supplied post-save hook; log-and-swallow exceptions.

    Called on WORLD rank 0 only, after every HF shard + LoRA adapter + FP8
    config patch have hit disk. Sync-return-fast contract: hooks that need to
    do heavy I/O (uploads, RPCs) must enqueue to their own background pool and
    return immediately.

    When ``force_sync=True`` (final save), also invokes the hook module's
    optional module-level ``flush()`` so the container does not exit while
    background work is still in flight. ``flush()`` is best-effort: absent
    attr is a no-op, and exceptions are swallowed.
    """
    hook_path = args.save_hf_post_hook_path
    if not hook_path:
        return
    try:
        from relax.utils.misc import load_function

        hook = load_function(hook_path)
        hook(
            args,
            str(hf_path),
            rollout_id,
            dtype=args.save_hf_dtype,
            is_lora=is_lora,
        )
    except Exception:
        logger.exception(f"save-hf post-hook {hook_path!r} raised; training continues")

    if force_sync:
        try:
            import importlib

            module_path = hook_path.rpartition(".")[0]
            hook_module = importlib.import_module(module_path)
            flush = getattr(hook_module, "flush", None)
            if callable(flush):
                logger.info(f"save-hf post-hook: draining {module_path}.flush() on final save")
                flush()
        except Exception:
            logger.exception(f"save-hf post-hook flush for {hook_path!r} raised; training continues")


def _resolve_save_hf_path(save_hf: str, rollout_id: int) -> Path:
    """Resolve an HF checkpoint path while preserving legacy templates."""
    has_rollout_id = any(field_name == "rollout_id" for _, field_name, _, _ in string.Formatter().parse(save_hf))
    path = Path(save_hf.format(rollout_id=rollout_id))
    if not has_rollout_id:
        path /= f"iter_{rollout_id:07d}"
    return path


def _hf_export_reference(args: Namespace) -> str:
    """Use unquantized shard keys when exporting a BF16 model from FP8
    rollout."""
    reference = args.hf_checkpoint
    ref_load = args.ref_load
    if args.save_hf_dtype == "fp8" or not ref_load:
        return reference
    config_path = Path(reference) / "config.json"
    ref_config_path = Path(ref_load) / "config.json"
    if config_path.is_file() and ref_config_path.is_file():
        config = json.loads(config_path.read_text())
        ref_config = json.loads(ref_config_path.read_text())
        if config.get("quantization_config") and not ref_config.get("quantization_config"):
            return ref_load
    return reference


def save_hf_model(args, rollout_id: int, model: Sequence[DDP], *, force_sync: bool = False) -> None:
    """Save Megatron model in HuggingFace format.

    Args:
        args: Export settings including the reference checkpoint, output path, and weight dtype.
        rollout_id (int): Rollout ID for path formatting.
        model (Sequence[DDP]): Sequence of DDP-wrapped model chunks.
        force_sync (bool): Call the post-save hook module's optional ``flush()`` to drain pending work.
    """
    should_log = not torch.distributed.is_initialized() or (
        mpu.get_data_parallel_rank(with_context_parallel=True) == 0 and mpu.get_tensor_model_parallel_rank() == 0
    )

    try:
        from megatron.bridge import AutoBridge

        path = _resolve_save_hf_path(args.save_hf, rollout_id)

        if should_log:
            logger.info(f"Saving model in HuggingFace format to {path}")

        from relax.models.qwen3_8.precision import is_qwen_fp8_source
        from relax.utils.hf_export import bf16_export_reference_loader, write_bf16_export_config

        export_reference = _hf_export_reference(args)
        bridge = AutoBridge.from_hf_pretrained(export_reference, trust_remote_code=True)
        save_fp8 = args.save_hf_dtype == "fp8"
        bf16_reference = None if save_fp8 else bf16_export_reference_loader(bridge)
        bf16_artifacts = bf16_reference is not None
        # GLM drops source scales via its Bridge declaration and preserves each exported tensor's dtype.
        cast_weights_to_bf16 = bf16_artifacts and is_qwen_fp8_source(bridge)
        if export_reference != args.hf_checkpoint:
            # Only shard keys come from ref_load; tokenizer, processor and templates
            # must retain the actor checkpoint's semantics. Both bridges load lazily.
            actor_bridge = AutoBridge.from_hf_pretrained(args.hf_checkpoint, trust_remote_code=True)
            bridge.hf_pretrained.save_artifacts = actor_bridge.hf_pretrained.save_artifacts
            bf16_artifacts = bf16_export_reference_loader(actor_bridge) is not None

        path.mkdir(parents=True, exist_ok=True)

        # strict=True fails whenever the reference declares weights this model structurally
        # never emits: Bridge refuses every shard holding such a key, losing the real
        # tensors that shared it (measured on gemma-4-26B text-mode SFT: 58 of 657
        # language tensors written). Relax only where that is still true after the vision
        # supplement below. It is the only export-time guard against a mapping bug
        # silently truncating the checkpoint.
        from relax.utils.hf_export import (
            reconcile_hf_export_index,
            reference_expects_mtp,
            reference_expects_vision,
        )

        model_has_mtp = bool(args.mtp_num_layers)
        allow_missing_mtp_keys = reference_expects_mtp(export_reference) and not model_has_mtp
        # Short-circuits: a reference without vision weights can never be missing them.
        vision_absent_from_model = reference_expects_vision(export_reference) and not hasattr(
            get_model_config(model[0]), "vision_config"
        )

        fp8_writer = None
        restore_save_generator = None
        supplementing_vision = False
        if save_fp8:
            fp8_writer, restore_save_generator = _install_streaming_fp8_writer(
                bridge,
                args.save_hf_fp8_quant_mode,
                args.save_hf_fp8_block_size,
            )
        elif vision_absent_from_model:
            # elif: the reference tower is BF16, so under FP8 it would be neither
            # quantized nor listed in modules_to_not_convert, and a loader would
            # decode it as FP8.
            restore_save_generator = _install_vision_supplement(bridge, export_reference)
            supplementing_vision = restore_save_generator is not None

        # Relax only for a group that really will end up absent.
        allow_missing_vision_keys = vision_absent_from_model and not supplementing_vision
        omit_ple = getattr(args, "disable_qwen_ple", False)
        strict = not (allow_missing_mtp_keys or allow_missing_vision_keys)
        if omit_ple:
            # Bridge builds output shards from the reference index. Exclude only PLE
            # so strict validation still covers every other tensor in a mixed shard.
            source = bridge.hf_pretrained.state.source
            save_generator = source.save_generator
            ple_keys = tuple(key for key in source.get_all_keys() if ".ple." in key)

            def save_without_ple(*args, ignored_source_keys=None, **kwargs):
                return save_generator(*args, ignored_source_keys=(*(ignored_source_keys or ()), *ple_keys), **kwargs)

            source.save_generator = save_without_ple

        restore_draft_supplement = None
        try:
            hf_config = getattr(getattr(bridge, "hf_pretrained", None), "config", None)
            if getattr(hf_config, "model_type", None) == "glm5_next" and args.loss_type == "sft":
                from relax.models.glm53_flash import supplement_draft_weights

                restore_draft_supplement = supplement_draft_weights(
                    bridge, bf16_export_reference_loader(bridge) if save_fp8 else bf16_reference
                )
            with patch_megatron_model(model):
                bridge.save_hf_pretrained(
                    model,
                    path=path,
                    strict=strict,
                    **({"weight_dtype": torch.bfloat16} if cast_weights_to_bf16 else {}),
                )
        finally:
            if omit_ple:
                source.save_generator = save_generator
            if restore_draft_supplement is not None:
                restore_draft_supplement()
            if restore_save_generator is not None:
                restore_save_generator()

        # A non-strict save can leave "ghost" index entries: keys Bridge listed but wrote
        # to no shard (seen for mtp.*, not for vision -- but this is a no-op when there is
        # nothing to fix, so gate on both relaxations). Rebuilds the index from what was
        # written and supplements MTP from the base so the checkpoint stays deployable.
        # Vision is not supplemented here -- it goes in through the generator above, or
        # not at all. Bridge writes on WORLD rank 0, so reconcile there. FP8 has its own
        # streaming index and is skipped.
        is_export_writer = (
            not torch.distributed.is_initialized()
            or torch.distributed.get_rank(group=torch.distributed.group.WORLD) == 0
        )
        if not strict and is_export_writer and not save_fp8:
            reconcile_hf_export_index(
                str(path),
                reference_hf_dir=export_reference,
                supplement_mtp=allow_missing_mtp_keys,
                bf16_reference_weight=bf16_reference,
            )

        if bf16_artifacts and is_export_writer:
            write_bf16_export_config(path / "config.json")

        if save_fp8 and is_export_writer and fp8_writer is not None:
            _apply_fp8_quantization_config(
                str(path / "config.json"),
                args.save_hf_fp8_quant_mode,
                args.save_hf_fp8_block_size,
                fp8_writer.result.modules_to_not_convert,
            )

        if omit_ple and is_export_writer:
            config_path = path / "config.json"
            config = json.loads(config_path.read_text())
            config.get("text_config", config).update(ple_layer_ids=[], number_of_conv_states=1)
            config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")

        if is_lora_enabled(args):
            _save_lora_to_checkpoint(model, str(path), args, bridge=bridge)
        if should_log:
            logger.info(f"Successfully saved HuggingFace model to {path}")

        if is_export_writer:
            _invoke_save_hf_post_hook(args, path, rollout_id, is_lora=is_lora_enabled(args), force_sync=force_sync)
    except Exception as e:
        if should_log:
            logger.error(f"Failed to save HuggingFace format: {e}")
        raise


def initialize_model_and_optimizer(
    args: Namespace, role: str = "actor", *, initial_weights: "InitialWeights | None" = None
) -> tuple[list[DDP], MegatronOptimizer, OptimizerParamScheduler, int]:
    """Initialize model(s), optimizer, scheduler, and load from checkpoint.

    Args:
        args (Namespace): Runtime arguments.
        role (str): Logical role of the model (e.g., "actor", "critic").
        initial_weights: Optional job snapshot for independent training trials.

    Returns:
        tuple[list[DDP], MegatronOptimizer, OptimizerParamScheduler, int]:
            DDP-wrapped model chunks, optimizer, scheduler, and iteration index.
    """
    if torch.version.hip:
        import megatron.core.dist_checkpointing.strategies.filesystem_async as filesystem_async_module

        from relax.utils.rocm_checkpoint_writer import ROCmFileSystemWriterAsync

        filesystem_async_module.FileSystemWriterAsync = ROCmFileSystemWriterAsync
        logger.info("[ROCm] Applied FileSystemWriterAsync patch for HIP compatibility")

    trial = getattr(args, "_sft_trial", None)
    timings = trial.timings if trial else None
    started = time.monotonic()
    restore = initial_weights is not None and initial_weights.restore
    model, optimizer, opt_param_scheduler = setup_model_and_optimizer(args, role, initial_weights)
    model[0].role = role
    if timings is not None:
        timings["model_and_optimizer"] = time.monotonic() - started
    value_head_param_ids = ()
    reward_head_param_ids = ()
    classification_head_param_ids = ()
    if role == "critic":
        value_head_param_ids = validate_critic_value_head_registration(model, optimizer)
    if role == "actor" and args.task_type == "seq_cls":
        classification_head_param_ids = validate_sequence_classification_head_registration(model, optimizer, args)
    if role == "actor" and is_rm_mode(args):
        reward_head_param_ids = validate_reward_model_head_registration(model, optimizer)
    if not restore:
        clear_memory()
    started = time.monotonic()
    if restore:
        iteration = 0
    else:
        iteration, _ = load_checkpoint(
            model,
            optimizer,
            opt_param_scheduler,
            checkpointing_context={},
            skip_load_to_model_and_opt=False,
        )
        if initial_weights is not None:
            initial_weights.transfer(model, timings)
    if timings is not None:
        timings["load_weights"] = time.monotonic() - started
    if (
        optimizer is not None
        and getattr(args, "fp8_param_gather", False)
        and getattr(args, "reuse_grad_buf_for_mxfp8_param_ag", False)
    ):
        # Native checkpoints serialize dequantized model tensors. Recreate both
        # MXFP8 layouts from restored FP32 masters before the first forward.
        _sync_loaded_mxfp8_params(optimizer)
    if role == "critic":
        release_critic_lm_heads(model)
        loaded_value_head_param_ids = validate_critic_value_head_registration(model, optimizer)
        assert loaded_value_head_param_ids == value_head_param_ids, (
            "critic value head parameter identities changed during checkpoint loading"
        )
        install_critic_value_head_runtime_check(model)
    elif is_rm_mode(args):
        release_critic_lm_heads(model)
        loaded_reward_head_param_ids = validate_reward_model_head_registration(model, optimizer)
        assert loaded_reward_head_param_ids == reward_head_param_ids, (
            "reward-model head parameter identities changed during checkpoint loading"
        )
    if role == "actor" and args.task_type == "seq_cls":
        release_sequence_classification_lm_heads(model)
        loaded_classification_head_param_ids = validate_sequence_classification_head_registration(
            model, optimizer, args
        )
        assert loaded_classification_head_param_ids == classification_head_param_ids, (
            "sequence classification head parameter identities changed during checkpoint loading"
        )
    if optimizer is not None:
        _maybe_offload_optimizer_state_for_forward(args, optimizer)
    if restore:
        # Release build-only GPU allocations before the first training step.
        torch.cuda.empty_cache()
    else:
        clear_memory()

    return model, optimizer, opt_param_scheduler, iteration


def flush_resident_sft_param_sync(model_chunks: Sequence[DDP]) -> None:
    """Publish full parameters before a resident SFT weight reader or
    offload."""
    disable_forward_pre_hook(model_chunks, param_sync=True)
    enable_forward_pre_hook(model_chunks)
    get_model_config(model_chunks[0])._relax_resident_sft_hooks_ready = False


def _patch_gdn_cu_seqlens_validation() -> None:
    """Memoize ``GatedDeltaNet._resolve_cu_seqlens`` to drop redundant D2H
    syncs.

    Upstream re-validates ``cu_seqlens`` inside every GDN layer's forward
    (``gated_delta_net.py``), and each validation costs two device syncs:
    ``cu_seqlens[-1].cpu().item()`` and ``(seq_lengths % cp_size != 0).any()``
    consumed by a Python ``if``. It is called twice per layer (q and kv), so a
    Qwen3.5-style model with 30 GDN layers pays ~120 syncs per microbatch
    forward -- doubled again when ``--recompute-modules gdn`` replays the
    forward during backward.

    The validated invariant is identical across layers and constant for a
    microbatch, so one check per ``(cu_seqlens tensor, total_seq_len, cp_size)``
    suffices. Relax builds ``cu_seqlens`` fresh per microbatch and passes the
    *same* tensor object as both ``cu_seqlens_q`` and ``cu_seqlens_kv``
    (``data.py``), so a single-entry cache collapses all calls in a microbatch
    to one real validation and turns over naturally on the next microbatch.

    Correctness rests on the cache holding a strong reference and comparing
    with ``is`` and checking the tensor version: in-place changes require
    revalidation. Inference tensors without version counters bypass the cache.
    Idempotent; monkey-patch only, so
    it degrades to a no-op on Megatron builds without this helper.
    """
    try:
        from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    except ImportError:
        return

    if getattr(GatedDeltaNet, "_relax_cu_seqlens_memoized", False):
        return

    _orig_resolve = getattr(GatedDeltaNet, "_resolve_cu_seqlens", None)
    if _orig_resolve is None:
        return

    # Single entry: (cu_seqlens tensor, total_seq_len, cp_size) of the last validation.
    last: dict[str, Any] = {}

    def _memoized_resolve(self, cu_seqlens_padded, cu_seqlens_actual, total_seq_len, name, cp_size: int = 1):
        cu_seqlens = cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens_actual
        try:
            version = cu_seqlens._version
        except (AttributeError, RuntimeError):
            return _orig_resolve(self, cu_seqlens_padded, cu_seqlens_actual, total_seq_len, name, cp_size=cp_size)
        prev = last.get("key")
        if prev is not None and prev[0] is cu_seqlens and prev[1:] == (total_seq_len, cp_size, version):
            return last["resolved"]
        resolved = _orig_resolve(self, cu_seqlens_padded, cu_seqlens_actual, total_seq_len, name, cp_size=cp_size)
        last["key"] = (cu_seqlens, total_seq_len, cp_size, version)
        last["resolved"] = resolved
        return resolved

    GatedDeltaNet._resolve_cu_seqlens = _memoized_resolve
    GatedDeltaNet._relax_cu_seqlens_memoized = True
