# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Describe the Turbo configuration in the context of the initialized Relax
actor."""

from __future__ import annotations

import inspect
import json
from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING, Any

from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from .actor import FSDPTurboTrainRayActor


logger = get_logger(__name__)


def _config_fields(value: Any) -> dict[str, Any]:
    declared = {field.name: getattr(value, field.name) for field in fields(value)}
    return {**declared, **vars(value)}


def _json_value(value: Any) -> Any:
    if is_dataclass(value):
        return _config_fields(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    return str(value)


def log_runtime_config(actor: FSDPTurboTrainRayActor, scheduler_steps: int, warmup_steps: float) -> None:
    """Log every backend field after checkpoint restore, with the source of
    each reported value."""
    import torch
    from fsdp_turbo.training.clip_grads import clip_grad_norm

    from .checkpoint_publication import checkpoint_saving_enabled

    args = actor.args
    config = actor.turbo.config
    state = actor.parallel_state
    model = getattr(actor.turbo.model, "config", None)
    if model is None:
        # The native V4.1 adapter stores the effective depth in ModelArgs.
        model = actor.turbo.model.model_args
    text_model = getattr(model, "text_config", model)
    optimizer = actor.optimizer
    scheduler = actor.lr_scheduler
    live: dict[str, tuple[Any, str]] = {}

    def record(path: str, value: Any, source: str) -> None:
        live[path] = (value, source)

    axes = {
        "data_parallel_size": "dp",
        "fully_shard_parallel_size": "fsdp",
        "tensor_parallel_size": "tp",
        "expert_data_parallel_size": "edp",
        "expert_fully_shard_parallel_size": "efsdp",
        "expert_parallel_size": "ep",
        "ulysses_parallel_size": "ulysses",
        "vocab_data_parallel_size": "vdp",
        "vocab_parallel_size": "vp",
        "vocab_fully_shard_parallel_size": "vfsdp",
        "kv_allgather_parallel_size": "kvallgather",
    }
    for field, axis in axes.items():
        record(f"distributed.{field}", state.get_group_size(axis), f"mesh.{axis}")
    for axis in ("cp", "data"):
        record(f"runtime.{axis}", state.get_group_size(axis), f"mesh.{axis}")
    mesh_summary = " ".join(f"{axis}={state.get_group_size(axis)}" for axis in (*axes.values(), "cp", "data"))
    logger.info(f"[fsdp_turbo] runtime mesh: world_size={state.world_size} {mesh_summary}")
    record("runtime.world_size", state.world_size, "mesh")
    record("runtime.global_batch_size", args.global_batch_size, "Relax.global_batch_size")
    if getattr(actor, "_packing_plan", None) is not None:
        record("runtime.packing_window", actor._packing_plan.window_docs, "Relax.greedy_fill_packing_window")
        record("runtime.packing_rounds", actor._update_rounds, "GBS / DP")

    for path, name in {
        "model.model_name_or_path": "hf_checkpoint",
        "checkpoint.output_dir": "save",
        "checkpoint.resume_from_checkpoint": "load",
        "checkpoint.save_steps": "save_interval",
        "run.max_steps": "num_rollout",
        "run.num_train_epochs": "num_epoch",
    }.items():
        record(path, getattr(args, name), f"Relax.{name}")
    record("model.tokenizer_name_or_path", actor.tokenizer.name_or_path, "actor.tokenizer.name_or_path")
    for field in (
        "num_hidden_layers",
        "ple_layer_ids",
        "mtp_num_layers",
        "mtp_detach_embedding",
        "mtp_detach_backbone",
        "mtp_detach_lm_head",
    ):
        if hasattr(text_model, field):
            record(f"model.{field}", getattr(text_model, field), f"model.text_config.{field}")
    if not hasattr(text_model, "num_hidden_layers") and hasattr(text_model, "n_layers"):
        record("model.num_hidden_layers", text_model.n_layers, "model.model_args.n_layers")
    if hasattr(text_model, "enable_shared_expert_overlap"):
        record("model.enable_shared_expert_overlap", text_model.enable_shared_expert_overlap, "model.model_args")
    if hasattr(text_model, "_attn_implementation"):
        record("model.attn_implementation", text_model._attn_implementation, "text model attention registry key")
    if any(getattr(cfg, "model_type", None) == "qwen4_exp" for cfg in (model, text_model)):
        from .model_utils import load_qwen4_exp_weights_sharded

        record("model.load_pretrained_weights", True, "Relax Qwen4 sharded HF loader")
        strict = inspect.signature(load_qwen4_exp_weights_sharded).parameters["strict"].default
        record("model.pretrained_strict", strict, "Relax Qwen4 sharded HF loader default")
        record("model.skip_weight_load", False, "Relax Qwen4 sharded HF loader")
        record("relax_performance.skip_gdn_recompute", text_model.skip_gdn_recompute, "model.text_config")
        record("memory.chunk_loss", text_model.enable_chunk_loss, "model.text_config.enable_chunk_loss")
        record("memory.chunk_loss_size", text_model.sft_chunk_rows, "model.text_config.sft_chunk_rows")
        if hasattr(text_model, "mm_merge_chunk_tokens"):
            record("memory.mm_merge_chunk_tokens", text_model.mm_merge_chunk_tokens, "model.text_config")
        else:
            record("memory.mm_merge_chunk_tokens", None, "not installed on the Qwen model config")
    for path, enabled in (
        ("distributed.tp_plan", state.get_group_size("tp") > 1),
        ("memory.chunk_batch_plan", config.memory.chunk_batch),
        ("memory.recompute_plan", config.memory.recompute),
        ("memory.swap_activation_plan", config.memory.swap_activation),
    ):
        if not enabled:
            record(path, None, "feature disabled")
    record("run.deterministic", torch.are_deterministic_algorithms_enabled(), "torch deterministic algorithms")
    record("run.gradient_accumulation_steps", None, "dynamic; see train/gradient_accumulation_steps for each step")
    record("run.logging_steps", 1, "Relax actor step metrics")
    if args.manual_gc:
        record("run.manual_gc_interval", args.manual_gc_interval, "Relax.manual_gc_interval")
    else:
        record(
            "run.manual_gc_interval",
            config.run.manual_gc_interval,
            "Python GC interval in training steps",
        )
    if actor._turbo_memory_snapshot.window_suppressed:
        record("run.memory_snapshot", None, "Turbo window suppressed by --record-memory-history on this rank")
    else:
        record("run.memory_snapshot", config.run.memory_snapshot, "Turbo tracker driven by complete Relax train steps")
    record(
        "runtime.memory_snapshot_step_unit",
        "zero-based rollout_id",
        "one step includes all microbatches, optimizer, checkpoint save and weight sync",
    )
    record("checkpoint.strict", None, "Relax checkpoint loader selects its restore policy")
    save_optim = checkpoint_saving_enabled(args) and not args.no_save_optim
    record("checkpoint.save_optim", save_optim, "Relax checkpoint schedule and --no-save-optim")
    # Both DCP and legacy loaders fail before this log if requested optimizer state is missing.
    record(
        "checkpoint.load_optim", args.load is not None and not args.no_load_optim, "Relax --load and --no-load-optim"
    )

    if args.loss_type == "sft":
        for path, name in {
            "run.seed": "seed",
            "data.dataset_path": "prompt_data",
            "data.batch_size": "micro_batch_size",
            "data.max_seq_length": "seq_length",
            "data.conversation_column": "input_key",
        }.items():
            record(path, getattr(args, name), f"Relax SFT.{name}")
        record("runtime.max_tokens_per_gpu", args.max_tokens_per_gpu, "Relax SFT packing budget")
        record("runtime.rollout_max_context_len", args.rollout_max_context_len, "Relax SFT context limit")
        record("runtime.sft_prefetch_num_workers", args.sft_prefetch_num_workers, "Relax SFT prefetch worker setting")
        record("runtime.multimodal_keys", args.multimodal_keys, "Relax SFT input")
        if getattr(config.distributed.ep_plan, "dispatcher", None) == "moonep":
            record("runtime.moonep_static_batch_size", config.data.batch_size, "Turbo MoonEP shape input")
            record("runtime.moonep_static_max_seq_length", config.data.max_seq_length, "Turbo MoonEP shape input")

    record("optimizer.optimizer_type", type(optimizer).__name__, "actor.optimizer")
    record("optimizer.lr_scheduler_type", type(scheduler).__name__ if scheduler else None, "actor.lr_scheduler")
    record("runtime.scheduler_steps", scheduler_steps, "actor scheduler construction")
    record("runtime.scheduler_warmup_steps", warmup_steps, "actor scheduler construction")
    record("runtime.scheduler_base_lr", config.optimizer.lr, "base learning rate used to construct optimizer")
    keep = inspect.signature(clip_grad_norm).parameters.get("keep_on_device")
    record("optimizer.clip_grad_keep_on_device", keep.default if keep is not None else None, "clip_grad_norm default")
    record(
        "optimizer.prefetch_states_at_backward",
        config.optimizer.prefetch_states_at_backward if actor._prefetch_module else None,
        f"Relax backward hook: {actor._prefetch_module}",
    )
    for field, attr in {
        "mem_fraction_static": "mem_fraction_static",
        "state_keys": "state_keys",
        "param_prefetch": "param_prefetch",
        "swap_chunk_numel": "chunk_numel",
        "resident_states_ratio": "resident_states_ratio",
        "swap_prefetch_budget_ratio": "_prefetch_budget_ratio",
        "swap_prefetch_batches": "_prefetch_batches",
    }.items():
        record(f"optimizer.{field}", getattr(optimizer, attr, None), f"actor.optimizer.{attr}")
    if hasattr(optimizer, "_backend"):
        backend = optimizer._backend
        record(
            "optimizer.backend", type(backend).__name__ if backend is not None else "local", "actor.optimizer._backend"
        )
    group_fields = {
        "optimizer.lr": "lr",
        "optimizer.weight_decay": "weight_decay",
        "optimizer.adam_epsilon": "eps",
        "optimizer.adam_beta1": "betas",
        "optimizer.adam_beta2": "betas",
        "relax_performance.adamw_fused": "fused",
        "relax_performance.adamw_foreach": "foreach",
    }
    for path, key in group_fields.items():
        values = [group.get(key) for group in optimizer.param_groups]
        if key == "betas":
            index = 0 if path == "optimizer.adam_beta1" else 1
            values = [betas[index] if betas is not None else None for betas in values]
        record(path, values[0] if len(values) == 1 else values, f"optimizer.param_groups.{key} after restore")

    def emit(path: str, value: Any, source: str, **metadata: Any) -> None:
        payload = {"value": value, "source": source, **metadata}
        logger.info(f"[fsdp_turbo] config.{path}={json.dumps(payload, default=_json_value, ensure_ascii=False)}")

    # Walk the instance, including Relax extensions and future Turbo fields.
    # Plan dictionaries can contain module patterns with dots; preserve their keys verbatim.
    for section, settings in _config_fields(config).items():
        if not is_dataclass(settings):
            emit(section, settings, "initialized Turbo config")
            continue
        for key, value in _config_fields(settings).items():
            path = f"{section}.{key}"
            if path in live:
                effective, source = live.pop(path)
            elif section in ("data", "checkpoint", "run", "model") and path not in (
                "run.profile",
                "model.torch_dtype",
                "model.mtp_loss_scaling_factor",
            ):
                effective, source = None, "no observed actor value; configured input preserved"
            else:
                effective, source = value, "initialized backend setting"
            if source == "initialized backend setting":
                emit(path, effective, source)
            else:
                emit(path, effective, source, configured=value)
    for path, (value, source) in live.items():
        emit(path, value, source)
