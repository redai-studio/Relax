# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Parse ``--turbo-config`` and validate the fsdp_turbo backend.

Model, optimizer and parallel-plan settings come from this config; Relax
CLI optimizer flags do not override them.

The raw YAML path or inline JSON stays serializable in ``args``; the heavy
``fsdp_turbo`` dependency is imported lazily in the train actor.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from relax.backends.sglang.admin_auth import admin_request_headers, load_turbo_admin_key
from relax.utils.data.greedy_packing import PackingPlan
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig


logger = get_logger(__name__)

_YAML_SUFFIXES = (".yaml", ".yml")
V41_PAD_MULTIPLE = 128


def load_turbo_config(source: str | None) -> FSDPTurboConfig:
    """Load a YAML path or inline JSON object into ``FSDPTurboConfig``."""
    if not source:
        raise ValueError(
            "--train-backend fsdp_turbo requires --turbo-config pointing to a FSDPTurbo YAML file, "
            "e.g. configs/turbo_config/qwen3_8_flash_next.yaml."
        )

    from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, _dict_to_dataclass, load_config_from_yaml

    is_path = source.endswith(_YAML_SUFFIXES) or os.path.exists(source)
    if is_path:
        if not os.path.isfile(source):
            raise FileNotFoundError(f"--turbo-config path not found: {source}")
        import yaml

        with open(source, "r", encoding="utf-8") as file:
            payload = yaml.safe_load(file) or {}
        config = load_config_from_yaml(source)
        logger.info(f"Loaded FSDPTurbo config from YAML: {source}")
    else:
        try:
            payload: Any = json.loads(source)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--turbo-config is neither a YAML path nor valid inline JSON: {source[:200]!r}") from exc
        if not isinstance(payload, dict):
            raise ValueError("--turbo-config inline JSON must be an object at the root.")
        config = _dict_to_dataclass(FSDPTurboConfig, payload)
        logger.info("Loaded FSDPTurbo config from inline JSON.")

    model_payload = payload.get("model") or {}
    optimizer_payload = payload.get("optimizer") or {}
    if "warmup_steps" in optimizer_payload:
        warmup_steps = optimizer_payload["warmup_steps"]
        if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, (int, float)) or warmup_steps < 0:
            raise ValueError("optimizer.warmup_steps must be a nonnegative number")
        config.optimizer.warmup_steps = warmup_steps
    from .performance_config import PerformanceConfig

    config.relax_performance = PerformanceConfig.from_dict(payload.get("relax_performance"))
    # The inline JSON loader drops model-specific fields outside ModelConfig.
    for key in ("ple_layer_ids", "long_sequence_chunking_plan", "enable_shared_expert_overlap"):
        if key in model_payload:
            setattr(config.model, key, model_payload[key])
    for _flag in (
        "mtp_detach_embedding",
        "mtp_detach_backbone",
        "mtp_detach_lm_head",
        "npu_fused_attention",
        "use_fused_clipped_swiglu",
    ):
        # The inline-JSON path (and ModelConfig versions without these fields)
        # drops unknown keys; preserve these Relax-side switches on both paths.
        if _flag in model_payload and model_payload[_flag] is not None:
            setattr(config.model, _flag, bool(model_payload[_flag]))
    for _key in ("dsa_implementation", "indexer_implementation"):
        if _key in model_payload and model_payload[_key] is not None:
            setattr(config.model, _key, str(model_payload[_key]))
    return config


def read_turbo_payload(source: str) -> dict:
    """Read Relax scheduling options without importing the training backend."""
    if source.endswith(_YAML_SUFFIXES) or os.path.exists(source):
        import yaml

        with open(source, encoding="utf-8") as file:
            payload = yaml.safe_load(file)
    else:
        payload = json.loads(source)
    if not isinstance(payload, dict):
        raise ValueError("Turbo config must be a mapping")
    return payload


def turbo_packing_options(args) -> tuple[PackingPlan | None, int | None]:
    """Read the same opt-in recipe in the producer, controller and workers."""
    if getattr(args, "sft_packing_strategy", None) != "greedy_fill":
        return None, None
    payload = read_turbo_payload(args.turbo_config)
    plan = PackingPlan(args.greedy_fill_packing_window)
    perf = payload.get("relax_performance") or {}
    if perf.get("sft_greedy_packing") or perf.get("sft_length_sorted_rounds"):
        raise ValueError("greedy_fill conflicts with legacy Turbo packing strategies")
    if (payload.get("relax_performance") or {}).get("use_packing") is not True:
        raise ValueError("greedy_fill requires relax_performance.use_packing")
    if int((payload.get("distributed") or {}).get("tensor_parallel_size") or 1) != 1:
        raise ValueError("greedy_fill requires TP1")
    if (getattr(args, "max_tokens_per_gpu", None) or 0) <= 0:
        raise ValueError("greedy_fill requires a positive max_tokens_per_gpu")
    # SFT model builders validate their loss heads. In particular, GLM supports
    # packed CP1 without the Qwen chunk-loss projection.
    if args.loss_type != "sft" and not (payload.get("memory") or {}).get("chunk_loss"):
        raise ValueError("greedy_fill RL requires chunk loss")
    rounds = None
    if args.loss_type == "sft":
        if any(getattr(args, key, None) == "epoch" for key in ("save_interval", "eval_interval")):
            raise ValueError("greedy_fill requires step-based evaluation and checkpoints")
        dp = get_turbo_dp_size(args)
        if not args.global_batch_size or args.global_batch_size % dp or not args.calculate_per_token_loss:
            raise ValueError("greedy_fill SFT requires GBS divisible by DP and per-token loss")
        rounds = args.global_batch_size // dp
        if getattr(args, "custom_dataset_class_path", None) or getattr(args, "num_epoch", None) is not None:
            raise ValueError(
                "greedy_fill SFT requires the streaming dataset and explicit --num-rollout, not --num-epoch"
            )
    elif any(getattr(args, flag, False) for flag in ("partial_rollout", "use_dynamic_global_batch_size")) or getattr(
        args, "num_steps_per_rollout", None
    ) not in (None, 1):
        raise ValueError("greedy_fill GRPO requires one complete policy rollout per update")
    return plan, rounds


def sft_packing_geometry(args, payload: dict) -> dict[str, int]:
    distributed = payload.get("distributed") or {}
    with open(os.path.join(args.hf_checkpoint, "config.json"), encoding="utf-8") as file:
        hf = json.load(file)
    from .packed_sft import indexer_compress_ratio

    cp = int(distributed.get("ulysses_parallel_size") or 1)
    return dict(
        limit=args.max_tokens_per_gpu,
        cp=cp,
        ratio=indexer_compress_ratio(hf.get("text_config", hf), allow_missing=cp == 1),
        mbs=args.micro_batch_size,
    )


def length_round_sampler(args, algo_key: str, dp_size: int):
    """Return an opt-in sampler, rejecting paths that would bypass its
    ordering."""
    if getattr(args, "train_backend", "megatron") != "fsdp_turbo":
        return None
    from .performance_config import PerformanceConfig

    payload = read_turbo_payload(args.turbo_config)
    options = PerformanceConfig.from_dict(payload.get("relax_performance"))
    # RL train fetches supply their packing geometry to the identity-aware sampler.
    if algo_key != "sft" and options.use_packing:
        return None
    plan, _ = turbo_packing_options(args)
    if not options.uses_global_sft_plan and plan is None:
        return None
    mbs = getattr(args, "micro_batch_size", None)
    if algo_key != "sft" or type(mbs) is not int or mbs <= 0:
        raise ValueError("sft_length_sorted_rounds requires SFT with a positive integer micro_batch_size")
    if getattr(args, "n_samples_per_prompt", 1) != 1:
        raise ValueError("sft_length_sorted_rounds requires n_samples_per_prompt=1")
    for flag in ("sft_async_prepack", "sft_wholepack", "debug_train_only"):
        if getattr(args, flag, False):
            raise ValueError(f"sft_length_sorted_rounds is incompatible with {flag}")
    from relax.engine.sft.runtime import is_i2i_sft

    if is_i2i_sft(args):
        raise ValueError("sft_length_sorted_rounds does not support i2i SFT")
    distributed = payload.get("distributed") or {}
    unit = int(distributed.get("ulysses_parallel_size") or 1) * int(distributed.get("tensor_parallel_size") or 1)
    kv_size = int(distributed.get("kv_allgather_parallel_size") or 1)
    unit *= kv_size
    ep = int(distributed.get("expert_parallel_size") or 1)
    if ep <= 0 or (ep % unit and unit % ep):
        raise ValueError("Length rounds require nested EP and CP*TP domains")
    from relax.utils.data.length_sorted_rounds import LengthSortedRoundSampler

    packing = {}
    if options.use_packing:
        limit = getattr(args, "max_tokens_per_gpu", None)
        if type(limit) is not int or limit <= 0:
            raise ValueError("use_packing with a global SFT plan requires positive max_tokens_per_gpu")
        if int(distributed.get("tensor_parallel_size") or 1) != 1:
            raise ValueError("Document packing currently requires TP1")
        if not getattr(args, "calculate_per_token_loss", False):
            raise ValueError("Packed length rounds require per-token loss")
        geometry = sft_packing_geometry(args, payload)
        packing = dict(
            greedy=options.sft_greedy_packing,
            sort_rounds=options.sft_length_sorted_rounds,
            packing_limit=limit,
            cp_size=geometry["cp"],
            compress_ratio=geometry["ratio"],
            sealed=plan is not None,
        )
    elif kv_size > 1 and args.max_tokens_per_gpu:
        packing = dict(
            token_budget=args.max_tokens_per_gpu * kv_size,
            pad_multiple=V41_PAD_MULTIPLE,
        )
    return LengthSortedRoundSampler(dp_size, args.global_batch_size, max(ep // unit, 1), mbs, **packing)


def get_turbo_dp_size(args) -> int:
    """Return the input-data group size (DP*FSDP/CP) without importing
    ``fsdp_turbo``.

    Megatron tp/pp/cp args do not describe this backend. The controller must
    use the actor's DP size for TQ samplers, or unfetched logical slots can
    deadlock the fetch loop.
    """
    source = args.turbo_config
    if not source:
        return 1
    is_path = source.endswith(_YAML_SUFFIXES) or os.path.exists(source)
    if is_path:
        if not os.path.isfile(source):
            raise FileNotFoundError(f"--turbo-config path not found: {source}")
        import yaml

        with open(source, "r", encoding="utf-8") as file:
            payload = yaml.safe_load(file) or {}
    else:
        payload = json.loads(source)
    distributed = payload.get("distributed") or {}
    if int(distributed.get("kda_p2p_parallel_size") or 1) > 1:
        raise ValueError("fsdp_turbo does not support KDA P2P; keep distributed.kda_p2p_parallel_size=1.")
    replicas = int(distributed.get("data_parallel_size") or 1)
    shards = int(distributed.get("fully_shard_parallel_size") or 1)
    context = int(distributed.get("ulysses_parallel_size") or 1)
    context *= int(distributed.get("kv_allgather_parallel_size") or 1)
    tensor = int(distributed.get("tensor_parallel_size") or 1)
    resource = args.resource or {}
    world_size = int(resource["actor"][1]) if "actor" in resource else replicas * shards * tensor
    if (
        min(replicas, shards, context, tensor) < 1
        or world_size <= 0
        or world_size % (shards * tensor)
        or world_size % (context * tensor)
    ):
        raise ValueError("Turbo actor world size must be divisible by FSDP*TP and CP*TP")
    return world_size // (context * tensor)


def get_turbo_admin_auth(args, server_args: dict[str, Any]) -> dict[str, Any]:
    """Return admin-request kwargs for an fsdp_turbo engine, else ``{}``.

    The Turbo image keeps SGLang's weight-update and generation-control
    endpoints at ``admin_force``, which rejects requests unless the engine was
    started with an admin key. Relax reads the key from the private file named
    by ``FSDPTURBO_ADMIN_KEY_FILE``, starts the engine with it and sends it on
    management requests.
    """
    admin_key = load_turbo_admin_key(args)
    if admin_key is None:
        return {}
    server_args["admin_api_key"] = admin_key
    return {"headers": admin_request_headers(admin_key)}


def get_turbo_sglang_model_override(source: str, model_path: str, existing: str | None = None) -> str:
    """Keep rollout architecture aligned with the training plan in Turbo
    YAML."""
    from transformers import PretrainedConfig

    config = load_turbo_config(source)
    # Read the raw layer types: Transformers normalizes Qwen4's full_attention
    # to indexed_attention, while SGLang's decoder registry uses the former.
    hf_config, _ = PretrainedConfig.get_config_dict(model_path)
    config_key = next((key for key in ("text_config", "language_config") if hf_config.get(key) is not None), None)
    text_config = hf_config[config_key] if config_key else hf_config
    num_layers = config.model.num_hidden_layers
    if num_layers is None:
        num_layers = text_config["num_hidden_layers"]
    if num_layers <= 0 or num_layers > text_config["num_hidden_layers"]:
        raise ValueError(
            f"model.num_hidden_layers={num_layers} must be between 1 and "
            f"the checkpoint layer count ({text_config['num_hidden_layers']})."
        )

    overrides = json.loads(existing or "{}")
    text_overrides = overrides.setdefault(config_key, {}) if config_key else overrides
    text_overrides["num_hidden_layers"] = num_layers
    layer_types = text_config.get("layer_types")
    if layer_types is not None:
        text_overrides["layer_types"] = list(layer_types[:num_layers])

    if hf_config.get("model_type") == "qwen4_exp":
        ple_layer_ids = getattr(config.model, "ple_layer_ids", None)
        text_overrides["ple_layer_ids"] = list(
            ple_layer_ids if ple_layer_ids is not None else text_config["ple_layer_ids"]
        )
        conv_states = text_config.get("number_of_conv_states")
        if ple_layer_ids is not None and not ple_layer_ids:
            conv_states = 1
        if conv_states is not None:
            text_overrides["number_of_conv_states"] = conv_states
        text_overrides["mtp_num_layers"] = int(getattr(config.model, "mtp_num_layers", 0) or 0)

    return json.dumps(overrides)


def validate_turbo_config(
    config: FSDPTurboConfig, allow_cp: bool = False, native_cp: bool = False, *, native_kv_cp: bool = False
) -> None:
    """Reject unsupported FSDPTurbo plans.

    Qwen4 chunk loss requires TP=1. SFT and packed GRPO also support MTP and
    Ulysses CP with internal sequence sharding. DeepSeek V4.1 SFT uses its
    native KV-allgather path with TP=1.
    """
    distributed = config.distributed
    packing = getattr(getattr(config, "relax_performance", None), "use_packing", False)
    if int(getattr(distributed, "kda_p2p_parallel_size", 1) or 1) > 1:
        raise ValueError("fsdp_turbo does not support KDA P2P; keep distributed.kda_p2p_parallel_size=1.")
    if native_kv_cp:
        if packing:
            raise ValueError("Document packing currently supports Qwen4-Exp. Disable use_packing for DeepSeek V4.1.")
        if not allow_cp or any(
            getattr(distributed, field, 1) != 1
            for field in ("tensor_parallel_size", "ulysses_parallel_size", "kcp_parallel_size")
        ):
            raise ValueError("DeepSeek V4.1 requires SFT, TP=1 and only supports KV-allgather CP.")
        kv_cp = distributed.kv_allgather_parallel_size
        if kv_cp < 1 or V41_PAD_MULTIPLE % kv_cp:
            raise ValueError(f"DeepSeek V4.1 KV-allgather CP must divide the padding multiple of {V41_PAD_MULTIPLE}.")
        if getattr(config.model, "mtp_num_layers", 0):
            raise ValueError("DeepSeek V4.1 SFT requires MTP disabled.")
        if getattr(config.model, "indexer_loss_coeff", 0):
            raise ValueError("DeepSeek V4.1 SFT requires model.indexer_loss_coeff=0.")
        if config.model.engram_storage_backend != "host_offload":
            raise ValueError("DeepSeek V4.1 SFT requires model.engram_storage_backend=host_offload.")
        return
    if getattr(config.memory, "chunk_loss", False):
        if not native_cp:
            raise ValueError("Relax chunk loss currently requires Qwen4 Exp.")
        if any(
            int(getattr(distributed, field, 1) or 1) != 1
            for field in (
                "tensor_parallel_size",
                "kcp_parallel_size",
                "kv_allgather_parallel_size",
            )
        ):
            raise ValueError("Relax chunk loss requires TP=1 and supports only Ulysses CP.")
        if not allow_cp and not packing and int(getattr(config.model, "mtp_num_layers", 0) or 0):
            raise ValueError("GRPO chunk loss does not support MTP without packing.")
    if not allow_cp:
        for field in ("data_parallel_size", "tensor_parallel_size"):
            if int(getattr(distributed, field, 1) or 1) != 1:
                raise ValueError(f"fsdp_turbo RL currently requires distributed.{field}=1.")
    if getattr(distributed, "kcp_parallel_size", 1) > 1:
        raise ValueError("fsdp_turbo backend does not support KCP in Relax; keep distributed.kcp_parallel_size=1.")
    # TODO: Support combined CP after aligning data slots, targets/masks, loss
    # reductions and evaluation deduplication with the complete CP group.
    if getattr(distributed, "kv_allgather_parallel_size", 1) > 1:
        raise ValueError("fsdp_turbo backend does not yet support KV-allgather CP; keep it at 1.")
    ulysses_size = int(getattr(distributed, "ulysses_parallel_size", 1) or 1)
    if ulysses_size > 1:
        if not (allow_cp or packing):
            raise ValueError(
                "Ulysses context parallel requires SFT or packed GRPO. "
                "Set distributed.ulysses_parallel_size=1 for unpacked RL runs."
            )
        if not config.module_patches and not native_cp:
            raise ValueError(
                "Ulysses context parallel requires module_patches that shard the fused sequence "
                "across the ulysses group inside the model forward, or a model built from "
                "fsdp_turbo's consolidated modeling (qwen4_exp modeling_qwen4_exp) whose forward "
                "shards natively — Relax feeds whole samples and never splits batches externally."
            )


def validate_sft_kv_cp(kv_cp: int, context_parallel_size: int, *, evaluation: bool = False) -> None:
    """The producer and Actor must agree on the full token budget even at KV CP1."""
    if context_parallel_size != kv_cp:
        raise ValueError("--context-parallel-size must match distributed.kv_allgather_parallel_size")
    if kv_cp > 1 and evaluation:
        raise ValueError("DeepSeek V4.1 KV-allgather CP supports training only. Disable --eval-interval or use CP=1.")


def resolve_sft_sample_limit(args) -> int | None:
    """Resolve the opt-in per-row limit for both sample filtering and data cursor validation."""
    from .performance_config import PerformanceConfig

    payload = read_turbo_payload(args.turbo_config)
    kv_cp = (payload.get("distributed") or {}).get("kv_allgather_parallel_size", 1)
    options = PerformanceConfig.from_dict(payload.get("relax_performance"))
    if kv_cp != 1 or options.sft_limit_to_max_seq_length:
        validate_sft_kv_cp(kv_cp, args.context_parallel_size)
    if not options.sft_limit_to_max_seq_length or args.sft_oversize_strategy != "skip":
        return None
    limit = (payload.get("data") or {}).get("max_seq_length")
    if type(limit) is not int or limit <= 0:
        raise ValueError("sft_limit_to_max_seq_length requires a positive data.max_seq_length")
    # V4.1 pads the full row before KV sharding. Only the budget includes padding.
    budget = args.max_tokens_per_gpu * kv_cp
    if budget < V41_PAD_MULTIPLE:
        raise ValueError(f"--max-tokens-per-gpu * KV CP must fit one padded row of {V41_PAD_MULTIPLE} tokens")
    return min(limit, budget - budget % V41_PAD_MULTIPLE)


def _validate_v41_sft_paths(args) -> None:
    """Check the final paths after CLI and custom YAML overrides have been merged."""
    from relax.utils.model_assets import get_local_model_assets

    from .checkpoint_metadata import validate_sft_save_directory

    _, config = get_local_model_assets(getattr(args, "hf_checkpoint", None))
    if config.get("model_type") != "deepseek_v41":
        return
    if args.save:
        validate_sft_save_directory(args.save, args.load)
    if not (Path(args.hf_checkpoint) / "model.safetensors.index.json").is_file():
        raise ValueError(f"Missing checkpoint index in {args.hf_checkpoint}")
    if isinstance(args.prompt_data, str) and args.prompt_data.endswith((".jsonl", ".parquet", ".yaml", ".yml")):
        data = Path(args.prompt_data)
        if not data.is_dir() and (not data.is_file() or not data.stat().st_size):
            raise ValueError(f"Missing training data: {data}")


def validate_fsdp_turbo_args(args) -> None:
    """Validate Relax args without importing ``fsdp_turbo`` during parsing.

    Only colocated, critic-free/KL-free GRPO and SFT are supported. GRPO can
    offload training shards between phases when FSDP CPU offload is disabled.
    """
    from relax.algorithms import algorithm_needs_critic

    is_sft = args.loss_type == "sft"
    plan, _ = turbo_packing_options(args)
    args.greedy_fill = plan is not None

    problems: list[str] = []
    if getattr(args, "use_routing_replay", False) and not getattr(args, "use_rollout_routing_replay", False):
        problems.append(
            "--use-routing-replay (train-side record/replay) is not implemented for fsdp_turbo; "
            "use --use-rollout-routing-replay to replay the rollout engine's MoE top-k ids"
        )
    if getattr(args, "use_rollout_routing_replay", False):
        from relax.utils.env import Envs

        if not Envs.RELAX_SFT_ROUTER_FP32:
            problems.append(
                "--use-rollout-routing-replay requires RELAX_SFT_ROUTER_FP32=1 "
                "(the replay-aware router implementation lives in router_precision.py)"
            )
    save_interval = args.save_interval
    if isinstance(save_interval, (int, float)) and save_interval <= 0:
        problems.append("--save-interval must be positive")
    max_keep = args.max_actor_ckpt_to_keep
    if max_keep is not None and max_keep < 0:
        problems.append("--max-actor-ckpt-to-keep must be non-negative")
    if is_sft and args.task_type != "causal_lm":
        problems.append("fsdp_turbo SFT only supports --task-type causal_lm")
    if args.loss_type not in ("sft", "policy_loss"):
        problems.append("only --loss-type sft and policy_loss are supported")
    if not args.colocate:
        problems.append("--colocate is required (fsdp_turbo is colocate-only)")
    if args.fully_async:
        problems.append("--fully-async is not supported")
    if args.hybrid:
        problems.append("--hybrid is not supported")
    if args.sft_predict_interval is not None:
        problems.append("--sft-predict-interval is not supported (SFT on fsdp_turbo runs no rollout service)")
    if args.kl_coef != 0:
        problems.append("--kl-coef must be 0 (reference model is not supported)")
    if args.use_kl_loss:
        problems.append("--use-kl-loss is not supported")
    if not is_sft and algorithm_needs_critic(args):
        problems.append("critic-based advantage estimators are not supported; use a GRPO-family estimator")
    if not is_sft:
        if args.rollout_external:
            problems.append("fsdp_turbo RL requires local policy engines; --rollout-external is not supported")
        if int(getattr(args, "sglang_pp_size", 1) or 1) != 1:
            problems.append("fsdp_turbo weight synchronization requires --sglang-pp-size 1")
        if int(getattr(args, "sglang_dp_size", 1) or 1) != 1:
            problems.append("fsdp_turbo weight synchronization requires --sglang-dp-size 1")
        # Engine-level DP/PP stay rejected; attention-DP (--sglang-attn-dp-size)
        # is supported by the sync paths.
        rows = int(args.rollout_batch_size or 0) * int(args.n_samples_per_prompt or 1)
        if rows != int(args.global_batch_size or rows):
            problems.append(
                "fsdp_turbo requires rollout_batch_size * n_samples_per_prompt == global_batch_size "
                "(one optimizer batch per rollout)"
            )
        if args.advantage_estimator != "grpo":
            problems.append("only --advantage-estimator grpo is implemented for fsdp_turbo RL")
        # use_tis is implemented in grpo_microbatch_loss (vanilla TIS plus
        # --custom-tis-function-path); use_rollout_logprobs + use_tis is
        # rejected globally in relax_validate_args.
        for name in ("normalize_advantages", "use_opd", "use_opsm", "custom_pg_loss_reducer_function_path"):
            if getattr(args, name):
                problems.append(f"--{name.replace('_', '-')} is not implemented for fsdp_turbo RL")
        if args.entropy_coef != 0:
            problems.append("--entropy-coef must be 0 (entropy regularization is not implemented)")
        if float(args.rollout_temperature) <= 0:
            problems.append("--rollout-temperature must be positive for RL log-probabilities")
    if not args.turbo_config:
        problems.append("--turbo-config is required (path to a FSDPTurbo YAML, see configs/turbo_config/)")

    if problems:
        raise ValueError("Invalid fsdp_turbo configuration:\n  - " + "\n  - ".join(problems))
    if is_sft:
        args.sft_max_sample_length = resolve_sft_sample_limit(args)
        _validate_v41_sft_paths(args)
