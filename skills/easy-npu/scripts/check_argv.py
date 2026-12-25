# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check a Relax dry-run JSON object, optionally using the target image's
SGLang parser."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[3]
SENSITIVE_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "PASSWD", "AUTH")


def is_sensitive_env_key(key: str) -> bool:
    upper = key.upper()
    if upper == "TOKENIZERS_PARALLELISM":
        return False
    return upper.startswith("CLEARML_API_") or any(marker in upper for marker in SENSITIVE_ENV_MARKERS)


def parse_moe_layer_freq(raw: str | None, layers: int) -> int:
    """Safely evaluate Megatron's --moe-layer-freq integer stride or list
    expression (e.g. '[0]*1+[1]*46') and return the count of MoE layers."""
    if raw is None:
        return layers
    text = raw.strip()
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid --moe-layer-freq expression: {raw!r}") from exc

    def eval_node(node: ast.AST) -> int | list[int]:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.List):
            items: list[int] = []
            for elt in node.elts:
                val = eval_node(elt)
                if type(val) is not int or val not in (0, 1):
                    raise ValueError(f"--moe-layer-freq list elements must be 0 or 1: {raw!r}")
                items.append(val)
            return items
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult)):
            left = eval_node(node.left)
            right = eval_node(node.right)
            if isinstance(node.op, ast.Add) and isinstance(left, list) and isinstance(right, list):
                return left + right
            if isinstance(node.op, ast.Mult):
                if isinstance(left, list) and type(right) is int and right >= 0:
                    return left * right
                if type(left) is int and left >= 0 and isinstance(right, list):
                    return left * right
        raise ValueError(f"unsupported --moe-layer-freq expression: {raw!r}")

    value = eval_node(tree.body)
    if type(value) is int:
        if value < 1:
            raise ValueError(f"--moe-layer-freq stride must be positive, got {value}")
        return sum(1 for idx in range(layers) if idx % value == 0)
    if isinstance(value, list):
        if len(value) != layers:
            raise ValueError(f"--moe-layer-freq expands to {len(value)} layers, expected --num-layers={layers}")
        return sum(value)
    raise ValueError(f"unsupported --moe-layer-freq expression: {raw!r}")


def turbo_data_size(
    source: str | None, actor: int, sft: bool, option, model_type: str | None, replay: bool = False
) -> int:
    """Check the sampler layout from get_turbo_dp_size without importing the
    training stack."""
    if not source:
        raise ValueError("fsdp_turbo requires --turbo-config")
    is_inline = source.lstrip().startswith("{")
    if is_inline:
        config = json.loads(source)
    else:
        path = Path(source)
        if not path.is_file():
            raise ValueError(f"--turbo-config file not found: {path}")
        try:
            import yaml
        except ImportError as exc:
            raise ValueError("checking a Turbo YAML requires PyYAML from requirements.txt") from exc
        try:
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError("invalid --turbo-config YAML") from exc

    if not isinstance(config, dict) or not isinstance(config.get("distributed", {}), dict):
        raise ValueError("expected a Turbo config object with a distributed mapping")
    if "optimizer" in config and not isinstance(config["optimizer"], dict):
        raise ValueError("Turbo config optimizer section must be a mapping")
    if not is_inline and (not isinstance(config.get("optimizer"), dict) or "lr" not in config["optimizer"]):
        raise ValueError("Turbo YAML must define an optimizer section with lr (CLI --lr is ignored)")
    mesh = config.get("distributed", {})
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from relax.backends.fsdp_turbo.performance_config import PerformanceConfig

    performance = PerformanceConfig.from_dict(config.get("relax_performance"))

    def axis(name: str) -> int:
        value = mesh.get(f"{name}_parallel_size", 1)
        if type(value) is not int or value < 1:
            raise ValueError(f"distributed.{name}_parallel_size must be a positive integer")
        return value

    replicas, shards, tp, cp = axis("data"), axis("fully_shard"), axis("tensor"), axis("ulysses")
    if axis("kda_p2p") != 1 or axis("kcp") != 1:
        raise ValueError("fsdp_turbo does not support KDA P2P or KCP")
    kv_cp = axis("kv_allgather")
    # A mounted checkpoint takes precedence over the offline recipe's model type.
    checkpoint = option("--hf-checkpoint")
    if checkpoint and (path := Path(checkpoint) / "config.json").is_file():
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("expected a JSON object in the checkpoint config.json")
        model_type = metadata.get("model_type")
    if model_type == "deepseek_v41":
        from relax.backends.fsdp_turbo.turbo_config_utils import validate_sft_kv_cp, validate_turbo_config

        model = config.get("model") or {}
        turbo = SimpleNamespace(
            distributed=SimpleNamespace(**{**mesh, "kv_allgather_parallel_size": kv_cp}),
            model=SimpleNamespace(**{"engram_storage_backend": None, **model}),
            relax_performance=performance,
        )
        validate_turbo_config(turbo, single_replica_only=not sft, native_kv_cp=True)
        validate_sft_kv_cp(
            kv_cp,
            int(option("--context-parallel-size", "1")),
            evaluation=bool(option("--eval-interval") and (option("--eval-size") or option("--eval-prompt-data"))),
        )
        cp = kv_cp
    elif kv_cp > 1:
        raise ValueError("KV-allgather CP requires a DeepSeek V4.1 checkpoint or dry-run model_type=deepseek_v41")
    if not sft and (replicas, tp) != (1, 1):
        raise ValueError("fsdp_turbo RL requires data and tensor parallel sizes of 1")
    if not sft and not performance.use_packing and replay and cp != 1:
        raise ValueError(
            "--use-rollout-routing-replay with distributed.ulysses_parallel_size>1 requires use_packing: "
            "only the packed path shards replay rows through the document layout"
        )
    if actor % (shards * tp) or actor % (cp * tp):
        raise ValueError(f"actor={actor} must be divisible by Turbo FSDP×TP={shards * tp} and CP×TP={cp * tp}")
    # Turbo builds the expert mesh independently of the dense FSDP mesh.
    expert_group = axis("expert") * axis("expert_fully_shard")
    if actor % expert_group:
        raise ValueError(f"actor={actor} must be divisible by Turbo EP×EFSDP={expert_group}")
    return actor // (cp * tp)


def validate_turbo_cli_args(
    argv: list[str],
    option,
    size,
    sglang_pp: int,
    sglang_dp: int,
    turbo_config: str | None,
    runtime_env: dict | None = None,
) -> int | None:
    """Reuse Relax's pure-Python validate_fsdp_turbo_args to stay in sync with
    backend validation."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from relax.backends.fsdp_turbo.turbo_config_utils import validate_fsdp_turbo_args

    is_sft = option("--loss-type", "policy_loss") == "sft"
    n_samples = size("--n-samples-per-prompt")
    rollout_bs_raw = option("--rollout-batch-size")
    gbs_raw = option("--global-batch-size")
    num_steps_raw = option("--num-steps-per-rollout")
    rollout_bs = int(rollout_bs_raw) if rollout_bs_raw is not None else None
    gbs = int(gbs_raw) if gbs_raw is not None else None
    num_steps = int(num_steps_raw) if num_steps_raw is not None else None

    # Mirror relax_validate_args: derive rollout_batch_size when omitted, then fold --num-steps-per-rollout.
    if rollout_bs is None and gbs is not None:
        if not is_sft and gbs % n_samples != 0:
            raise ValueError(
                f"--global-batch-size ({gbs}) must be divisible by --n-samples-per-prompt ({n_samples}) "
                "when --rollout-batch-size is omitted"
            )
        rollout_bs = gbs // n_samples
    if num_steps is not None:
        if num_steps < 1:
            raise ValueError(f"--num-steps-per-rollout must be positive, got {num_steps}")
        if rollout_bs is not None:
            derived_gbs = rollout_bs * n_samples // num_steps
            if gbs is not None and gbs != derived_gbs:
                raise ValueError(
                    f"global_batch_size {gbs} is not equal to rollout_batch_size {rollout_bs} * "
                    f"n_samples_per_prompt {n_samples} // num_steps_per_rollout {num_steps}"
                )
            gbs = derived_gbs

    save_interval_raw = option("--save-interval")
    max_keep_raw = option("--max-actor-ckpt-to-keep")
    ns = SimpleNamespace(
        loss_type=option("--loss-type", "policy_loss"),
        task_type=option("--task-type", "causal_lm"),
        colocate="--colocate" in argv,
        fully_async="--fully-async" in argv,
        hybrid="--hybrid" in argv,
        sft_predict_interval=option("--sft-predict-interval"),
        kl_coef=float(option("--kl-coef") or "0"),
        use_kl_loss="--use-kl-loss" in argv,
        rollout_external="--rollout-external" in argv,
        sglang_pp_size=sglang_pp,
        sglang_dp_size=sglang_dp,
        rollout_batch_size=rollout_bs,
        n_samples_per_prompt=n_samples,
        global_batch_size=gbs,
        advantage_estimator=option("--advantage-estimator", "grpo"),
        normalize_advantages="--normalize-advantages" in argv,
        use_opd="--use-opd" in argv,
        use_opsm="--use-opsm" in argv,
        custom_pg_loss_reducer_function_path=option("--custom-pg-loss-reducer-function-path"),
        entropy_coef=float(option("--entropy-coef") or "0"),
        rollout_temperature=float(option("--rollout-temperature") or "1.0"),
        turbo_config=turbo_config,
        context_parallel_size=size("--context-parallel-size"),
        sft_oversize_strategy=option("--sft-oversize-strategy", "keep"),
        max_tokens_per_gpu=int(option("--max-tokens-per-gpu", "0")),
        save_interval=int(save_interval_raw) if save_interval_raw is not None else None,
        max_actor_ckpt_to_keep=int(max_keep_raw) if max_keep_raw is not None else None,
        use_routing_replay="--use-routing-replay" in argv,
        use_rollout_routing_replay="--use-rollout-routing-replay" in argv,
    )

    env_vars = runtime_env.get("env_vars") if isinstance(runtime_env, dict) else None
    if isinstance(env_vars, dict):
        prev_router_fp32 = os.environ.get("RELAX_SFT_ROUTER_FP32")
        try:
            if "RELAX_SFT_ROUTER_FP32" in env_vars:
                os.environ["RELAX_SFT_ROUTER_FP32"] = str(env_vars["RELAX_SFT_ROUTER_FP32"])
            else:
                os.environ.pop("RELAX_SFT_ROUTER_FP32", None)
            validate_fsdp_turbo_args(ns)
        finally:
            if prev_router_fp32 is None:
                os.environ.pop("RELAX_SFT_ROUTER_FP32", None)
            else:
                os.environ["RELAX_SFT_ROUTER_FP32"] = prev_router_fp32
    else:
        validate_fsdp_turbo_args(ns)
    return gbs


def check_sglang_args(argv: list[str]) -> None:
    """Validate exact SGLang flag names and values without starting a
    server."""
    from relax.backends.sglang.arguments import add_sglang_arguments

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_sglang_arguments(parser)
    # This checkpoint option belongs to the Relax training parser.
    parser.add_argument("--sglang-hf-checkpoint")
    _, remaining = parser.parse_known_args(argv)
    unknown = [arg.split("=", 1)[0] for arg in remaining if arg.startswith("--sglang-")]
    if unknown:
        raise ValueError(f"unsupported SGLang options in this image: {', '.join(unknown)}")
    print("Target SGLang parser accepted rollout options.")


def check_runtime_env(runtime_env: object) -> None:
    """Validate optional Ray runtime_env JSON emitted alongside dry-run argv."""
    if not isinstance(runtime_env, dict):
        raise ValueError("runtime_env must be a JSON object")
    env_vars = runtime_env.get("env_vars")
    if env_vars is None:
        return
    if not isinstance(env_vars, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env_vars.items()
    ):
        raise ValueError("runtime_env.env_vars must map string keys to string values")
    for key, value in env_vars.items():
        if is_sensitive_env_key(key) and value and value != "***":
            raise ValueError(f"sensitive key {key} must be redacted in dry-run runtime_env")
    print(f"Runtime env JSON checks passed ({len(env_vars)} env vars).")


def estimate_megatron_hbm(
    argv: list[str],
    option,
    size,
    alias_size,
    actor: int,
    rollout: int,
    tp: int,
    pp: int,
    cp: int,
    ep: int,
    etp: int,
    sglang_pp: int,
    sglang_dp: int,
    device_hbm_gib: float,
) -> str | None:
    """Estimate per-die resident HBM lower bound directly from Megatron model
    args."""
    if option("--num-layers") is None or option("--hidden-size") is None:
        return None
    layers = size("--num-layers")
    hidden = size("--hidden-size")
    if option("--pipeline-model-parallel-layout") is None:
        first_pp = (
            size("--decoder-first-pipeline-num-layers")
            if option("--decoder-first-pipeline-num-layers") is not None
            else 0
        )
        last_pp = (
            size("--decoder-last-pipeline-num-layers")
            if option("--decoder-last-pipeline-num-layers") is not None
            else 0
        )
        middle_stages = pp - (1 if first_pp else 0) - (1 if last_pp else 0)
        middle_layers = layers - first_pp - last_pp
        if middle_stages < 0 or middle_layers < 0:
            raise ValueError(
                f"invalid pipeline layer split: layers={layers}, first={first_pp}, last={last_pp}, PP={pp}"
            )
        if (middle_stages == 0 and middle_layers != 0) or (middle_stages > 0 and middle_layers % middle_stages):
            raise ValueError(
                f"remaining layers ({middle_layers}) must be divisible by remaining PP stages ({middle_stages})"
            )
    if option("--num-attention-heads") is not None and size("--num-attention-heads") % tp:
        raise ValueError(f"--num-attention-heads must be divisible by TP={tp}")

    heads = size("--num-attention-heads", 0) if option("--num-attention-heads") is not None else 0
    kv_groups = size("--num-query-groups", heads) if option("--num-query-groups") is not None else heads
    default_head_dim = hidden // heads if heads else 0
    head_dim = size("--kv-channels", default_head_dim) if option("--kv-channels") is not None else default_head_dim
    ffn = size("--ffn-hidden-size", hidden * 4) if option("--ffn-hidden-size") is not None else hidden * 4
    swiglu_mul = 3 if "--swiglu" in argv else 2
    if option("--padded-vocab-size") is not None:
        vocab = size("--padded-vocab-size", 0)
    elif option("--vocab-size") is not None:
        vocab = size("--vocab-size", 0)
    else:
        vocab = 0
    embed_mul = 2 if "--untie-embeddings-and-output-weights" in argv else 1
    embed_params = embed_mul * vocab * hidden

    q_dim = heads * head_dim if heads and head_dim else hidden
    kv_dim = kv_groups * head_dim if kv_groups and head_dim else hidden
    q_mul = 2 if "--attention-output-gate" in argv else 1
    attn_per_layer = hidden * q_dim * q_mul + 2 * hidden * kv_dim + q_dim * hidden

    num_experts = size("--num-experts", 0) if option("--num-experts") is not None else 0
    if num_experts:
        if num_experts % ep:
            raise ValueError(f"--num-experts={num_experts} must be divisible by EP={ep}")
        moe_ffn = size("--moe-ffn-hidden-size", ffn) if option("--moe-ffn-hidden-size") is not None else ffn
        shared_ffn = (
            size("--moe-shared-expert-intermediate-size", 0)
            if option("--moe-shared-expert-intermediate-size") is not None
            else 0
        )
        moe_layers = parse_moe_layer_freq(option("--moe-layer-freq"), layers)
        dense_ffn_layers = max(layers - moe_layers, 0)
        layer_dense_params = layers * attn_per_layer + dense_ffn_layers * swiglu_mul * hidden * ffn
        layer_dense_params += moe_layers * swiglu_mul * hidden * shared_ffn
        moe_params = moe_layers * num_experts * swiglu_mul * hidden * moe_ffn
    else:
        layer_dense_params = layers * (attn_per_layer + swiglu_mul * hidden * ffn)
        moe_params = 0

    weight_bytes = 4 if "--fp32" in argv else 2
    grad_bytes = 4 if "--accumulate-allreduce-grads-in-fp32" in argv else weight_bytes
    dp = actor // (tp * pp * cp)
    edp = actor // (etp * ep * pp)
    # Mirror _set_default_megatron_args: Adam enables DistributedOptimizer by default.
    opt_name = (option("--optimizer", "adam") or "adam").lower()
    use_dist_opt = "--no-use-distributed-optimizer" not in argv and opt_name != "sgd"
    if use_dist_opt:
        dense_opt_bytes = 12.0 / (dp * cp)
        moe_opt_bytes = 12.0 / edp
    else:
        dense_opt_bytes = 12.0
        moe_opt_bytes = 12.0
    offload_enabled = "--optimizer-cpu-offload" in argv
    offload_frac = 1.0
    if offload_enabled:
        offload_raw = option("--optimizer-offload-fraction")
        offload_frac = float(offload_raw) if offload_raw is not None else 1.0
        if not (0.0 <= offload_frac <= 1.0):
            raise ValueError(f"--optimizer-offload-fraction must be in [0.0, 1.0], got {offload_frac}")
        device_opt_scale = 1.0 - offload_frac
        dense_opt_bytes *= device_opt_scale
        moe_opt_bytes *= device_opt_scale

    partial_freeze = (
        any(
            flag in argv
            for flag in (
                "--freeze-params-name-list",
                "--only-train-params-name-list",
                "--freeze-vision-model",
                "--freeze-vision-projection",
                "--freeze-language-model",
                "--mtp-only-training",
            )
        )
        or int(option("--lora-rank") or "0") > 0
    )

    gib = float(1 << 30)
    usable_gib = max(device_hbm_gib - 3.0, 1.0)
    total_params_b = (embed_params + layer_dense_params + moe_params) / 1e9
    # Embeddings/LM head live on stage 0 (and stage PP-1 if untied) rather than across all PP stages.
    dense_per_die = (layer_dense_params / (tp * pp)) + (embed_params / (tp * min(pp, embed_mul)))
    moe_per_die = moe_params / (etp * ep * pp) if moe_params else 0.0
    weights_only_gib = (dense_per_die + moe_per_die) * (weight_bytes / gib)
    if partial_freeze:
        train_resident_gib = weights_only_gib
        if train_resident_gib > usable_gib:
            raise ValueError(
                f"estimated resident model weights {train_resident_gib:.1f} GiB/die (params={total_params_b:.1f}B) "
                f"exceed usable {usable_gib:.1f} GiB on a {device_hbm_gib:.0f} GiB die; increase TP/PP/EP/dies"
            )
    else:
        train_dense_gib = dense_per_die * (weight_bytes + grad_bytes + dense_opt_bytes) / gib
        train_moe_gib = moe_per_die * (weight_bytes + grad_bytes + moe_opt_bytes) / gib
        train_resident_gib = train_dense_gib + train_moe_gib
        if train_resident_gib > usable_gib:
            raise ValueError(
                f"estimated resident training HBM {train_resident_gib:.1f} GiB/die "
                f"(dense={train_dense_gib:.1f}, moe={train_moe_gib:.1f}, params={total_params_b:.1f}B) "
                f"exceeds usable {usable_gib:.1f} GiB on a {device_hbm_gib:.0f} GiB die; "
                "enable --optimizer-cpu-offload or increase TP/PP/EP/dies"
            )

    rollout_note = ""
    if rollout:
        engine_dies = size("--rollout-num-gpus-per-engine")
        static_frac = float(option("--sglang-mem-fraction-static") or "0.8")
        static_pool_gib = device_hbm_gib * static_frac
        sglang_tp = engine_dies // sglang_pp
        sglang_attn_dp = size("--sglang-attn-dp-size") if option("--sglang-attn-dp-size") is not None else 1
        sglang_ep = alias_size("--sglang-ep-size", "--sglang-expert-parallel-size")
        dense_tp = max(sglang_tp // max(sglang_dp * sglang_attn_dp, 1), 1)
        rollout_dense_per_die = (layer_dense_params / (dense_tp * sglang_pp)) + (
            embed_params / (dense_tp * min(sglang_pp, embed_mul))
        )
        moe_divisor = (sglang_tp // sglang_dp if sglang_ep == 1 and sglang_dp > 1 else sglang_tp) * sglang_pp
        rollout_moe_per_die = moe_params / max(moe_divisor, 1) if moe_params else 0.0
        rollout_weight_gib = (rollout_dense_per_die + rollout_moe_per_die) * weight_bytes / gib
        quant = (option("--sglang-quantization") or "").strip().lower()
        quantized_rollout = bool(quant) and quant not in ("none", "bf16", "bfloat16", "fp16", "float16")
        if rollout_weight_gib > static_pool_gib:
            if quantized_rollout:
                print(
                    f"Warning: unquantized rollout weights estimate {rollout_weight_gib:.1f} GiB/die exceeds "
                    f"SGLang static pool {static_pool_gib:.1f} GiB, but --sglang-quantization={quant} is set; "
                    "verify quantized rollout HBM on target hardware.",
                    file=sys.stderr,
                )
            else:
                raise ValueError(
                    f"estimated rollout weights {rollout_weight_gib:.1f} GiB/die exceed SGLang static pool "
                    f"{static_pool_gib:.1f} GiB ({static_frac:.2f} × {device_hbm_gib:.0f} GiB); "
                    "increase --rollout-num-gpus-per-engine"
                )
        quant_suffix = f", quant={quant}" if quantized_rollout else ""
        rollout_note = (
            f", rollout_weights={rollout_weight_gib:.1f} GiB/die (static_pool={static_pool_gib:.1f} GiB{quant_suffix})"
        )

    if train_resident_gib > usable_gib * 0.75:
        print(
            f"Warning: resident training HBM {train_resident_gib:.1f} GiB/die leaves tight headroom for activations "
            f"on a {device_hbm_gib:.0f} GiB die; verify first-step HBM carefully.",
            file=sys.stderr,
        )
    if partial_freeze:
        return (
            f"Estimated resident weights lower bound ({device_hbm_gib:.0f} GiB/die): "
            f"weights_only={train_resident_gib:.1f} GiB/die (params={total_params_b:.1f}B; "
            f"parameter freezing/LoRA active, trainable grad/opt HBM unverified){rollout_note}."
        )
    offload_label = "off" if not offload_enabled else ("on" if offload_frac == 1.0 else f"on({offload_frac:g})")
    return (
        f"Estimated resident HBM lower bound ({device_hbm_gib:.0f} GiB/die): "
        f"train={train_resident_gib:.1f} GiB/die (params={total_params_b:.1f}B, "
        f"offload={offload_label}, "
        f"dist_opt={'on' if use_dist_opt else 'off'}){rollout_note}."
    )


def check(
    argv: list[str],
    total: int,
    expected_backend: str | None = None,
    check_sglang: bool = False,
    device_hbm_gib: float = 64.0,
    runtime_env: dict | None = None,
    model_type: str | None = None,
) -> list[str]:
    """Validate a dry run and return the flags for the optional target image
    parser."""
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
        raise ValueError("expected a string array in argv")
    if argv[:3] in (["python3", "-m", "relax.entrypoints.train"], ["python", "-m", "relax.entrypoints.train"]):
        argv = argv[3:]
    if not argv or not argv[0].startswith("--"):
        raise ValueError("expected training flags or python3 -m relax.entrypoints.train followed by flags")
    if "--help" in argv or "-h" in argv:
        raise ValueError("help is not a training configuration")

    def option(key: str, default: str | None = None) -> str | None:
        values = []
        for i, arg in enumerate(argv):
            if arg == key:
                if i + 1 == len(argv) or argv[i + 1].startswith("--"):
                    raise ValueError(f"missing value for {key}")
                values.append(argv[i + 1])
            elif arg.startswith(key + "="):
                values.append(arg.split("=", 1)[1])
        if len(values) > 1:
            raise ValueError(f"duplicate {key}")
        return values[0] if values else default

    def size(key: str, default: int | None = 1) -> int:
        raw = option(key)
        value = int(raw) if raw is not None else default
        if value is None:
            raise ValueError(f"missing required {key}")
        if value < 1:
            raise ValueError(f"{key} must be positive")
        return value

    def alias_size(primary: str, legacy: str, default: int = 1) -> int:
        primary_raw = option(primary)
        legacy_raw = option(legacy)
        if primary_raw is not None and legacy_raw is not None and int(primary_raw) != int(legacy_raw):
            raise ValueError(f"conflicting {primary}={primary_raw} and {legacy}={legacy_raw}")
        raw = primary_raw if primary_raw is not None else legacy_raw
        value = int(raw) if raw is not None else default
        if value < 1:
            raise ValueError(f"{primary} must be positive")
        return value

    backend = option("--train-backend", "megatron")
    if expected_backend is not None and backend != expected_backend:
        raise ValueError(f"expected --train-backend {expected_backend}, got {backend}")
    if backend not in ("megatron", "fsdp", "fsdp_turbo"):
        raise ValueError(f"unknown --train-backend {backend}")
    turbo_config = option("--turbo-config")
    if backend != "fsdp_turbo" and turbo_config is not None:
        raise ValueError("--turbo-config requires --train-backend fsdp_turbo")
    if backend == "fsdp_turbo" and ("--colocate" not in argv or "--fully-async" in argv or "--hybrid" in argv):
        raise ValueError("fsdp_turbo requires --colocate without --fully-async or --hybrid")

    roles = json.loads(option("--resource") or "{}")
    if not isinstance(roles, dict) or "actor" not in roles:
        raise ValueError("expected --resource with actor")
    cards = {}
    for role, pair in roles.items():
        if not (
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(n) is int for n in pair)
            and pair[0] == 1
            and pair[1] >= 0
        ):
            raise ValueError(f"invalid resource for {role}")
        cards[role] = pair[1]

    actor = cards["actor"]
    rollout = cards.get("rollout", 0)
    shared = "--colocate" in argv and rollout > 0
    if shared and ("--fully-async" in argv or rollout != actor):
        raise ValueError("expected equal colocated actor/rollout without fully-async")
    used = sum(cards.values()) - (rollout if shared else 0)
    if not actor or used != total:
        raise ValueError(f"actor={actor}, allocated={used}, target={total}")
    if option("--loss-type") == "sft" and "sft" not in cards:
        raise ValueError('SFT requires a producer in --resource, e.g. "sft": [1, 0]')
    if any(arg == "--use-shard-p2p-weight-sync" or arg.startswith("--shard-p2p-") for arg in argv):
        print(
            "Warning: Shard P2P weight sync on Ascend 910C requires a compatible Relax build/backend; "
            "verify your target image supports NPU Shard P2P or remove Shard P2P flags to fall back to native sync.",
            file=sys.stderr,
        )
    if option("--moe-flex-dispatcher-backend") is not None:
        raise ValueError(
            "Ascend NPU does not support GPU DeepEP/flex dispatcher backends; remove --moe-flex-dispatcher-backend"
        )
    if option("--moe-token-dispatcher-type") == "flex":
        raise ValueError("Ascend NPU does not support --moe-token-dispatcher-type flex; use alltoall")
    if option("--nnodes") is not None:
        cluster_nodes = size("--nnodes")
        cluster_per_node = size("--num-gpus-per-node", 8)
        if cluster_nodes * cluster_per_node != total:
            raise ValueError(
                f"cluster layout --nnodes={cluster_nodes} × --num-gpus-per-node={cluster_per_node} "
                f"conflicts with target={total}"
            )

    sglang_pp = alias_size("--sglang-pp-size", "--sglang-pipeline-parallel-size")
    sglang_dp = alias_size("--sglang-dp-size", "--sglang-data-parallel-size")
    if rollout:
        engine_dies = size("--rollout-num-gpus-per-engine")
        if rollout % engine_dies:
            raise ValueError("rollout cannot be split into whole engines")
        if engine_dies % sglang_pp:
            raise ValueError(
                f"--rollout-num-gpus-per-engine ({engine_dies}) must be divisible by SGLang PP ({sglang_pp})"
            )
        if option("--sglang-device") != "npu":
            raise ValueError("expected --sglang-device npu for SGLang rollout")
        if option("--sglang-attention-backend") != "ascend":
            raise ValueError("expected --sglang-attention-backend ascend for NPU SGLang rollout")
    elif option("--loss-type") != "sft" or "--fully-async" in argv:
        raise ValueError("missing rollout for non-SFT or async task")
    if "--fully-async" in argv:
        if "--hybrid" not in argv and option("--loss-type") != "sft" and "advantages" not in cards:
            raise ValueError('fully-async RL requires an advantages producer in --resource, e.g. "advantages": [1, 0]')
        if ("--use-kl-loss" in argv or float(option("--kl-coef") or "0")) and not cards.get("reference"):
            raise ValueError("async KL requires a reference worker in --resource")
        if option("--global-batch-size") is not None:
            batch = size("--global-batch-size")
            samples = size("--n-samples-per-prompt")
            if batch < size("--num-iters-per-train-update") * samples:
                raise ValueError("async transfer batch would contain zero prompt groups")
            if option("--rollout-batch-size") is not None:
                prompts = size("--rollout-batch-size")
                if size("--over-sampling-batch-size", prompts) < prompts:
                    raise ValueError("over-sampling batch must cover the rollout batch")
                if prompts * samples != batch and "--true-on-policy-mode" not in argv and not cards.get("actor_fwd"):
                    raise ValueError("async training needs actor_fwd when one rollout differs from one global batch")

    data_size = None
    if backend == "fsdp_turbo":
        sft = option("--loss-type", "policy_loss") == "sft"
        if sft and rollout:
            raise ValueError("fsdp_turbo SFT does not support rollout or prediction")
        if int(option("--lora-rank") or "0") > 0:
            raise ValueError("fsdp_turbo does not support LoRA or reference KL")
        if "--dynamic-context-parallel" in argv:
            raise ValueError("set Ulysses in the Turbo SFT config instead of Megatron dynamic CP")
        data_size = turbo_data_size(
            turbo_config, actor, sft, option, model_type, replay="--use-rollout-routing-replay" in argv
        )
        effective_gbs = validate_turbo_cli_args(
            argv, option, size, sglang_pp, sglang_dp, turbo_config, runtime_env=runtime_env
        )
        if effective_gbs is not None and effective_gbs % data_size:
            raise ValueError(f"--global-batch-size must be divisible by Turbo data group size {data_size}")
        optimizer_flags = ("--lr", "--min-lr", "--weight-decay", "--adam-beta1", "--adam-beta2", "--clip-grad")
        ignored = [flag for flag in optimizer_flags if option(flag) is not None]
        if ignored:
            print(
                f"Warning: Turbo uses optimizer settings from --turbo-config, not {', '.join(ignored)}",
                file=sys.stderr,
            )

    dynamic = "--use-dynamic-batch-size" in argv
    dynamic_cp = "--dynamic-context-parallel" in argv
    tp = size("--tensor-model-parallel-size")
    cp = size("--context-parallel-size")
    if option("--qkv-format") == "bshd" and (backend != "megatron" or dynamic):
        raise ValueError("BSHD requires Megatron with static batching")
    if dynamic_cp and not dynamic:
        raise ValueError("--dynamic-context-parallel requires --use-dynamic-batch-size")
    if dynamic:
        # Mirror relax_validate_args. A token budget does not measure free device memory.
        tokens = size("--max-tokens-per-gpu", None)
        log_tokens = size("--log-probs-max-tokens-per-gpu", tokens)
        alignment = tp * size("--data-pad-size-multiplier", 128)
        for flag, budget in (("--max-tokens-per-gpu", tokens), ("--log-probs-max-tokens-per-gpu", log_tokens)):
            if budget % alignment:
                raise ValueError(f"{flag}={budget} must be divisible by TP × padding multiplier ({alignment})")
        if dynamic_cp:
            # Megatron derives the maximum CP group from the longest sequence.
            context = size("--rollout-max-context-len", None)
            cp = 1 << ((context - 1) // tokens).bit_length()
        elif option("--rollout-max-context-len") is not None:
            context = size("--rollout-max-context-len")
            if tokens * cp < context:
                raise ValueError(f"token budget × CP ({tokens * cp}) cannot fit --rollout-max-context-len={context}")
    elif backend == "fsdp_turbo" and option("--loss-type") == "sft":
        size("--max-tokens-per-gpu", None)
    elif backend == "megatron" and option("--loss-type") == "sft":
        # Mirror relax_validate_args: Megatron SFT without dynamic batching only permits static BSHD.
        max_tokens_raw = option("--max-tokens-per-gpu")
        static_bshd_sft = (
            option("--qkv-format") == "bshd"
            and size("--micro-batch-size") == 1
            and max_tokens_raw is not None
            and int(max_tokens_raw) > 0
            and option("--sft-oversize-strategy") == "skip"
        )
        if not static_bshd_sft:
            raise ValueError(
                "--loss-type sft requires --use-dynamic-batch-size (with --max-tokens-per-gpu); "
                "static BSHD SFT instead requires --qkv-format bshd --micro-batch-size 1, "
                "a positive --max-tokens-per-gpu and --sft-oversize-strategy skip"
            )
        pad_mul = size("--data-pad-size-multiplier", 128)
        alignment = tp * pad_mul
        if "--allgather-cp" in argv:
            alignment *= 2 * cp
        elif cp > 1:
            alignment = math.lcm(alignment, 2 * cp)
        if int(max_tokens_raw) * cp % alignment:
            raise ValueError(
                f"static BSHD SFT requires --max-tokens-per-gpu ({max_tokens_raw}) × CP ({cp}) "
                f"to be divisible by {alignment}"
            )

    if backend == "megatron":
        nodes = size("--actor-num-nodes")
        per_node = size("--actor-num-gpus-per-node", 8)
        if (nodes, per_node) == (1, 8):
            # Mirror _derive_cluster_args_from_resource when actor layout uses default (1, 8).
            num_per_node = size("--num-gpus-per-node", 8)
            derived_per_node = min(num_per_node, actor)
            derived_nodes = max(1, actor // derived_per_node)
            if derived_nodes * derived_per_node != actor:
                raise ValueError(
                    f"default Megatron actor layout derives {derived_nodes} × {derived_per_node} != actor={actor}; "
                    "pass --actor-num-nodes and --actor-num-gpus-per-node explicitly"
                )
        elif nodes * per_node != actor:
            raise ValueError(f"actor={actor} conflicts with actor layout {nodes} × {per_node}")
        pp = size("--pipeline-model-parallel-size")
        if actor % (tp * pp * cp):
            raise ValueError(f"actor={actor} not divisible by TP×PP×CP={tp * pp * cp}")
        dp = actor // (tp * pp * cp)
        if not dynamic and "--use-dynamic-global-batch-size" not in argv and option("--global-batch-size"):
            micro = size("--micro-batch-size")
            if size("--global-batch-size") % (dp * micro):
                raise ValueError(f"static global batch must be divisible by DP × micro batch ({dp * micro})")
        if "--fully-async" in argv and dynamic and "--hybrid" not in argv and option("--loss-type") != "sft":
            # Mirror build_rollout_minibatch_plan in relax/backends/megatron/data.py.
            n_samples = size("--n-samples-per-prompt")
            gbs = size("--global-batch-size") if option("--global-batch-size") is not None else None
            rollout_bs = (
                size("--rollout-batch-size")
                if option("--rollout-batch-size") is not None
                else (gbs // n_samples if gbs is not None else None)
            )
            num_steps = size("--num-steps-per-rollout") if option("--num-steps-per-rollout") is not None else None
            if rollout_bs is not None and (num_steps is not None or gbs is not None):
                total_samples = rollout_bs * n_samples
                if num_steps is None:
                    if total_samples % gbs:
                        raise ValueError(
                            "fully-async dynamic batching requires rollout_batch_size * n_samples_per_prompt "
                            f"({total_samples}) to be divisible by global_batch_size ({gbs})"
                        )
                    num_rollout_minis = total_samples // gbs
                else:
                    num_rollout_minis = num_steps
                if rollout_bs % num_rollout_minis:
                    raise ValueError(
                        f"rollout_batch_size ({rollout_bs}) must be divisible by num_rollout_minis "
                        f"({num_rollout_minis})"
                    )
                mini_global_samples = (rollout_bs // num_rollout_minis) * n_samples
                if mini_global_samples % dp:
                    raise ValueError(
                        f"mini_rollout_batch_size * n_samples_per_prompt ({mini_global_samples}) "
                        f"must be divisible by DP ({dp})"
                    )
                if gbs is not None and gbs != mini_global_samples:
                    raise ValueError(f"global_batch_size ({gbs}) must match rollout mini size ({mini_global_samples})")
        ep = size("--expert-model-parallel-size")
        etp = size("--expert-tensor-parallel-size", tp)
        if actor % (etp * ep * pp):
            raise ValueError("invalid expert parallel layout")
        hbm_summary = estimate_megatron_hbm(
            argv, option, size, alias_size, actor, rollout, tp, pp, cp, ep, etp, sglang_pp, sglang_dp, device_hbm_gib
        )
        if hbm_summary:
            print(hbm_summary)
    if rollout and check_sglang:
        check_sglang_args(argv)
    if data_size is not None:
        print(f"Turbo input data group size: {data_size}")
    print(
        f"Static checks passed: backend={backend}, {used} logical NPUs, actor={actor}, rollout={rollout}, "
        f"shared_rollout={shared}. HBM unverified."
    )
    return argv


def check_payload(
    payload: object, total: int, expected_backend: str | None, check_sglang: bool, device_hbm_gib: float = 64.0
) -> list[str]:
    """Apply the same dry-run contract in the offline and target-image checks."""
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object on stdin")
    if "runtime_env" in payload:
        check_runtime_env(payload["runtime_env"])
    return check(
        payload["argv"],
        total,
        expected_backend,
        check_sglang,
        device_hbm_gib,
        runtime_env=payload.get("runtime_env"),
        model_type=payload.get("model_type"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("total", type=int)
    parser.add_argument("--expect-backend", choices=["megatron", "fsdp_turbo"])
    parser.add_argument("--check-sglang", action="store_true", help="parse rollout options in the target Relax image")
    parser.add_argument(
        "--device-hbm-gib",
        type=float,
        default=64.0,
        help="per logical NPU (die) HBM capacity in GiB for resident memory feasibility checks (default: 64 for 910C)",
    )
    args = parser.parse_args()
    try:
        check_payload(json.load(sys.stdin), args.total, args.expect_backend, args.check_sglang, args.device_hbm_gib)
    except (ValueError, TypeError, KeyError, OSError, ImportError) as error:
        parser.error(str(error))
