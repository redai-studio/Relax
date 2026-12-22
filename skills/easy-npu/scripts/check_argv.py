# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check a Relax dry-run JSON object, optionally using the target image's
SGLang parser."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def turbo_data_size(source: str | None, actor: int, sft: bool) -> int:
    """Check the sampler layout from get_turbo_dp_size without importing the
    training stack."""
    if not source:
        raise ValueError("fsdp_turbo requires --turbo-config")
    if source.lstrip().startswith("{"):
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
    mesh = config.get("distributed", {})

    def axis(name: str) -> int:
        value = mesh.get(f"{name}_parallel_size", 1)
        if type(value) is not int or value < 1:
            raise ValueError(f"distributed.{name}_parallel_size must be a positive integer")
        return value

    replicas, shards, tp, cp = axis("data"), axis("fully_shard"), axis("tensor"), axis("ulysses")
    if any(axis(name) != 1 for name in ("kda_p2p", "kcp", "kv_allgather")):
        raise ValueError("fsdp_turbo does not support KDA P2P, KCP or KV-allgather CP")
    if not sft and (replicas, tp, cp) != (1, 1, 1):
        raise ValueError("fsdp_turbo RL requires data, tensor and Ulysses parallel sizes of 1")
    if actor % (shards * tp) or actor % (cp * tp):
        raise ValueError(f"actor={actor} must be divisible by Turbo FSDP×TP={shards * tp} and Ulysses×TP={cp * tp}")
    # Turbo builds the expert mesh independently of the dense FSDP mesh.
    expert_group = axis("expert") * axis("expert_fully_shard")
    if actor % expert_group:
        raise ValueError(f"actor={actor} must be divisible by Turbo EP×EFSDP={expert_group}")
    return actor // (cp * tp)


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


def check(argv: list[str], total: int, expected_backend: str | None = None, check_sglang: bool = False) -> list[str]:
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
    if rollout:
        if rollout % size("--rollout-num-gpus-per-engine"):
            raise ValueError("rollout cannot be split into whole engines")
        if option("--sglang-device") != "npu":
            raise ValueError("expected --sglang-device npu for SGLang rollout")
    elif option("--loss-type") != "sft" or "--fully-async" in argv:
        raise ValueError("missing rollout for non-SFT or async task")
    if "--fully-async" in argv:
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
        loss = option("--loss-type", "policy_loss")
        sft = loss == "sft"
        if loss not in ("sft", "policy_loss") or (sft and option("--task-type", "causal_lm") != "causal_lm"):
            raise ValueError("fsdp_turbo supports causal_lm SFT or GRPO")
        if sft and (rollout or option("--sft-predict-interval") is not None):
            raise ValueError("fsdp_turbo SFT does not support rollout or prediction")
        if not sft:
            if option("--advantage-estimator", "grpo") != "grpo" or "--rollout-external" in argv:
                raise ValueError("fsdp_turbo RL requires GRPO with local rollout engines")
            if size("--sglang-pp-size") != 1 or size("--sglang-dp-size") != 1:
                raise ValueError("fsdp_turbo RL requires SGLang PP and DP sizes of 1")
            if option("--rollout-batch-size") is not None and option("--global-batch-size") is not None:
                rows = size("--rollout-batch-size") * size("--n-samples-per-prompt")
                if rows != size("--global-batch-size"):
                    raise ValueError("fsdp_turbo RL requires one global batch per rollout")
        if int(option("--lora-rank") or "0") > 0 or "--use-kl-loss" in argv or float(option("--kl-coef") or "0"):
            raise ValueError("fsdp_turbo does not support LoRA or reference KL")
        if "--dynamic-context-parallel" in argv:
            raise ValueError("set Ulysses in the Turbo SFT config instead of Megatron dynamic CP")
        data_size = turbo_data_size(turbo_config, actor, sft)
        if option("--global-batch-size") is not None and size("--global-batch-size") % data_size:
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

    if backend == "megatron":
        nodes = size("--actor-num-nodes")
        per_node = size("--actor-num-gpus-per-node", 8)
        # Megatron re-derives only its default actor layout from --resource.
        if (nodes, per_node) != (1, 8) and nodes * per_node != actor:
            raise ValueError(f"actor={actor} conflicts with actor layout {nodes} × {per_node}")
        pp = size("--pipeline-model-parallel-size")
        if actor % (tp * pp * cp):
            raise ValueError(f"actor={actor} not divisible by TP×PP×CP={tp * pp * cp}")
        if not dynamic and "--use-dynamic-global-batch-size" not in argv and option("--global-batch-size"):
            dp = actor // (tp * pp * cp)
            micro = size("--micro-batch-size")
            if size("--global-batch-size") % (dp * micro):
                raise ValueError(f"static global batch must be divisible by DP × micro batch ({dp * micro})")
        ep = size("--expert-model-parallel-size")
        etp = size("--expert-tensor-parallel-size", tp)
        if actor % (etp * ep * pp):
            raise ValueError("invalid expert parallel layout")
    if rollout and check_sglang:
        check_sglang_args(argv)
    if data_size is not None:
        print(f"Turbo input data group size: {data_size}")
    print(
        f"Static checks passed: backend={backend}, {used} logical NPUs, actor={actor}, rollout={rollout}, "
        f"shared_rollout={shared}. HBM unverified."
    )
    return argv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("total", type=int)
    parser.add_argument("--expect-backend", choices=["megatron", "fsdp_turbo"])
    parser.add_argument("--check-sglang", action="store_true", help="parse rollout options in the target Relax image")
    args = parser.parse_args()
    try:
        check(json.load(sys.stdin)["argv"], args.total, args.expect_backend, args.check_sglang)
    except (ValueError, TypeError, KeyError, OSError, ImportError) as error:
        parser.error(str(error))
