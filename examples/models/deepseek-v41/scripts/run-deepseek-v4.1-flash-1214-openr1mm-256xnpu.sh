#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# DeepSeek V4.1 Flash 1214, OpenR1MM GRPO, 16 hosts x 8 physical 910Cs (256 logical devices).
# Run once on the Ray head. See configs/turbo_config/deepseek_v41_flash.md.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "$SCRIPT_DIR/../../../.." && pwd)"
cd "$RELAX_ROOT"

FSDP_TURBO_ROOT="${FSDP_TURBO_ROOT:-$HOME/FSDPTurbo}"
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR:?Set MODEL_DIR to the composite BF16 checkpoint directory}}"
: "${DATA_DIR:?Set DATA_DIR to the original stratified-eval128-v1 directory}"
EXP_NAME="${EXP_NAME:-deepseek-v4.1-flash-1214-openr1mm-grpo-256xnpu}"
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX_ROOT/configs/turbo_config/deepseek_v41_flash_grpo.yaml}"
now=$(date +%Y%m%d-%H%M%S)

RESOURCE_ARGS=(
    --resource '{"actor":[1,256],"rollout":[1,256]}'
    --nnodes 16
    --num-gpus-per-node 16
    --num-data-storage-units 16
    --max-staleness 0
    --colocate
)

BACKEND_ARGS=(
    --train-backend fsdp_turbo
    --turbo-config "$TURBO_CONFIG"
    # Native KV CP splits each padded sequence across two training ranks.
    --context-parallel-size 2
    --seq-length 8192
    --data-pad-size-multiplier 128
    --micro-batch-size 1
    --max-tokens-per-gpu 4096
    --log-probs-max-tokens-per-gpu 4096
    --calculate-per-token-loss
    --use-dynamic-batch-size
    --offload-train
    --offload-rollout
    --selective-offload
    --disable-weights-backuper
    --update-weight-buffer-size 1073741824
    --distributed-timeout-minutes 90
    # Only the training workers need CANN's standard operators. SGLang needs its bundled vendor.
    --train-env-vars '{"MIMALLOC_ALLOW_THP":"0","SGL_KERNEL_NPU_SKIP_STANDARD_OPP":"1"}'
    --seed 1234
    --log-interval 1
)

CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
    --trust-remote-code
)
if [[ -n "${LOAD_PATH:-}" ]]; then
    CKPT_ARGS+=(--load "$LOAD_PATH")
fi
if [[ -n "${SAVE_DIR:-}" ]]; then
    CKPT_ARGS+=(
        --save "$SAVE_DIR/$EXP_NAME"
        --save-interval "${SAVE_INTERVAL:-200}"
        --max-actor-ckpt-to-keep 1
    )
fi

FREEZE_ARGS=(
    --freeze-params-name-list
    '^model[.]vision[.]'
    '^model[.]aligner[.]'
    '^model[.]image_'
    '[.]ffn[.]gate[.]'
    '[.]attn[.]indexer[.]'
    '[.]engram[.]embed[.]'
)

ROLLOUT_ARGS=(
    --prompt-data "${DATA_DIR}/train.parquet"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"image"}'
    --apply-chat-template
    --apply-chat-template-kwargs '{"thinking_mode":"thinking","reasoning_effort":"low"}'
    --system-prompt 'Solve the problem and put your final answer inside <answer> </answer> tags.'
    --rollout-shuffle
    --rollout-seed 42
    --custom-rm-path examples.models.deepseek-v41.rewards.openr1mm.reward_func
    --num-rollout "${NUM_STEPS:-200}"
    --rollout-batch-size 64
    --n-samples-per-prompt 8
    --global-batch-size 512
    --num-steps-per-rollout 1
    --num-iters-per-train-update 1
    --rollout-max-prompt-len 2048
    --rollout-max-response-len 6144
    --rollout-max-context-len 8192
    --rollout-temperature 1
    --image-max-token-num 1024
    --balance-data
    --use-rollout-routing-replay
    --get-mismatch-metrics
    --routing-replay-num-layers 40
    --routing-replay-topk 6
)

GRPO_ARGS=(
    --advantage-estimator grpo
    --eps-clip 0.2
    --eps-clip-high 0.28
    --loss-type policy_loss
    --kl-coef 0
    --kl-loss-coef 0
    --entropy-coef 0
)

SGL_ARGS=(
    --sglang-device npu
    --rollout-num-gpus-per-engine 32
    --sglang-ep-size 32
    --sglang-cuda-graph-backend-decode full
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-router-policy round_robin
    --sglang-engram-config '{"placement":"gpu"}'
    --sglang-context-length 8192
    --sglang-attention-backend dsv4
    --sglang-image-processor-backend pil
    # Frozen image parameters are loaded from HF and must survive colocated weight release/resume.
    --sglang-enable-weights-cpu-backup
    --sglang-dist-timeout 1800
    --sglang-watchdog-timeout 3600
)
if [[ -n "${DSPARK_DRAFT_MODEL:-}" ]]; then
    # The vision checkpoint may omit the three frozen draft stages.
    SGL_ARGS+=(
        --sglang-speculative-algorithm DSPARK
        --sglang-speculative-draft-model-path "$DSPARK_DRAFT_MODEL"
        --sglang-speculative-draft-model-quantization unquant
        --sglang-speculative-draft-attention-backend ascend
        --sglang-speculative-draft-kv-cache-dtype bf16
        --sglang-speculative-num-draft-tokens 6
        --sglang-speculative-dspark-block-size 5
        --sglang-attn-dp-size 32
        --sglang-enable-dp-lm-head
        --sglang-moe-a2a-backend deepep
        --sglang-deepep-mode auto
        --sglang-deepep-dispatcher-output-dtype bf16
        --sglang-page-size 128
        --sglang-cuda-graph-max-bs-decode 1
        --sglang-cuda-graph-bs-decode 1
        --sglang-server-concurrency 32
        --sglang-max-running-requests 32
        --sglang-chunked-prefill-size 32768
        --sglang-max-prefill-tokens 32768
        --sglang-mem-fraction-static 0.88
    )
else
    SGL_ARGS+=(
        --sglang-moe-a2a-backend ascend_ops
        --sglang-attn-dp-size 4
        --sglang-cuda-graph-max-bs-decode 16
        --sglang-cuda-graph-bs-decode 8 16
        --sglang-server-concurrency 64
        --sglang-max-running-requests 64
        --sglang-chunked-prefill-size 16384
        --sglang-mem-fraction-static 0.85
    )
fi

EVAL_ARGS=(
    --eval-prompt-data openr1_holdout "${DATA_DIR}/eval.parquet"
    --eval-interval 10
    --n-samples-per-eval-prompt 1
    --eval-temperature 0
)

TRAIN_ARGS=(
    "${RESOURCE_ARGS[@]}"
    "${BACKEND_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${FREEZE_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${SGL_ARGS[@]}"
    "${EVAL_ARGS[@]}"
)
if [[ "${USE_CLEARML:-0}" == 1 ]]; then
    TRAIN_ARGS+=(
        --use-clearml
        --use-metrics-service
        --tb-project-name "${PROJECT_NAME:-Relax/rl/openr1mm}"
        --tb-experiment-name "$EXP_NAME-$now"
    )
else
    TRAIN_ARGS+=(--no-use-metrics-service)
fi
TRAIN_ARGS+=("$@")

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    printf '\n'
    exit 0
fi

: "${GLOO_SOCKET_IFNAME:?Set GLOO_SOCKET_IFNAME to the inter-host interface shared by all hosts}"
export RAY_JOBS_ADDRESS="${RAY_JOBS_ADDRESS:-${RAY_JOB_ADDRESS:?Set RAY_JOB_ADDRESS to the Ray dashboard URL}}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export RELAX="$RELAX_ROOT" FSDP_TURBO_ROOT
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-$GLOO_SOCKET_IFNAME}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-$GLOO_SOCKET_IFNAME}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-900}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-900}"
test -r "$HF_CHECKPOINT/model.safetensors.index.json" || { echo "Missing checkpoint index" >&2; exit 1; }
test -r "$FSDP_TURBO_ROOT/fsdp_turbo/__init__.py" || { echo "Missing FSDPTurbo checkout" >&2; exit 1; }
FSDP_TURBO_ROOT="$(cd -- "$FSDP_TURBO_ROOT" && pwd)"
for split in train eval; do
    test -s "$DATA_DIR/$split.parquet" || { echo "Missing $split.parquet" >&2; exit 1; }
done

# Check final paths, including explicit overrides, before starting Ray.
python3 - "${TRAIN_ARGS[@]}" <<'PY'
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument("--save", type=Path)
parser.add_argument("--load", type=Path)
paths, _ = parser.parse_known_args()
if paths.save and (paths.save / ".metadata").is_file():
    raise SystemExit(f"--save points to a checkpoint step ({paths.save}). Use the experiment root or a new directory.")
if paths.save and paths.save.exists() and any(paths.save.iterdir()):
    if not paths.load or paths.load.resolve() != paths.save.resolve():
        raise SystemExit(
            f"Refusing to reuse non-empty checkpoint directory {paths.save}. "
            "Choose a fresh EXP_NAME or set LOAD_PATH to this directory to resume."
        )
PY

if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    export RELAX_SKIP_CLUSTER_CLEANUP=1
    # Preserve caller overrides across ray-job.sh runtime environment setup.
    export _V41_RUNTIME_ENV_JSON="${RUNTIME_ENV_JSON:-}"
    source "$RELAX_ROOT/scripts/entrypoint/ray-job.sh"
    set +x
fi

RUNTIME_ENV_JSON=$(python3 - "${TRAIN_ARGS[@]}" <<'PY'
import json
import os
import sys
import sysconfig
from pathlib import Path
from uuid import uuid4

runtime = json.loads(os.getenv("RUNTIME_ENV_JSON") or "{}")
overrides = json.loads(os.getenv("_V41_RUNTIME_ENV_JSON") or "{}")
custom_env = overrides.pop("env_vars", {})
runtime.update(overrides)
env = runtime.setdefault("env_vars", {})
rollout_env = {}
for source in (os.environ, env, custom_env):
    for spec in source.get("RELAX_ROLLOUT_EXTRA_ENV_VARS", "").split(","):
        name, _, value = spec.strip().partition("=")
        if name:
            rollout_env[name] = value
# Expandable segments bypass memory saver on 910C. Inference must release weights before training.
rollout_env.update(
    PYTORCH_NPU_ALLOC_CONF="expandable_segments:False",
    SGLANG_SKIP_FREEZE_GC="1",
    SGL_KERNEL_NPU_SKIP_STANDARD_OPP="0",
)
if "--sglang-speculative-dspark-block-size" in sys.argv[1:]:
    rollout_env.update(
        SGLANG_OPT_BF16_FP32_GEMM_ALGO="torch",
        SGLANG_OPT_USE_FUSED_HASH_TOPK="0",
        SGLANG_OPT_USE_TILELANG_MHC_PRE="0",
        SGLANG_OPT_USE_TILELANG_MHC_POST="0",
        SGLANG_OPT_FP8_WO_A_GEMM="0",
        SGLANG_ENABLE_OVERLAP_PLAN_STREAM="1",
        SGLANG_RAGGED_VERIFY_MODE="static",
        SGLANG_DSPARK_NVLINK_VOCAB_GATHER="0",
        DEEP_NORMAL_MODE_USE_INT8_QUANT="0",
        DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ="1",
        DEEPEP_NORMAL_LONG_SEQ_ROUND="16",
        DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS="2048",
        SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK="100",
        DEEPEP_HCCL_BUFFSIZE="2048",
    )
if "--use-shard-p2p-weight-sync" in sys.argv[1:]:
    # Only actors write remote shards. Rollout keeps a single HIXL channel for the receiver.
    rollout_env["RELAX_SHARD_P2P_HIXL_MAX_ACTIVE_CHANNELS"] = "1"
home = Path.home()
paths = [
    os.environ["FSDP_TURBO_ROOT"], os.environ["RELAX"],
    os.environ.get("MEGATRON_BRIDGE_SRC", str(home / "Megatron-Bridge/src")),
    os.environ.get("MINDSPEED", str(home / "MindSpeed")),
    os.environ.get("MEGATRON", str(home / "Megatron-LM")),
    custom_env.pop("PYTHONPATH", ""), env.get("PYTHONPATH", os.getenv("PYTHONPATH", "")),
]
env.update(custom_env)
env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(p for part in paths for p in part.split(os.pathsep) if p))
# ray-job.sh synthesizes CUDA library paths even when the submitter has none.
# In that case inherit the CANN library path already set on each Ray worker.
ray_launcher = os.environ["RELAX_ENTRYPOINT_MODE"] == "ray-job" and "RELAX_REAL_RAY" in os.environ
worker_overrides = custom_env if ray_launcher or "_V41_RUNTIME_ENV_JSON" in os.environ else env
lib_path = worker_overrides.get("LD_LIBRARY_PATH", os.getenv("LD_LIBRARY_PATH"))
if lib_path:
    torch_lib = os.path.join(sysconfig.get_path("platlib"), "torch", "lib")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(filter(None, [*lib_path.split(os.pathsep), torch_lib])))
else:
    env.pop("LD_LIBRARY_PATH", None)
env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
env["RAY_OVERRIDE_JOB_RUNTIME_ENV"] = "1"
# Propagate recipe settings through detached Serve replicas.
workers = {
    "FSDP_TURBO_ROOT": os.environ["FSDP_TURBO_ROOT"],
    # MindSpeed removes a build directory with stale locks. Keep retries on a live Ray cluster isolated.
    "TORCH_EXTENSIONS_DIR": (
        env.get("TORCH_EXTENSIONS_DIR") or os.getenv("TORCH_EXTENSIONS_DIR")
        or str(home / ".cache" / "relax" / "torch_extensions" / uuid4().hex)
    ),
    "RELAX_SFT_ROUTER_FP32": "1",
    "SGLANG_DSV4_FP4_EXPERTS": "0",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "0",
    "SGLANG_HEALTH_CHECK_TIMEOUT": "1200",
    # Keep decode graphs resident. The image can pause weights and KV with
    # the torch allocator hook, but graph pause requires the preload hook.
    "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "false",
    "RELAX_ROLLOUT_EXTRA_ENV_VARS": ",".join(f"{name}={value}" for name, value in rollout_env.items()),
    # Multiple training collectives remain initialized during rollout.
    # Limit the default per-group buffer, preserving the separate MoE budget.
    "HCCL_BUFFSIZE": "32",
    "DEEPEP_HCCL_BUFFSIZE": "512",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "16",
    "RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING": "1",
    # Keep the same contiguous BF16 expert layout for native and direct updates.
    "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "1",
    "FSDPTURBO_SYNC_CPU_SHM": "1",
    "FSDPTURBO_SYNC_DENSE_BUCKET_MB": "256",
}
# Without an explicit file, Relax shares a per-job admin key through Ray.
if key_file := env.get("FSDPTURBO_ADMIN_KEY_FILE", os.getenv("FSDPTURBO_ADMIN_KEY_FILE")):
    workers["FSDPTURBO_ADMIN_KEY_FILE"] = key_file
for key in (
    "GLOO_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "HCCL_NPU_SOCKET_PORT_RANGE",
    "HCCL_CONNECT_TIMEOUT", "HCCL_EXEC_TIMEOUT",
):
    workers[key] = env.get(key, os.environ[key])
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTORCH_NPU_ALLOC_CONF"):
    workers[key] = worker_overrides.get(key, os.environ[key])
env.update(workers)
names = [
    *workers,
    *os.getenv("RELAX_PROPAGATE_ENV_VARS", "").split(","),
    *env.get("RELAX_PROPAGATE_ENV_VARS", "").split(","),
]
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(dict.fromkeys(name.strip() for name in names if name.strip()))
print(json.dumps(runtime))
PY
)

export RUNTIME_ENV_JSON
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/log}"
mkdir -p "$LOG_DIR"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="$RAY_JOBS_ADDRESS" \
    --submission-id "${SUBMISSION_ID:-$EXP_NAME-$now}" \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    ${WORKING_DIR:+--working-dir "$WORKING_DIR"} \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "$LOG_DIR/$EXP_NAME-$now.log"
