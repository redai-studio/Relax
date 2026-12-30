#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# OpenR1 GRPO with low reasoning effort and a frozen vision tower on 16 x 8 H800.
# Four BF16 rollout engines each span four nodes (attention DP4 x TP8, MoE EP32).
# Set MODEL_DIR, DATA_DIR and SAVE_DIR on the Ray head, then use:
# bash scripts/entrypoint/ray-job.sh examples/models/deepseek-v41/scripts/run-deepseek-v4.1-flash-1017-openr1mm-128xh800.sh
set -eo pipefail
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
: "${MODEL_DIR:?Set MODEL_DIR to the parent of the composite BF16 checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to the experiment root}"

HF_CKPT=${HF_CKPT:-${MODEL_DIR}/DeepSeek-V4.1-Flash-1017-bf16-vision}
split_dir="${DATA_DIR}/multimodal-open-r1-8k-verified/splits/stratified-eval128-v1"
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-64}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8}
EXP_NAME="${EXP_NAME:-deepseek-v41-1017-openr1mm-128xh800-bf16-ep32-grpo-gbs512-think-low}"
now=$(date +%Y%m%d-%H%M%S)
RUN_DIR="${SAVE_DIR}/${EXP_NAME}"
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-4096}
SAVE_INTERVAL=${SAVE_INTERVAL:-50}

source "${ROOT}/scripts/models/deepseek-v4.1-flash.sh"
validate_deepseek_v41_1017_base "${HF_CKPT}"

CKPT_ARGS=(
    --hf-checkpoint "${HF_CKPT}"
    --megatron-to-hf-mode bridge
    --trust-remote-code
)
if [[ ${SAVE_INTERVAL} -gt 0 ]]; then
    CKPT_ARGS+=(
        --load "${RUN_DIR}/checkpoints"
        --save "${RUN_DIR}/checkpoints"
        --save-interval "${SAVE_INTERVAL}"
        --max-actor-ckpt-to-keep 2
    )
fi
ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_DATA:-${split_dir}/train.parquet}"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"image"}'
    --apply-chat-template
    --apply-chat-template-kwargs '{"thinking_mode":"thinking","reasoning_effort":"low"}'
    --system-prompt 'Solve the problem and put your final answer inside <answer> </answer> tags.'
    --rollout-shuffle
    --rollout-seed 42
    --custom-rm-path examples.models.deepseek-v41.rewards.openr1mm.reward_func
    --num-rollout 200
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
    --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
    --global-batch-size "$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))"
    --num-steps-per-rollout 1
    --num-iters-per-train-update 1
    --rollout-max-prompt-len 2048
    --rollout-max-response-len 6144
    --rollout-max-context-len 8192
    --rollout-temperature 1
    --image-max-token-num 1024
    --balance-data
    --use-rollout-routing-replay
)
PERF_ARGS=(
    --qkv-format thd
    --use-dynamic-batch-size
    --cp-partition-mode contiguous
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 4
    --context-parallel-size 2
    --expert-model-parallel-size 32
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --vision-dp-when-tp
    --allgather-cp
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    --moe-enable-ultraep
    --moe-num-redundant-experts-per-rank 2
    --moe-shared-expert-overlap
    --moe-permute-fusion
    --overlap-grad-reduce
    --overlap-param-gather
    --data-pad-size-multiplier 32
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
    --log-probs-max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
    --calculate-per-token-loss
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --recompute-loss-function
    --bf16
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --transformer-impl transformer_engine
    --attention-backend flash
    --attention-dropout 0
    --hidden-dropout 0
    --offload-train
    --offload-rollout
    --selective-offload
    # UltraEP needs the same EP group after the colocated actor wakes up.
    --keep-train-process-groups
    --train-memory-margin-bytes 1073741824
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

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --adam-eps 1e-8
    --clip-grad 1
    --chunked-optimizer-state-offload
    --optimizer-state-offload-chunk-size-mb 512
    --optimizer-state-offload-fraction 1.0
    --use-precision-aware-optimizer
)
SGL_ARGS=(
    --rollout-num-gpus-per-engine 32
    --sglang-ep-size 32
    --sglang-attn-dp-size 4
    --sglang-router-policy cache_aware
    --sglang-server-concurrency 64
    --sglang-chunked-prefill-size 16384
    --sglang-engram-config '{"placement":"cpu"}'
    --sglang-context-length 8192
    --sglang-attention-backend dsv4
    --sglang-image-processor-backend pil
    # Frozen image parameters are loaded from HF and must survive colocated weight release/resume.
    --sglang-enable-weights-cpu-backup
    --sglang-mem-fraction-static 0.8
    --sglang-watchdog-timeout 3600
)
RESOURCE_ARGS=(
    --resource '{"actor":[1,128],"rollout":[1,128]}'
    --num-gpus-per-node 8
    --num-data-storage-units 16
    --max-staleness 0
    --colocate
)

EVAL_ARGS=(
    --eval-prompt-data openr1_holdout "${EVAL_DATA:-${split_dir}/eval.parquet}"
    --eval-interval 10
    --n-samples-per-eval-prompt 1
    --eval-temperature 0
)

WEIGHT_SYNC_ARGS=(
    --update-weight-buffer-size 1073741824
)

TRACKING_ARGS=(
    --log-interval 1
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME:-Relax/rl/openr1mm}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)

MISC_ARGS=(
    --train-env-vars '{"PYTORCH_ALLOC_CONF":"expandable_segments:True","OMP_NUM_THREADS":"8","MKL_NUM_THREADS":"8"}'
    --disable-weights-backuper
    --seed 1234
)

TRAIN_ARGS=(
    "${RESOURCE_ARGS[@]}"
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${SGL_ARGS[@]}"
    "${EVAL_ARGS[@]}"
    "${WEIGHT_SYNC_ARGS[@]}"
    "${TRACKING_ARGS[@]}"
    "${MISC_ARGS[@]}"
    "$@"
)
if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    printf '\n'
    exit 0
fi
if [[ -z ${RELAX_ENTRYPOINT_MODE:-} ]]; then
    source "${ROOT}/scripts/entrypoint/local.sh"
fi
RUNTIME_ENV_JSON=$(python3 - "${RUN_DIR}/tensorboard" <<'PY'
import json
import os
import sys

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON") or "{}")
env = runtime.setdefault("env_vars", {})
env.update({
    "TENSORBOARD_DIR": sys.argv[1],
    # Engram supports mmap (framework default), preload and mlock (script default).
    "RELAX_DSV41_ENGRAM_TABLE_MODE": os.environ.get(
        "RELAX_DSV41_ENGRAM_TABLE_MODE", env.get("RELAX_DSV41_ENGRAM_TABLE_MODE", "mlock")
    ),
    "NCCL_CUMEM_ENABLE": "1", "NCCL_NVLS_ENABLE": "0",
    # Online updates can deliver the Q and KV projections in separate weight buckets.
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_HEALTH_CHECK_TIMEOUT": "900", "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "MEGATRON_SYNC_SAVE_BOUNDED_STAGING": "1",
})
# Preserve custom passthrough names for detached Serve deployments.
propagate = [
    "SGLANG_OPT_FUSE_WQA_WKV",
    *os.environ.get("RELAX_PROPAGATE_ENV_VARS", "").split(","),
    *env.get("RELAX_PROPAGATE_ENV_VARS", "").split(","),
]
names = dict.fromkeys(key.strip() for key in propagate if key.strip())
if names:
    env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(names)
print(json.dumps(runtime))
PY
)
export RUNTIME_ENV_JSON
mkdir -p "${RUN_DIR}/logs"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOB_ADDRESS:-${RAY_DASHBOARD_ADDRESS:-http://127.0.0.1:8265}}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${RUN_DIR}/logs/submit-${now}.log"
