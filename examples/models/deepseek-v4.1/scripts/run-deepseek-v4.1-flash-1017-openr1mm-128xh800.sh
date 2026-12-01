#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Full-model OpenR1 GRPO with a frozen vision tower on 16 x 8 H800.
# Four BF16 rollout engines each span four nodes (attention DP4 x TP8, MoE EP32).
# Set MODEL_DIR, DATA_DIR and SAVE_DIR on the Ray head, then use:
# bash scripts/entrypoint/ray-job.sh examples/models/deepseek-v4.1/scripts/run-deepseek-v4.1-flash-1017-openr1mm-128xh800.sh
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
: "${MODEL_DIR:?Set MODEL_DIR to the parent of the composite BF16 checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to the experiment root}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

HF_CKPT=${HF_CKPT:-${MODEL_DIR}/DeepSeek-V4.1-Flash-1017-bf16-vision}
split_dir="${DATA_DIR}/multimodal-open-r1-8k-verified/splits/stratified-eval128-v1"
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-64}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8}
EXP_NAME=${EXP_NAME:-deepseek-v41-1017-openr1mm-128xh800-bf16-ep32-grpo-gbs512}
RUN_DIR="${SAVE_DIR}/${EXP_NAME}"
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-1024}
SAVE_INTERVAL=${SAVE_INTERVAL:-100}

python3 - "${HF_CKPT}/config.json" <<'CHECKPOINT'
import json
import sys

with open(sys.argv[1]) as source:
    cfg = json.load(source)
text = cfg.get("text_config") or {}
model = {**text, **cfg}
if (
    cfg.get("model_type") != "deepseek_v41"
    or not cfg.get("vision_config")
    or (model.get("dtype") or model.get("torch_dtype")) != "bfloat16"
    or cfg.get("quantization_config")
    or text.get("quantization_config")
    or text.get("num_hidden_layers") != 40
):
    raise SystemExit("Expected the 40-layer 1017 composite BF16 checkpoint with its vision tower")
CHECKPOINT
source "${ROOT}/scripts/models/deepseek-v4.1-flash.sh"

CKPT_ARGS=(
    --hf-checkpoint "${HF_CKPT}"
    --megatron-to-hf-mode bridge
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
    --apply-chat-template-kwargs '{"thinking_mode":"thinking"}'
    --system-prompt 'Solve the problem and put your final answer inside <answer> </answer> tags.'
    --rollout-shuffle
    --rollout-seed 42
    --rm-type openr1mm
    --num-rollout "${NUM_ROLLOUT:-200}"
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
    --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
    --global-batch-size "$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))"
    --num-steps-per-rollout 1
    --num-iters-per-train-update 1
    --rollout-max-prompt-len 2048
    --rollout-max-response-len "${RESPONSE_LEN:-2048}"
    --rollout-max-context-len 4096
    --rollout-temperature 1
    --image-max-token-num 1024
    --balance-data
    --use-rollout-routing-replay
)
ACTOR_ARGS=(
    --qkv-format thd
    --use-dynamic-batch-size
    --cp-partition-mode contiguous
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 4
    --context-parallel-size 4
    --expert-model-parallel-size 32
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --allgather-cp
    --moe-token-dispatcher-type alltoall
    --micro-batch-size 1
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
    --advantage-estimator grpo
    --eps-clip 0.2
    --eps-clip-high 0.28
    --loss-type policy_loss
    --kl-coef 0
    --kl-loss-coef 0
    --entropy-coef 0
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --adam-eps 1e-8
    --clip-grad 1
    --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
    --no-pin-cpu-grads
    --no-pin-cpu-params
    --empty-unused-memory-level 1
)
SGL_ARGS=(
    --rollout-num-gpus-per-engine 32
    --sglang-ep-size 32
    --sglang-dp-size 4
    --sglang-enable-dp-attention
    --sglang-server-concurrency 64
    --sglang-chunked-prefill-size 16384
    --sglang-external-model-package relax.backends.sglang.deepseekv41
    --sglang-engram-config '{"placement":"cpu"}'
    --sglang-context-length 4096
    --sglang-attention-backend dsv4
    --sglang-image-processor-backend pil
    # Frozen image parameters are loaded from HF and must survive colocated weight release/resume.
    --sglang-enable-weights-cpu-backup
    --sglang-mem-fraction-static 0.8
    --sglang-watchdog-timeout 3600
)
TRAIN_ARGS=(
    --resource '{"actor":[1,128],"rollout":[1,128]}'
    --num-gpus-per-node 8
    --num-data-storage-units 16
    --max-staleness 0
    --colocate
    --offload-train
    --offload-rollout
    --selective-offload
    --train-env-vars '{"PYTORCH_ALLOC_CONF":"expandable_segments:True"}'
    --disable-weights-backuper
    --optimizer-offload-fraction 1.0
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${ACTOR_ARGS[@]}"
    "${SGL_ARGS[@]}"
    --seed 1234
    --trust-remote-code
    --log-interval 1
    --update-weight-buffer-size 1073741824
    --train-memory-margin-bytes 1073741824
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME:-Relax/rl/openr1mm}"
    --tb-experiment-name "${EXP_NAME}-$(date +%Y%m%d-%H%M%S)"
    --eval-prompt-data openr1_holdout "${EVAL_DATA:-${split_dir}/eval.parquet}"
    --eval-interval 10
    --n-samples-per-eval-prompt 1
    --eval-temperature 0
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
import shutil
import sys
from pathlib import Path

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON") or "{}")
env = runtime.setdefault("env_vars", {})
env.update({
    "TENSORBOARD_DIR": sys.argv[1],
    "CUDA_DEVICE_MAX_CONNECTIONS": "1", "NCCL_CUMEM_ENABLE": "1", "NCCL_NVLS_ENABLE": "0",
    "SGLANG_DSV4_FP4_EXPERTS": "0", "SGLANG_OPT_FP8_WO_A_GEMM": "0",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "0", "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_DISABLE_MULTIMEM_AG": "1", "SGLANG_DG_CACHE_DIR_PER_PROCESS": "1",
    "SGLANG_HEALTH_CHECK_TIMEOUT": "900", "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "MEGATRON_SYNC_SAVE_BOUNDED_STAGING": "1",
})
# Preserve custom passthrough names for detached Serve deployments.
propagate = [
    *os.environ.get("RELAX_PROPAGATE_ENV_VARS", "").split(","),
    *env.get("RELAX_PROPAGATE_ENV_VARS", "").split(","),
]
names = dict.fromkeys(key.strip() for key in propagate if key.strip())
if names:
    env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(names)
# Load the CUDA 13 compatibility library before the host driver on H800 Ray workers.
nvcc = shutil.which("nvcc")
cuda = os.environ.get("CUDA_HOME") or (str(Path(nvcc).parent.parent) if nvcc else None)
if cuda and (Path(cuda) / "compat/libcuda.so.1").is_file():
    paths = [str(Path(cuda) / "compat"), *env.get("LD_LIBRARY_PATH", "").split(os.pathsep)]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(p for p in paths if p))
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
    2>&1 | tee "${RUN_DIR}/logs/submit-$(date +%Y%m%d-%H%M%S).log"
