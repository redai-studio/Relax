#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4-35B-A3B 128K SFT benchmark on 4 x 8 SM103, DDP with NVFP4 routed experts.
# See README.md for the shared adapter, cuBLAS and data paths. Run with
# bash scripts/entrypoint/ray-job.sh scripts/training/sft/qwen4_nvfp4/run-32xgpu.sh
# To inspect the command without Ray, run this file directly with DRY_RUN=1.
# The benchmark starts from HF weights and excludes checkpoint I/O.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the Qwen4-35B-A3B HF model directory}"
: "${DATA_DIR:?Set DATA_DIR to the SFT data directory or file}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    : "${SAVE_DIR:?Set SAVE_DIR to the benchmark output directory}"
    : "${MEGATRON:?Set MEGATRON to the patched Blackwell Megatron root}"
    : "${QWEN38_ADAPTER_DIR:?Set QWEN38_ADAPTER_DIR to the shared NVFP4 adapter build}"
    : "${QWEN38_CUBLAS_LIB_DIR:?Set QWEN38_CUBLAS_LIB_DIR to the cuBLAS 13.4.3.11 directory}"
    if [[ "${1:-}" != --check && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
        exec bash "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
    fi
fi
source "${RELAX_ROOT}/scripts/models/qwen4-35B-A3B.sh"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}"
    --ref-load "${MODEL_DIR}"
    --megatron-to-hf-mode bridge
    --num-rollout "${NUM_STEPS:-10}"
    --ckpt-format torch_dist
    --max-actor-ckpt-to-keep 2
    --trust-remote-code
)

SFT_ARGS=(
    --loss-type sft
    --prompt-data "${DATA_DIR}"
    --input-key messages
    --tool-key tools
    --apply-chat-template
    --apply-chat-template-kwargs '{"add_generation_prompt":false,"preserve_thinking":true}'
    --sft-invalid-multimodal-strategy error
    --sft-oversize-strategy custom
    --sft-oversize-custom-function-path relax.engine.sft.dataset.oversize.keep_within_sequence_limit
    --calculate-per-token-loss
    --global-batch-size 512
    --rollout-batch-size 512
    --n-samples-per-prompt 1
    --micro-batch-size 1
    --seq-length 131072
    --use-dynamic-batch-size
    --max-tokens-per-gpu 131072
    --data-pad-size-multiplier 4096
    --per-rank-fetch
    --sft-prefetch-num-workers 16
    --sft-train-data-prefetch
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list '(^|\.)per_layer_embedding\.|self_attention\.indexer\.' 'ple[.]ple_embedding[.]weight$'
    --enable-mtp-training
    --mtp-num-layers 1
    --mtp-loss-scaling-factor 0.1
    --mtp-detach-paths none
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num 128
    --sft-image-preprocess-on-rank
)

PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --linear-cp-mode headwise
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-layout 'Et*40mL'
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --colocate
    --no-rope-fusion
    --sft-chunked-logits
    --sft-logits-chunk-size 32768
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 2
    --no-offload-train
    --empty-unused-memory-level 0
    --moe-router-fusion
    --moe-megakernel-backend mok
    --moe-megakernel-backend-config '{"shared_expert_mode":"native","fixed_num_local_tokens":131072,"macrobatch_size":131072,"fwd_num_comm_sms":64,"bwd_num_comm_sms":56}'
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 2e-5
    --lr-decay-style cosine
    --lr-decay-iters 200
    --min-lr 2e-6
    --lr-warmup-fraction 0.05
    --lr-warmup-init 0
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --adam-eps 1e-8
    --clip-grad 1.0
    --use-distributed-optimizer
    --use-precision-aware-optimizer
    --no-store-param-remainders
    --moe-aux-loss-coeff 0
    --moe-router-load-balancing-type aux_loss
)

TRAIN_CMD=(python3 -m relax.entrypoints.train)
TRAIN_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,32]}'
    --actor-num-nodes 4
    --actor-num-gpus-per-node 8
    --sft-max-in-flight-steps 4
    --sft-tq-timeout-minutes 120
    --num-data-storage-units 2
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${SFT_ARGS[@]}"
    "${PARALLEL_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    --seed 9714
    --bf16
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --attention-softmax-in-fp32
    --attention-backend flash
    --accumulate-allreduce-grads-in-fp32
    --use-health-check
    --max-global-restart 0
    --overlap-grad-reduce
    --custom-config-path "${SCRIPT_DIR}/policy.yaml"
    --overlap-param-gather
    --use-metrics-service
    "$@"
)
if [[ "${USE_CLEARML:-0}" == 1 ]]; then
    TRAIN_ARGS+=(--use-clearml)
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    python3 - "${TRAIN_CMD[@]}" "${TRAIN_ARGS[@]}" <<'PY'
import json
import os
import sys

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON") or "{}")
json.dump({"runtime_env": runtime, "argv": sys.argv[1:]}, sys.stdout, indent=2)
sys.stdout.write("\n")
PY
    exit 0
fi

cd "${RELAX_ROOT}"
export EXP_NAME="${EXP_NAME:-qwen4-35b-a3b-128k-ddp-nvfp4-32gpu}"
TRAIN_ENV_JSON="$(python3 -B -m scripts.training.sft.qwen4_nvfp4.environment)"
if [[ "${1:-}" == --check ]]; then
    echo "Local Qwen4 paths, adapter checksums and cuBLAS files verified."
    exit 0
fi
source "${RELAX_ROOT}/scripts/entrypoint/ray-status.sh"
RUNTIME_ENV_JSON="$(python3 - "${TRAIN_ENV_JSON}" <<'PYRAY'
import json
import os
import sys

runtime = json.loads(os.environ["RUNTIME_ENV_JSON"])
env = runtime.setdefault("env_vars", {})
env.pop("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", None)
env.update(json.loads(sys.argv[1]))
# The benchmark uses one connection on the Ray driver and 32 on the training actors.
env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
json.dump(runtime, sys.stdout, separators=(",", ":"))
PYRAY
)"

SUBMISSION_ID="${SUBMISSION_ID:-${EXP_NAME}-$(date +%Y%m%d-%H%M%S)}"
TRAIN_ARGS+=(
    --load "${SAVE_DIR}/${EXP_NAME}/checkpoints"
    --tb-project-name "${PROJECT_NAME:-Relax/sft/qwen4-128k-nvfp4}"
    --tb-experiment-name "${SUBMISSION_ID}"
    --train-env-vars "${TRAIN_ENV_JSON}"
)
mkdir -p "${SAVE_DIR}/${EXP_NAME}/logs"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --submission-id "${SUBMISSION_ID}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- "${TRAIN_CMD[@]}" \
    "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SAVE_DIR}/${EXP_NAME}/logs/${SUBMISSION_ID}.log"
