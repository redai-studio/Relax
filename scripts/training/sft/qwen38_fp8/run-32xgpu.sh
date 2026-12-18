#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# 128K Qwen3.8 text SFT on 4 x 8 Blackwell GPUs. See README.md for paths and resume.
# DRY_RUN=1 bash scripts/training/sft/qwen38_fp8/run-32xgpu.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RELAX="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the BF16 HF checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the SFT messages dataset}"
: "${SAVE_DIR:?Set SAVE_DIR to the persistent checkpoint root}"
: "${MEGATRON:?Set MEGATRON to the patched Megatron root}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export RELAX_SKIP_CLUSTER_CLEANUP=1
PROJECT_NAME="${PROJECT_NAME:-Relax/sft/qwen38-fp8-128k}"
PRECISION="${PRECISION:-fp8}"
TRAIN_STEPS="${TRAIN_STEPS:-30}"
SAVE_INTERVAL="${SAVE_INTERVAL:-$TRAIN_STEPS}"
Q38_MTP="${Q38_MTP:-0}"
DRY_RUN="${DRY_RUN:-0}"
export EXP_NAME="${EXP_NAME:-q38-128k-proj-${PRECISION}-mtp${Q38_MTP}}"

if [[ "$#" != 0 || ! "$PRECISION" =~ ^(fp8|bf16)$ || ! "$EXP_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ||
      ! "$TRAIN_STEPS" =~ ^[1-9][0-9]*$ || ! "$SAVE_INTERVAL" =~ ^[1-9][0-9]*$ ||
      ! "$Q38_MTP" =~ ^[01]$ || ! "$DRY_RUN" =~ ^[01]$ ]]; then
    echo "Expected PRECISION=fp8|bf16, a stable EXP_NAME, positive step counts and 0/1 switches. See README.md." >&2
    exit 2
fi
for path in "$MODEL_DIR" "$DATA_DIR" "$SAVE_DIR" "$MEGATRON"; do
    [[ "$path" == /* ]] || { echo "Data, model, checkpoint and Megatron paths must be absolute." >&2; exit 2; }
done
if [[ "$DRY_RUN" == 0 ]]; then
    : "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the Ray Jobs HTTP endpoint}"
    [[ -f "$MODEL_DIR/config.json" && -e "$DATA_DIR" && -d "$MEGATRON/megatron" ]] || {
        echo "Check MODEL_DIR, DATA_DIR and MEGATRON before submitting." >&2
        exit 2
    }
    if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
        exec bash "${RELAX}/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}"
    fi
fi

now=$(date "+%Y%m%d-%H%M%S")
source "${RELAX}/scripts/models/qwen38-flash-next.sh"
# Keep a single value for the router's auxiliary loss.
for index in "${!MODEL_ARGS[@]}"; do
    if [[ "${MODEL_ARGS[index]}" == --moe-aux-loss-coeff ]]; then
        MODEL_ARGS[index+1]=0
    fi
done
# Keep the entrypoint's cluster settings. DeepEPv2 requires cuMem on the training actors.
runtime_json=$(python - "${SCRIPT_DIR}/environment.json" "${RUNTIME_ENV_JSON:-}" "$RELAX" "$MEGATRON" "$SAVE_DIR" <<'PY'
import json
import os
import sys
from pathlib import Path

settings, base, root, megatron, save = sys.argv[1:]
runtime = json.loads(base or "{}")
env = runtime.setdefault("env_vars", {})
env.pop("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", None)
worker = json.loads(Path(settings).read_text())
worker.update(
    RELAX=root,
    MEGATRON=megatron,
    PYTHONPATH=os.pathsep.join((root, megatron)),
    LD_LIBRARY_PATH=env.get("LD_LIBRARY_PATH", os.environ.get("LD_LIBRARY_PATH", "")),
    SAVE_DIR=save,
    CLEARML_CACHE_DIR=str(Path(save) / "clearml"),
    TENSORBOARD_DIR=str(Path(save) / "tensorboard"),
)
env.update(worker)
worker["NCCL_CUMEM_ENABLE"] = "1"
print(json.dumps(runtime))
print(json.dumps(worker))
PY
)
RUNTIME_ENV_JSON=${runtime_json%%$'\n'*}
TRAIN_ENV_JSON=${runtime_json#*$'\n'}

layout='Et*24|t*24L'
EXTRA_ARGS=()
if [[ "$PRECISION" == fp8 ]]; then
    EXTRA_ARGS+=(--custom-config-path "${SCRIPT_DIR}/policy.yaml")
fi
if [[ "$Q38_MTP" == 1 ]]; then
    layout='Et*26|t*22mL'
    EXTRA_ARGS+=(--enable-mtp-training)
fi

TRAIN_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,32]}'
    --actor-num-nodes 4
    --actor-num-gpus-per-node 8
    --sft-max-in-flight-steps 4
    --num-data-storage-units 2
    "${MODEL_ARGS[@]}"
    --hf-checkpoint "${MODEL_DIR}"
    --ref-load "${MODEL_DIR}"
    --megatron-to-hf-mode bridge
    --load "${SAVE_DIR}/${EXP_NAME}"
    --save "${SAVE_DIR}/${EXP_NAME}"
    --save-interval "${SAVE_INTERVAL}"
    --max-actor-ckpt-to-keep 2
    --num-rollout "${TRAIN_STEPS}"
    --loss-type sft
    --prompt-data "${DATA_DIR}"
    --eval-size 512
    --input-key messages
    --tool-key tools
    --apply-chat-template
    --apply-chat-template-kwargs '{"add_generation_prompt":false,"preserve_thinking":true}'
    --sft-invalid-multimodal-strategy skip
    --sft-oversize-strategy skip
    --calculate-per-token-loss
    --rollout-max-context-len 131072
    --global-batch-size 1024
    --micro-batch-size 1
    --seq-length 131072
    --use-dynamic-batch-size
    --max-tokens-per-gpu 131072
    --data-pad-size-multiplier 16384
    --per-rank-fetch
    --sft-prefetch-num-workers 16
    --sft-train-data-prefetch
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list '(^|\.)per_layer_embedding\.|self_attention\.indexer\.'
    --mtp-num-layers "$Q38_MTP"
    --mtp-loss-scaling-factor 0.1
    --mtp-detach-paths none
    --eval-interval 100
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 2
    --context-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-layout "$layout"
    --sequence-parallel
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepepv2
    --moe-flex-dispatcher-num-sms 80
    --moe-shared-expert-overlap
    --moe-grouped-gemm
    --colocate
    --no-rope-fusion
    --sft-chunked-logits
    --sft-logits-chunk-size 8192
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --no-offload-train
    --optimizer adam
    --lr 2e-5
    --lr-decay-style cosine
    --lr-decay-iters 2023
    --min-lr 2e-6
    --lr-warmup-fraction 0.05
    --lr-warmup-init 0
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --use-distributed-optimizer
    --use-precision-aware-optimizer
    --no-store-param-remainders
    --seed 1234
    --bf16
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --attention-softmax-in-fp32
    --attention-backend flash
    --accumulate-allreduce-grads-in-fp32
    --train-env-vars "${TRAIN_ENV_JSON}"
    --overlap-grad-reduce
    --overlap-param-gather
    --use-health-check
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
    --use-megatron-fsdp
    --custom-megatron-init-path relax.backends.megatron.fused_linear_ce.enable_mfsdp_persistent_head
    --create-all-gather-group
    --data-parallel-sharding-strategy optim_grads_params
    --ckpt-format fsdp_dtensor
    --megatron-fsdp-main-grads-dtype fp32
    --megatron-fsdp-grad-comm-dtype bf16
    --no-gradient-accumulation-fusion
    --sft-packing-strategy binpack
    --moe-router-fusion
    --max-global-restart 0
    "${EXTRA_ARGS[@]}"
)

if [[ "$DRY_RUN" == 1 ]]; then
    python - "${RUNTIME_ENV_JSON}" python -m relax.entrypoints.train "${TRAIN_ARGS[@]}" <<'PY'
import json
import sys

print(json.dumps({"runtime_env": json.loads(sys.argv[1]), "argv": sys.argv[2:]}, indent=2))
PY
    exit 0
fi

cd "${RELAX}"
mkdir -p "${SCRIPT_DIR}/log"
ray job submit \
    ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS}" \
    --submission-id "${EXP_NAME}-${now}-$$" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    -- python -m relax.entrypoints.train \
    "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
