#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# OpenR1MM GRPO on 16 x 8 H800, with the vision tower and projector frozen.
# On the Ray head, set MODEL_DIR, DATA_DIR, SAVE_DIR and RAY_ADDRESS, then run:
# bash scripts/entrypoint/ray-job.sh scripts/training/multimodal/run-minimax-m3.1-flash-128xgpu-openr1mm.sh
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the shared model root}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
: "${RAY_ADDRESS:?Set RAY_ADDRESS to the Ray Jobs dashboard HTTP address}"
EXP_NAME="${EXP_NAME:-minimax-m3.1-flash-openr1mm-32k-128xgpu}"
now="$(date +%Y%m%d-%H%M%S)"
SUBMISSION_ID="${SUBMISSION_ID:-${EXP_NAME}-${now}}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${ROOT}/scripts/entrypoint/ray-job.sh"
fi
source "${ROOT}/scripts/models/minimax-m3.1-flash.sh"

# Use the train split only. PROMPT_DATA can point to any converted OpenR1MM
# parquet with prompt (messages), image (list of bytes) and label (string).
# Convert the public dataset with scripts/tools/process_openr1.py --mode train
# --input-dir INPUT.parquet --output-dir OUTPUT.parquet, then set PROMPT_DATA.
split_dir="${DATA_DIR}/multimodal-open-r1-8k-verified/splits/stratified-eval128-v1"
SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
HF_CKPT="${MODEL_DIR}/MiniMax-M3.1-Flash-BF16"
CKPT_ARGS=(
    --hf-checkpoint "$HF_CKPT"
    --megatron-to-hf-mode bridge
    --trust-remote-code
)
if [[ ${SAVE_INTERVAL} -gt 0 ]]; then
    CKPT_ARGS+=(
        --load "${SAVE_DIR}/${EXP_NAME}/checkpoints"
        --save "${SAVE_DIR}/${EXP_NAME}/checkpoints"
        --save-interval "${SAVE_INTERVAL}"
        --max-actor-ckpt-to-keep 1
    )
fi
# NUM_EPOCH takes precedence over the short run's rollout limit.
if [[ -n "${NUM_EPOCH:-}" ]]; then
    RUN_LENGTH_ARGS=(--num-epoch "$NUM_EPOCH")
else
    RUN_LENGTH_ARGS=(--num-rollout "${NUM_ROLLOUT:-50}")
fi
ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_DATA:-${split_dir}/train.parquet}"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"image"}'
    --image-resize-scale-factor 0
    --image-max-token-num 1024
    --apply-chat-template
    --system-prompt 'Solve the problem. Put the final answer inside a single <answer>...</answer> block.'
    --rm-type openr1mm
    --use-streaming-dataset
    --prefetch-chunk-size 0
    --rollout-shuffle
    --rollout-seed 1234
    "${RUN_LENGTH_ARGS[@]}"
    --num-steps-per-rollout 1
    --rollout-batch-size 8
    # Values above 8 favor faster groups. Unused samples are discarded each round.
    --over-sampling-batch-size "${OVER_SAMPLING_BATCH_SIZE:-8}"
    --n-samples-per-prompt 8
    --global-batch-size 64
    --rollout-max-prompt-len 3072
    --rollout-max-response-len 29695
    --rollout-max-context-len 32768
    --rollout-temperature 0.8
    --balance-data
    --use-rollout-routing-replay
)
# Eight two-node engines serve 64 samples per round. Capture decode graphs
# for small batches and spread requests across engines.
SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 16
    --sglang-ep-size 16
    --sglang-router-policy round_robin
    --sglang-context-length 32768
    --sglang-mem-fraction-static 0.85
    --sglang-max-running-requests 16
    --sglang-server-concurrency 16
    --sglang-load-format auto
    --sglang-kv-cache-dtype bfloat16
    --sglang-cuda-graph-max-bs-decode 16
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-mm-enable-dp-encoder
    --update-weights-interval 1
    --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE:-268435456}"
)
if [[ "${USE_SHARD_P2P_WEIGHT_SYNC:-0}" == 1 ]]; then
    SGLANG_ARGS+=(--use-shard-p2p-weight-sync --check-shard-p2p-weight-consistency)
fi
PARALLEL_ARGS=(
    --tensor-model-parallel-size 4
    --pipeline-model-parallel-size 4
    --context-parallel-size 2
    --expert-model-parallel-size 32
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --moe-permute-fusion
    --moe-router-bias-update-rate 0
    --qkv-format thd
    --use-dynamic-batch-size
    --max-tokens-per-gpu 16384
    --log-probs-max-tokens-per-gpu 16384
    --log-probs-chunk-size 1024
)
GRPO_ARGS=(
    --loss-type policy_loss
    --advantage-estimator grpo
    --eps-clip 0.2
    --eps-clip-high 0.28
    --kl-coef 0
    --kl-loss-coef 0
    --entropy-coef 0
    --freeze-vision-model
    --freeze-vision-projection
)
OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0
    --clip-grad 1
    --use-distributed-optimizer
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
    --accumulate-allreduce-grads-in-fp32
)
MISC_ARGS=(
    --seed 1234
    --bf16
    --seq-length 32768
    --attention-backend flash
    --no-rope-fusion
    --attention-dropout 0
    --hidden-dropout 0
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --recompute-loss-function
    --empty-unused-memory-level 1
    --use-metrics-service
    --use-tensorboard
    --tb-project-name "${PROJECT_NAME:-Relax/grpo/openr1mm}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)

# SGLang starts multiple tokenizer processes per host. Populate the local HF
# module cache once before they import the custom image processor concurrently.
# Ray Core on the head discovers the local cluster separately from Ray Jobs.
env -u RAY_ADDRESS python3 - "$HF_CKPT" <<'PY'
import sys

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


@ray.remote(num_cpus=1)
def warm_processor(model: str) -> None:
    from transformers import AutoProcessor

    AutoProcessor.from_pretrained(model, trust_remote_code=True)


ray.init(address="auto")
nodes = [node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("GPU")]
ray.get(
    [
        warm_processor.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False)).remote(sys.argv[1])
        for node in nodes
    ],
    timeout=300,
)
ray.shutdown()
PY

ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_ADDRESS}" \
    --submission-id="${SUBMISSION_ID}" \
    --entrypoint-num-cpus=1 \
    --working-dir="${WORKING_DIR:-${ROOT}}" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"actor":[1,128],"rollout":[1,128]}' \
    --num-gpus-per-node 8 \
    --colocate \
    --max-staleness 0 \
    --num-data-storage-units 1 \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${ROLLOUT_ARGS[@]}" \
    "${SGLANG_ARGS[@]}" \
    "${PARALLEL_ARGS[@]}" \
    "${GRPO_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${MISC_ARGS[@]}"
