#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# 48-layer BF16 MiMo Flash on an existing Ray cluster, 64 actor + 64 rollout GPUs.
# Set AGENT_COMMAND and AGENT_CWD to a resident agent that returns trajectory rewards.
# Usage: bash run-mimo-v2.6-flash-agentic-grpo.sh HF_CHECKPOINT PROMPT_JSONL SAVE_DIR [extra train args...]
# Set DRY_RUN=1 to inspect the command. Extra arguments can supply a custom reward or loss.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HF_CHECKPOINT=${1:?provide the converted split-QKV checkpoint}
PROMPT_DATA=${2:?provide a JSONL dataset with messages, images, label and metadata}
SAVE_DIR=${3:?provide the checkpoint output directory}
shift 3
: "${AGENT_COMMAND:?provide a resident agent command}"
: "${AGENT_CWD:?provide the agent working directory}"
source "${MODEL_CONFIG_DIR:-${SCRIPT_DIR}/../../models}/mimo-v2.6-flash.sh"
if [[ "$layers" != 48 ]]; then
    echo "The pipeline layout requires a 48-layer MiMo Flash checkpoint." >&2
    exit 1
fi

TRAIN_CMD=(
    "${PYTHON:-python3}" -m relax.entrypoints.train
    --resource '{"actor":[1,64],"rollout":[1,64]}' --num-gpus-per-node 8
    --num-data-storage-units 16 --max-staleness 0
    --hf-checkpoint "$HF_CHECKPOINT" --ref-load "$HF_CHECKPOINT" --trust-remote-code
    --megatron-to-hf-mode bridge --load "$SAVE_DIR" --save "$SAVE_DIR"
    --save-interval "${SAVE_INTERVAL:-10}" --max-actor-ckpt-to-keep 2
    "${MODEL_ARGS[@]}"
    --tensor-model-parallel-size 2 --pipeline-model-parallel-size 4
    --pipeline-model-parallel-layout 'Et*11|t*13|t*14|t*10L'
    --expert-model-parallel-size 16 --expert-tensor-parallel-size 1
    --context-parallel-size 8 --cp-comm-type a2a --sequence-parallel --qkv-format thd
    --freeze-vision-model --freeze-vision-projection --bf16
    --seq-length 131072 --use-dynamic-batch-size --max-tokens-per-gpu 16384
    --log-probs-max-tokens-per-gpu 16384 --log-probs-chunk-size 4096
    --attention-backend fused --attention-softmax-in-fp32 --moe-permute-fusion
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 --recompute-loss-function
    --optimizer adam --lr "${LEARNING_RATE:-1e-6}" --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98 --clip-grad 1 --accumulate-allreduce-grads-in-fp32
    --optimizer-cpu-offload --optimizer-offload-fraction 1.0 --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer --calculate-per-token-loss
    --prompt-data "$PROMPT_DATA" --input-key messages --label-key label --metadata-key metadata
    --multimodal-keys '{"image":"images"}' --image-max-token-num 1024
    --use-agentic-rollout --agent-command "$AGENT_COMMAND" --agent-cwd "$AGENT_CWD"
    --agent-timeout 1800 --agentic-concurrency 32
    --agentic-reasoning-parser mimo --agentic-tool-call-parser mimo
    --apply-chat-template-kwargs '{"thinking_mode":"thinking","enable_thinking":true}'
    --advantage-estimator grpo --eps-clip 0.2 --eps-clip-high 0.28
    --num-rollout "${NUM_ROLLOUT:-2}" --num-steps-per-rollout 1 --rollout-shuffle --balance-data
    --rollout-batch-size 64 --n-samples-per-prompt 4 --global-batch-size 256
    --rollout-temperature 0.8 --rollout-top-p 1.0 --rollout-top-k -1
    --rollout-max-prompt-len 122880 --rollout-max-response-len 8192 --rollout-max-context-len 131072
    --rollout-num-gpus-per-engine 16 --sglang-pipeline-parallel-size 1 --sglang-mm-enable-dp-encoder
    --sglang-router-policy consistent_hashing --sglang-router-request-timeout-secs 1800
    --sglang-watchdog-timeout 3600 --sglang-context-length 131072 --sglang-chunked-prefill-size 2048
    --sglang-json-model-override-args '{"moe_router_dtype":"float32","mimo_enable_audio_encoder":false}'
    --sglang-dtype bfloat16 --sglang-disable-cuda-graph --sglang-mem-fraction-static 0.85
    --use-rollout-routing-replay
    "$@"
)
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${TRAIN_CMD[@]}"
    printf '\n'
    exit 0
fi
if [[ -n "${RAY_JOB_CONFIG_JSON_ENV_VAR:-}" ]]; then
    exec "${TRAIN_CMD[@]}"
fi
RUNTIME_ENV_JSON=${RUNTIME_ENV_JSON:-'{}'}
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_DASHBOARD_ADDRESS:?set the existing cluster dashboard address}" \
    ${WORKING_DIR:+--working-dir "$WORKING_DIR"} \
    --runtime-env-json="$RUNTIME_ENV_JSON" -- "${TRAIN_CMD[@]}"
