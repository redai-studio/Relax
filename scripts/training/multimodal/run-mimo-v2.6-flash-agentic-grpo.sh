#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# 48-layer BF16 MiMo Flash on an existing Ray cluster, 64 actor + 64 rollout GPUs.
# Set AGENT_COMMAND and AGENT_CWD to a resident agent that returns trajectory rewards.
# Usage: bash run-mimo-v2.6-flash-agentic-grpo.sh HF_CHECKPOINT PROMPT_JSONL SAVE_DIR [extra train args...]
# Set DRY_RUN=1 to inspect the command. Extra arguments can supply a custom reward or loss.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${AGENT_COMMAND:?provide a resident agent command}"
: "${AGENT_CWD:?provide the agent working directory}"
SAVE_INTERVAL=${SAVE_INTERVAL:-10}
CONTEXT_LENGTH=131072
TOKENS_PER_GPU=16384
TASK_ARGS=(
    --context-parallel-size 8 --cp-comm-type a2a
    --input-key messages --label-key label --metadata-key metadata
    --multimodal-keys '{"image":"images"}' --image-max-token-num 1024
    --use-agentic-rollout --agent-command "$AGENT_COMMAND" --agent-cwd "$AGENT_CWD"
    --agent-timeout 1800 --agentic-concurrency 32
    --agentic-reasoning-parser mimo --agentic-tool-call-parser mimo
    --apply-chat-template-kwargs '{"thinking_mode":"thinking","enable_thinking":true}'
    --num-rollout "${NUM_ROLLOUT:-2}"
    --rollout-batch-size 64 --n-samples-per-prompt 4 --global-batch-size 256
    --rollout-temperature 0.8 --rollout-top-p 1.0 --rollout-top-k -1
    --rollout-max-prompt-len 122880 --rollout-max-response-len 8192 --rollout-max-context-len 131072
    --use-rollout-routing-replay
)
source "$SCRIPT_DIR/mimo-v2.6-flash-grpo-common.sh"
