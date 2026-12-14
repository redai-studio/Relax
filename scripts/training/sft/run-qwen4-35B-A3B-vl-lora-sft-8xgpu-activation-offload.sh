#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Opt-in Qwen4 LoRA activation offload. See the SFT guide for host memory requirements.
set -euo pipefail

if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    exec bash "$(dirname "${BASH_SOURCE[0]}")/../../entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi

# The shared launcher forwards these settings to train actors. Set them for the Ray Job driver as well.
export RELAX_QWEN38_HC_RECOMPUTE=${RELAX_QWEN38_HC_RECOMPUTE:-1}
# With the five-step interval below, collect generation 1 at steps 5 and 10, and all generations at 0, 15 and final.
export RELAX_MANUAL_GC_FULL_EVERY=${RELAX_MANUAL_GC_FULL_EVERY:-3}
RUNTIME_ENV_JSON=$(python3 - <<'PY_ENV'
import json
import os

runtime = json.loads(os.environ["RUNTIME_ENV_JSON"])
for name in ("RELAX_QWEN38_HC_RECOMPUTE", "RELAX_MANUAL_GC_FULL_EVERY"):
    runtime.setdefault("env_vars", {})[name] = os.environ[name]
print(json.dumps(runtime))
PY_ENV
)

export RELAX_CHECKPOINT_OFFLOAD_MAX_MIB=${RELAX_CHECKPOINT_OFFLOAD_MAX_MIB:-65536}
export SEQ_LENGTH=${SEQ_LENGTH:-8192}
export GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-8}
export NUM_STEPS=${NUM_STEPS:-12}
export SUBMISSION_ID=${SUBMISSION_ID:-qwen4-lora-activation-offload-$(date +%Y%m%d-%H%M%S)}

exec bash "$(dirname "${BASH_SOURCE[0]}")/run-qwen4-35B-A3B-vl-lora-sft-16xgpu.sh" \
    --resource '{"sft":[1,0],"actor":[1,8]}' \
    --actor-num-nodes 1 \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 1 \
    --freeze-params-name-list 'per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$' \
    --qsa-indexer-loss-coeff 0 \
    --enable-mtp-training \
    --mtp-num-layers 1 \
    --mtp-detach-paths none \
    --manual-gc \
    --manual-gc-interval 5 \
    --custom-megatron-before-train-step-hook-path relax.models.qwen4.checkpoint_offload.install \
    "$@"
