#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Kimi-K3.1-Pro OpenR1-MM GRPO on 128 or 256 x 280 GB Blackwell GPUs, using SGLang v1.0.0.
# Set MODEL_DIR, DATA_DIR and SAVE_DIR before running this script.
# Scale to 256 GPUs with NUM_GPUS=256 (auto EP=64, TP2/PP4[23,24,24,22]/CP4/DP8, 16 rollout engines).
set -eo pipefail

export KIMI_MODEL_CONFIG=kimi-k3.1-pro
export KIMI_MODEL_SUBDIR=Kimi-K3.1-Pro
export NUM_GPUS="${NUM_GPUS:-128}"
export EXP_NAME="${EXP_NAME:-kimi-k3.1-pro-openr1mm-grpo-${NUM_GPUS}xblackwell-280g}"
export PROJECT_NAME="${PROJECT_NAME:-Relax/rl/kimi-k3.1-pro-openr1mm}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}/${EXP_NAME}}"
export LOAD_DIR="${LOAD_DIR:-${CHECKPOINT_DIR}}"
export SAVE_OPTIMIZER="${SAVE_OPTIMIZER:-1}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
exec bash "${SCRIPT_DIR}/run-kimi-k3-openr1mm-128xblackwell-grpo.sh" "$@"
