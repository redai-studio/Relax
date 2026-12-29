#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# GLM-5.4 BF16 multimodal GRPO with a frozen vision tower and projection.
# The 128-GPU layout trains all 78 layers. Run on an existing
# Ray cluster with the GLM-5 Hybrid Megatron Bridge, TileLang, DeepEP and SGLang 0.5.21.
# MODEL_DIR=... DATA_DIR=... SAVE_DIR=... RAY_JOBS_ADDRESS=... NUM_ROLLOUT=20 SAVE_INTERVAL=20 \
#   bash scripts/training/multimodal/run-glm5.4-bf16-128xgpu.sh
# Set SAVE_INTERVAL=0 to benchmark without checkpoint I/O. Otherwise keep
# EXP_NAME and SAVE_DIR to resume a native checkpoint.

set -eo pipefail
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the HF checkpoint directory or its parent when using MODEL_NAME}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root containing prompt, images and reference label}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
: "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the Ray Jobs HTTP URL}"
HF_CHECKPOINT="${MODEL_DIR}${MODEL_NAME:+/${MODEL_NAME}}"
TRAIN_FILE="${TRAIN_FILE:-train.jsonl}"
# The 64-GPU entrypoint keeps the original reduced-depth layout.
if [[ "${GLM54_REDUCED:-0}" == 1 ]]; then
    EXP_NAME="${EXP_NAME:-glm5.4-bf16-grpo}"
    gpus=64
    tp=4
    ep=32
    offload=0.66
    engine_args=(
        --rollout-num-gpus-per-engine 8
        --sglang-mem-fraction-static 0.65
    )
else
    EXP_NAME="${EXP_NAME:-glm5.4-bf16-full-grpo}"
    gpus=128
    tp=16
    ep=128
    offload=1.0
    engine_args=(
        --rollout-num-gpus-per-engine 32
        --sglang-ep-size 32
        --sglang-moe-runner-backend triton
        # The vision encoder has only 16 attention heads.
        --sglang-mm-enable-dp-encoder
        --sglang-mem-fraction-static 0.82
    )
fi

if [[ ! -f "${DATA_DIR}/${TRAIN_FILE}" ]]; then
    echo "Missing training data: ${DATA_DIR}/${TRAIN_FILE}" >&2
    exit 1
fi
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
    exec bash "${SCRIPT_DIR}/../../entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi

# Spawned SGLang workers read AutoConfig before importing external model packages.
# The dataset cursor includes this path, so it must stay stable across restarts.
HF_CHECKPOINT=$(python3 - "${HF_CHECKPOINT}" "${SAVE_DIR}/${EXP_NAME}" "${SCRIPT_DIR}" <<'PYCONFIG'
import json
from pathlib import Path
import shutil
import sys

source, run, scripts = (Path(arg).resolve() for arg in sys.argv[1:])
config = json.loads((source / "config.json").read_text())
if "AutoConfig" in config.get("auto_map", {}):
    print(source)
else:
    target = run / "hf_input"
    if target.exists():
        index = "model.safetensors.index.json"
        if not (target / index).samefile(source / index):
            raise ValueError(f"{target} links to a different checkpoint. Use a new EXP_NAME.")
    else:
        target.mkdir(parents=True)
        for item in source.iterdir():
            if item.name not in {"config.json", "configuration_glm_loop.py"}:
                (target / item.name).symlink_to(item)
        shutil.copyfile(scripts.parents[2] / "relax/models/glm_loop/config.py", target / "configuration_glm_loop.py")
        config.setdefault("auto_map", {})["AutoConfig"] = "configuration_glm_loop.GlmLoopConfig"
        (target / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    print(target)
PYCONFIG
)

source "${SCRIPT_DIR}/../../models/glm5.4-754B-A40B.sh"

TRAIN_ENV_VARS='{"TORCHINDUCTOR_COMPILE_THREADS":"1"}'

CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
    --ckpt-format torch_dist
)
# Short benchmarks can skip both native and HF checkpoint writes.
if [[ "${SAVE_INTERVAL:-20}" != 0 || "${GLM54_REDUCED:-0}" == 1 ]]; then
    CKPT_ARGS+=(
        --load "${SAVE_DIR}/${EXP_NAME}/native"
        --save "${SAVE_DIR}/${EXP_NAME}/native"
        --save-interval "${SAVE_INTERVAL:-20}"
        --max-actor-ckpt-to-keep 2
    )
fi

ROLLOUT_ARGS=(
    --num-rollout "${NUM_ROLLOUT:-20}"
    --freeze-vision-model
    --freeze-vision-projection
    --vision-dp-when-tp
    --prompt-data "${DATA_DIR}/${TRAIN_FILE}"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"images"}'
    --apply-chat-template
    --apply-chat-template-kwargs '{"reasoning_effort":"low"}'
    --image-max-token-num 1024
    --rollout-result-dir "${SAVE_DIR}/${EXP_NAME}/results"
    --rm-type f1
    --rollout-batch-size 4
    --n-samples-per-prompt 4
    --global-batch-size 16
    --rollout-max-prompt-len 3072
    --rollout-max-response-len 128
    --rollout-max-context-len 4096
    --rollout-temperature 1
    --rollout-skip-special-tokens
    --rollout-seed 42
    --seed 42
    --seq-length 4096
    --use-dynamic-batch-size
    --max-tokens-per-gpu 4096
    --qkv-format thd
    --data-pad-size-multiplier 128
    --balance-data
    --advantage-estimator grpo
    --calculate-per-token-loss
    --kl-coef 0
    --kl-loss-coef 0
    --entropy-coef 0
    --get-mismatch-metrics
)

SGLANG_ARGS=(
    "${engine_args[@]}"
    --sglang-external-model-package relax.models.glm_loop.sglang
    --sglang-load-format dummy
    --sglang-dtype bfloat16
    --sglang-kv-cache-dtype bfloat16
    --sglang-attention-backend triton
    --sglang-context-length 4096
    --sglang-max-total-tokens 16384
    --sglang-max-running-requests 4
    --sglang-chunked-prefill-size 1024
    --sglang-disable-decode-cuda-graph
    --sglang-disable-prefill-cuda-graph
    --sglang-dist-timeout 1800
    --sglang-watchdog-timeout 1800
)

PERF_ARGS=(
    --train-env-vars "${TRAIN_ENV_VARS}"
    --distributed-timeout-minutes 120
    --bf16
    --tensor-model-parallel-size "${tp}"
    --sequence-parallel
    # Both backward passes through the recurrent layers must add to main_grad.
    --disable-parameter-transpose-cache
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --cp-comm-type allgather
    --expert-model-parallel-size "${ep}"
    --expert-tensor-parallel-size 1
    --moe-router-fusion
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    --moe-flex-dispatcher-num-sms 24
    --moe-shared-expert-overlap
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 2
    --attention-backend flash
    --attention-softmax-in-fp32
    --attention-dropout 0
    --hidden-dropout 0
    --manual-gc
    --manual-gc-interval 10
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 2e-6
    --min-lr 0
    --lr-decay-style constant
    --lr-warmup-iters 0
    --weight-decay 0
    --adam-beta1 0.9
    --adam-beta2 0.999
    --adam-eps 1e-8
    --clip-grad 1.0
    --chunked-optimizer-state-offload
    --optimizer-state-offload-fraction "${offload}"
    --optimizer-state-offload-chunk-size-mb 192
    --use-precision-aware-optimizer
    --main-grads-dtype fp32
    --accumulate-allreduce-grads-in-fp32
)

# Ray workers otherwise inherit their local socket interfaces, even when the
# submitter selected a common network for all nodes.
RUNTIME_ENV_JSON=$(python3 - <<'PYENV'
import json
import os

runtime = json.loads(os.environ["RUNTIME_ENV_JSON"])
for name in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "NCCL_SOCKET_FAMILY"):
    if os.environ.get(name):
        runtime["env_vars"][name] = os.environ[name]
print(json.dumps(runtime))
PYENV
)

ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS}" \
    ${RAY_SUBMISSION_ID:+--submission-id "${RAY_SUBMISSION_ID}"} \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource "{\"actor\":[1,${gpus}],\"rollout\":[1,${gpus}]}" \
    --colocate \
    --max-staleness 0 \
    --num-gpus-per-node 8 \
    --num-data-storage-units 1 \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${ROLLOUT_ARGS[@]}" \
    "${SGLANG_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "$@"
