#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# DeepSeek V4.1 Flash 1214 SFT on 16 hosts x 8 physical 910Cs (256 logical devices).
# Run once on the Ray head. See configs/turbo_config/deepseek_v41_flash.md.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX_ROOT/configs/turbo_config/deepseek_v41_flash.yaml}"
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR:?Set MODEL_DIR to the composite BF16 checkpoint directory}}"
DATA_PATH="${DATA_PATH:-${DATA_DIR:?Set DATA_DIR to the directory containing train.jsonl}/train.jsonl}"
EXP_NAME="${EXP_NAME:-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu}"
now=$(date +%Y%m%d-%H%M%S)

# Keep the SFT producer's token budget in sync with the Turbo actor.
read -r KV_CP MBS < <(python3 -c '
import sys, yaml
cfg = yaml.safe_load(sys.stdin)
cp = cfg.get("distributed", {}).get("kv_allgather_parallel_size", 1)
mbs = cfg.get("data", {}).get("batch_size", 1)
if any(type(n) is not int or n <= 0 for n in (cp, mbs)):
    sys.exit("kv_allgather_parallel_size and batch_size must be positive integers")
print(cp, mbs)
' < "$TURBO_CONFIG")

RESOURCE_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,256]}'
    --nnodes 16
    --num-gpus-per-node 16
    --colocate
    --train-backend fsdp_turbo
    --turbo-config "$TURBO_CONFIG"
)

CKPT_ARGS=(--hf-checkpoint "$HF_CHECKPOINT")
if [[ -n "${LOAD_PATH:-}" ]]; then
    CKPT_ARGS+=(--load "$LOAD_PATH")
fi
if [[ -n "${SAVE_DIR:-}" ]]; then
    CKPT_ARGS+=(
        --save "$SAVE_DIR/$EXP_NAME"
        --save-interval "${SAVE_INTERVAL:-25}"
        --max-actor-ckpt-to-keep 2
    )
fi

# The per-rank budget covers a 36K microbatch. Each sample is capped at 32K in the YAML.
SFT_ARGS=(
    --loss-type sft
    --num-rollout "${NUM_STEPS:-50}"
    --global-batch-size 512
    --micro-batch-size "${MICRO_BATCH_SIZE:-$MBS}"
    --max-tokens-per-gpu "$((36864 / KV_CP))"
    --context-parallel-size "$KV_CP"
    --seq-length 32768
    --rollout-max-context-len 32768
    --calculate-per-token-loss
    --manual-gc
    --manual-gc-interval 4
    --use-dynamic-batch-size
    --balance-data
    --sft-max-in-flight-steps 2
    --num-data-storage-units 16
)

DATA_ARGS=(
    --prompt-data "$DATA_PATH"
    --input-key messages
    --apply-chat-template-kwargs '{"thinking_mode":"thinking","preserve_thinking":true}'
    --multimodal-keys '{"image":"images"}'
    --sft-oversize-strategy skip
    --seed 1234
    --rollout-shuffle
    --image-min-token-num 1
    --image-max-token-num 256
    --sft-prefetch-num-workers 16
    --sft-prefetch-buffer-size 512
    --sft-tq-timeout-minutes 60
    --distributed-timeout-minutes 90
)

FREEZE_ARGS=(
    --freeze-params-name-list
    '^model[.]vision[.]'
    '^model[.]aligner[.]'
    '^model[.]image_'
    '[.]ffn[.]gate[.]'
    '[.]attn[.]indexer[.]'
    '[.]engram[.]embed[.]'
)

TRAIN_ARGS=(
    "${RESOURCE_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${SFT_ARGS[@]}"
    "${DATA_ARGS[@]}"
    "${FREEZE_ARGS[@]}"
)
if [[ "${USE_CLEARML:-0}" == 1 ]]; then
    TRAIN_ARGS+=(
        --use-clearml
        --use-metrics-service
        --tb-project-name "${PROJECT_NAME:-Relax/sft/deepseek-v4.1}"
        --tb-experiment-name "$EXP_NAME-$now"
    )
fi
TRAIN_ARGS+=("$@")

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exec jq -cn --args '{model_type:"deepseek_v41", argv:$ARGS.positional}' -- \
        python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
fi

: "${GLOO_SOCKET_IFNAME:?Set the inter-host network interface}"
export RAY_JOBS_ADDRESS="${RAY_JOBS_ADDRESS:-${RAY_JOB_ADDRESS:?Set the Ray dashboard URL}}"
export RELAX="$RELAX_ROOT"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-128}"

# Check the final paths, including trailing --flag=value overrides.
save="" load=""
for ((i=0; i<${#TRAIN_ARGS[@]}; i++)); do
    arg=${TRAIN_ARGS[i]}
    value=${TRAIN_ARGS[i+1]:-}
    if [[ $arg == *=* ]]; then value=${arg#*=}; fi
    case ${arg%%=*} in
        --hf-checkpoint) checkpoint=$value ;;
        --prompt-data) data=$value ;;
        --save) save=$value ;;
        --load) load=$value ;;
    esac
done
[[ -f "$checkpoint/model.safetensors.index.json" ]] || { echo "Missing checkpoint index in $checkpoint" >&2; exit 1; }
if [[ ! -d "$data" && "$data" =~ \.(jsonl|parquet|ya?ml)$ && ! -s "$data" ]]; then
    echo "Missing training data: $data" >&2
    exit 1
fi
# Publishing into a DCP step would overwrite its completion marker.
if [[ -n "$save" && -f "$save/.metadata" ]]; then
    echo "--save points to a checkpoint step ($save). Use the experiment root or a new directory." >&2
    exit 1
fi
# Rewinding into a populated run can overwrite its data cursors before the next model save fails.
if [[ -e "$save" && ! "$save" -ef "$load" ]]; then
    first=$(find -H "$save" -mindepth 1 -print -quit)
    if [[ ! -d "$save" || -n "$first" ]]; then
        latest=$(PYTHONPATH="$RELAX" python3 -c '
import sys
from relax.backends.fsdp_turbo.checkpoint_metadata import find_latest_complete_checkpoint
print(find_latest_complete_checkpoint(sys.argv[1]) or "")
' "$save")
        if [[ -z "$latest" || ! -f "$load/.metadata" || ! "$load" -ef "$latest" ]]; then
            echo "Refusing to reuse $save. Resume its latest complete step or choose a new EXP_NAME." >&2
            exit 1
        fi
    fi
fi

if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    export RELAX_SKIP_CLUSTER_CLEANUP=1
    # ray-job.sh can re-exec this recipe after preparing a fresh runtime.
    export _SFT_RUNTIME_ENV="${RUNTIME_ENV_JSON:-}"
    source "$RELAX/scripts/entrypoint/ray-job.sh"
    set +x
fi
# Keep explicit job overrides and discard paths generated by the generic Ray launcher.
export RUNTIME_ENV_JSON=${RUNTIME_ENV_JSON:-'{}'}
if [[ $RELAX_ENTRYPOINT_MODE == ray-job && -n ${RELAX_REAL_RAY:-} ]]; then
    overrides=${_SFT_RUNTIME_ENV:-'{}'}
    RUNTIME_ENV_JSON=$(jq -cs '
        (.[0] | del(.env_vars | .OMP_NUM_THREADS, .MKL_NUM_THREADS, .OPENBLAS_NUM_THREADS,
                    .PYTORCH_NPU_ALLOC_CONF, .PATH, .PYTHONPATH, .LD_LIBRARY_PATH)) * .[1]
    ' <<< "$RUNTIME_ENV_JSON $overrides")
fi
source "$RELAX/scripts/entrypoint/runtime-env-npu.sh"
nic=$(jq -r '.env_vars.GLOO_SOCKET_IFNAME // env.GLOO_SOCKET_IFNAME' <<< "$RUNTIME_ENV_JSON")
RUNTIME_ENV_JSON=$(
    # Keep the image's toolchain. Only inherit communication and training settings from the submit host.
    export -n "${_RELAX_910C_COMMON_ENV[@]}" SGLANG_ADMIN_API_KEY
    export RELAX MASTER_ADDR_IP GLOO_SOCKET_IFNAME HCCL_CONNECT_TIMEOUT HCCL_HOST_SOCKET_PORT_RANGE \
        HCCL_NPU_SOCKET_PORT_RANGE RAY_DEDUP_LOGS RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES \
        RAY_OVERRIDE_JOB_RUNTIME_ENV PYTORCH_NPU_ALLOC_CONF PYTHONUNBUFFERED HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-$nic}" TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-$nic}"
    merge_910c_recipe_runtime_env 0 \
        PYTHONPATH='${PYTHONPATH}' \
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
        PYTORCH_NPU_ALLOC_CONF=expandable_segments:True SGL_KERNEL_NPU_SKIP_STANDARD_OPP=1 \
        HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_CONNECT_TIMEOUT=900 HCCL_EXEC_TIMEOUT=900 \
        ${HCCL_BUFFSIZE:+HCCL_BUFFSIZE="$HCCL_BUFFSIZE"} \
        RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 RAY_OVERRIDE_JOB_RUNTIME_ENV=1 |
        jq -c --arg root "$RELAX" '.env_vars.PYTHONPATH |= ([$root] + ((. // "") | split(":") - [$root, ""]) | join(":"))'
)
mkdir -p "$SCRIPT_DIR/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="$RAY_JOBS_ADDRESS" \
    --submission-id "${SUBMISSION_ID:-$EXP_NAME-$now}" \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    ${WORKING_DIR:+--working-dir "$WORKING_DIR"} \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" 2>&1 | tee "$SCRIPT_DIR/log/$EXP_NAME-$now.log"
