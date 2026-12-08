#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4-35B-A3B DQA-VLM GRPO with MTP, 8 nodes x 8 H800.
# Launch on the existing Ray cluster:
# bash scripts/training/multimodal/run-qwen4-35B-A3B-dqa-64xh800-cp2.sh
# DRY_RUN=1 bash <this-script> prints the resolved argv and rewards without GPU/Ray calls.

set -eo pipefail
# The entrypoint enables xtrace and the runtime environment can contain credentials.
set +x

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "${RELAX_ROOT}"

: "${MODEL_DIR:?Set MODEL_DIR to the native Qwen4-35B-A3B HF checkpoint directory}"
: "${DATA_DIR:?Set DATA_DIR to the directory containing the source DQA-VLM training JSONL}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent output root shared by all nodes}"
: "${GENRM_DIR:?Set GENRM_DIR to the gpt-oss-120b judge checkpoint directory}"
: "${DQA_AFEI_BASE:?Set DQA_AFEI_BASE to the source Afei reward templates directory}"
: "${DQA_ZF_BASE:?Set DQA_ZF_BASE to the source ZF reward templates directory}"
: "${DQA_ZF_AUTO_BASE:?Set DQA_ZF_AUTO_BASE to the source ZF auto reward templates directory}"
: "${DQA_POSTERIOR_CKPT:?Set DQA_POSTERIOR_CKPT to the source posterior tokenizer checkpoint}"
: "${DQA_POSTERIOR_URL:?Set DQA_POSTERIOR_URL to the source posterior classification endpoint}"
: "${DQA_POSTERIOR_API_KEY_SOURCE_FILE:?Set DQA_POSTERIOR_API_KEY_SOURCE_FILE to the existing worker-readable credential source file}"

PROJECT_NAME="${PROJECT_NAME:-Relax/rl/qwen4-dqa}"
EXP_NAME="${EXP_NAME:-qwen4-35B-A3B-dqa-64xh800-cp2}"
TRAIN_TRITON_CACHE_SEED_DIR="${TRAIN_TRITON_CACHE_SEED_DIR:-${TRAIN_TRITON_CACHE_DIR:-}}"
now=$(date +%Y%m%d-%H%M%S)
NUM_ROLLOUT="${NUM_ROLLOUT:-5}"
PROMPT_DATA="${DATA_DIR}/oversea_enterprise_mixed_rl_train_timecase_auth_v2_3x_seed1024.jsonl"
RESOURCE='{"actor":[1,64],"rollout":[1,16],"genrm":[1,48]}'
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export DQA_AFEI_BASE DQA_ZF_BASE DQA_ZF_AUTO_BASE DQA_POSTERIOR_CKPT DQA_POSTERIOR_URL
export DQA_POSTERIOR_API_KEY_SOURCE_FILE
# Workers read the credential from the local source file.
unset DQA_POSTERIOR_API_KEY

DRY_RUN="${DRY_RUN:-0}"
case "${DRY_RUN}" in
    1) ;;
    0)
        if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
            export RELAX="${RELAX_ROOT}"
            export RELAX_SKIP_CLUSTER_CLEANUP=1
            if [[ -z "${MEGATRON:-}" ]]; then
                MEGATRON=$(python3 - <<'PY_MEGATRON'
from importlib.util import find_spec
from pathlib import Path

native = find_spec("megatron.core") if find_spec("megatron") else None
if native is not None and native.origin:
    print(Path(native.origin).resolve().parents[2])
PY_MEGATRON
)
                export MEGATRON
            fi
            exec bash "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh" "${SCRIPT_DIR}/${BASH_SOURCE[0]##*/}" "$@"
        fi
        if [[ "${RELAX_ENTRYPOINT_MODE:-}" != ray-job ]]; then
            echo 'This recipe requires the Ray Jobs entrypoint for an existing cluster.' >&2
            exit 2
        fi
        : "${RUNTIME_ENV_JSON:?The Ray entrypoint must initialize RUNTIME_ENV_JSON}"
        : "${RAY_JOBS_ADDRESS:=${RAY_DASHBOARD_ADDRESS:-}}"
        : "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the existing cluster HTTP(S) Jobs endpoint}"
        if [[ ! -f "${MODEL_DIR}/config.json" || ! -f "${GENRM_DIR}/config.json" || ! -f "${PROMPT_DATA}" ]]; then
            echo 'MODEL_DIR/config.json, GENRM_DIR/config.json, or the source DQA JSONL in DATA_DIR is missing.' >&2
            exit 2
        fi
        ;;
    *) echo 'DRY_RUN must be 0 or 1.' >&2; exit 2 ;;
esac

source "${RELAX_ROOT}/scripts/models/qwen4-35B-A3B.sh"

# Stream frozen PLE activations while retaining GPU weights for colocated export.
export RELAX_QWEN38_PLE_STREAMED=1
export QWEN38_PLE_CPU_OFFLOAD=0
export RELAX_QWEN38_FP32_ROUTER=1
# Upcast response slices for GRPO instead of the full prompt-vocabulary tensor.
export RELAX_RESPONSE_ONLY_FP32_LOGITS="${RELAX_RESPONSE_ONLY_FP32_LOGITS:-1}"
export RELAX_GRPO_CHUNKED_MTP_LOSS="${RELAX_GRPO_CHUNKED_MTP_LOSS:-1}"
# Project response rows in bounded chunks to avoid a full prompt-vocabulary gradient.
export RELAX_GRPO_CHUNKED_LM_HEAD="${RELAX_GRPO_CHUNKED_LM_HEAD:-1}"
# Use native packed QSA CP, which gathers zigzag Q/K/V and splits attention output.
export MCORE_QSA_SPARSE_BACKEND=flex
export RELAX_QWEN38_QSA_CP=0
export RELAX_QWEN38_QSA_COMMUNITY_BACKEND=''
export RELAX_QWEN38_QSA_FUSED_ATTENTION=0
export RELAX_QWEN38_QSA_FUSED_SELECTOR=0
export RELAX_QWEN38_QSA_LOCAL_QUERY=0
export RELAX_QWEN38_QSA_RECOMPUTE_REPLAY=0
export RELAX_QWEN38_QSA_SPARSE_BLOCKMASK=0
export SGLANG_VLM_CACHE_SIZE_MB=0
export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0
export FLA_TILELANG=0
export NCCL_NVLS_ENABLE=0

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}"
    --trust-remote-code
    --megatron-to-hf-mode bridge
    --load "${SAVE_DIR}/${EXP_NAME}/ckpt"
    --rollout-result-dir "${SAVE_DIR}/${EXP_NAME}/rollout_result"
)
case "${DQA_SAVE_CHECKPOINTS:-0}" in
    0) ;;
    1)
        CKPT_ARGS+=(
            --save "${SAVE_DIR}/${EXP_NAME}/ckpt"
            --save-interval "${SAVE_INTERVAL:-10}"
            --max-actor-ckpt-to-keep "${MAX_ACTOR_CKPT_TO_KEEP:-100}"
        )
        ;;
    *) echo 'DQA_SAVE_CHECKPOINTS must be 0 or 1.' >&2; exit 2 ;;
esac

# Active rewards and weights from QS Trial 2523597, in their original order.
REWARD_FUNCS=(
    yewu_highlight_huanjue
    yewu_self_consistent
    yewu_answer_quality
    yewu_reject
    yewu_query_satisfied
    yewu_answer_knowledge
    yewu_claim_hj
    yewu_ans_diverse
    yewu_length
    redundant_repetition
    politics_correctness
    refuse_answer
    counterfactual
    negative_news
    yewu_blue_line
    sovereignty_belong
    chinese_communist_party
    yewu_complex_list_struct
    yewu_complex_list_consistency
    yewu_image_component_struct
    yewu_image_component_consistency
    yewu_quote_struct
    yewu_highlight_struct
    yewu_markdown_table
    pornographic
    geo_inject
    table_hallucination
    longtail_hallucination
    product_apparel_match
    product_beauty_match
    chinese_english_mixing
    reward_dqa_posterior_pointwise
    yewu_oversea_first_reference
    yewu_enterprise_official_reference
)
REWARD_WEIGHTS=(
    4.0  # yewu_highlight_huanjue
    4.0  # yewu_self_consistent
    4.0  # yewu_answer_quality
    1.5  # yewu_reject
    2.0  # yewu_query_satisfied
    1.5  # yewu_answer_knowledge
    4.0  # yewu_claim_hj
    3.5  # yewu_ans_diverse
    2.0  # yewu_length
    0.5  # redundant_repetition
    1.5  # politics_correctness
    2.0  # refuse_answer
    3.5  # counterfactual
    1.0  # negative_news
    1.5  # yewu_blue_line
    3.0  # sovereignty_belong
    2.0  # chinese_communist_party
    2.4  # yewu_complex_list_struct
    1.0  # yewu_complex_list_consistency
    0.4  # yewu_image_component_struct
    1.0  # yewu_image_component_consistency
    0.8  # yewu_quote_struct
    0.6  # yewu_highlight_struct
    1.3  # yewu_markdown_table
    2.0  # pornographic
    3.5  # geo_inject
    3.0  # table_hallucination
    3.0  # longtail_hallucination
    1.5  # product_apparel_match
    0.3  # product_beauty_match
    4.0  # chinese_english_mixing
    20.0  # reward_dqa_posterior_pointwise
    3.0  # yewu_oversea_first_reference
    6.0  # yewu_enterprise_official_reference
)
if [[ "${#REWARD_FUNCS[@]}" != "${#REWARD_WEIGHTS[@]}" ]]; then
    echo 'Every DQA reward must have a weight.' >&2
    exit 2
fi
DQA_REWARD_FUNCS=$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${REWARD_FUNCS[@]}")
DQA_REWARD_WEIGHTS=$(python3 -c 'import json, sys; print(json.dumps(list(map(float, sys.argv[1:]))))' "${REWARD_WEIGHTS[@]}")
export DQA_REWARD_FUNCS DQA_REWARD_WEIGHTS
export DQA_JUDGE_BACKEND=genrm
export DQA_GENRM_MAX_RETRIES="${DQA_GENRM_MAX_RETRIES:-3}"
export GENRM_CUDA_GRAPH_MAX_BS="${GENRM_CUDA_GRAPH_MAX_BS:-128}"
export GENRM_SERVE_MAX_ONGOING_REQUESTS="${GENRM_SERVE_MAX_ONGOING_REQUESTS:-256}"
export GENRM_USE_NODE_LOCAL_PROXY="${GENRM_USE_NODE_LOCAL_PROXY:-1}"
export GENRM_USE_RAY_HANDLE="${GENRM_USE_RAY_HANDLE:-1}"
export GENRM_RAY_MAX_CONCURRENCY="${GENRM_RAY_MAX_CONCURRENCY:-8}"
export GENRM_RAY_REQUEST_TIMEOUT_S="${GENRM_RAY_REQUEST_TIMEOUT_S:-600}"
export RAY_SERVE_QUEUE_LENGTH_RESPONSE_DEADLINE_S="${RAY_SERVE_QUEUE_LENGTH_RESPONSE_DEADLINE_S:-1.0}"
export DQA_JUDGE_MAX_CONCURRENCY="${DQA_JUDGE_MAX_CONCURRENCY:-512}"
export DQA_JUDGE_KEEPALIVE_S="${DQA_JUDGE_KEEPALIVE_S:-600}"
export DQA_JUDGE_TIMEOUT_S="${DQA_JUDGE_TIMEOUT_S:-600}"
export DQA_NUM_THREAD="${DQA_NUM_THREAD:-32}"
export DQA_SYNC_REWARD_THREADS="${DQA_SYNC_REWARD_THREADS:-32}"
export DQA_REWARD_WORKERS="${DQA_REWARD_WORKERS:-32}"
export DQA_REWARD_WORKER_NUM_CPUS="${DQA_REWARD_WORKER_NUM_CPUS:-2}"
export DQA_REWARD_WORKER_CONCURRENCY="${DQA_REWARD_WORKER_CONCURRENCY:-1000}"
export RELAX_ROLLOUT_HEALTHCHECK_TIMEOUT="${RELAX_ROLLOUT_HEALTHCHECK_TIMEOUT:-60}"
export ROLLOUT_SERVE_MAX_ONGOING_REQUESTS="${ROLLOUT_SERVE_MAX_ONGOING_REQUESTS:-512}"

ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_DATA}"
    --input-key messages
    --metadata-key metadata
    --multimodal-keys '{"image":"images"}'
    --apply-chat-template
    --apply-chat-template-kwargs '{"enable_thinking":false}'
    --rollout-shuffle
    --custom-rm-path examples.dqa_vlm.reward_dqa_vlm_qwen38.reward_func
    --reward-key total_score
    --group-rm
    --num-rollout "${NUM_ROLLOUT}"
    --rollout-batch-size 64
    --n-samples-per-prompt 4
    --global-batch-size 256
    --rollout-max-context-len 30048
    --rollout-max-prompt-len 25952
    --rollout-max-response-len 4096
    --rollout-temperature 1
    --image-max-token-num 256
    --balance-data
    --rollout-seed 1024
    --use-fault-tolerance
    --use-streaming-dataset
    --use-health-check
    --rollout-health-check-timeout 360
    --rollout-health-check-max-consecutive-failures 3
)
PERF_ARGS=(
    --tensor-model-parallel-size 4
    --pipeline-model-parallel-size 1
    --context-parallel-size 2
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --micro-batch-size 1
    --seq-length 32768
    --use-dynamic-batch-size
    --max-tokens-per-gpu 30720
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.'
    --no-rope-fusion
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
)
GRPO_ARGS=(
    --advantage-estimator grpo
    --entropy-coef 0.0
    --eps-clip 3e-4
    --eps-clip-high 4e-4
    --use-tis
    --tis-clip 2.0
    --tis-clip-low 0.0
    --get-mismatch-metrics
    --custom-tis-function-path relax.backends.megatron.loss.vanilla_tis_function
)
OPTIMIZER_ARGS=(
    --override-opt-param-scheduler
    --optimizer adam
    --lr "${LR:-1e-6}"
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95
    --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
)
MTP_ARGS=(
    --enable-mtp-training
    --mtp-num-layers 1
    --mtp-loss-scaling-factor 0.2
    --mtp-detach-paths embedding backbone lm-head
    --sglang-speculative-algorithm EAGLE
    --sglang-speculative-num-steps 1
    --sglang-speculative-eagle-topk 1
    --sglang-speculative-num-draft-tokens 2
    --sglang-mamba-radix-cache-strategy extra_buffer
)
SGLANG_ARGS=(
    --sglang-load-format "${SGLANG_LOAD_FORMAT:-dummy}"
    --rollout-num-gpus-per-engine 8
    --sglang-enable-dp-attention
    --sglang-dp-size 2
    --sglang-ep-size 8
    --sglang-router-policy round_robin
    --sglang-router-health-check-timeout-secs 360
    --sglang-server-concurrency 32
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.8}"
    --sglang-context-length 30048
    --sglang-max-total-tokens "${SGLANG_MAX_TOTAL_TOKENS:-262144}"
    --sglang-max-running-requests "${SGLANG_MAX_RUNNING_REQUESTS:-32}"
    --sglang-max-mamba-cache-size "${SGLANG_MAX_MAMBA_CACHE_SIZE:-128}"
    --sglang-moe-runner-backend triton
    --sglang-bf16-gemm-backend torch
    --sglang-linear-attn-prefill-backend triton
    --sglang-disable-prefill-cuda-graph
    --sglang-cuda-graph-max-bs-decode 32
)
GENRM_ARGS=(
    --genrm-model-path "${GENRM_DIR}"
    --genrm-num-gpus-per-engine 8
    # Each judge uses TP8 attention and EP8 Triton experts.
    --genrm-engine-config '{"mem_fraction_static":0.8,"cuda_graph_max_bs_decode":'"${GENRM_CUDA_GRAPH_MAX_BS}"',"disable_hybrid_swa_memory":true,"speculative_algorithm":null,"speculative_num_steps":null,"speculative_eagle_topk":null,"speculative_num_draft_tokens":null,"mamba_radix_cache_strategy":"auto","max_running_requests":1024,"dp_size":1,"pp_size":1,"ep_size":8,"enable_dp_attention":false,"moe_runner_backend":"triton","moe_a2a_backend":"none","bf16_gemm_backend":"auto","context_length":null,"max_total_tokens":null,"max_mamba_cache_size":null,"disable_cuda_graph":false,"disable_prefill_cuda_graph":true}'
    --genrm-sampling-config '{"temperature":0.3,"top_p":1.0,"top_k":-1,"max_response_len":8192}'
)
MISC_ARGS=(
    --bf16
    --attention-backend flash
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0.0
)
case "${QWEN4_MOE_PERMUTE_WARMUP:-1}" in
    1)
        MISC_ARGS+=(
            --custom-megatron-before-train-step-hook-path
            relax.utils.training.moe_permute_warmup.warmup_before_train_step
        )
        ;;
    0) ;;
    *) echo 'QWEN4_MOE_PERMUTE_WARMUP must be 0 or 1.' >&2; exit 2 ;;
esac
TRACKING_ARGS=(--use-metrics-service)
if [[ "${USE_CLEARML:-1}" == 1 ]]; then
    TRACKING_ARGS+=(
        --use-clearml
        --tb-project-name "${PROJECT_NAME}"
        --tb-experiment-name "${EXP_NAME}-${now}"
    )
fi

# Actors copy the prewarmed seed into independent local compiler caches.
TRAIN_ENV_ARGS=(
    FLA_TILELANG=0
    FLA_CACHE_MODE=disabled
    FLA_CACHE_RESULTS=1
    TRITON_CACHE_AUTOTUNING=1
    TORCH_SHOW_CPP_STACKTRACES=1
    "RELAX_AUTOTUNE_LOG_DIR=${SAVE_DIR}/${EXP_NAME}/autotune"
)
if [[ -n "${TRAIN_TRITON_CACHE_SEED_DIR}" ]]; then
    TRAIN_ENV_ARGS+=("RELAX_TRITON_CACHE_SEED_DIR=${TRAIN_TRITON_CACHE_SEED_DIR}")
fi
# Keep IPC diagnostics and reclamation opt-in without changing the RL settings.
for name in RELAX_COLOCATE_IPC_RECLAIM RELAX_DEBUG_IPC_MEMORY RELAX_DEBUG_IPC_MEMORY_HISTORY RELAX_DEBUG_IPC_FENCE_LOADER; do
    if [[ -n "${!name:-}" ]]; then
        TRAIN_ENV_ARGS+=("${name}=${!name}")
    fi
done
TRAIN_ENV_JSON=$(python3 -c 'import json, sys; print(json.dumps(dict(item.split("=", 1) for item in sys.argv[1:])))' "${TRAIN_ENV_ARGS[@]}")

TRAIN_ARGS=(
    python3 -m relax.entrypoints.train
    --resource "${RESOURCE}"
    --colocate
    --max-staleness 0
    --actor-num-nodes 8
    --actor-num-gpus-per-node 8
    --num-data-storage-units 1
    --distributed-timeout-minutes 120
    --train-env-vars "${TRAIN_ENV_JSON}"
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${MTP_ARGS[@]}"
    "${GENRM_ARGS[@]}"
    "${MISC_ARGS[@]}"
    "${TRACKING_ARGS[@]}"
    "$@"
)
if [[ "${DRY_RUN}" == 1 ]]; then
    python3 - "${TRAIN_ARGS[@]}" <<'PY_DRY'
import json
import os
import sys

funcs = json.loads(os.environ["DQA_REWARD_FUNCS"])
weights = json.loads(os.environ["DQA_REWARD_WEIGHTS"])
print(json.dumps({
    "argv": sys.argv[1:],
    "reward_count": len(funcs),
    "rewards": list(zip(funcs, weights)),
    "env_vars": {
        "GENRM_USE_NODE_LOCAL_PROXY": os.environ["GENRM_USE_NODE_LOCAL_PROXY"],
        "GENRM_USE_RAY_HANDLE": os.environ["GENRM_USE_RAY_HANDLE"],
        "GENRM_RAY_MAX_CONCURRENCY": os.environ["GENRM_RAY_MAX_CONCURRENCY"],
        "GENRM_RAY_REQUEST_TIMEOUT_S": os.environ["GENRM_RAY_REQUEST_TIMEOUT_S"],
        "RELAX_RESPONSE_ONLY_FP32_LOGITS": os.environ["RELAX_RESPONSE_ONLY_FP32_LOGITS"],
        "RELAX_GRPO_CHUNKED_MTP_LOSS": os.environ["RELAX_GRPO_CHUNKED_MTP_LOSS"],
        "RELAX_GRPO_CHUNKED_LM_HEAD": os.environ["RELAX_GRPO_CHUNKED_LM_HEAD"],
        "RELAX_QWEN38_PLE_STREAMED": os.environ["RELAX_QWEN38_PLE_STREAMED"],
        "QWEN38_PLE_CPU_OFFLOAD": os.environ["QWEN38_PLE_CPU_OFFLOAD"],
    },
}, indent=2))
PY_DRY
    exit 0
fi

# Forward DQA and model settings from the job driver to detached deployments.
RUNTIME_ENV_JSON=$(python3 - <<'PY_ENV'
import json
import os

runtime = json.loads(os.environ["RUNTIME_ENV_JSON"])
env = runtime.setdefault("env_vars", {})
# Preserve separate weight-version evidence from both rollout engines.
env["RAY_DEDUP_LOGS"] = "0"
env.pop("DQA_POSTERIOR_API_KEY", None)
names = {
    "CLEARML_CONFIG_FILE", "FLA_TILELANG", "MCORE_QSA_SPARSE_BACKEND", "NCCL_NVLS_ENABLE",
    "QWEN38_PLE_CPU_OFFLOAD",
    "RELAX_GRPO_CHUNKED_MTP_LOSS",
    "RELAX_GRPO_CHUNKED_LM_HEAD",
    "RAY_SERVE_QUEUE_LENGTH_RESPONSE_DEADLINE_S", "RELAX_RESPONSE_ONLY_FP32_LOGITS",
    "RELAX_ROLLOUT_HEALTHCHECK_TIMEOUT",
    "ROLLOUT_SERVE_MAX_ONGOING_REQUESTS", "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM",
    "SGLANG_VLM_CACHE_SIZE_MB",
}
for name, value in os.environ.items():
    if name in names or name.startswith(("DQA_", "GENRM_", "RELAX_QWEN38_")):
        env[name] = value
propagated = [*env.get("RELAX_PROPAGATE_ENV_VARS", "").split(","), *env]
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(dict.fromkeys(name for name in propagated if name))
print(json.dumps(runtime))
PY_ENV
)

SUBMIT_ARGS=(
    job submit
    --address="${RAY_JOBS_ADDRESS}"
    --entrypoint-num-cpus 1
)
if [[ -n "${RAY_NO_WAIT}" ]]; then
    SUBMIT_ARGS+=(--no-wait)
fi
if [[ -n "${WORKING_DIR:-}" ]]; then
    SUBMIT_ARGS+=(--working-dir "${WORKING_DIR}")
fi
if [[ -n "${SUBMISSION_ID:-}" ]]; then
    SUBMIT_ARGS+=(--submission-id "${SUBMISSION_ID}")
fi
SUBMIT_ARGS+=(
    --runtime-env-json="${RUNTIME_ENV_JSON}"
    --
    "${TRAIN_ARGS[@]}"
)
LOG_DIR="${LOG_DIR:-${SAVE_DIR}/logs}"
mkdir -p "${LOG_DIR}"
ray "${SUBMIT_ARGS[@]}" 2>&1 | tee "${LOG_DIR}/${EXP_NAME}-${now}.log"
