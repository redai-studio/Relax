#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4 text SFT on 2 x 8 H800. Set MODEL_DIR, DATA_PATH (JSONL with messages) and optionally SAVE_DIR.
# Experimental Hopper recipe for the b35a2c75 image, TP1/CP8 and one long sequence per microbatch.
# Chunkwise GDN changes the order of state accumulation and can change expert routing.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${SCRIPT_DIR}/../../entrypoint/ray-job.sh"
fi
source "${SCRIPT_DIR}/../../models/qwen4-35B-A3B.sh"

HF_CHECKPOINT=${HF_CHECKPOINT:-${MODEL_DIR:?Set MODEL_DIR or HF_CHECKPOINT}}
DATA_PATH=${DATA_PATH:-${DATA_DIR:?Set DATA_DIR or DATA_PATH}/train.jsonl}
NUM_STEPS=${NUM_STEPS:-30}
SEQ_LENGTH=${SEQ_LENGTH:-262144}
CP_SIZE=8

CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
    --trust-remote-code
    --megatron-to-hf-mode bridge
    # The SFT checkpoint signature includes this value even for text-only data.
    --image-max-token-num "${IMAGE_MAX_TOKEN_NUM:-1024}"
)
if [[ -n "${SAVE_DIR:-}" ]]; then
    # Resume from the same native directory even when --save is overridden.
    native_save="$SAVE_DIR/native"
    overrides=("$@")
    for ((i = 0; i < ${#overrides[@]}; i++)); do
        case "${overrides[i]}" in
            --save) native_save=${overrides[i+1]:?Missing directory after --save} ;;
            --save=*) native_save=${overrides[i]#--save=} ;;
        esac
    done
    CKPT_ARGS+=(
        --load "$native_save"
        --save "$native_save"
        --save-hf "$SAVE_DIR/hf-{rollout_id}"
        --save-interval "$NUM_STEPS"
    )
fi

RESOURCE_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,16]}'
    --actor-num-nodes 2
    --actor-num-gpus-per-node 8
    --num-data-storage-units 2
    --colocate
)

SFT_ARGS=(
    --loss-type sft
    --prompt-data "$DATA_PATH"
    --input-key messages
    --tool-key tools
    --apply-chat-template
    --apply-chat-template-kwargs '{"preserve_thinking":true}'
    --seq-length "$SEQ_LENGTH"
    --rollout-max-context-len "$SEQ_LENGTH"
    --num-rollout "$NUM_STEPS"
    --global-batch-size "${GLOBAL_BATCH_SIZE:-256}"
    --micro-batch-size 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu "$((SEQ_LENGTH / CP_SIZE))"
    --calculate-per-token-loss
    --sft-oversize-strategy skip
    --per-rank-fetch
    --sft-max-in-flight-steps 2
    --sft-prefetch-num-workers 1
    --sft-prefetch-buffer-size 2
    --sft-prefetch-chunk-size 1
    --sft-tq-timeout-minutes 90
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list 'self_attention\.indexer\.' 'per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$'
)

PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 2
    --context-parallel-size "$CP_SIZE"
    --linear-cp-mode chunkwise
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --overlap-grad-reduce
    --overlap-param-gather
)

MOE_ARGS=(
    --moe-grouped-gemm
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    --moe-flex-dispatcher-num-sms 96
    --moe-shared-expert-overlap
    # UltraEP reserves two slots per EP rank for replicas of hot experts.
    --moe-enable-ultraep
    --moe-num-redundant-experts-per-rank 2
)

PERF_ARGS=(
    --no-offload-train
    --no-rope-fusion
    --attention-backend flash
    --qkv-format thd
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --empty-unused-memory-level 1
    --recompute-loss-function
    --sft-chunked-logits
    --sft-logits-chunk-size 2048
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR:-1e-5}"
    --lr-decay-style constant
    --weight-decay 0.01
    --adam-beta1 0.9
    --adam-beta2 0.999
    --clip-grad 1
    --use-distributed-optimizer
    --use-precision-aware-optimizer
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --overlap-cpu-optimizer-d2h-h2d
)

# The image already has the Relax patches. Apply only the experiment deltas
# to private copies shared by this job's driver and both workers.
RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os
import shutil
import subprocess
import tempfile
from importlib.util import find_spec
from pathlib import Path

repo = Path(os.environ["RELAX"]).resolve()
patches = repo / "scripts/training/sft/qwen4-256k"
runtime = Path(tempfile.mkdtemp(prefix="qwen4-runtime-", dir=repo.parent))
sources = {
    "megatron": Path(os.environ["MEGATRON"]) / "megatron/core",
    "fla": Path(find_spec("fla").origin).parent,
}
for package, source in sources.items():
    target = runtime / "megatron/core" if package == "megatron" else runtime / "fla"
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(["git", "apply", "--no-index", patches / f"{package}.patch"], cwd=runtime, check=True)

env = json.loads(os.environ["RUNTIME_ENV_JSON"])
env["env_vars"]["PYTHONPATH"] = f"{runtime}:{env['env_vars']['PYTHONPATH']}"
print(json.dumps(env))
PY
)

train_env=$(python3 - <<'PY'
import json
import os

env = {
    "QWEN38_PLE_CPU_OFFLOAD": "1",
    "RELAX_QWEN38_PLE_SHARDED": "1",
    "RELAX_SFT_FUSED_LINEAR_CE": "1",
    "INDEXER_ROPE_NEOX_STYLE": "0",
    # Hopper QSA: DoSA selection, grouped CP attention and CSR backward.
    "MCORE_QSA_SPARSE_BACKEND": "id_sparse",
    "RELAX_QWEN38_QSA_COMMUNITY_BACKEND": "mixed",
    "RELAX_QWEN38_QSA_CP": "1",
    "RELAX_QWEN38_QSA_MIXED_LONG_BACKEND": "grouped_cp",
    "RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD": "1",
    "RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K": "32",
    "RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES": "3",
    "RELAX_QWEN38_QSA_FUSED_SELECTOR": "0",
    "RELAX_QWEN38_QSA_FUSED_ATTENTION": "0",
    "RELAX_QWEN38_QSA_LOCAL_QUERY": "1",
    "RELAX_QWEN38_QSA_CPU_LAYOUT": "1",
    "RELAX_QWEN38_QSA_SPARSE_BLOCKMASK": "1",
    "RELAX_QWEN38_QSA_RECOMPUTE_REPLAY": "1",
    "RELAX_QWEN38_QSA_SELECTOR_BACKEND": "dosa",
    "QWEN38_DOSA_VARIANT": "boundary",
    "QWEN38_DOSA_INTERVAL_CONFIG": json.dumps({
        "coarse_rows": 128,
        "coarse_keys": 128,
        "chunk_rows": 1024,
        "compact_tile": 1024,
        "refine_tile": 64,
        "capacity": 256,
        "half_scores": True,
        "boundary_reuse_topk": True,
    }),
    "RELAX_QWEN38_HC_FUSED_COMBINE": "1",
    "RELAX_QWEN38_HC_TRITON_MIX": "1",
    "RELAX_QWEN38_FLA_CONV_CACHE_REUSE": "1",
    "RELAX_QWEN38_GDN_OUTPUT_SAFE_CONFIG": "1",
    "NVTE_USE_CUTLASS_GROUPED_GEMM": "1",
    "CUBLASLT_HEURISTICS_CACHE_CAPACITY": "32768",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
}
for name in ("NCCL_IB_DISABLE", "NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME"):
    if name in os.environ:
        env[name] = os.environ[name]
print(json.dumps(env))
PY
)

MISC_ARGS=(
    --seed 1234
    --bf16
    --attention-dropout 0
    --hidden-dropout 0
    --train-env-vars "$train_env"
)

ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS:-http://127.0.0.1:8265}" \
    --submission-id "${SUBMISSION_ID:-qwen4-sft-256k-$(date +%Y%m%d-%H%M%S)}" \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    -- python3 -m relax.entrypoints.train \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${RESOURCE_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${PARALLEL_ARGS[@]}" \
    "${MOE_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${MISC_ARGS[@]}" \
    "$@"
