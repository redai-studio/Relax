#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Full 40-layer Qwen4-35B-A3B SFT on one node with eight NPUs or CUDA GPUs.
# Load Qwen4 MoE checkpoints through the FSDPTurbo Qwen4-Exp adapter.
# The default Turbo plan keeps the frozen PLE n-gram table on CPU.
# Usage: bash scripts/training/sft/run-qwen4-35B-A3B-sft-fsdp-turbo-8xnpu.sh [train_file ...]
# Set TEST_FILE and HF_CHECKPOINT. Set TRAIN_FILE when passing no training paths.
# Set RESTART_LOCAL_RAY=1 to force-stop Ray before starting a fresh local head.

set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
: "${TEST_FILE:?Set TEST_FILE to the SFT evaluation dataset}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the Qwen4 checkpoint directory}"
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX_ROOT/configs/turbo_config/qwen4_35b_a3b_cp1_8npu.yaml}"
SAVE_DIR="${SAVE_DIR:-$RELAX_ROOT/checkpoints/qwen4-35b-a3b-sft}"
LOG_DIR="${LOG_DIR:-$RELAX_ROOT/log}"
EXP_NAME="${EXP_NAME:-qwen4-35b-a3b-sft-fsdp-turbo-8xnpu}"

if (( $# == 0 )); then
    set -- "${TRAIN_FILE:?Set TRAIN_FILE or pass training paths as arguments}"
fi
HF_CHECKPOINT="$(realpath -e -- "$HF_CHECKPOINT")"
TURBO_CONFIG="$(realpath -e -- "$TURBO_CONFIG")"
SAVE_DIR="$(realpath -m -- "$SAVE_DIR")"
LOG_DIR="$(realpath -m -- "$LOG_DIR")"

MEGATRON="${MEGATRON:-$HOME/Megatron-LM}"
MINDSPEED="${MINDSPEED:-$HOME/MindSpeed}"
MEGATRON_BRIDGE_SRC="${MEGATRON_BRIDGE_SRC:-$HOME/Megatron-Bridge/src}"
FSDPTURBO_DIR="${FSDPTURBO_DIR:-$HOME/FSDPTurbo}"
export PYTHONPATH="$RELAX_ROOT${FSDPTURBO_DIR:+:$FSDPTURBO_DIR}${MEGATRON_BRIDGE_SRC:+:$MEGATRON_BRIDGE_SRC}${MINDSPEED:+:$MINDSPEED}${MEGATRON:+:$MEGATRON}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 RAY_DEDUP_LOGS=0
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
    export ASCEND_COREDUMP_SIGNAL="${ASCEND_COREDUMP_SIGNAL:-none}"
    export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-63000-63150}"
    export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-64000-64150}"
    export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
    export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
else
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
fi

HF_CHECKPOINT="$(python3 - "$HF_CHECKPOINT" "$TURBO_CONFIG" "$LOG_DIR" <<'PYCHECK'
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

# Native extensions can log through stdout. Reserve the captured stream for the path.
checkpoint_output = os.fdopen(os.dup(sys.stdout.fileno()), "w")
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

source, turbo_config, log_dir = map(Path, sys.argv[1:])
config = json.loads((source / "config.json").read_text())
model_type = config.get("model_type")
if model_type not in {"qwen4_moe", "qwen4_exp"} or config["text_config"]["num_hidden_layers"] != 40:
    sys.exit("Expected the full 40-layer Qwen4-35B-A3B checkpoint.")

try:
    from fsdp_turbo.models.qwen.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration
    from relax.backends.fsdp_turbo.turbo_config_utils import load_turbo_config, validate_turbo_config
    from transformers import AutoConfig

    plan = load_turbo_config(str(turbo_config))
    validate_turbo_config(plan, allow_cp=True, native_cp=True)
except ImportError as exc:
    sys.exit(f"Use a Relax training environment with the FSDPTurbo Qwen4-Exp adapter: {exc}")

if plan.model.num_hidden_layers != 40 or plan.distributed.fully_shard_parallel_size != 8:
    sys.exit("Expected a 40-layer FSDPTurbo plan with 8 FSDP ranks.")

checkpoint = source
if model_type == "qwen4_moe":
    # The official checkpoint shares the Qwen4-Exp layout. Give the legacy
    # adapter a separate config and reuse the original checkpoint files.
    config["model_type"] = "qwen4_exp"
    config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    config["text_config"]["model_type"] = "qwen4_exp_text"
    if config.get("vision_config") is not None:
        config["vision_config"]["model_type"] = "qwen4_exp_vision"

    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(mkdtemp(prefix="qwen4_sft_", dir=log_dir))
    checkpoint.chmod(0o755)
    for path in source.iterdir():
        if path.name == "config.json":
            continue
        (checkpoint / path.name).symlink_to(path)
    (checkpoint / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Using FSDPTurbo Qwen4 checkpoint view at {checkpoint}", file=sys.stderr)

hf_config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
if hf_config.model_type != Qwen4ExpForConditionalGeneration.config_class.model_type:
    sys.exit("The Qwen4 checkpoint does not match the FSDPTurbo adapter.")
with checkpoint_output:
    print(checkpoint, file=checkpoint_output)
PYCHECK
)"

DATA_PATHS="$(python3 - "$LOG_DIR" "$TEST_FILE" "$@" <<'PYDATA'
import json
from pathlib import Path
import sys
from tempfile import mkdtemp


def prepare(log_dir, inputs):
    output_dir = None
    paths = []
    for name, raw_path in inputs:
        path = Path(raw_path).expanduser().resolve(strict=True)
        if not path.is_file() or path.suffix not in {".jsonl", ".parquet"}:
            sys.exit(f"Expected a JSONL or Parquet dataset: {path}")
        if path.suffix == ".jsonl":
            paths.append(str(path))
            continue

        import pyarrow as pa
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        schema = parquet.schema_arrow
        if "messages" in schema.names:
            paths.append(str(path))
            continue
        if not {"prompt", "images", "reward_model"}.issubset(schema.names):
            sys.exit(f"{path}: expected messages or Geo3K prompt, images and reward_model columns")
        if output_dir is None:
            log_dir.mkdir(parents=True, exist_ok=True)
            output_dir = Path(mkdtemp(prefix="geo3k-sft-", dir=log_dir))
        output = output_dir / f"{name}.parquet"
        output_schema = pa.schema([
            ("messages", schema.field("prompt").type),
            schema.field("images"),
        ])
        with pq.ParquetWriter(output, output_schema, use_dictionary=False) as writer:
            for batch in parquet.iter_batches(
                batch_size=128, columns=["prompt", "images", "reward_model"], use_threads=False
            ):
                rows = []
                for row in batch.to_pylist():
                    answer = (row["reward_model"] or {}).get("ground_truth")
                    if not isinstance(answer, str) or not answer.strip():
                        sys.exit(f"{path}: missing reward_model.ground_truth")
                    messages = [*row["prompt"], {"role": "assistant", "content": answer}]
                    rows.append({"messages": messages, "images": row["images"]})
                writer.write_table(pa.Table.from_pylist(rows, schema=output_schema))
        print(f"Prepared {name}: {parquet.metadata.num_rows} rows at {output}", file=sys.stderr)
        paths.append(str(output))
    return paths


inputs = [("eval", sys.argv[2])]
inputs.extend((f"train-{i}", path) for i, path in enumerate(sys.argv[3:]))
eval_path, *train_paths = prepare(Path(sys.argv[1]), inputs)
print(json.dumps(train_paths))
print(eval_path)
PYDATA
)"
mapfile -t DATA_ARGS <<< "$DATA_PATHS"
PROMPT_DATA="${DATA_ARGS[0]}"
EVAL_DATA="${DATA_ARGS[1]}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
DASHBOARD="${RAY_DASHBOARD_ADDRESS:-http://$MASTER_ADDR:8265}"
if [[ -z "${RAY_DASHBOARD_ADDRESS:-}${RAY_ADDRESS:-}${RELAX_ENTRYPOINT_MODE:-}" && "$MASTER_ADDR" == 127.0.0.1 ]]; then
    if [[ "${RESTART_LOCAL_RAY:-0}" == 1 ]] ||
        ! timeout 5 ray job list --address="$DASHBOARD" >/dev/null 2>&1; then
        ulimit -n 65535
        if [[ "${RESTART_LOCAL_RAY:-0}" == 1 ]]; then
            ray stop --force
        fi
        RAY_ACCELERATOR_ARGS=()
        if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
            RAY_ACCELERATOR_ARGS+=(--resources='{"NPU": 8}')
        fi
        ray start --head --node-ip-address "$MASTER_ADDR" --port 8260 \
            --dashboard-host=0.0.0.0 --dashboard-port=8265 --disable-usage-stats \
            "${RAY_ACCELERATOR_ARGS[@]}"
    fi
fi

RUNTIME_ENV_JSON="$(python3 - <<'PYENV'
import json
import os

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON") or "{}")
env = runtime.setdefault("env_vars", {})
env.setdefault("RAY_OVERRIDE_JOB_RUNTIME_ENV", "1")
for key in ("PYTHONPATH", "PYTHONUNBUFFERED", "RAY_DEDUP_LOGS", "HCCL_SOCKET_IFNAME",
            "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "ASCEND_COREDUMP_SIGNAL",
            "HCCL_HOST_SOCKET_PORT_RANGE", "HCCL_NPU_SOCKET_PORT_RANGE",
            "HCCL_CONNECT_TIMEOUT", "PYTORCH_NPU_ALLOC_CONF", "LD_LIBRARY_PATH",
            "ASCEND_HOME_PATH", "ASCEND_OPP_PATH", "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"):
    if key in os.environ:
        env[key] = os.environ[key]
print(json.dumps(runtime))
PYENV
)"
LOSS_ARGS=()
if [[ "${CALC_PER_TOKEN_LOSS:-1}" != 0 ]]; then
    LOSS_ARGS+=(--calculate-per-token-loss)
fi
FREEZE_ARGS=(--freeze-params-name-list '(^|\.)ngram_embedding\.')
if [[ "${FREEZE_INDEXER_VISUAL:-1}" == 1 ]]; then
    FREEZE_ARGS+=('(^|\.)self_attn\.indexer\.' '^model\.visual\.')
fi

mkdir -p -- "$LOG_DIR"
cd -- "$RELAX_ROOT"
TRAIN_COMMAND=(
    python3 -m relax.entrypoints.train
    --resource '{"sft":[1,0],"actor":[1,8]}'
    --nnodes 1
    --num-gpus-per-node 8
    --sft-max-in-flight-steps 4
    --num-data-storage-units 8
    --train-backend fsdp_turbo
    --turbo-config "$TURBO_CONFIG"
    --max-tokens-per-gpu 40960
    --seq-length 40960
    # --sft-oversize-strategy skip
    --hf-checkpoint "$HF_CHECKPOINT"
    --save "$SAVE_DIR"
    --save-interval 100
    --num-rollout "${NUM_STEPS:-50}"
    --loss-type sft
    --prompt-data "$PROMPT_DATA"
    --input-key messages
    --tool-key tools
    --apply-chat-template
    --apply-chat-template-kwargs '{"preserve_thinking":true}'
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num "${IMAGE_MAX_TOKEN_NUM:-1024}"
    --conversation-key-map '{"from":"role","value":"content","human":"user","gpt":"assistant"}'
    --global-batch-size "${GLOBAL_BATCH_SIZE:-128}"
    --seed 1234
    --sft-prefetch-num-workers 16
    --sft-prefetch-buffer-size 512
    --eval-prompt-data geo3k "$EVAL_DATA"
    --eval-interval 20
    --colocate
    --use-health-check
    "${LOSS_ARGS[@]}" "${FREEZE_ARGS[@]}"
)

# Pass a POSIX shell command directly to the SDK. The CLI applies Windows argument quoting.
python3 -u - "$DASHBOARD" "$RUNTIME_ENV_JSON" "${WORKING_DIR:-}" "${RAY_NO_WAIT:-0}" "${TRAIN_COMMAND[@]}" \
    <<'PYRAY' 2>&1 | tee "$LOG_DIR/$EXP_NAME-$(date +%Y-%m-%d-%H-%M-%S).log"
import asyncio
import json
import shlex
import sys

from ray.job_submission import JobSubmissionClient, JobStatus

address, encoded_env, working_dir, no_wait, *command = sys.argv[1:]
runtime_env = json.loads(encoded_env)
if working_dir:
    runtime_env["working_dir"] = working_dir

client = JobSubmissionClient(address)
job_id = client.submit_job(entrypoint=shlex.join(command), runtime_env=runtime_env)
print(f"Ray job submitted: {job_id}", flush=True)

if no_wait != "1":
    async def stream_logs():
        async for chunk in client.tail_job_logs(job_id):
            print(chunk, end="", flush=True)

    asyncio.run(stream_logs())
    status = client.get_job_status(job_id)
    print(f"Ray job {job_id} status: {status.value}", flush=True)
    if status != JobStatus.SUCCEEDED:
        print(client.get_job_info(job_id).message, file=sys.stderr)
        sys.exit(1)
PYRAY
