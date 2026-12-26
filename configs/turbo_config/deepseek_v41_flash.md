# DeepSeek V4.1 Flash SFT on 910C

The [training script](../../scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh) runs all 40 layers of the 1214 multimodal checkpoint on 16 hosts in one supernode. Each host exposes eight physical 910C cards as 16 logical NPUs, for 128 cards and 256 ranks.

## Prepare the environment

Use the [910C Turbo image built from Relax `d395405e`](https://github.com/redai-studio/Relax/blob/d395405ee94612360ecfa6dc8959856fe8abd4bc/docker/Dockerfile.npu_turbo) with CANN 9.2.0, PyTorch 2.13.0 and torch-npu 2.13.0. Start an idle Ray cluster with 16 NPU resources per host. Provide the same private admin key file on all hosts as described in the Dockerfile. Set `FSDPTURBO_ADMIN_KEY_FILE` if its location differs from the image default.

Run these commands from the Relax checkout on the Ray head. Mount Relax, the external FSDPTurbo checkout, the data and the weights at the same absolute paths on every host. Set `SHARED_DIR` to the absolute path of a shared directory outside Relax. Clone [FSDPTurbo `f8da83e0`](https://gitcode.com/Ascend/FSDPTurbo/commit/f8da83e00463c3253eb8d0ca873583c7a1831cf4) and apply the [V4.1 patch](../../docker/npu_patch/fsdp_turbo/deepseek_v41.patch) once.

```bash
set -eo pipefail
export FSDP_TURBO_ROOT="$(realpath "${SHARED_DIR:?Set SHARED_DIR}")/FSDPTurbo-f8da83e0"
git clone --single-branch --branch main https://gitcode.com/Ascend/FSDPTurbo.git "$FSDP_TURBO_ROOT"
git -C "$FSDP_TURBO_ROOT" checkout --detach f8da83e00463c3253eb8d0ca873583c7a1831cf4
patch_file="$PWD/docker/npu_patch/fsdp_turbo/deepseek_v41.patch"
git -C "$FSDP_TURBO_ROOT" apply --check "$patch_file"
git -C "$FSDP_TURBO_ROOT" apply "$patch_file"
```

For an unpatched baseline, stop after checkout and use the launch command below with `NUM_STEPS=3`. Large samples can exhaust memory in the eager Indexer. Wait for all actors to exit before applying the patch or switching checkouts.

The script puts this checkout first on the Ray driver's and workers' `PYTHONPATH`. The patch bounds the eager Indexer score buffer, reuses frozen selections during recomputation, avoids duplicate CP sorts and splits interleaved RoPE channels in pairs. It also reads sparse KV rows with `index_select` for eager MLA and waits for asynchronous KV gathers before calling fused MLA.

## Run SFT

Use the composite BF16 checkpoint with the original `config.json`, indexed safetensors, vision weights, Engram tables, tokenizer and native encoding files. The training data uses `messages`, `images` and optional `tools`. Set `MODEL_DIR`, `SFT_FILE`, `TRAIN_INTERFACE` and `MASTER_ADDR` for your cluster.

```bash
export HF_CHECKPOINT="$(realpath "${MODEL_DIR:?Set MODEL_DIR}")"
export DATA_PATH="$(realpath "${SFT_FILE:?Set SFT_FILE}")"
export GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE}"
export RAY_JOBS_ADDRESS="http://${MASTER_ADDR:?Set MASTER_ADDR to the Ray head}:8265"
export PYTHONPATH="$PWD:${MEGATRON_BRIDGE_SRC:-$HOME/Megatron-Bridge/src}:${MINDSPEED:-$HOME/MindSpeed}:${MEGATRON:-$HOME/Megatron-LM}${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
unset SAVE_DIR LOAD_PATH TURBO_CONFIG RAY_NO_WAIT USE_CLEARML MICRO_BATCH_SIZE RUNTIME_ENV_JSON
script=scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh
NUM_STEPS=8 DRY_RUN=1 bash "$script"
NUM_STEPS=8 bash "$script"
```

The [training configuration](deepseek_v41_flash.yaml) uses TP 1, KV CP 4, FSDP 64, EP 32 and expert FSDP 8. Each of the 64 data groups processes eight examples per update at GBS 512. The recipe uses up to 32,768 tokens per sequence, two ChunkMoE chunks, fused `torch.optim.AdamW`, zero weight decay and full-layer recomputation. It freezes the vision tower, aligner, image markers, router, Indexer and host Engram embedding table. MTP and checkpoint writes are off. This KV CP recipe supports training only.

For throughput, exclude the first update and divide total `perf/actor_train_tokens` by total `perf/actor_train_time` and 128 physical cards. For accuracy, include the first update and compare loss and pre-clipping gradient norm on the same completed batches.

## Optional CANN 9.3 preview

Use the same patched checkout. Install matching toolkit, A3 ops and NNAL packages (`9.3.0~weekly.20261216.01`) in a separate directory at the same local path on every host. Set `CANN_ROOT` to that directory in a clean shell with the cluster settings above. Keep CANN 9.2 directories out of the search paths. The preview enables AscendC compression, sparse MLA and mHC premix. Each CP rank processes its local queries in one call. Shared experts run alongside MoE communication. Length sorting allows up to two examples per microbatch within the token budget. GBS stays at 512 and whole-layer recomputation stays on. Keep the two Indexers, `inplace_rope` and `partial_rope` on the eager backend with KV CP.

```bash
source "${CANN_ROOT:?Set CANN_ROOT to the preview installation}/cann/set_env.sh"
source "$CANN_ROOT/nnal/atb/set_env.sh" --cxx_abi=1
export TURBO_CONFIG="$(mktemp "${SHARED_DIR:?Set SHARED_DIR}/v41-XXXXXXXX.yaml")"
export TORCH_EXTENSIONS_DIR="$(mktemp -d)"
export SGL_KERNEL_NPU_SKIP_STANDARD_OPP=1
export MICRO_BATCH_SIZE=2
RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os
from importlib.util import find_spec
from pathlib import Path

import yaml

config = yaml.safe_load(Path("configs/turbo_config/deepseek_v41_flash.yaml").read_text())
config["ops"].update(compressor="ascendc", sparse_flash_mla="ascendc", mhc_pre_sinkhorn_premix="ascendc")
config["model"]["long_sequence_chunking_plan"]["attention_query_tile"] = 0
config["model"]["enable_shared_expert_overlap"] = True
config["relax_performance"]["sft_length_sorted_rounds"] = True
Path(os.environ["TURBO_CONFIG"]).write_text(yaml.safe_dump(config, sort_keys=False))

keys = ("PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME",
        "ASCEND_OPP_PATH", "ASCEND_AICPU_PATH", "ATB_HOME_PATH", "TORCH_EXTENSIONS_DIR",
        "SGL_KERNEL_NPU_SKIP_STANDARD_OPP")
env = {key: os.environ[key] for key in keys}
env["LD_LIBRARY_PATH"] += os.pathsep + str(Path(find_spec("torch").origin).parent / "lib")
print(json.dumps({"env_vars": env}))
PY
)
export RUNTIME_ENV_JSON
NUM_STEPS=8 bash "$script"
```

The Ray job uses the preview libraries and a fresh extension cache. The SGLang flag prevents its bundled standard operators from overriding CANN's implementations. Two upstream sparse MLA tests return NaNs on this preview when they select fewer than the available top-k compressed keys. Keep the default Indexer settings and check loss and gradient norms against 9.2 on your data.
