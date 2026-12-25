# DeepSeek V4.1 Flash SFT on 910C

The [training script](../../scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh) runs all 40 layers of the 1214 multimodal checkpoint on 16 hosts in one supernode. Each host exposes eight physical 910C cards as 16 logical NPUs, for 128 cards and 256 ranks.

## Prepare the environment

Use the [910C Turbo image built from Relax `d395405e`](https://github.com/redai-studio/Relax/blob/d395405ee94612360ecfa6dc8959856fe8abd4bc/docker/Dockerfile.npu_turbo) with CANN 9.2.0, PyTorch 2.13.0 and torch-npu 2.13.0. Start an idle Ray cluster with 16 NPU resources per host. Provide the same private admin key file on all hosts as described in the Dockerfile. Set `FSDPTURBO_ADMIN_KEY_FILE` if its location differs from the image default.

Run the following commands on the Ray head from the Relax checkout. Mount Relax, the external FSDPTurbo checkout, the data and the weights at the same absolute paths on every host. Set `SHARED_DIR` to a shared directory outside Relax and clone once.

```bash
set -eo pipefail
export FSDP_TURBO_ROOT="$(realpath "${SHARED_DIR:?Set SHARED_DIR}")/FSDPTurbo-961d259a"
git clone --single-branch --branch main https://gitcode.com/Ascend/FSDPTurbo.git "$FSDP_TURBO_ROOT"
git -C "$FSDP_TURBO_ROOT" checkout --detach 961d259a25f3feec92aafada22e09d43a98ec603
```

The script puts this checkout first on the Ray driver's and workers' `PYTHONPATH`. Keep the image's installed packages unchanged. The [V4.1 patch](../../docker/npu_patch/fsdp_turbo/deepseek_v41.patch) applies only to this revision. It bounds the Indexer score temporary, reuses frozen selections during recomputation, gathers sparse KV rows with `index_select`, avoids repeated CP sorting, rotates interleaved RoPE channels and returns expert outputs in BF16 before FP32 accumulation.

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
```

For a baseline, run `NUM_STEPS=3 bash "$script"` on the clean checkout. Wait for the job to finish and the actors to exit before changing the shared source. For the optimized run, apply the patch once and start from the same checkpoint.

```bash
patch_file="$PWD/docker/npu_patch/fsdp_turbo/deepseek_v41.patch"
git -C "$FSDP_TURBO_ROOT" apply --check "$patch_file"
git -C "$FSDP_TURBO_ROOT" apply "$patch_file"
NUM_STEPS=8 bash "$script"
```

The [training configuration](deepseek_v41_flash.yaml) uses TP 1, KV CP 4, FSDP 64, EP 32 and expert FSDP 8. The 64 data groups each process eight examples per update at GBS 512. The recipe uses 32,768-token sequences, fused `torch.optim.AdamW`, zero weight decay and full-layer recomputation. It freezes the vision tower, aligner, image markers, router, Indexer and host Engram embedding table. MTP and checkpoint writes are off. KV CP supports training only in this recipe.

For throughput, exclude the first update and divide total `perf/actor_train_tokens` by total `perf/actor_train_time` and 128 physical cards. For accuracy, include the first update and compare loss and pre-clipping gradient norm on the same completed batches.
