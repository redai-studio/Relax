# DeepSeek V4.1 Flash SFT on two 910C hosts

The [training script](../../scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-32xnpu.sh) reads the native 1214 multimodal checkpoint. It trains decoder layers 0–3 with all 384 routed experts, keeps the full vision tower and disables MTP. Layers 0–1 use sliding windows, layer 2 produces compressed KV and index entries, and layer 3 reuses them. The vision tower, aligner, image markers, router, indexer and host Engram embedding table stay frozen.

## Prepare FSDPTurbo

Use the Torch 2.13 and Transformers 5.19 environment from [Dockerfile.npu_turbo](../../docker/Dockerfile.npu_turbo). The image's default FSDPTurbo revision predates this adapter. From the Relax root, prepare a separate checkout on a shared filesystem mounted at the same path on both hosts.

```bash
export FSDP_TURBO_ROOT="$PWD/../FSDPTurbo-v41"
git clone https://gitcode.com/Ascend/FSDPTurbo.git "$FSDP_TURBO_ROOT"
git -C "$FSDP_TURBO_ROOT" checkout --detach 30b5dfb7c40e247ae77a3ba7903dc6c2514c8abc
git -C "$FSDP_TURBO_ROOT" apply --check "$PWD/docker/npu_patch/fsdp_turbo/deepseek_v41.patch"
git -C "$FSDP_TURBO_ROOT" apply "$PWD/docker/npu_patch/fsdp_turbo/deepseek_v41.patch"
```

The patch defers the custom FSDP import for native FSDP and uses a flat row lookup for eager sparse attention. It only affects this checkout. Keep Megatron-LM, Megatron-Bridge's `src` directory and MindSpeed on `PYTHONPATH` for the Relax argument parser.

## Run SFT

Start with an existing Ray cluster exposing 16 logical NPUs per host. Both hosts need the same absolute paths for Relax, FSDPTurbo, the checkpoint and the dataset. Set `HF_CHECKPOINT` to the original directory containing the composite `config.json`, tokenizer, native encoding files and indexed safetensors. Set `DATA_PATH` to a JSONL or Parquet file with `messages` and `images`. Relax uses the native 1214 template and supervision mask. The loader reads local rows from FP8 weights, packed FP4 experts and the host Engram table without creating a converted checkpoint.

```bash
export HF_CHECKPOINT="$(realpath "${MODEL_DIR:?Set MODEL_DIR to the 1214 checkpoint directory}")"
export DATA_PATH="$(realpath "${SFT_FILE:?Set SFT_FILE to the training file}")"
export GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE to the inter-host interface on both nodes}"
export RAY_JOB_ADDRESS="http://${MASTER_ADDR:?Set MASTER_ADDR to the Ray head address}:8265"
script=scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-32xnpu.sh
DRY_RUN=1 bash "$script"
RAY_NO_WAIT=1 bash "$script"
```

The [plan](deepseek_v41_flash_4l.yaml) uses FSDP 32, EP 32, KV context parallelism 2 and vocabulary parallelism 16. Each pair of KV ranks consumes one sample, giving 16 distinct samples per optimizer step. The script runs 14 steps by default with a sequence limit of 8192 and a microbatch of one. Set `NUM_STEPS` to change the run length. The cosine schedule spans 1000 steps independently of the smoke run length. BF16 forward computation uses FP32 master shards and fused AdamW on device. This plan targets the four-layer SFT run only.

## Checkpointing and evaluation

Keep `model.engram_storage_backend: host_offload` and the Engram embedding freeze rule. Use the default distributed checkpoint (DCP) format for `--save` and `--load`. On resume, each rank reads its frozen Engram rows from the original `--hf-checkpoint`, so keep that directory unchanged. Legacy HF checkpoints and HF export are unsupported.

The pinned FSDPTurbo version supports KV-AllGather only during training. For periodic SFT evaluation with `--eval-interval`, use a plan with `kv_allgather_parallel_size: 1` and adjust the batch size for the new data parallel degree.
