# DeepSeek V4.1 Flash SFT on 910C

Choose the recipe by the number of logical devices exposed to Ray. Each host has eight physical 910C cards and exposes 16 logical devices.

| Recipe                                                                                                                                | Hosts | Cards | Logical devices | Sequence limit | Global batch | Steps |
| ------------------------------------------------------------------------------------------------------------------------------------- | ----: | ----: | --------------: | -------------: | -----------: | ----: |
| [First four layers](../../scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-32xnpu.sh) · [YAML](deepseek_v41_flash_4l.yaml) |     2 |    16 |              32 |          8,192 |           16 |    14 |
| [All 40 layers](../../scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh) · [YAML](deepseek_v41_flash_40l.yaml)   |    16 |   128 |             256 |         32,768 |          512 |    50 |

Both recipes use the 1214 multimodal checkpoint, all 384 routed experts and the complete vision tower. They disable MTP and freeze the vision tower, aligner, image markers, router, indexer and host Engram embedding table. The four-layer run covers layers 0–3. Layers 0–1 use sliding windows, layer 2 produces compressed KV and index entries, and layer 3 reuses them.

## Prepare FSDPTurbo

Use the Torch 2.13 and Transformers 5.19 environment from [Dockerfile.npu_turbo](../../docker/Dockerfile.npu_turbo). The image's default FSDPTurbo revision predates this adapter. From the Relax root, prepare a separate checkout on a shared filesystem mounted at the same path on all hosts.

```bash
export FSDP_TURBO_ROOT="$PWD/../FSDPTurbo-v41"
git clone https://gitcode.com/Ascend/FSDPTurbo.git "$FSDP_TURBO_ROOT"
git -C "$FSDP_TURBO_ROOT" checkout --detach 30b5dfb7c40e247ae77a3ba7903dc6c2514c8abc
git -C "$FSDP_TURBO_ROOT" apply --check "$PWD/docker/npu_patch/fsdp_turbo/deepseek_v41.patch"
git -C "$FSDP_TURBO_ROOT" apply "$PWD/docker/npu_patch/fsdp_turbo/deepseek_v41.patch"
```

The patch applies only to this checkout and defers the custom FSDP import when using native FSDP. Keep Megatron-LM, Megatron-Bridge's `src` directory and MindSpeed on `PYTHONPATH` for the Relax argument parser.

With KV context parallelism, each shard gathers only the sliding-window boundary for raw KV when it covers the window. Compressed KV still uses the full group. The eager indexer ranks keys stably in query tiles and skips keys that no query in a tile can see. When the indexer loss is disabled, each block reuses its own selection during activation recomputation. The MoE return exchange keeps the expert output dtype and accumulates routes in FP32.

## Run SFT

Use a dedicated, idle Ray cluster with 16 logical NPUs per host. Run the following commands once on the Ray head from the Relax root. All workers need the same absolute paths for the two checkouts, the checkpoint and the data. Keep the composite `config.json`, tokenizer, native encoding files, vision weights, Engram tables and indexed safetensors together. The examples take a JSONL or Parquet file with `messages` and `images` and use the native 1214 supervision mask.

```bash
export HF_CHECKPOINT="$(realpath "${MODEL_DIR:?Set MODEL_DIR to the 1214 checkpoint directory}")"
export DATA_PATH="$(realpath "${SFT_FILE:?Set SFT_FILE to the training file}")"
export GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE to the shared inter-host interface}"
export RAY_JOB_ADDRESS="http://${MASTER_ADDR:?Set MASTER_ADDR to the Ray head address}:8265"
```

### Full model on 256 logical devices

Use a single supernode and the BF16 multimodal checkpoint for the 50-step benchmark. Keep the original frozen Engram tables and their scales. Start from the initial weights with the supplied YAML and no checkpoint I/O. The script sets up the Ray job environment and skips cluster cleanup. `DRY_RUN=1` prints the training command without contacting Ray.

```bash
unset SAVE_DIR LOAD_PATH TURBO_CONFIG RAY_NO_WAIT USE_CLEARML NUM_STEPS MICRO_BATCH_SIZE RUNTIME_ENV_JSON
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True RELAX_SFT_SELECTIVE_LOGITS=1
script=scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh
DRY_RUN=1 bash "$script"
bash "$script"
```

The [40-layer plan](deepseek_v41_flash_40l.yaml) uses TP 1, KV CP 4, FSDP 64, EP 32, expert FSDP 8 and vocabulary parallelism 128. Four ranks share each example. The 64 data groups process eight examples each per optimizer step with a microbatch of one. The 8,192-token budget per rank covers a 32,768-token example. The run uses fused `torch.optim.AdamW` on NPU with FP32 moments, a 1,000-step cosine schedule, seed 1234, shuffled data, two in-flight SFT steps, manual GC every step and 1,024-row attention tiles. It prefetches one layer of parameters in each direction and offloads recomputation inputs. The plan selects the eager backend for sparse attention and mHC premix.

For a quick check, run `NUM_STEPS=3 bash "$script"`. The run follows the step count across epoch boundaries. Extra training arguments after the script name apply to both the preview and the Ray job. For a throughput comparison, keep the same input file and seed, discard the warm-up step and divide the sum of `perf/actor_train_tokens` by the sum of `perf/actor_train_time` over steps 2–50. Use the sum of `perf/train_time` and `perf/train_wait_time` for throughput including waits. Divide by 128 for per-card rates.

#### Save and resume

Set `SAVE_DIR` to a shared directory and choose a fresh `EXP_NAME` for each independent run. The recipe saves model shards, AdamW state, the learning rate scheduler and the SFT data cursor under `$SAVE_DIR/$EXP_NAME`. SFT writes its data cursor before the first model checkpoint. To protect an existing run, the script accepts a non-empty output directory only when `LOAD_PATH` points to that same experiment root.

The recipe saves every 25 steps by default and at the end of training. One 256-die checkpoint of the 40-layer model took about 6.02 TiB. Allow room for the new checkpoint before older checkpoints are pruned.

Run these commands in order, waiting for the first Ray job to finish. The first job saves after step 2. The second reads the latest complete checkpoint and trains steps 3 and 4 without writing another checkpoint.

```bash
export EXP_NAME="deepseek-v41-resume-$(date +%Y%m%d-%H%M%S)"
ckpt_root="${SHARED_DIR:?Set SHARED_DIR to a shared filesystem path}/checkpoints"
SAVE_DIR="$ckpt_root" SAVE_INTERVAL=2 NUM_STEPS=2 bash "$script"
LOAD_PATH="$ckpt_root/$EXP_NAME" NUM_STEPS=4 bash "$script"
```

`NUM_STEPS` is the total target across runs. Set both `LOAD_PATH` and `SAVE_DIR` to keep saving during resumed training. Keep the original `HF_CHECKPOINT` for frozen Engram rows, the same input data and the same training plan. Resume from a checkpoint that includes the first and second moments of AdamW. Set `USE_CLEARML=1` to enable ClearML and the metrics service.

### First four layers on 32 logical devices

The four-layer run accepts the original quantized 1214 checkpoint. The loader reads local rows from FP8 weights, packed FP4 experts and the host Engram table without converting the entire checkpoint.

```bash
script=scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-32xnpu.sh
DRY_RUN=1 bash "$script"
RAY_NO_WAIT=1 bash "$script"
```

The [plan](deepseek_v41_flash_4l.yaml) uses FSDP 32, EP 32, KV context parallelism 2 and vocabulary parallelism 16. Each pair of KV ranks consumes one sample, giving 16 distinct samples per optimizer step. The script runs 14 steps by default with a sequence limit of 8192 and a microbatch of one. Set `NUM_STEPS` to change the run length. The cosine schedule spans 1000 steps independently of the smoke run length. BF16 forward computation uses FP32 master shards and fused AdamW on device. This plan targets the four-layer SFT run only.

## Throughput options for the four-layer run

The script enables `RELAX_SFT_SELECTIVE_LOGITS=1`. With KV context parallelism and chunked loss, Relax selects prediction rows from CPU supervision masks. A shard with no targets keeps one ignored row to participate in the loss reduction. Set `RELAX_SFT_SELECTIVE_LOGITS=0` to use FSDPTurbo's default chunked loss. It filters ignored rows on the device when a shard contains both valid and ignored targets. A fully ignored shard still projects all its rows.

Set `MICRO_BATCH_SIZE` to cap the number of examples per microbatch. The default plan has one example per data rank, so a larger cap requires more examples per rank to have an effect. With `--calculate-per-token-loss`, KV partners batch similar lengths under the per-rank padded token budget. For sample-mean training, Relax uses one example per microbatch because the native head returns a single token mean for the batch. Evaluation can still batch examples.

To change the number of query rows processed together, add the following entry to the existing `model` section of the YAML plan. Inline JSON accepts the same fields. The default is 256 rows. A larger tile reduces the number of attention calls, but it can use more device memory and change floating-point results. Compare both throughput and gradients on the same batches.

```yaml
model:
  long_sequence_chunking_plan:
    attention_query_tile: 1024
```

If Python garbage collection stalls workers during a training step, add `--manual-gc --manual-gc-interval 1` to `SFT_ARGS` in the script. The actor then runs a full collection at the start of each training step. A positive interval counts steps starting with the first. An interval of zero skips periodic collections. The final collection and the default collections around SFT evaluation still run. The example keeps automatic collection.

For longer sequences, FSDPTurbo can offload recomputation inputs with `memory.recompute_plan.swap_inputs`. Relax releases the swap buffers at the end of each optimizer step. The example leaves this off.

## Checkpointing and evaluation

Keep `model.engram_storage_backend: host_offload` and the Engram embedding freeze rule. Use the default distributed checkpoint (DCP) format for `--save` and `--load`. On resume, each rank reads its frozen Engram rows from the original `--hf-checkpoint`, so keep that directory unchanged. Legacy HF checkpoints and HF export are unsupported.

The pinned FSDPTurbo version supports KV-AllGather only during training. For periodic SFT evaluation with `--eval-interval`, use a plan with `kv_allgather_parallel_size: 1` and adjust the batch size for the new data parallel degree.
