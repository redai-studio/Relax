# DeepSeek V4.1 Flash SFT on 910C

The [SFT script](../../scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh) and [training configuration](deepseek_v41_flash.yaml) run the 40-layer 1214 model on a single supernode with 16 hosts. Each host exposes eight physical 910C cards as 16 logical NPUs, for 128 cards and 256 ranks in total.

The recipe uses the BF16 multimodal checkpoint with all 384 routed experts and the complete vision tower. It disables MTP and freezes the vision tower, aligner, image markers, router, indexer and host Engram embedding table.

## Environment

Use the PyTorch 2.13 environment from [Dockerfile.npu_turbo](../../docker/Dockerfile.npu_turbo) on every host. The script puts the image's `$HOME/FSDPTurbo` checkout (revision `86c476bd` with the image's compatibility changes) first on `PYTHONPATH`. Keep Megatron-LM, Megatron-Bridge's `src` directory and MindSpeed on `PYTHONPATH` for the Relax argument parser.

This revision takes the attention, indexer, vision and activation switches under `model`. The `ops` mapping selects the two mHC implementations. The original image checks for both premix and post kernels. Keep both operations on `eager` for the baseline. The optimized configuration below selects Triton for Sinkhorn and AscendC for the post operation. It uses the Triton kernels shipped with the 910C image.

FSDPTurbo handles KV AllGather and chunked loss. Labels shift before sharding, so the preceding shard predicts each supervised token at a shard boundary. Host Engram tables are sharded over the expert parallel group.

## Run SFT

Use a dedicated, idle Ray cluster with 16 logical NPUs per host. Run the following commands once on the Ray head from the Relax root. All workers need the same paths to Relax, the checkpoint and the data. Keep the composite `config.json`, tokenizer, native encoding files, vision weights, Engram tables and indexed safetensors together. The script reads `messages` and `images` from JSONL or Parquet and uses the native 1214 supervision mask.

```bash
export HF_CHECKPOINT="$(realpath "${MODEL_DIR:?Set MODEL_DIR to the 1214 checkpoint directory}")"
export DATA_PATH="$(realpath "${SFT_FILE:?Set SFT_FILE to the training file}")"
export GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE to the shared inter-host interface}"
export RAY_JOB_ADDRESS="http://${MASTER_ADDR:?Set MASTER_ADDR to the Ray head address}:8265"
```

Keep the original frozen Engram tables and their scales. The default 50-step benchmark starts from the initial weights without checkpoint I/O. The script sets up the Ray job environment and skips cluster cleanup. `DRY_RUN=1` prints the training command without contacting Ray.

```bash
unset FSDP_TURBO_ROOT SAVE_DIR LOAD_PATH TURBO_CONFIG RAY_NO_WAIT USE_CLEARML NUM_STEPS MICRO_BATCH_SIZE RUNTIME_ENV_JSON
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
script=scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh
DRY_RUN=1 bash "$script"
bash "$script"
```

The training plan uses TP 1, KV CP 4, FSDP 64, EP 32, expert FSDP 8 and vocabulary parallelism 128. Four ranks share each example. The 64 data groups process eight examples each per optimizer step with a default microbatch of one. Set `MICRO_BATCH_SIZE` to cap the number of examples per microbatch. The 8,192-token budget per rank covers a 32,768-token example. The run uses fused `torch.optim.AdamW` on NPU with FP32 moments, a 1,000-step cosine schedule, seed 1234, shuffled data, two in-flight SFT steps, manual GC every step and 1,024-row attention tiles. It prefetches one layer of parameters in each direction and offloads recomputation inputs. Sparse attention runs in eager mode.

For a quick check, run `NUM_STEPS=3 bash "$script"`. The run follows the step count across epoch boundaries. Extra training arguments after the script name apply to both the preview and the Ray job. For a throughput comparison, keep the same input file and seed, discard the warm-up step and divide the sum of `perf/actor_train_tokens` by the sum of `perf/actor_train_time` over steps 2–50. Use the sum of `perf/train_time` and `perf/train_wait_time` for throughput including waits. Divide by 128 for per-card rates.

## Reproduce on an earlier 910C image

Use the same Relax revision for both measurements. For the baseline, run `NUM_STEPS=2 bash "$script"` with the FSDPTurbo bundled in the original PyTorch 2.13 image. Keep the image's compatibility changes. The initial baseline completed two steps and timed out in the AI CPU `Index` operator on step 3. When the Relax training path changes, measure this baseline again before comparing the FSDPTurbo patch.

In FSDPTurbo, the optimized NPU fallback gathers sparse KV rows with `index_select`. This keeps multi-dimensional indexing off the AI CPU, preserves the masked positions and accumulates gradients for repeated rows. Frozen host Engram tables skip the backward lookup so their sparse gradients cannot affect the global clipping coefficient. On NPU, eager attention distributes masked positions across KV rows so zero gradients do not all target row zero. The CP indexer also gathers candidate keys by row and sorts bounded integer positions in FP32. Score ranking and tie order stay unchanged. The AscendC mHC post wrapper loads its forward and backward kernels independently, as in [upstream FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo/commit/0c7545e84781778f73774c923c5bd234e1520440). On a rebuilt image, set `ops.mhc_pre_sinkhorn_premix: triton` and `ops.mhc_post: ascendc` in a copy of the recipe and export its path as `TURBO_CONFIG`. During layer recomputation, KV CP reuses the eager Indexer's selections from that forward pass when its auxiliary loss is disabled. The Triton backend reuses FSDPTurbo's HC split and Sinkhorn kernel. V4.1 still mixes with the previous sublayer's coefficients. The device context uses `torch.accelerator.device_index` on PyTorch 2.13. The candidate gather also distributes masked reads over key rows. These scores are excluded before ranking. RoPE views adjacent channels in pairs for the backward pass. Experts exchange rows in projection precision and accumulate the returned rows in FP32.

Images built from this revision of `Dockerfile.npu_turbo` already include the changes. On the earlier image only, set up the same shell variables as above, including `script`. From the updated Relax root, copy the image package to a fresh shared directory and apply only the affected files. This leaves the original checkout intact.

```bash
set -eo pipefail
FSDP_TURBO_ROOT="$(mktemp -d "${SHARED_DIR:?Set SHARED_DIR outside any Git checkout}/v41-turbo.XXXXXXXX")"
export FSDP_TURBO_ROOT
cp -a "$HOME/FSDPTurbo/fsdp_turbo" "$FSDP_TURBO_ROOT/"
patch_file="$PWD/docker/npu_patch/fsdp_turbo/fsdpturbo.patch"
files=(--include='fsdp_turbo/models/deepseek/deepseek_v41/*' --include='fsdp_turbo/ops/cpu/rope.py' --include='fsdp_turbo/ops/cpu/sparse_attention.py' --include='fsdp_turbo/ops/mhc/mhc_ascendc.py' --include='fsdp_turbo/ops/mhc/mhc_eager.py' --include='fsdp_turbo/ops/triton/utils.py')
git -C "$FSDP_TURBO_ROOT" apply --check "${files[@]}" "$patch_file"
git -C "$FSDP_TURBO_ROOT" apply "${files[@]}" "$patch_file"
export TURBO_CONFIG="$FSDP_TURBO_ROOT/deepseek_v41_flash.yaml"
sed -e 's/^  mhc_pre_sinkhorn_premix: eager$/  mhc_pre_sinkhorn_premix: triton/' \
    -e 's/^  mhc_post: eager$/  mhc_post: ascendc/' configs/turbo_config/deepseek_v41_flash.yaml > "$TURBO_CONFIG"
grep -qx '  mhc_pre_sinkhorn_premix: triton' "$TURBO_CONFIG"
grep -qx '  mhc_post: ascendc' "$TURBO_CONFIG"
NUM_STEPS=3 bash "$script"
```

Use the same initial weights and data order for both runs. Check the input and supervised token counts at each step before comparing loss and gradient norm. Exclude step 1 from throughput and divide the remaining input tokens by the sum of `actor_train_time` over the same steps. Divide by 128 for tokens per physical card per second.

## Save and resume

Set `SAVE_DIR` to a shared directory and choose a fresh `EXP_NAME` for each independent run. The recipe saves model shards, AdamW state, the learning rate scheduler and the SFT data cursor under `$SAVE_DIR/$EXP_NAME`. SFT writes its data cursor before the first model checkpoint. To protect an existing run, the script accepts a non-empty output directory only when `LOAD_PATH` points to that same experiment root.

The recipe saves every 25 steps by default and at the end of training. Allow several TiB per checkpoint and leave room for the next save before older checkpoints are pruned.

Run these commands in order, waiting for the first Ray job to finish. The first job saves after step 2. The second reads the latest complete checkpoint and trains steps 3 and 4 without writing another checkpoint.

```bash
export EXP_NAME="deepseek-v41-resume-$(date +%Y%m%d-%H%M%S)"
ckpt_root="${SHARED_DIR:?Set SHARED_DIR to a shared filesystem path}/checkpoints"
SAVE_DIR="$ckpt_root" SAVE_INTERVAL=2 NUM_STEPS=2 bash "$script"
LOAD_PATH="$ckpt_root/$EXP_NAME" NUM_STEPS=4 bash "$script"
```

`NUM_STEPS` is the total target across runs. Set both `LOAD_PATH` and `SAVE_DIR` to keep saving during resumed training. Keep the original `HF_CHECKPOINT` for frozen Engram rows, the same input data and the same training plan. Resume from a checkpoint that includes the first and second moments of AdamW. Set `USE_CLEARML=1` to enable ClearML and the metrics service.

Use distributed checkpoints (DCP) for `--save` and `--load`. Keep `model.engram_storage_backend: host_offload` and the Engram embedding freeze rule. Legacy HF checkpoints and HF export are unsupported.

## Evaluation

The FSDPTurbo revision in the image supports KV-AllGather only during training. For periodic SFT evaluation with `--eval-interval`, use a plan with `kv_allgather_parallel_size: 1` and adjust the batch size for the new data parallel degree.
