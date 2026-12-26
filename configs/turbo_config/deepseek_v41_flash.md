# DeepSeek V4.1 Flash SFT on 910C

Use the same 910C Turbo image on all 16 Ray hosts in one supernode. The [Dockerfile](../../docker/Dockerfile.npu_turbo) installs CANN 9.3.0-beta.2 and [FSDPTurbo `64a85795`](https://gitcode.com/Ascend/FSDPTurbo/commit/64a857956aec27cb1d52e2316b2bfbe2a3ff086f) with the [training patch](../../docker/npu_patch/fsdp_turbo/fsdpturbo.patch). Use the Relax source bundled in the image. Each host exposes eight physical cards as 16 logical NPUs.

Mount the composite BF16 checkpoint and the OpenSearch-VL SFT file at the same absolute paths on every host. The checkpoint includes the original configuration, indexed safetensors, vision weights, Engram tables, tokenizer and native encoding files. Each JSONL record contains `messages`, `images` and optional `tools`.

Run the [training script](../../scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh) once on the Ray head. Set the checkpoint directory, JSONL path and inter-host network interface for your cluster.

```bash
cd /root/Relax
MODEL_DIR=/path/to/checkpoint DATA_PATH=/path/to/train.jsonl \
GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE}" RAY_JOBS_ADDRESS=http://127.0.0.1:8265 \
bash scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh
```

The [recipe](deepseek_v41_flash.yaml) runs 50 updates with GBS 512, KV CP 4, FSDP 64 and EP 32. Each of the 64 data groups sorts eight samples by length and forms microbatches of up to two samples within a 32,768-token budget. All 40 layers use recomputation. AscendC handles compression, sparse MLA and mHC premix. The two Indexers and partial RoPE use eager execution. The optimizer is fused AdamW with zero weight decay. The vision tower, aligner, image markers, router, Indexer and host Engram table stay frozen. MTP and checkpoint writes are off.

Use `DRY_RUN=1` to inspect the command or `NUM_STEPS=8` for a short run. For throughput in token/s/card, divide the sum of `perf/actor_train_tokens` by the sum of `perf/actor_train_time` and by 128 physical cards, excluding the first update. Compare loss and pre-clipping gradient norm on the same batches from step one.

## Run multimodal GRPO

The [GRPO script](../../examples/models/deepseek-v41/scripts/run-deepseek-v4.1-flash-1214-openr1mm-256xnpu.sh) pairs the [GRPO configuration](deepseek_v41_flash_grpo.yaml) with the [OpenR1MM reward](../../examples/models/deepseek-v41/rewards/openr1mm.py). Build the image from this revision with the [SGLang patch](../../docker/npu_patch/fsdp_turbo/sglang.patch), [FSDP Turbo patch](../../docker/npu_patch/fsdp_turbo/fsdpturbo.patch) and [router](../../docker/patch/sglang-router/README.md). The router preserves expert IDs during generation. The default weight update uses BF16 experts in NZ format. The optional [Shard P2P path](#enable-shard-p2p-weight-sync) uses contiguous BF16 experts in ND format.

Run once from the Relax root on an idle Ray head. Every host needs the same absolute paths. Point `MODEL_DIR` at the composite BF16 checkpoint and `OPENR1MM_SPLIT` at the `stratified-eval128-v1` directory containing `train.parquet` and `eval.parquet`. Both files use `prompt`, `image` and `label` columns. Keep the 128 evaluation examples separate from training.

```bash
export HF_CHECKPOINT="$(realpath "${MODEL_DIR:?Set MODEL_DIR to the 1214 checkpoint directory}")"
export DATA_DIR="$(realpath "${OPENR1MM_SPLIT:?Set OPENR1MM_SPLIT to the split directory}")"
export GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE to the shared inter-host interface}"
export RAY_JOB_ADDRESS="http://${MASTER_ADDR:?Set MASTER_ADDR to the Ray head address}:8265"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
unset FSDP_TURBO_ROOT TURBO_CONFIG LOAD_PATH SAVE_DIR RAY_NO_WAIT NUM_STEPS
unset SGLANG_NPU_DSV41_FUSE_SINKHORN SGLANG_NPU_DSV41_FUSE_DECODE
script=examples/models/deepseek-v41/scripts/run-deepseek-v4.1-flash-1214-openr1mm-256xnpu.sh
DRY_RUN=1 bash "$script"
```

Run `NUM_STEPS=2 bash "$script"` to exercise a complete update and the next rollout. Run `bash "$script"` on an idle cluster for a fresh 200-update job. Each update samples eight replies for each of 64 prompts (GBS 512). Each sequence allows 2,048 prompt tokens and 6,144 response tokens. The holdout runs every ten updates with one reply per prompt at temperature zero.

| Phase       | Configuration                                                                                                                                                                                            |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Training    | TP 1, KV CP 2, EP 32, FSDP 64, expert FSDP 8, vocabulary parallelism 128. The 128 data groups process four samples each with microbatch size one. FSDP offloads shards to the host and uses fused AdamW. |
| Rollout     | Eight colocated SGLang engines with 32 ranks each, EP 32 and attention DP 4. Decode graphs cover batch sizes 8 and 16. Prefill runs eagerly.                                                             |
| Weight sync | By default, each engine receives one dense copy per host and complete local BF16 expert projections through shared memory. Keep the engine CPU backup enabled so frozen weights survive offload.         |

This recipe uses round-robin routing to distribute 512 requests across eight engines. For batches with shared prefixes, compare `--sglang-router-policy cache_aware` on your workload. Routing changes request placement and can change sampled replies.

The recipe enables two SGLang switches before capturing the BF16 decode graphs on 910C. Both default to off outside this recipe. `SGLANG_NPU_DSV41_FUSE_SINKHORN=1` fuses the 4×4 mHC normalization. With Sinkhorn enabled, `SGLANG_NPU_DSV41_FUSE_DECODE=1` overlaps residual and shared expert computation, fuses partial RoPE, reuses attention metadata, skips padded expert rows and gathers all 40 layers of expert IDs together for routing replay. Prefill, actor training and weight synchronization use the same paths in both runs.

Run each command separately on an idle cluster. Restart the engines when changing the switches so the graphs capture the selected implementation.

```bash
# Sinkhorn alone, with cache-aware routing
SGLANG_NPU_DSV41_FUSE_DECODE=0 NUM_STEPS=4 bash "$script" --skip-eval-before-train --sglang-router-policy cache_aware

# Full decode optimizations and round-robin routing
NUM_STEPS=4 bash "$script" --skip-eval-before-train
```

To disable both kernel switches, set `SGLANG_NPU_DSV41_FUSE_SINKHORN=0`. Explicit worker settings in `RUNTIME_ENV_JSON` take precedence over shell settings.

Check that each optimizer step completes and the next rollout uses the updated weights. Compare training reward and holdout accuracy separately. `train_rollout_logprob_abs_diff` averages the absolute difference between the actor and rollout log probabilities over valid response tokens. It compares the two paths on the same generated replies.

Checkpoint writes are disabled by default. To save, set `SAVE_DIR` to a shared path and choose a fresh `EXP_NAME`. The script writes to `$SAVE_DIR/$EXP_NAME` with a default interval of 200 updates and retains one actor checkpoint. Allow space for a complete new checkpoint before the previous one is removed.

### Enable Shard P2P weight sync

Use a 910C image with HIXL and the SGLang patch from this revision on every host. Start fresh engines when changing layouts. The script sets `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1` on training and rollout workers when you pass `--use-shard-p2p-weight-sync`. Keep `FSDPTURBO_SYNC_CPU_SHM=1` for weights that require native loading, including normalization, mHC and compressor parameters.

```bash
# First run after a model, topology or image change
NUM_STEPS=4 bash "$script" --skip-eval-before-train \
    --use-shard-p2p-weight-sync --check-shard-p2p-weight-consistency

# Subsequent runs with the same layout
bash "$script" --use-shard-p2p-weight-sync
```

Look for `Shard P2P mode=unified` and `transport=hixl scatter=triton` in the bound schedule. The logged `direct_pct` uses all registered parameter bytes in one rollout replica as the denominator, including frozen weights.

For V4.1 the consistency check compares the initial publication and the first trained policy with native loading. It clears only the parameters written by the native loader before each replay, then compares fingerprints across all device parameters. Expect two `consistency_check PASSED` messages with `mismatches=0`. Exclude these checks and graph capture from steady-state timing.
