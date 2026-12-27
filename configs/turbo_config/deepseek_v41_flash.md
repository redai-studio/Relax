# DeepSeek V4.1 Flash on 910C

Use the same 910C Turbo image on all 16 Ray hosts in one supernode. Each host exposes eight physical cards as 16 logical NPUs. The [Dockerfile](../../docker/Dockerfile.npu_turbo) installs CANN 9.3.0-beta.2 and [FSDPTurbo `64a85795`](https://gitcode.com/Ascend/FSDPTurbo/commit/64a857956aec27cb1d52e2316b2bfbe2a3ff086f) with the [training patch](../../docker/npu_patch/fsdp_turbo/fsdpturbo.patch).

The bundled image includes the Relax checkout at `/root/Relax`. If you build the Dockerfile directly, mount this checkout at `/root/Relax` on every host.

## Run multimodal SFT

Mount the composite BF16 checkpoint and the OpenSearch-VL SFT file at the same absolute paths on every host. The checkpoint includes the original configuration, indexed safetensors, vision weights, Engram tables, tokenizer and native encoding files. Each JSONL record contains `messages`, `images` and optional `tools`.

Run the [training script](../../scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh) once on the Ray head. Set the checkpoint directory, JSONL path and inter-host network interface for your cluster.

```bash
cd /root/Relax
MODEL_DIR=/path/to/checkpoint DATA_PATH=/path/to/train.jsonl \
GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE}" RAY_JOBS_ADDRESS=http://127.0.0.1:8265 \
bash scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh
```

The [recipe](deepseek_v41_flash.yaml) runs 50 updates with GBS 512, KV CP 4, FSDP 64 and EP 32. Relax sorts each global batch by length and distributes eight samples to each of 64 data groups. Microbatches hold up to two samples within a 32,768-token budget. All 40 layers use recomputation. AscendC handles compression, sparse MLA and mHC premix. The two Indexers and partial RoPE use eager execution. The optimizer is fused AdamW with zero weight decay. The vision tower, aligner, image markers, router, Indexer and host Engram table stay frozen. MTP and checkpoint writes are off.

Use `DRY_RUN=1` to inspect the command or `NUM_STEPS=8` for a short run. For throughput in token/s/card, divide the sum of `perf/actor_train_tokens` by the sum of `perf/actor_train_time` and by 128 physical cards, excluding the first update. Compare loss and pre-clipping gradient norm on the same batches from step one.

## Run multimodal GRPO

Run the [OpenR1MM recipe](../../examples/models/deepseek-v41/scripts/run-deepseek-v4.1-flash-1214-openr1mm-256xnpu.sh) once on the head of an idle 16-host Ray cluster. Use a 910C Turbo image built from the same Relax revision on every host. It needs the [SGLang patch](../../docker/npu_patch/fsdp_turbo/sglang.patch), [FSDPTurbo patch](../../docker/npu_patch/fsdp_turbo/fsdpturbo.patch) and [router with expert ID support](../../docker/patch/sglang-router/README.md). The Turbo Dockerfile installs the dependencies. Use a published image that also includes this checkout in `/root/Relax`. Launch from that directory with the image's Python environment.

Mount the composite BF16 checkpoint and the original OpenR1MM `stratified-eval128-v1` split on every host. The [reward function](../../examples/models/deepseek-v41/rewards/openr1mm.py) uses answers from the `label` column. Both `train.parquet` and `eval.parquet` must contain `prompt`, `image` and `label`. Keep the 128 holdout prompts separate.

```bash
export HF_CHECKPOINT="$(realpath "${MODEL_DIR:?Set MODEL_DIR to the 1214 checkpoint directory}")"
export DATA_DIR="$(realpath "${OPENR1MM_SPLIT:?Set OPENR1MM_SPLIT to the split directory}")"
export GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE to the inter-host interface}"
export RAY_JOBS_ADDRESS="http://${MASTER_ADDR:?Set MASTER_ADDR to the Ray head address}:8265"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset FSDP_TURBO_ROOT TURBO_CONFIG LOAD_PATH SAVE_DIR NUM_STEPS RAY_NO_WAIT
unset SGLANG_NPU_DSV41_FUSE_SINKHORN SGLANG_NPU_DSV41_FUSE_DECODE
script=examples/models/deepseek-v41/scripts/run-deepseek-v4.1-flash-1214-openr1mm-256xnpu.sh
sync_args=(--use-shard-p2p-weight-sync --shard-p2p-staging-buffer-size 128)
DRY_RUN=1 bash "$script" --skip-eval-before-train "${sync_args[@]}" --check-shard-p2p-weight-consistency
```

Start with four updates to check both weight publications. Run the 200-update command separately on fresh engines after the check passes. Both commands start from the HF checkpoint and skip the initial evaluation.

```bash
NUM_STEPS=4 bash "$script" --skip-eval-before-train "${sync_args[@]}" --check-shard-p2p-weight-consistency

NUM_STEPS=200 bash "$script" --skip-eval-before-train "${sync_args[@]}"
```

To evaluate the original policy and check the first two weight publications in the same run, use the command below instead. Set `NUM_STEPS` to the desired number of updates. Leaving `SAVE_DIR` unset disables checkpointing, so an interrupted run loses training progress.

```bash
NUM_STEPS=200 bash "$script" "${sync_args[@]}" --check-shard-p2p-weight-consistency
```

The [GRPO configuration](deepseek_v41_flash_grpo.yaml) samples eight replies per prompt for 64 prompts per update (GBS 512). Each sequence allows 2,048 prompt tokens and 6,144 response tokens. Every ten updates the engines answer each holdout prompt once at temperature zero.

| Phase   | Settings                                                                                                                                                                                                                                                                    |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Rollout | Eight engines with 32 ranks each, EP 32, attention DP 4 and round-robin routing. Eager prefill and BF16 decode graphs for batch sizes 8 and 16. The `ascend_ops` backend uses MC2 for decode.                                                                               |
| Actor   | TP 1, KV CP 2, EP 32, FSDP 64, expert FSDP 8 and vocabulary parallelism 128. Each of the 128 data groups receives four replies. Dynamic batching uses 4,096 tokens per KV rank. The actor replays the six expert IDs per token from all 40 layers for scoring and training. |
| Memory  | The actor and rollout engines share the devices in separate phases. FSDP offloads shards to the host and uses fused CPU AdamW. Keep the engine CPU backup enabled so frozen weights survive offload.                                                                        |

The actor uses AscendC compression, sparse attention and mHC. ChunkMoE splits tokens into two chunks, overlaps the shared expert with dispatch and combine, and reuses dispatch splits during layer recomputation. The script sets `SGL_KERNEL_NPU_SKIP_STANDARD_OPP=1` only on training workers. Rollout needs the SGLang operator vendor.

The actor recomputes each layer and keeps its inputs on the NPU with `memory.recompute_plan.swap_inputs: false`. FSDP still offloads shards to the CPU. Its `pin_memory: false` setting applies only to those shards. Enabling input offload can request additional 2 GiB blocks of pinned host memory per rank. Check both host memory and peak NPU memory on long replies before changing this setting.

### Check weight sync and training

Shard P2P needs HIXL. The script sets `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1` on both sides for contiguous BF16 expert weights in ND format. It keeps the native loader for parameters that need packing or conversion, including mHC, compressor and normalization weights. To use native sync throughout, omit the P2P flags and start fresh engines. Native sync uses shared memory and NZ expert weights.

The script sets `RELAX_SHARD_P2P_HIXL_MAX_ACTIVE_CHANNELS=1` only in rollout workers when Shard P2P is enabled. The engines receive remote writes and broadcast the shards across replicas. Limiting HIXL stream use on the receivers leaves room for decode graphs. Keep the actor setting unset. Each actor can write to multiple peers and needs a transfer slot per peer.

Look for `Shard P2P mode=unified` and `transport=hixl scatter=triton` in the logs. The reported `direct_pct` divides direct bytes by all registered parameter bytes in one replica, including frozen weights. With the consistency check enabled, expect two `consistency_check PASSED` messages with `mismatches=0`. The first compares the initial weights with native loading. The second checks the first updated policy. Exclude both audits and graph capture from steady-state timing.

Verify that the optimizer completes each step and the next rollout uses the updated weights. Compare training reward and holdout accuracy separately. `train_rollout_logprob_abs_diff` measures the mean absolute difference between actor and rollout log probabilities over the same valid response tokens. For end-to-end throughput, divide total response tokens by the elapsed time for those updates and by 128 physical cards. Report evaluation time separately.

The managed engines share a job-scoped admin key. To supply your own, mount the same non-empty file with mode `0600` on every host and set `FSDPTURBO_ADMIN_KEY_FILE` to its path. An explicit path must resolve to a private file. Checkpoints are disabled by default. To save, set `SAVE_DIR` to a shared path and choose a fresh `EXP_NAME`. The script writes to `$SAVE_DIR/$EXP_NAME` every 200 updates by default and retains one actor checkpoint. Leave space for the new checkpoint before the previous one is removed.

### Compare rollout settings

The script enables two switches before graph capture. Both default to off outside this recipe.

- `SGLANG_NPU_DSV41_FUSE_SINKHORN` fuses the 4×4 mHC normalization.
- `SGLANG_NPU_DSV41_FUSE_DECODE` overlaps residual and shared expert computation, fuses partial RoPE, reuses attention metadata, skips padded expert rows and gathers expert IDs across layers. Before replaying the 8- or 16-row BF16 graph, one kernel updates both sets of compressed KV indices. Inside the graph, inverse RoPE masks padded rows. Adjacent mHC sublayers share a kernel for the residual update and the next input, preserving the intermediate BF16 rounding.

Run each command separately with fresh engines. Keep weight sync and routing fixed when measuring the decode kernels. Changing the router can change request placement and sampled responses.

```bash
# Sinkhorn only
SGLANG_NPU_DSV41_FUSE_DECODE=0 NUM_STEPS=4 bash "$script" --skip-eval-before-train "${sync_args[@]}"

# Both decode switches
NUM_STEPS=4 bash "$script" --skip-eval-before-train "${sync_args[@]}"

# Both switches with cache-aware routing
NUM_STEPS=4 bash "$script" --skip-eval-before-train "${sync_args[@]}" --sglang-router-policy cache_aware
```

Set `SGLANG_NPU_DSV41_FUSE_SINKHORN=0` to disable both kernel switches. Explicit worker settings for these switches in `RUNTIME_ENV_JSON` take precedence over shell settings.
