# DeepSeek V4.1 Flash on 910C

Use the same [910C Turbo image](../../docker/Dockerfile.npu_turbo) on all 16 Ray hosts in one supernode. Each host exposes eight physical cards as 16 logical NPUs.

Build the image from this revision. The [HyperMulticore patch](../../docker/npu_patch/fsdp_turbo/fused_ops/hyper-multicore.patch) leaves mHC tiling registration to CANN. An older wheel can register the same functions twice and produce non-finite values.

Use the matching Relax checkout at `/root/Relax` on every host. Mount it there if the image does not include Relax. Mounting the checkout alone does not update the installed wheels.

## Run multimodal SFT

Mount the composite BF16 checkpoint and the OpenSearch-VL SFT file at the same absolute paths on every host. The checkpoint includes the original configuration, indexed safetensors, vision weights, Engram tables, tokenizer and native encoding files. Each JSONL record contains `messages`, `images` and optional `tools`.

Run the [training script](../../scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh) once on the Ray head. Set the checkpoint directory, JSONL path and inter-host network interface for your cluster.

```bash
cd /root/Relax
MODEL_DIR=/path/to/checkpoint DATA_PATH=/path/to/train.jsonl \
GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE}" RAY_JOBS_ADDRESS=http://127.0.0.1:8265 \
bash scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh
```

The [recipe](deepseek_v41_flash.yaml) runs 50 updates with GBS 512, KV CP 4, FSDP 64 and EP 32. Relax sorts each global batch by length and distributes eight samples to each of 64 data groups. Training skips samples that exceed 32,768 tokens after multimodal expansion. A microbatch holds up to four samples and 36,864 tokens after padding, or 9,216 tokens per rank with KV CP 4. Data groups can use different sample counts per microbatch while keeping the same number of forward and backward passes. Relax runs manual garbage collection every four updates. All 40 layers use recomputation. AscendC handles compression, sparse MLA and mHC premix. The two Indexers and partial RoPE use eager execution. The optimizer is fused AdamW with zero weight decay. The vision tower, aligner, image markers, router, Indexer and host Engram table stay frozen. MTP and checkpoint writes are off.

KV CP 4 supports training only. For evaluation, copy the YAML file, set `distributed.kv_allgather_parallel_size: 1` and `ops.sparse_flash_mla: eager`, and pass the copy via `TURBO_CONFIG`. With KV CP 1, the fused kernel cannot apply the mask for right-padded sequences.

Use `DRY_RUN=1` to inspect the command or `NUM_STEPS=8` for a short run. Read per-card training throughput from `perf/actor_train_tok_per_s_per_card`. For a multi-step average, exclude the first update and divide total input tokens by total Actor training time and 128 physical cards. `perf/mfu/actor_train` uses the per-die BF16 peak and all 256 logical devices. Compare loss and pre-clipping gradient norm on the same batches from step one.

## Run multimodal GRPO

Run the [OpenR1MM recipe](../../examples/models/deepseek-v41/scripts/run-deepseek-v4.1-flash-1214-openr1mm-256xnpu.sh) once on the Ray head. Use the Turbo image and matching checkout described above. The image includes the [SGLang patch](../../docker/npu_patch/fsdp_turbo/sglang.patch), [FSDPTurbo patch](../../docker/npu_patch/fsdp_turbo/fsdpturbo.patch) and [router with expert ID support](../../docker/patch/sglang-router/README.md).

Mount the composite 1214 BF16 checkpoint and the OpenR1MM `stratified-eval128-v1` directory at the same paths on all 16 hosts. Both `train.parquet` and `eval.parquet` need `prompt`, `image` and `label` columns. The [reward function](../../examples/models/deepseek-v41/rewards/openr1mm.py) compares the generated answer with `label`. Keep the 128 evaluation prompts out of training.

```bash
cd /root/Relax
export MODEL_DIR=/path/to/checkpoint DATA_DIR=/path/to/stratified-eval128-v1
export GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE}"
export RAY_JOBS_ADDRESS=http://127.0.0.1:8265
script=examples/models/deepseek-v41/scripts/run-deepseek-v4.1-flash-1214-openr1mm-256xnpu.sh
sync_args=(--use-shard-p2p-weight-sync --shard-p2p-staging-buffer-size 128)
DRY_RUN=1 bash "$script" "${sync_args[@]}"
```

Run four updates to check Shard P2P against native loading at initialization and after the first optimizer step. Once both checks pass, start the 200-update run on fresh engines. It evaluates the initial policy before sampling training replies. For native shared-memory sync, omit the Shard P2P flags and the consistency check.

```bash
NUM_STEPS=4 bash "$script" --skip-eval-before-train "${sync_args[@]}" --check-shard-p2p-weight-consistency

NUM_STEPS=200 bash "$script" "${sync_args[@]}"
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

The actor and policy engines must load the same checkpoint directory. Symlinks to that directory work, but separate copies are rejected. FSDPTurbo skips frozen weights such as the vision tower and Engram tables even on the first sync.

With rollout offload and `--sglang-config`, every policy engine must report `enable_weights_cpu_backup=true` after group overrides. A missing or disabled backup stops the first sync before generation pauses.

The recipe sets `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1` on both sides so both sync paths use contiguous BF16 expert weights in ND format. Shard P2P requires HIXL and uses the native loader for parameters that need packing or conversion, including mHC, compressor and normalization weights. The consistency check clears only the parameters written by the native loader. Frozen weights stay at their original checkpoint values.

The script sets `RELAX_SHARD_P2P_HIXL_MAX_ACTIVE_CHANNELS=1` only in rollout workers when Shard P2P is enabled. The engines receive remote writes and broadcast the shards across replicas. Limiting HIXL stream use on the receivers leaves room for decode graphs. Keep the actor setting unset. Each actor can write to multiple peers and needs a transfer slot per peer.

Look for `Shard P2P mode=unified` and `transport=hixl scatter=triton` in the logs. The reported `direct_pct` divides direct bytes by all registered parameter bytes in one replica, including frozen weights. With the consistency check enabled, expect two `consistency_check PASSED` messages with `mismatches=0`. The first compares the initial weights with native loading. The second checks the first updated policy. Exclude both audits and graph capture from steady-state timing.

Verify that the optimizer completes each step and the next rollout uses the updated weights. Compare training reward and holdout accuracy separately. `train_rollout_logprob_abs_diff` measures the mean absolute difference between actor and rollout log probabilities over the same valid response tokens. For end-to-end throughput, divide total response tokens by the elapsed time for those updates and by 128 physical cards. Report evaluation time separately.

Both routed and shared experts clip BF16 projections before SiLU when the model specifies a positive `swiglu_limit`. A missing routed expert clip can produce large token-level log probability errors even before the first update. Check `train_rollout_logprob_abs_max` alongside the mean. On a free 910C, run `pytest -q tests/npu/backends/sglang/test_deepseek_v41_swiglu.py` to verify both NPU dispatch paths.

The managed engines share a job-scoped admin key. To supply your own, mount the same non-empty file with mode `0600` on every host and set `FSDPTURBO_ADMIN_KEY_FILE` to its path. An explicit path must resolve to a private file.

### Save and resume

Checkpoints are disabled by default. Set `SAVE_DIR` to a shared directory and choose a fresh `EXP_NAME` to enable them. The script retains one actor checkpoint and needs room for two during publication. The example saves every ten updates.

```bash
export SAVE_DIR=/path/to/checkpoints EXP_NAME=openr1mm-1214 SAVE_INTERVAL=10
NUM_STEPS=200 bash "$script" "${sync_args[@]}"
```

After an interruption, keep the same model, data, parallelism, frozen parameters and save settings. Freezing a previously trained layer on resume leaves the policy engine at its original HF weights for that layer. The actor restores its trained weights from the checkpoint.

The saved iteration must contain `v41-frozen-base.json`. Turbo checks the contents of the vision tower, aligner, image markers, router, Indexer and host Engram tables against this record before restoring the actor. Keep the original BF16 directory immutable.

```bash
LOAD_PATH="$SAVE_DIR/$EXP_NAME" NUM_STEPS=200 bash "$script" "${sync_args[@]}"
```

To resume a specific step, set `LOAD_PATH` to the published step directory or a symlink to it and use a fresh `EXP_NAME`. Keep the matching `dataset/global_dataset_state_dict_<step>.pt` under the original experiment root. A step directory cannot serve as the save root.

### Compare rollout settings

Use `RELAX_ROLLOUT_EXTRA_ENV_VARS` for comma-separated `NAME=value` pairs that apply only to inference. Ray runtime settings take precedence over shell settings. The recipe keeps its required allocator, garbage collection and operator settings, plus the HIXL channel limit when Shard P2P is enabled.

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
