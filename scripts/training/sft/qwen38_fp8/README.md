# Qwen3.8 128K FP8 projection training

The [Blackwell script](../../../../examples/models/qwen3.8-flash-next/scripts/run-qwen38-flash-next-fp8-32xgpu-blackwell.sh) runs text SFT on four eight-GPU Blackwell nodes (SM103). It uses TP2 with sequence parallelism, PP2, CP1, DP8, EP8, ETP1, MFSDP sharding of parameters, gradients and optimizer state, a global batch of 1,024, microbatch size 1 and full recomputation in groups of one layer. Both the sequence length and the per-GPU token cap are 131,072.

## Precision and execution

| Component                                            | Default compute path                                                       |
| ---------------------------------------------------- | -------------------------------------------------------------------------- |
| GDN input and output, QSA QKV and output projections | TE tensorwise current scaling with HYBRID, E4M3 forward and E5M2 gradients |
| QSA core and frozen Indexer                          | BF16 with FP32 Indexer scores, native DoSA                                 |
| Routed and shared experts                            | BF16 MoK routed experts and native BF16 shared experts                     |
| One MTP layer                                        | FP8 QSA projections with BF16 mixing and vocabulary head                   |

The BF16 model keeps FP32 master gradients and uses BF16 gradient communication. The opt-in `policy.yaml` installs an exact-path Megatron quantization recipe. Bridge can reapply it before MFSDP wrapping, and Megatron can refresh TE weight caches on the first microbatch of each update. The MoK backend in this branch requires separate BF16 expert parameters under MFSDP. Leave global FP8, FP4 and low-precision parameter gather unset. This recipe measures the projection optimizations independently of the NVFP4 expert kernels.

For full training packs, the input projections compute the local QKV or Q prefix during TP All-Gather, fill in the remote rows and write the remaining columns separately. Short packs use the normal GEMM and materialize only the contiguous prefix. Backward packs four eligible gradient segments using one shared E5M2 scale. Non-contiguous gradients fall back to ordinary concatenation. The QSA output projection retains its E4M3 input for the weight gradient.

## Launch

Use the final Relax CUDA 13 Blackwell image with [MoK](../../../../docker/mok/README.md), this branch's TE 2.18.0 and Megatron patches. Each EP8 group requires peer access within its node. The producer and consumer of the two-plane projection layout must be present together on every worker. The recipe checks both at model construction. Use the same checkout and absolute paths on all nodes. Point `MODEL_DIR` at the BF16 HF model and `DATA_DIR` at prepared text SFT records with `messages` and optional `tools`.

```bash
export MODEL_DIR="$hf_model"
export DATA_DIR="$sft_messages"
export SAVE_DIR="$persistent_checkpoints"
export MEGATRON="$patched_megatron_root"
recipe=examples/models/qwen3.8-flash-next/scripts/run-qwen38-flash-next-fp8-32xgpu-blackwell.sh

# Offline inspection of the actual argv and Ray runtime environment
DRY_RUN=1 bash "$recipe"

# Set this to the verified Ray Jobs HTTP endpoint on a dedicated cluster
export RAY_JOBS_ADDRESS="$ray_jobs_http"
bash "$recipe"
```

## Default run and comparisons

The default PP layout `Et*26|t*22mL` places the embedding and 26 decoder layers on the first stage. The second stage contains the remaining 22 decoder layers, one MTP layer and the vocabulary head. The MTP loss weight is 0.1 and all gradient paths stay connected. GDN and QSA use the same projection policy across the backbone and MTP. The MTP mixing projections stay in BF16. The two prediction heads use 8,192-row logits chunks and a backward vocabulary split of 62,208 columns.

By default the recipe runs 11 updates and profiles the last one on ranks 0, 8, 16 and 24. Compare updates 7–10 for the historical timing window. The reported throughput of the earlier NVFP4 experiment cannot be assigned to this BF16 MoK run.

```bash
# Match the workload and change only the attention projection precision.
PRECISION=bf16 bash "$recipe"

# Run without profiling or capture a particular optimizer update (one-based).
PROFILE=0 bash "$recipe"
PROFILE=1 PROFILE_UPDATE=5 bash "$recipe"

# Disable MTP and use 24+24 decoder layers, 20 updates and no profiler.
Q38_MTP=0 bash "$recipe"
```

The earlier `scripts/training/sft/qwen38_fp8/run-32xgpu.sh` entry point keeps its DeepEPv2 backend, 24+24 layout, 30 updates, checkpoint interval and experiment namespace. It delegates to this script. Use `EXPERT_BACKEND=deepepv2` on the Blackwell entry point to compare dispatch backends at the same PP layout.

## Saving and monitoring

The benchmark starts from the HF model when `$SAVE_DIR/$EXP_NAME` contains no training checkpoint. Checkpoint writes are disabled by default to match the profiled run. For persistent training use a positive interval, for example `TRAIN_STEPS=200 SAVE_INTERVAL=50 PROFILE=0 bash "$recipe"`. The last two checkpoints include optimizer and RNG state. Keep the path stable to resume or choose a new `EXP_NAME` for an independent run. The default name separates the expert backend, precision and MTP settings.

ClearML defaults to `Relax/sft/qwen38-fp8-128k`. Set `PROJECT_NAME` to override the project or `CLEARML=0` to disable reporting. Logs go to the example script's `log/` directory and traces to `$SAVE_DIR/$EXP_NAME/traces/` with a timestamp per launch. Ray waits by default. Set `RAY_NO_WAIT=1` for asynchronous submission. The script skips cluster cleanup.
