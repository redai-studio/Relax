# Qwen3.8 128K FP8 projection training

This recipe runs text SFT on four eight-GPU Blackwell nodes. It uses TP2 with sequence parallelism, PP2, CP1, DP8, EP8, ETP1, MFSDP sharding of parameters, gradients and optimizer state, a global batch of 1,024, microbatch size 1 and full recomputation in groups of one layer. Both the sequence length and the per-GPU token cap are 131,072.

## Precision and execution

| Component                                            | Default compute path                                                       |
| ---------------------------------------------------- | -------------------------------------------------------------------------- |
| GDN input and output, QSA QKV and output projections | TE tensorwise current scaling with HYBRID, E4M3 forward and E5M2 gradients |
| QSA core and frozen Indexer                          | BF16 with FP32 Indexer scores, native DoSA                                 |
| Routed and shared experts                            | BF16 grouped expert path with native DeepEPv2 dispatch for routed experts  |
| Optional MTP                                         | FP8 QSA projections with BF16 mixing and vocabulary head                   |

The BF16 model keeps FP32 master gradients and uses BF16 gradient communication. The opt-in `policy.yaml` installs an exact-path Megatron quantization recipe. Bridge can reapply it before MFSDP wrapping, and Megatron can refresh TE weight caches on the first microbatch of each update. The existing global `--fp8` recipe selects expert computation and must be left unset for this experiment.

For full training packs, the input projections compute the local QKV or Q prefix during TP All-Gather, fill in the remote rows and write the remaining columns separately. Short packs use the normal GEMM and materialize only the contiguous prefix. Backward packs four eligible gradient segments using one shared E5M2 scale. Non-contiguous gradients fall back to ordinary concatenation. The QSA output projection retains its E4M3 input for the weight gradient.

## Launch

Build the Relax CUDA 13 Blackwell image with this branch's TE 2.18.0 and Megatron patches. The producer and consumer of the two-plane projection layout must be present together on every worker. The recipe checks both at model construction. Use the same checkout and absolute paths on all nodes. Point `MODEL_DIR` at the BF16 HF model and `DATA_DIR` at prepared text SFT records with `messages` and optional `tools`.

```bash
export MODEL_DIR="$hf_model"
export DATA_DIR="$sft_messages"
export SAVE_DIR="$persistent_checkpoints"
export MEGATRON="$patched_megatron_root"
recipe=scripts/training/sft/qwen38_fp8/run-32xgpu.sh

# Offline inspection of the actual argv and Ray runtime environment
DRY_RUN=1 bash "$recipe"

# Set this to the verified Ray Jobs HTTP endpoint on a dedicated cluster
export RAY_JOBS_ADDRESS="$ray_jobs_http"
bash "$recipe"
```

The default run uses FP8 projections, 24+24 decoder layers, MTP disabled and 30 updates. Use `PRECISION=bf16 bash "$recipe"` for a matched BF16 run. Use `Q38_MTP=1 bash "$recipe"` for one MTP layer on the last stage with 26+22 decoder layers. The two MTP settings have different work per input token. Compare precision modes with the same MTP setting.

## Saving and monitoring

`TRAIN_STEPS` sets the total run length. `SAVE_INTERVAL` defaults to that length. The last two checkpoints, including optimizer and RNG state, are retained under `$SAVE_DIR/$EXP_NAME`. The default experiment name includes the precision and MTP settings. Keep the path stable to resume. Choose a fresh `EXP_NAME` for an independent run. Checkpoint writes can affect step timing.

ClearML defaults to `Relax/sft/qwen38-fp8-128k`. Override `PROJECT_NAME` as needed. Logs under the recipe's `log/` directory and ClearML tasks use a timestamp per launch. Ray waits by default. Set `RAY_NO_WAIT=1` for asynchronous submission. The launcher skips cluster cleanup.
