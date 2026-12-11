# Qwen3.8 and Qwen4 long-context SFT

On 32 Blackwell GPUs, Qwen3.8 selects a backend by sequence length for 32K–1M SFT. Qwen4 defaults to MoK BF16/DDP for 32K–1M SFT. The runtime needs the selected MoK backend, HC/head recomputation, PLE chunking and checkpoint-input offload support.

The BF16 MoK profiles support **SM103 only**, matching the supplied MoK wheel. Before submission, the BF16 MoK recipe checks the GPU capability on every live GPU node. `DRY_RUN=1` skips hardware checks. Qwen3.8 also provides a native profile. `RELAX_SKIP_NONFINITE_GRAD=1` is incompatible with MoK/FSDP.

The preflight preserves an explicit GCS or `ray://` address in `RAY_ADDRESS` and checks that it belongs to the Jobs endpoint resolved by Ray. With an HTTP(S) `RAY_ADDRESS`, it discovers an existing local Core connection and verifies that same membership; remote Jobs access alone does not discover a remote Core address. Set an explicit Core/Client address for remote clusters. The full preflight has a 90-second timeout.

## Configuration and data

Qwen3.8 uses 48 layers, EP8, ETP1 and MBS1 on four 8-GPU nodes. The shared entrypoint defaults to MTP1, Adam and BF16 at every length. The 32K preset uses radix selection; longer presets use the DoSA boundary selector. Sequence parallelism is enabled at TP2.

| Length | TP/PP/CP/DP | GBS | Backend | Packing budget | MoK local capacity |
| --- | --- | --- | --- | --- | --- |
| 32K | 1/1/1/32 | 128 | DDP, MoK | 32K | 32K |
| 128K | 2/2/1/8 | 1024 | FSDP, DeepEPv2 | 128K | — |
| 256K | 2/1/1/16 | 32 | FSDP, MoK | 256K | 128K |
| 512K | 1/1/8/4 | 32 | FSDP, MoK | 64K | 64K |
| 1M | 1/1/8/4 | 32 | FSDP, MoK | 64K | 128K |

Training choices can be overridden independently:

| Variable | Shared entrypoint default | Effect |
| --- | --- | --- |
| `MTP_NUM_LAYERS` | `1` | `0` disables MTP and removes it from the default pipeline layout |
| `OPTIMIZER` | `adam` | Select `adam` or `muon` |
| `USE_MXFP8` | `0` | `1` enables MXFP8 computation |
| `FP8_PARAM_GATHER` | `0` | `1` enables MXFP8 parameter storage/gather; requires `USE_MXFP8=1` |
| `TRAIN_BACKEND` | `ddp` at 32K, `fsdp` at 128K–1M | Longer `qwen38-length` presets can also select `ddp` |

Muon does not support FSDP, and MoK/FSDP requires BF16. Select DDP explicitly for these combinations. This model's FP8 parameter gather is unsupported with FSDP. FP8 parameter gather with Adam disables parameter-gather overlap; with Muon it requires MoK. Changing the backend changes memory requirements; untested combinations are not performance claims. A custom `PIPELINE_LAYOUT` must match the MTP layer count.

```bash
# Disable MTP independently of sequence length.
CONTEXT_LENGTH=512k MTP_NUM_LAYERS=0 \
  bash scripts/training/sft/run-qwen38-long-context.sh

# Reproduce the historical 32K optimizer and precision settings.
CONTEXT_LENGTH=32k MTP_NUM_LAYERS=0 OPTIMIZER=muon USE_MXFP8=1 FP8_PARAM_GATHER=1 \
  bash scripts/training/sft/run-qwen38-long-context.sh
```

K=1024 and M=1024². The 512K preset uses 32768-row PLE checkpointing and asynchronous checkpoint-input offload/prefetch. The 256K and 1M presets keep checkpoint-input offload disabled as in the historical runs, and 1M uses adaptive halo transport. The 128K–1M presets use the compiled HC residual mix. The historical 128K ragged wgrad and 1M bounded superset workspace are separate operator optimizations. Override individual features with `RELAX_QWEN38_PLE_POINTWISE_CHUNK_ROWS`, `RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD`, `RELAX_QWEN38_CHECKPOINT_ASYNC_D2H` and `RELAX_QWEN38_CHECKPOINT_H2D_PREFETCH`.

At 256K, 512K and 1M the decoder HC compiler minimizes saved activations, and CuTe sparse attention rebuilds its superset from the checkpointed selection. To test the two policies independently, set `RELAX_QWEN38_HC_RECOMPUTE_ACTIVATIONS=0` to use the default compiler budget or `RELAX_QWEN38_QSA_CACHE_CUTE_METADATA=1` to retain supersets across checkpoint replay.

Supply text-only data in `messages` format. Native SFT handles rendering, supervision masks and data recovery without repeating or filling samples. Rendered samples above the sequence limit are filtered; other samples remain intact. At least GBS valid samples must remain after the evaluation split. Throughput depends on input lengths and packing.

## Run

Prepare an exclusive 32-GPU Ray cluster and model, data and output paths accessible on every node.

```bash
export MODEL_DIR=/shared/models/Qwen3.8-Flash-Next
export DATA_DIR=/shared/data/train.jsonl
export SAVE_DIR=/shared/output/qwen38
export MEGATRON=/root/Megatron-LM
# Optional: otherwise Ray resolves the existing cluster's Jobs address.
export RAY_API_SERVER_ADDRESS=http://127.0.0.1:8265

# Inspect actual argv and worker environment without submission or output writes.
DRY_RUN=1 bash scripts/training/sft/run-qwen38-512k-cp.sh

# Choose one entrypoint; the default training horizon is 200 steps.
bash scripts/training/sft/run-qwen38-512k-cp.sh
bash scripts/training/sft/run-qwen38-1m-cp.sh
CONTEXT_LENGTH=128k bash scripts/training/sft/run-qwen38-long-context.sh
CONTEXT_LENGTH=256k bash scripts/training/sft/run-qwen38-long-context.sh
```

The default Qwen3.8 profile is `qwen38-length`. Select `CONTEXT_LENGTH=32k|128k|256k|512k|1m` (default 512K). At 32K, set `RAY_JOBS_ADDRESS` and use the [Muon launcher](../../../examples/models/qwen3.8-flash-next/scripts/run-qwen38-32k-mok-muon.sh) checkpoint and logging conventions. For 128K–1M, the following conventions apply. Submission follows logs and waits for completion. Set `RAY_NO_WAIT=1` for asynchronous submission. Logs and effective arguments are saved under `$SAVE_DIR/$EXP_NAME/logs/`. Common overrides include `NUM_STEPS`, `EXP_NAME`, `SAVE_INTERVAL` and `MAX_TOKENS_PER_GPU`. Additional training arguments can be appended.

Explicit CUDA cache clearing and checkpoint saving are disabled by default. `NUM_STEPS` controls optimizer updates; the native iterator reads across data epochs as needed.

## Qwen4

Set `QWEN_LONG_CONTEXT_MODEL=qwen4` and use a Qwen4-35B-A3B model directory. New runs default to `QWEN38_BACKEND_PROFILE=mok-bf16-ddp` with 40 layers, TP1/PP1/EP8/ETP1, DoSA boundary mode and `torch_dist` checkpoints. Set `CONTEXT_LENGTH` to choose a preset. It defaults to `128k`.

| Context length | CP | DP | GBS | Packing budget per GPU | Checkpoint-input offload/async prefetch |
| --- | ---: | ---: | ---: | ---: | --- |
| `32k` | 1 | 32 | 128 | 32K | Disabled |
| `128k` | 1 | 32 | 512 | 128K | Disabled |
| `256k` | 4 | 8 | 32 | 64K | Disabled |
| `512k` | 4 | 8 | 32 | 128K | Enabled |
| `1m` | 8 | 4 | 32 | 128K | Disabled |

After the evaluation split, keep at least as many valid samples as the selected GBS. Set `GBS` to override the preset.

```bash
export QWEN_LONG_CONTEXT_MODEL=qwen4
export MODEL_DIR=/shared/models/Qwen4-35B-A3B
export SAVE_DIR=/shared/output/qwen4

# Choose one workload; DATA_DIR must contain enough valid samples for its GBS.
CONTEXT_LENGTH=128k EXP_NAME=qwen4-128k \
  bash scripts/training/sft/run-qwen38-long-context.sh
CONTEXT_LENGTH=1m EXP_NAME=qwen4-1m \
  bash scripts/training/sft/run-qwen38-long-context.sh
```

For the legacy Qwen4 FSDP recipe, set `QWEN38_BACKEND_PROFILE=mok-fsdp-bf16`. It uses CP1/2/4/8 for 128K/256K/512K/1M, GBS32, a 128K packing budget per GPU, checkpoint-input offload at 512K and 1M, and `fsdp_dtensor` checkpoints. With `RESUME=1` and no explicit profile, the launcher reads the backend from the source `recipe-config.json`. Use the original run's training settings when resuming.

Both model routes leave ClearML disabled by default. To enable it explicitly, configure ClearML in the runtime and set `USE_CLEARML=1`. The default project is `Relax/sft/${QWEN_LONG_CONTEXT_MODEL}-long-context`; `PROJECT_NAME` overrides it and `EXP_NAME` names the run. Save and resume use the same contract below, including matching the selected model and training horizon.

## Save and resume

```bash
# Save iter_0000179 / iter_0000199 after 180 / 200 updates.
EXP_NAME=reference SAVE_INTERVAL=180 NUM_STEPS=200 \
  bash scripts/training/sft/run-qwen38-512k-cp.sh

# Resume checkpoint 179 into separate output, preserving the continuous reference.
RESUME=1 LOAD_DIR="$SAVE_DIR/reference" EXP_NAME=resumed SAVE_INTERVAL=180 NUM_STEPS=200 \
  bash scripts/training/sft/run-qwen38-512k-cp.sh --ckpt-step 179
```

Without `LOAD_DIR`, resume reads `$SAVE_DIR/$EXP_NAME`. The entrypoint checks the checkpoint tracker and `recipe-config.json`, requiring matching model, data, optimizer, parallelism, training horizon and feature settings. Save interval, output locations and checkpoint step may change. Fresh runs reject existing checkpoints; a separate resume destination must also have no checkpoints. Set paths through `SAVE_DIR`, `LOAD_DIR` and `EXP_NAME`; extra `--load` / `--save` arguments are rejected.

Resume enables `--use-checkpoint-opt_param-scheduler` and uses native checkpoint recovery for model, optimizer, LR/WD schedule and data position.

## Legacy checkpoints

To resume an existing PP2/native checkpoint, set `QWEN38_BACKEND_PROFILE=native` and retain the original `EXP_NAME` and training configuration. This preserves CP8/DP2 for 512K, CP16/DP1 for 1M, HybridEP and optimizer offload. The image must supply `RELAX_HYBRID_EP_COMMIT`. Legacy native checkpoints are not converted to the default FSDP format.

The standalone `examples/models/qwen3.8-flash-next/scripts/run-qwen38-32k-mok-muon.sh` example defaults to Muon, MXFP8 and FP8 parameter gather, with MTP enabled. The optimizer and precision variables above override those defaults. Set `MTP_NUM_LAYERS=0` explicitly when resuming a historical MTP0 run.

## December 2026 recipe regression

This update restores the five length-specific recipes and includes the previously omitted HC/CuTe memory fixes. The memory changes reduce retained activations and metadata/supersets so the long-context recipes can use their historical offload settings.

The December 11 nightly (base commit `e392a458`) was tested on 32 Blackwell GPUs with main's [Qwen compatibility fix](https://github.com/redai-studio/Relax/pull/1005) applied through the versioned Megatron patch. The length presets were rebased onto main `42e4a2f`; measured training source was `0ad2672`. The 256K row reuses a completed 20-update window whose active training files are identical. Each length retains its historical weights, data, GBS, layers and MTP setting. The 32K comparison explicitly uses MTP0/Muon/MXFP8/FP8 parameter gather; other lengths use MTP1/Adam/BF16. These results do not validate the new 32K MTP1 default or other parameter combinations.

| Length | Completed updates | TPS/card, steps 2–19 | MFU | NVML peak (GiB) | TPS change vs previous image, same window |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 20 measured | 5837.82 | 10.9598% | 207.74 | −2.23% |
| 128K | 20 | 5129.25 | 9.7362% | 213.47 | −6.10% |
| 256K | 20 measured | 5381.06 | 10.3665% | 241.36 | +0.10% |
| 512K | 20 | 4817.02 | 9.3891% | 151.34 | −0.97% |
| 1M | 20 | 5033.20 | 10.0131% | 239.41 | +0.90% |

TPS/card is total actual tokens divided by total complete-step time and 32 GPUs; MFU is weighted by the same complete-step time. Step numbers are zero-based. The 256K–1M comparisons retain historical repeat-filled capacity workloads, so they do not establish natural-data quality or throughput. Historical headline numbers use different windows and sometimes a different estimated FLOPs counter.

All recorded values in completed windows are finite, but cross-image numerical equality has not been established. At 32K the largest relative loss/gradient-norm differences are 1.72%/5.96%. At 128K every persisted data boundary and LR matches, but processed token counts differ by 60–3553 per update; the comparison is not a same-token numerical test. At 512K data boundaries, tokens, supervised-token counts and LR match; maximum absolute LM/MTP raw CE/gradient-norm differences are 0.00007587/0.00031503/0.14429. The gradient-norm difference reaches 38.20%, with its source unresolved. The 256K window matches the earlier run on this image exactly for recorded metrics and data boundaries. At 1M all 20 data boundaries, token and supervised-token counts, and LR match; maximum absolute LM/MTP raw CE/gradient-norm differences are 0.00005147/0.00007260/0.004826, with maximum relative differences of 0.054%/0.056%/1.42%. CPU checks and documentation work ran on the submission node during the 1M run; the complete measurement window is retained.

Historical 32K radix-full/adjacent HC reduction/Muon CUDA Graph work, 128K ragged wgrad/early route release, and the bounded temporary superset workspace remain separate operator work. These presets restore available paths and do not claim all historical peak optimizations are merged.

## Earlier GPU validation with `mok-fsdp-bf16`

The following measurements used the earlier CP8 `mok-fsdp-bf16` profile on 32 Blackwell GPUs. MFU and TPS/card use complete training-step time.

| Length | Completed steps | Measurement window | TPS/card | MFU |
| --- | ---: | --- | ---: | ---: |
| 256K | 27 | steps 3–26 | 5221 | 11.04% |
| 512K | 200 | steps 3–178, before saving | 4846 | 10.35% |
| 1M | 5 | steps 2–4 | 4806 | 10.45% |

Physical peak memory was 143.2/231.1 GiB for 256K/1M. The 512K run resumed checkpoint 179 through step199: all 240 training metrics and 20 data boundaries matched exactly. State samples before resuming across 32 ranks and 390 final on-disk state checks also matched, covering model/main/Adam samples, RNG, scheduler and optimizer metadata.
