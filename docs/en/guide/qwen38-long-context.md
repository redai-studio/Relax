# Qwen3.8 and Qwen4 long-context SFT

On 32 Blackwell GPUs, Qwen3.8 defaults to MoK BF16/FSDP for 128K–1M SFT. Qwen4 defaults to MoK BF16/DDP for 32K–1M SFT. The runtime needs the selected MoK backend, HC/head recomputation, PLE chunking and checkpoint-input offload support.

Both MoK profiles support **SM103 only**, matching the supplied MoK wheel. Before submission, the recipe checks the GPU capability on every live GPU node. `DRY_RUN=1` skips hardware checks. Qwen3.8 also provides a native profile. `RELAX_SKIP_NONFINITE_GRAD=1` is incompatible with MoK/FSDP.

The preflight preserves an explicit GCS or `ray://` address in `RAY_ADDRESS` and checks that it belongs to the Jobs endpoint resolved by Ray. With an HTTP(S) `RAY_ADDRESS`, it discovers an existing local Core connection and verifies that same membership; remote Jobs access alone does not discover a remote Core address. Set an explicit Core/Client address for remote clusters. The full preflight has a 90-second timeout.

## Configuration and data

Qwen3.8 settings: 4 nodes × 8 GPUs, TP1/PP1/CP8/DP4/EP8/ETP1, 48 layers, MTP1, GBS32/MBS1, BF16 Adam, FSDP `optim_grads_params`, and seed9714. Vision, projection, PLE and indexer parameters are frozen. The recipes enable full uniform recompute2, DoSA ordinal-full, CuTe, HC Triton mix and head recomputation.

| Sequence limit | Packing budget per GPU | PLE chunk rows | Checkpoint-input offload/async prefetch |
| --- | --- | --- | --- |
| 128K | 16K | Disabled | Disabled |
| 256K | 32K | Disabled | Disabled |
| 512K | 64K | 32768 | Enabled |
| 1M | 128K | 32768 | Enabled |

K=1024 and M=1024². PLE uses halo communication. Override individual features with `RELAX_QWEN38_PLE_POINTWISE_CHUNK_ROWS`, `RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD`, `RELAX_QWEN38_CHECKPOINT_ASYNC_D2H` and `RELAX_QWEN38_CHECKPOINT_H2D_PREFETCH`.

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

For Qwen3.8 with MoK/FSDP, the shared entrypoint accepts `CONTEXT_LENGTH=128k|256k|512k|1m` and defaults to 512K. Submission follows logs and waits for completion. Set `RAY_NO_WAIT=1` for asynchronous submission. Logs and effective arguments are saved under `$SAVE_DIR/$EXP_NAME/logs/`. Common overrides include `NUM_STEPS`, `EXP_NAME`, `SAVE_INTERVAL` and `MAX_TOKENS_PER_GPU`. Additional training arguments can be appended.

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

The long-context recipes enable selective logits for new runs. Append `--no-sft-selective-logits` to disable it. A resumed run inherits the setting recorded in its checkpoint directory. If an older checkpoint's records do not establish the setting, append `--sft-selective-logits` or `--no-sft-selective-logits` to match the original run.

If your old command passed `RELAX_SFT_SELECTIVE_LOGITS`, `RELAX_SFT_FUSED_LINEAR_CE`, `RELAX_LOGPROB_CE_IMPL` or `RELAX_MTP_CE_IMPL` through `--train-env-vars`, remove those keys from the JSON and keep the other entries. Keep `--train-env-vars '{}'` if nothing remains, to preserve the explicit worker environment override. The recipe inherits the recorded CE backend when one backend can represent the old settings. If main and MTP used incompatible CE settings, resume with the original Relax revision.

Resume enables `--use-checkpoint-opt_param-scheduler` and uses native checkpoint recovery for model, optimizer, LR/WD schedule and data position.

## Legacy checkpoints

To resume an existing PP2/native checkpoint, set `QWEN38_BACKEND_PROFILE=native` and retain the original `EXP_NAME` and training configuration. This preserves CP8/DP2 for 512K, CP16/DP1 for 1M, HybridEP and optimizer offload. The image must supply `RELAX_HYBRID_EP_COMMIT`. Legacy native checkpoints are not converted to the default FSDP format.

The 32K MXFP8/Muon entrypoint remains `examples/models/qwen3.8-flash-next/scripts/run-qwen38-32k-mok-muon.sh`.

## Existing GPU validation

These are earlier Qwen3.8 runs of this recipe on 32 Blackwell GPUs. MFU and TPS/card use complete training-step time.

| Length | Completed steps | Measurement window | TPS/card | MFU |
| --- | ---: | --- | ---: | ---: |
| 256K | 27 | steps 3–26 | 5221 | 11.04% |
| 512K | 200 | steps 3–178, before saving | 4846 | 10.35% |
| 1M | 5 | steps 2–4 | 4806 | 10.45% |

Physical peak memory was 143.2/231.1 GiB for 256K/1M. The 512K run resumed checkpoint 179 through step199: all 240 training metrics and 20 data boundaries matched exactly. State samples before resuming across 32 ranks and 390 final on-disk state checks also matched, covering model/main/Adam samples, RNG, scheduler and optimizer metadata.
