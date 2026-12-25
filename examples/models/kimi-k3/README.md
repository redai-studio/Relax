# Kimi K3 Training and Export

[中文](./README.zh-CN.md)

## Kimi K3.1 training entrypoints

K3.1 provides three SFT entrypoints: `scripts/run-kimi-k3.1-pro-sft.sh` for full BF16 SFT, `scripts/run-kimi-k3.1-pro-sft-mxfp8.sh` as an experimental reference recipe for MXFP8 + MoK + cuDNN DSA SFT on 128× Blackwell GPUs, and `scripts/run-kimi-k3.1-pro-lora.sh` for LoRA. All support text and multimodal data. Submit through `scripts/entrypoint/ray-job.sh`; submission blocks by default. `DRY_RUN=1` only prints arguments.

Set `MODEL_DIR` to the original HF base, `DATA_DIR` to the dataset, and `SAVE_DIR` to a persistent checkpoint root. `EXP_NAME` identifies the experiment; save and resume share `${SAVE_DIR}/${EXP_NAME}`. `LOAD_DIR` can select another training checkpoint directory. Use a new save directory or experiment name for a new experiment.

| Variable                                                   | Full SFT (BF16)      | Full SFT (MXFP8)     | LoRA                |
| ---------------------------------------------------------- | -------------------- | -------------------- | ------------------- |
| `NUM_GPUS` / `TP_SIZE` / `PP_SIZE` / `CP_SIZE` / `EP_SIZE` | 128 / 2 / 4 / 4 / 32 | 128 / 1 / 16 / 4 / 8 | 64 / 4 / 4 / 4 / 16 |
| `PP_FIRST_LAYERS` / `PP_LAST_LAYERS`                       | 23 / 22              | 5 / 4                | 23 / 22             |
| `MAX_TOKENS_PER_GPU`                                       | 8192                 | 8192                 | 1024                |
| `NUM_ROLLOUT`                                              | 1000                 | 1000                 | 200                 |
| `GLOBAL_BATCH_SIZE`                                        | 512                  | 256                  | 128                 |
| `TRAIN_FILE` / `RAW_TEXT`                                  | train.parquet / 0    | train.parquet / 0    | train.parquet / 0   |
| `SAVE_INTERVAL` / `SAVE_OPTIMIZER`                         | 100 / 1              | 100 / 0              | 10 / 1              |
| `EVAL_INTERVAL`                                            | 0                    | 0                    | 0                   |

`PROMPT_DATA` overrides the training path. For evaluation, set `EVAL_INTERVAL` and `EVAL_FILE` relative to `DATA_DIR`. `NUM_ROLLOUT` maps to `--num-rollout`. Override learning rate, schedule length, token limit, adapter rank/alpha and first/last PP layers with `LR`, `LR_DECAY_STEPS`, `MAX_TOKENS_PER_GPU`, `LORA_RANK`/`LORA_ALPHA` and `PP_FIRST_LAYERS`/`PP_LAST_LAYERS`. Additional CLI arguments pass through to training.

```bash
# Set MODEL_DIR, DATA_DIR, SAVE_DIR and Ray addresses before submitting.
TRAIN_FILE=train.jsonl RAW_TEXT=1 GLOBAL_BATCH_SIZE=256 NUM_ROLLOUT=100 EXP_NAME=k31-text bash scripts/entrypoint/ray-job.sh examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-sft.sh
TRAIN_FILE=train.parquet NUM_ROLLOUT=336 EXP_NAME=k31-multimodal bash scripts/entrypoint/ray-job.sh examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-sft.sh
TRAIN_FILE=train.jsonl GLOBAL_BATCH_SIZE=256 NUM_ROLLOUT=100 EXP_NAME=k31-mxfp8 bash scripts/entrypoint/ray-job.sh examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-sft-mxfp8.sh
TRAIN_FILE=train.parquet NUM_ROLLOUT=1000 LR_DECAY_STEPS=1000 EXP_NAME=k31-lora bash scripts/entrypoint/ray-job.sh examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-lora.sh
TRAIN_FILE=train.absolute-images.jsonl GLOBAL_BATCH_SIZE=128 MAX_TOKENS_PER_GPU=16384 NUM_ROLLOUT=241 LR_DECAY_STEPS=241 EXP_NAME=k31-aim bash scripts/entrypoint/ray-job.sh examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-sft.sh
```

Full BF16 SFT defaults to `TP2/PP4[23,24,24,22]/CP4/EP32` (keeping `TP*CP=8` intra-node NVLink), `MAX_TOKENS_PER_GPU=8192`, `--balance-data` with `binpack` (`SFT_PACKING_STRATEGY=binpack`), chunked GPU-AdamW optimizer offload (`OPTIMIZER_OFFLOAD_MODE=chunked`, fraction `0.65`, `--store-param-remainders`, `--empty-unused-memory-level 0`), overlapped grad-reduce / param-gather / experts-wgrad, `--sft-chunked-logits` with `RELAX_SFT_SELECTIVE_LOGITS=1`, `FLA_CACHE_RESULTS=1`, `NVIDIA_TF32_OVERRIDE=1`, and configurable `DSA_KERNEL_BACKEND` (`tilelang` by default with `RELAX_KIMI_K31_DSA_SELECTION_REUSE=1` and `RELAX_KIMI_K31_DSA_FUSED_INDEXER=0`; `run-kimi-k3.1-pro-lora.sh` inherits these DSA settings via `exec`). On Blackwell (SM10), you may opt into `RELAX_KIMI_K31_DSA_FUSED_INDEXER=1` under TileLang or set `DSA_KERNEL_BACKEND=cudnn` for native FlashMLA/cuDNN DSA; when overriding quantization or non-default recomputation flags, set `RELAX_KIMI_K31_DSA_SELECTION_REUSE=0`, and set **both** DSA flags to `0` to restore baseline TileLang DSA behavior. For BF16 full SFT / LoRA only, when `RELAX_SKIP_NONFINITE_GRAD=1` is set and `OPTIMIZER_OFFLOAD_MODE` is unset, `run-kimi-k3.1-pro-sft.sh` automatically falls back to `OPTIMIZER_OFFLOAD_MODE=cpu` (also set `OPTIMIZER_OFFLOAD_MODE=cpu` explicitly when enabling `--async-save`, or for legacy CPU offload as used by LoRA). Full MXFP8 SFT (`run-kimi-k3.1-pro-sft-mxfp8.sh`) defaults to `PP16[5,6×14,4]/TP1/CP4/DP2/EP8` + MoK (`fixed_num_local_tokens=8192`) + `--dsa-kernel-backend cudnn` + native MXFP8 (`--fp8-format e4m3 --fp8-recipe mxfp8 --fp8-param-gather --reuse-grad-buf-for-mxfp8-param-ag`) + `chunked` offload `1.0` (`chunk=1024 MB`; `OPTIMIZER_OFFLOAD_MODE=cpu` is unsupported with `--fp8-param-gather` and rejected) + `KIMI_CUDA_DEVICE_MAX_CONNECTIONS=8` (also configurable on both SFT scripts so `ray-job.sh` does not override it back to `1`). Because MXFP8 SFT defaults to `SAVE_OPTIMIZER=0` (`--no-save-optim`), re-running with the same `EXP_NAME` and unset `LOAD_DIR` automatically adds `--no-load-optim` to restore model weights only; set `SAVE_OPTIMIZER=1` to save and resume Adam optimizer state.

## Overview

Relax provides full-parameter and LoRA SFT for Kimi K3, with image inputs, packing, fixed CP, PP and EP. The model configuration is `scripts/models/kimi-k3.sh`; public recipes live in `examples/models/kimi-k3/scripts/`.

Use a training image built with the pinned Megatron/Bridge, FLA and NVRx dependencies in `docker/Dockerfile` or `docker/Dockerfile.cu13`. Model and dataset directories must be readable from every training node. These recipes are reference configurations; validate memory use and numerical behavior on the target cluster before a long run.

## Open-Data Reproduction Results

The following Kimi K3 runs use HellaSwag, multimodal-open-r1-8k-verified (OpenR1-MM), Pokémon captions and LLaVA-OneVision v1.5 Instruct. Measurements below were collected on 128×280G Blackwell GPUs for full-parameter SFT/GRPO and 64×280G Blackwell GPUs for LoRA. They describe those experiment configurations; current recipe defaults may differ. Curves show raw steps with smoothing 0.25 and the unsmoothed trace in the background.

| Dataset                       | Experiment                      | Observed result                                                                                                   |
| ----------------------------- | ------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| HellaSwag                     | Raw context/target SFT          | Training loss settles around 1.4 over 100 steps; validation loss decreases to about 1.93.                         |
| OpenR1-MM                     | Full-parameter multimodal SFT   | Exported MXFP4 checkpoint improves pass@k on a 256-example held-out split; detailed scoring below.                |
| Pokémon captions (Chinese)    | Language-backbone LoRA          | Training loss decreases through step 198.                                                                         |
| LLaVA-OneVision v1.5 Instruct | Long-context SFT, frozen vision | Recorded through step 680; packed sequences around 110k tokens and step time around 60 s, with occasional spikes. |
| OpenR1-MM                     | Multimodal GRPO                 | Rollout reward increases; train/rollout logprob differences remain small and decrease during the illustrated run. |

### HellaSwag SFT

The raw-text recipe supervises the target ending from the original context. These are language-model loss measurements, not HellaSwag multiple-choice accuracy. The recorded training step time was approximately 40 s on 128×280G Blackwell.

|                      Training loss                      |                        Validation loss                         |
| :-----------------------------------------------------: | :------------------------------------------------------------: |
| ![HellaSwag training loss](./assets/hellaswag-loss.png) | ![HellaSwag validation loss](./assets/hellaswag-eval-loss.png) |

Recipe: [`run-kimi-k3-hellaswag-128xblackwell-rawtext.sh`](./scripts/run-kimi-k3-hellaswag-128xblackwell-rawtext.sh).

### OpenR1-MM SFT and Evaluation

The SFT experiment uses 7424 training examples and 256 held-out evaluation examples from multimodal-open-r1-8k-verified. Evaluation compares the original Kimi K3 weights with SFT checkpoint **iter86 after export to native MXFP4 HF weights**.

| Scoring rule                               | Model            |     pass@1 |     pass@4 |     pass@8 |    pass@16 |
| ------------------------------------------ | ---------------- | ---------: | ---------: | ---------: | ---------: |
| Original OpenR1-MM reward: format + answer | Original Kimi K3 |      7.50% |     11.92% |     14.98% |     20.00% |
| Original OpenR1-MM reward: format + answer | SFT iter86       | **66.25%** | **77.64%** | **84.00%** | **90.00%** |
| Final-answer scorer v2                     | Original Kimi K3 |     43.44% |     49.31% |     52.29% |     55.00% |
| Final-answer scorer v2                     | SFT iter86       | **56.25%** | **64.84%** | **70.10%** | **75.00%** |

These are two separate scoring implementations; their scores are not nested and should only be compared within the same rule. This is a held-out split of the SFT dataset, not an independent benchmark suite. The recorded summary does not specify all decoding settings, so these values should not be treated as a fully specified evaluation protocol. The current [`eval_openr1mm.py`](../../../scripts/tools/eval_openr1mm.py) provides a final-answer evaluator; its defaults do not establish the historical settings.

|                         Representative SFT training-loss curve                         |
| :------------------------------------------------------------------------------------: |
| ![OpenR1-MM SFT training loss, first recorded segment](./assets/openr1mm-sft-loss.png) |

The curve shows one recorded training segment, rather than the full trajectory to iter86. The context-capacity experiments on 128×280G Blackwell reported:

| Global batch size | Context | Vision tower | Outcome                             |
| ----------------: | ------: | ------------ | ----------------------------------- |
|               256 |     64k | Trainable    | Stable training in the recorded run |
|               256 |     96k | Trainable    | OOM at step 16                      |
|               256 |     96k | Frozen       | Stable training in the recorded run |
|               512 |    128k | Frozen       | Stable training in the recorded run |

Recipe: [`run-kimi-k3-openr1mm-128xblackwell.sh`](./scripts/run-kimi-k3-openr1mm-128xblackwell.sh).

### Pokémon LoRA

The 64×280G Blackwell LoRA run uses the Chinese Pokémon GPT-4o captions preparation (`pokemon_gpt4o_zh.parquet`). This run demonstrates LoRA optimization on image-caption data; no held-out accuracy was reported.

|                         Training loss                         |                           Gradient norm                            |
| :-----------------------------------------------------------: | :----------------------------------------------------------------: |
| ![Pokémon LoRA training loss](./assets/pokemon-lora-loss.png) | ![Pokémon LoRA gradient norm](./assets/pokemon-lora-grad-norm.png) |

Recipe: [`run-kimi-k3-pokemon-lora-64xblackwell.sh`](./scripts/run-kimi-k3-pokemon-lora-64xblackwell.sh).

### LLaVA-OneVision Long-Context SFT

The 128×280G Blackwell run uses frozen vision, global batch size 512 and CP8. Its training log spans steps 0–680, with packed sequences typically around 110k tokens under a 128k context budget. Loss trends downward and most steps take approximately 60 s; initialization and occasional spikes take longer. The run had a large gradient-norm spike later attributed to an FLA KDA issue; FLA 0.5.2 was reported to fix it. No downstream accuracy score was reported for this run.

|                      Training loss                      |                      Step time (s)                       |                              Packed tokens                              |
| :-----------------------------------------------------: | :------------------------------------------------------: | :---------------------------------------------------------------------: |
| ![OneVision training loss](./assets/onevision-loss.png) | ![OneVision step time](./assets/onevision-step-time.png) | ![OneVision packed sequence tokens](./assets/onevision-pack-tokens.png) |

Recipe: [`run-kimi-k3-llava-onevision-128xblackwell.sh`](./scripts/run-kimi-k3-llava-onevision-128xblackwell.sh).

### OpenR1-MM GRPO

The full-parameter multimodal GRPO run uses 128×280G Blackwell. In the illustrated run (steps 0–60), rollout reward rises from roughly 0.16 to 0.44, mismatch KL stays around 0.002–0.003, and mean absolute train/rollout logprob difference stays around 0.03. These are training diagnostics, not held-out pass@k results.

|                           Rollout reward                            |                       Train/rollout mismatch KL                       |                              Absolute logprob difference                               |
| :-----------------------------------------------------------------: | :-------------------------------------------------------------------: | :------------------------------------------------------------------------------------: |
| ![OpenR1-MM GRPO rollout reward](./assets/openr1mm-grpo-reward.png) | ![OpenR1-MM GRPO mismatch KL](./assets/openr1mm-grpo-mismatch-kl.png) | ![OpenR1-MM GRPO absolute logprob difference](./assets/openr1mm-grpo-logprob-diff.png) |

The recorded optimization results reduced representative iteration time from about **1100 s to 770 s** (30%) and weight synchronization from about **270 s to 80 s** (70%). These are approximate measurements from separate runs, not controlled throughput benchmarks. The timing comparison below includes a short optimized run recorded through step 8; startup and sequence-length variation affect the curves. Blue is the September 29 optimized run; yellow is the September 28 comparison run.

|                                        Before optimization                                        |                                    Later timing runs                                    |
| :-----------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------: |
| ![OpenR1-MM GRPO iteration time before optimization](./assets/openr1mm-grpo-step-time-before.png) | ![OpenR1-MM GRPO later iteration-time comparison](./assets/openr1mm-grpo-step-time.png) |

Recipe: [`run-kimi-k3-openr1mm-128xblackwell-grpo.sh`](./scripts/run-kimi-k3-openr1mm-128xblackwell-grpo.sh).

## Kimi K3.1 Pro

Use the official `moonshotai/Kimi-K3.1-Pro` checkpoint with `--trust-remote-code` and `--megatron-to-hf-mode bridge`. Relax selects its local K3.1 bridge from `KimiK31ForConditionalGeneration` / `kimi_k31`. The model configuration is `scripts/models/kimi-k3.1-pro.sh`; it reuses K3's backbone dimensions. Existing K3 SFT recipes can also read a K3.1 checkpoint by setting `MODEL_DIR` to that directory and using a new `EXP_NAME` and checkpoint directory.

K3.1 keeps the 93-layer backbone, KDA, latent MoE, AttnRes and image processor. Its 24 MLA layers add a NoPE DSA indexer with 32 heads of dimension 128 and top-2048 key selection. The bridge maps the five new indexer tensors per MLA layer. Indexer weights remain frozen during SFT/RL: hard top-k selection has no language-loss gradient, and this integration does not add an indexer distillation objective. K3.1 uses local trainable MoonViT and projector modules because its HF repository omits the modeling files loaded by K3. FLOPs/MFU are omitted for K3.1 until the estimator accounts for sparse attention and the frozen indexer; throughput and timing are still reported.

The training path supports Core's TileLang (`--dsa-kernel-backend tilelang`) and native FlashMLA/cuDNN (`--dsa-kernel-backend cudnn`) sparse attention backends, padding head tiles to the next power of two (`96 → 128`) for K3's 96 attention heads so neither backend falls back to quadratic attention. If LoRA wraps `kv_b_proj`, the expanded attention path preserves adapter gradients and dropout but uses more memory at long context lengths. KDA fixed context parallelism relies on Relax's Megatron patch, applied by both training Dockerfiles: it removes upstream Bridge's CP rejection and adds headwise/chunkwise CP. Use the patched training image; the unpatched pinned Bridge does not support KDA CP. K3.1 DSA delegates CP key gathering and packed zigzag permutations to Core. The other K3 parallelism limits below still apply.

### 128-GPU Blackwell SFT Tuning Notes

Controlled 128×280G Blackwell multimodal SFT experiments (`GBS=256`, `seq_length=32768`, frozen vision tower) established the following proven progression and engineering guardrails:

| Recipe / Configuration                                                                                                              | Precision    |      Steady-State Step Time      | Throughput (`tok/s/GPU`) | Peak MFU (`2250 TF` ref) |           Peak VRAM            | Key Takeaways                                                                                                                                                                      |
| ----------------------------------------------------------------------------------------------------------------------------------- | ------------ | :------------------------------: | :----------------------: | :----------------------: | :----------------------------: | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TP2×PP4[23,24,24,22]×CP4×EP32` + `binpack` + chunked offload `0.65` (`run-kimi-k3.1-pro-sft.sh`)                                   | Pure BF16    |            `~80–84 s`            |        `218–238`         |          `6.8%`          |         `193–211 GiB`          | Eliminates `expandable_segments` allocator retry storms via `offload` headroom + `--empty-unused-memory-level 0`; 100-step verified baseline.                                      |
| `PP8[11,12×6,10]×TP1×CP8×DP2×EP8` + MoK (`4096`) + `offload=0.80`                                                                   | Pure BF16    |            `~65–68 s`            |        `276–293`         |          `8.6%`          |         `209–238 GiB`          | Moves MoE all-to-all (`~40–50%` of step time under `EP32`) inside 8-GPU NVLink islands via MoK; requires the `token_dispatcher is not None` guard in `KimiK3MoELayer.postprocess`. |
| `PP16[5,6×14,4]×TP1×CP4×DP2×EP8` + MoK (`8192`) + `cuDNN` DSA + `full uniform 1` + `offload=1.0` (`run-kimi-k3.1-pro-sft-mxfp8.sh`) | Native MXFP8 | `~43–45 s` (pure `~40.6–42.4 s`) |        `430–468`         |         `13.2%`          | `167–237 GiB` (`~31 GiB` free) | Nearly 2× pure BF16 throughput with `~31 GiB` long-run safety margin and tight loss tracking against BF16 reference.                                                               |

- **Switch DSA to `--dsa-kernel-backend cudnn` on Blackwell**: Profiler traces showed TileLang `sparse_mla_bwd` taking `~19 s/step` on K3.1's 24 DSA layers. Padding K3.1's 96 heads to 128 unlocks native FlashMLA forward + cuDNN sparse backward (`~8×/token` faster at `8192` local tokens), removing the single largest compute bottleneck.
- **Prefer `8192` over `4096` local tokens/GPU under `PP16×EP8` + MoK + cuDNN**: Even though `PP16×CP4×DP2` (`8192 tok/GPU`) has a larger pipeline bubble than `PP16×CP8×DP1` (`4096 tok/GPU`), doubling the local token batch improves cuDNN sparse backward and MoK GEMM efficiency enough to win by `~10%` end-to-end.
- **MXFP8 stability and memory rules (experimental recipe)**: Enable `--use-distributed-optimizer --fp8-param-gather --reuse-grad-buf-for-mxfp8-param-ag` with zero-copy FP32 `main_grad` and BF16 Adam states (`--exp-avg-dtype bf16 --exp-avg-sq-dtype bf16`), align packed VL documents to 32 local rows, offload chunked optimizer masters immediately after checkpoint load before Step 0 forward, keep `--overlap-param-gather` disabled (so FP32 masters offload cleanly between steps), and disable `--moe-router-fusion` under MXFP8 (observed gradient spikes and loss drift when combined with MXFP8). Note that most of the end-to-end speedup over the BF16 baseline comes from `EP8 + MoK + cuDNN DSA` (all usable in pure BF16): under `full uniform 1` recomputation and `offload=1.0`, MXFP8 itself currently gives no per-layer VRAM reduction (dual-layout FP8 buffers plus FP32 `main_grad` require `PP16` vs `PP8` for BF16), adds only modest incremental GEMM speedup, and exhibits slightly wider loss drift than pure BF16.
- **Stream concurrency and TF32**: When `TP=1`, override `CUDA_DEVICE_MAX_CONNECTIONS=8` (the default `1` serializes streams unnecessarily) and set `NVIDIA_TF32_OVERRIDE=1` to avoid SIMT FP32 router GEMM overhead.
- **Architectural guardrails**: Block AttnRes (`wide_residual`) currently disallows VPP and `--overlap-moe-expert-parallel-comm`. Under `PP16` (15 in-flight microbatches), keep `--recompute-granularity full --recompute-method uniform --recompute-num-layers 1` with `offload=1.0` to retain `~31 GiB` headroom; `selective` recomputation exceeds 268 GiB on early PP stages because AttnRes snapshots and non-MoE projections remain resident across 15 microbatches.

The pinned Megatron-Bridge already supplies the reusable K3 backbone. Neither Bridge `v0.7.0` nor main at `20874c8db` includes K3.1; upgrading Bridge alone does not enable it. This integration keeps the existing dependency pins. See the [official model config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json) and [Bridge comparison](https://github.com/NVIDIA-NeMo/Megatron-Bridge/compare/6862ee170a2569607e8ebc5dde91f119779093ca...20874c8dbf87af6eafa8c93c0f44586ddc47fe5a).

For K3.1 RL rollout or serving, build the CUDA image with SGLang `v1.0.0` and `docker/patch/sglang/v1.0.0.patch`. This combines [K3.1 support](https://github.com/sgl-project/sglang/pull/48415) with Relax's online weight reload changes. The K3-specific offline export and streaming LoRA tools below have not been extended to K3.1. GPU numerics, distributed checkpointing and online rollout reload still require validation in the target training image and cluster.

## Training

Run commands from the repository root on an existing Ray cluster. `MODEL_DIR` points directly to the original HF model directory; `DATA_DIR` points to the prepared dataset directory. Existing `HF_CHECKPOINT`, `HELLASWAG_DATA_DIR`, `OPENR1MM_DATA_DIR`, `POKEMON_DATA_DIR` and `LLAVA_DATA_DIR` overrides remain supported.

```bash
export MODEL_DIR=/shared/models/Kimi-K3
export DATA_DIR=/shared/data/openr1mm
export SAVE_DIR=/shared/checkpoints
export EXP_NAME=kimi-k3-openr1mm-full
DRY_RUN=1 bash examples/models/kimi-k3/scripts/run-kimi-k3-openr1mm-128xblackwell.sh
bash scripts/entrypoint/ray-job.sh \
  examples/models/kimi-k3/scripts/run-kimi-k3-openr1mm-128xblackwell.sh
```

| Recipe filename                                  |               GPUs | Input                                              |
| ------------------------------------------------ | -----------------: | -------------------------------------------------- |
| `run-kimi-k3-hellaswag-128xblackwell.sh`         | 128×280G Blackwell | `train.jsonl`, `validation.jsonl`                  |
| `run-kimi-k3-hellaswag-128xblackwell-rawtext.sh` | 128×280G Blackwell | Same files; raw context/target baseline comparison |
| `run-kimi-k3-openr1mm-128xblackwell.sh`          | 128×280G Blackwell | `train.parquet`                                    |
| `run-kimi-k3-llava-onevision-128xblackwell.sh`   | 128×280G Blackwell | `train/` JSONL shards and `READY.json`             |
| `run-kimi-k3-pokemon-64xblackwell.sh`            |  64×280G Blackwell | `pokemon_gpt4o_zh.parquet`                         |
| `run-kimi-k3-pokemon-128xblackwell.sh`           | 128×280G Blackwell | Same Parquet file                                  |
| `run-kimi-k3-pokemon-192xgpu-blackwell.sh`       | 192×280G Blackwell | Same Parquet file                                  |
| `run-kimi-k3-pokemon-lora-64xblackwell.sh`       |  64×280G Blackwell | Same Parquet file; language-backbone LoRA          |

`SAVE_DIR` enables saving to the stable `${SAVE_DIR}/${EXP_NAME}` directory and loading from the same directory. Without it, recipes do not save checkpoints. OpenR1-MM and OneVision save **model weights only** by default; optimizer and scheduler state are not preserved. `SAVE_OPTIMIZER=1` enables full-state saving, which needs substantially more host memory and storage. A model-only checkpoint is not an exact training resume.

To continue an existing experiment after upgrading, keep `SAVE_DIR` unchanged and explicitly set `EXP_NAME` to the original experiment name. Using the new default changes the checkpoint directory and can restart training from the HF weights instead of resuming the existing checkpoint.

OpenR1-MM and OneVision default to frozen vision; set `FREEZE_VISION_TOWER=0` for joint vision training and revalidate memory use. `FLA_TILELANG=0` is passed to training actors by default; an explicit environment override is supported. ClearML uses the existing runtime configuration. Ray submission waits for completion and streams logs by default; set `RAY_NO_WAIT=1` to submit in the background, where submission success does not establish training success.

## OneVision Data Preparation

The processing tool remains at `scripts/tools/prepare_llavaonevision.py`.

```bash
python -m scripts.tools.prepare_llavaonevision prepare \
  --output-dir /shared/data/onevision --workers 8
export DATA_DIR=/shared/data/onevision/sft
```

Preparation pins the dataset revision in a manifest, extracts embedded images into shared files and publishes `READY.json` only after all shards complete. Re-running resumes completed shards. `--subsets` produces `SUBSET_READY.json` for smoke preparation; it is not a complete dataset readiness marker.

The `sample` subcommand can instead select a fixed number of valid rows from locally cached Parquet shards. Its images are inline data URIs. For a complete dataset, use `prepare` and make the extracted image paths accessible from every training node.

## Export

Run conversion inside the compatible training image, connected to a Ray cluster. `CKPT_PATH` must point to one `iter_*` directory. The original HF directory supplies model configuration, tokenizer and native quantization layout.

```bash
export CKPT_PATH=/shared/checkpoints/experiment/iter_0000100
python examples/models/kimi-k3/tools/convert_kimi_k3_torch_dist_to_hf_parallel.py \
  --input-dir "${CKPT_PATH}" --origin-hf-dir "${MODEL_DIR}" \
  --output-dir "${CKPT_PATH}_hf" \
  --world-size 16 --tp 4 --pp 1 --ep 16 --expert-tp 1 \
  --cpus-per-worker 16
```

The parallel exporter requires PP=1, expert-TP=1 and EP=world-size. It validates the output before publishing. Existing output is rejected unless `--replace-output` is explicitly supplied.

For a language LoRA checkpoint, use the **exact original model used for training**:

```bash
python examples/models/kimi-k3/tools/merge_kimi_k3_lora_to_hf.py \
  --input-dir "${CKPT_PATH}" --origin-hf-dir "${MODEL_DIR}" \
  --output-dir "${CKPT_PATH}_hf" --workers 8 --cpus-per-worker 4
```

This produces full HF weights with LoRA merged before native MXFP4 quantization. Vision adapters are not supported by this merge path. `compare_kimi_k3_hf_exports.py` and `validate_kimi_k3_parallel_export.py` in the same tools directory provide shard comparison and quantization checks.

## Validation and Serving

The temporary SGLang validator requires a log directory:

```bash
python examples/models/kimi-k3/tools/validate_kimi_k3_sglang.py \
  --model-path "${CKPT_PATH}_hf" --log-dir "${CKPT_PATH}_serve_logs" \
  --tp-size 8 -- \
  --weight-loader-prefetch-checkpoints --context-length 16384 \
  --max-running-requests 16 --cuda-graph-max-bs 16 --disable-decode-cuda-graph
```

Its built-in checks are text-only. Use `scripts/tools/eval_openr1mm.py` for image evaluation; inspect `--help` for endpoint, dataset and output arguments.

## Reinforcement Learning

Kimi K3 supports colocated GRPO with native MXFP4 rollout weights. Training keeps BF16 expert parameters; after each update, Bridge converts routed experts into paired `weight_packed` / E8M0 `weight_scale` tensors. Dense, shared-expert and vision weights retain their configured unquantized format. Quantization configuration is read from either the top level or `text_config`.

The SGLang v1.0.0 patch shipped in this repository must be installed on **every rollout node**. Its reload hooks preserve captured runtime storage while refreshing MXFP4 repacks, fused decode buffers, MLA projections and AttnRes caches. The router supports worker removal and re-registration without applying stale requests or health checks to a replacement worker. PP weight conversion broadcasts cleaned configuration copies and avoids repeating TP/EP collectives after weights have already been gathered.

| Recipe                                                                             | Layout                                                             | Purpose                                                                     |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------ | --------------------------------------------------------------------------- |
| `scripts/training/text/run-kimi-k3-5l-8xgpu-grpo.sh`                               | Training TP2/EP4/ETP1, rollout TP8; 8 GPUs                         | Reduced 5-layer/128-expert checkpoint, text-only DAPO math smoke run        |
| `examples/models/kimi-k3/scripts/run-kimi-k3-openr1mm-128xblackwell-grpo.sh`       | Training TP4/PP4/CP2/EP32/ETP1; 128×280G Blackwell                 | Full-parameter multimodal OpenR1-MM GRPO, including vision                  |
| `examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-openr1mm-128xblackwell-grpo.sh` | Training TP2/PP4\[23,24,24,22\]/CP4/EP32(128G) or EP64(256G); ETP1 | Full-parameter Kimi K3.1 Pro GRPO with TileLang DSA reuse and fused indexer |

The Kimi K3 full recipe uses PP layer counts 21/24/24/24, eight 16-GPU rollout engines with attention TP8/DP2 and MoE EP16, CPU optimizer offload (default fraction 0.9), dummy rollout initialization followed by a full weight push, and no reference model. It clears inherited allocator settings, limits compiler threads and keeps Ray Serve probes responsive during weight synchronization. Defaults are 200 training rollouts and a model-only save every 200 rollouts, retaining one checkpoint. It initializes from HF unless `LOAD_DIR` is set. Model-only checkpoints do **not** restore optimizer state.

The standalone Kimi K3.1 Pro GRPO recipe (`run-kimi-k3.1-pro-openr1mm-128xblackwell-grpo.sh`) scales cleanly across 128 GPUs (`EP32`, 8 rollout engines) and 256 GPUs (`NUM_GPUS=256`, auto `EP64`, 16 rollout engines) with balanced PP layers `23/24/24/22`, `TP2/CP4` (`TP*CP=8` intra-node NVLink), CPU optimizer offload (`OPTIMIZER_OFFLOAD_MODE=cpu` by default for colocated `--selective-offload` compatibility; `OPTIMIZER_OFFLOAD_MODE=chunked` is opt-in), overlapped grad-reduce / param-gather / experts-wgrad with `--moe-router-fusion`, `--keep-train-process-groups`, fast logprob normalization (`RELAX_LOGPROB_FAST_PATH=1`), and TileLang DSA selection reuse + fused indexer (Blackwell). Set `RELAX_INLINE_OLD_LOG_PROBS=1` only when pairing with `--loss-type custom_loss --custom-loss-function-path ...`, set `USE_KL_LOSS=1` to load a reference model for KL regularization (automatically keeping the weights backuper enabled), and set `ROLLOUT_MAX_CONTEXT_LEN=131072` with target `MAX_RESPONSE_LEN` and `MAX_TOKENS_PER_GPU=32768` for 128K long-context RL (when `MAX_PROMPT_LEN` is unset or empty, the script derives `--rollout-max-prompt-len` as `ROLLOUT_MAX_CONTEXT_LEN - MAX_RESPONSE_LEN` and requires the budget to be positive).

```bash
export MODEL_DIR=/shared/models/Kimi-K3.1-Pro
export DATA_DIR=/shared/data/openr1mm
export SAVE_DIR=/shared/checkpoints
export HF_CHECKPOINT="${MODEL_DIR}"
export PROMPT_SET="${DATA_DIR}/train.parquet"

# Kimi K3.1 Pro 128-GPU (EP32, 8 rollout engines):
DRY_RUN=1 bash examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-openr1mm-128xblackwell-grpo.sh
bash scripts/entrypoint/ray-job.sh \
  examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-openr1mm-128xblackwell-grpo.sh

# Kimi K3.1 Pro 256-GPU long-context KL-regularized RL (EP64, 16 rollout engines):
NUM_GPUS=256 USE_KL_LOSS=1 ROLLOUT_MAX_CONTEXT_LEN=131072 MAX_RESPONSE_LEN=32768 MAX_TOKENS_PER_GPU=32768 \
  bash scripts/entrypoint/ray-job.sh \
  examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-openr1mm-128xblackwell-grpo.sh
```

The full recipe defaults to `${MODEL_DIR}/Kimi-K3` for model weights and `${DATA_DIR}/multimodal-open-r1-8k-verified/data/train-00000-of-00001_converted_noextract.parquet` for data with `prompt`, `label` and `image` fields. The example above sets `HF_CHECKPOINT` and `PROMPT_SET` explicitly to reuse the SFT directory layout. The reduced recipe expects `dapo-math-17k.jsonl` under `DATA_DIR` and the reduced checkpoint directly under `MODEL_DIR`. Its entropy coefficient 0.01 keeps gradients nonzero when the unretrained smoke checkpoint receives zero rewards; it is not a quality baseline. Optional `SAVE_DIR` enables full-state saves and resume for this reduced recipe. Experiment names and checkpoint paths are stable; timestamps appear only in log/task names. ClearML uses existing runtime configuration.

The full recipe enables expert-routed weight updates by default; set `COLOCATE_EXPERT_WEIGHT_ROUTING=0` to use broadcast. Dynamic sampling filters are disabled by default; they can be enabled with explicit CLI arguments.

The full OpenR1-MM recipe selects the Kimi K3 reward in [`rewards/openr1mm.py`](./rewards/openr1mm.py) through `--custom-rm-path examples.models.kimi-k3.rewards.openr1mm.reward_func`. It scores complete final answers, including XML `<answer>...</answer>` blocks and Kimi-native final channels; unfinished or ambiguous final answers receive zero reward. Use this custom path when adapting the recipe. The reduced DAPO math recipe uses `deepscaler`.

Both recipes enable `OPEN_TRAINING_MXFP4_FAKE_QAT_FLAG=1` and `FLA_TILELANG=0` through `--train-env-vars`. Fake QAT uses a straight-through estimator: routed-expert forward weights use the same quantize/dequantize grid as online MXFP4 export, while gradients reach the BF16 master. The hook is disabled by default outside these recipes. Rollout sends exactly one raw media token per image; the training processor retains the original prompt and performs its own image expansion.

### Bounded Synchronous Checkpoint Saving

Both Dockerfiles include bounded synchronous staging through the `common` section of `docker/patch/latest/megatron.patch`. The full GRPO recipe explicitly enables it; set `MEGATRON_SYNC_SAVE_BOUNDED_STAGING=0` to revert that recipe to the original synchronous writer. For other launches, the patch defaults to disabled. Async saving is unchanged.

- `MEGATRON_SYNC_SAVE_BOUNDED_STAGING=1`: stage a bounded window and write sequentially instead of preloading the complete checkpoint onto CPU.
- `MEGATRON_SYNC_SAVE_STAGE_BYTES`: per-rank live staging budget, default 1 GiB. A single larger tensor is allowed when the window is empty, so the bound is `max(budget, largest_tensor)`.
- Budget `0` stages/writes one tensor at a time; it does **not** select the original writer.
- This bounds live staging tensors, not total RSS, optimizer/offload memory, serialization scratch or filesystem page cache. Writing may trade throughput for memory; measure on the target storage.

The recipe forwards both environment variables to training actors; use the same settings on every rank before launch. Old images without this patch continue using their original save implementation even if these variables are set; deploy a rebuilt image consistently on all nodes to obtain the optimization. Existing running jobs do not pick up the patch. Checkpoint format and loading remain unchanged.

Staging, write and cleanup errors propagate through checkpoint finalization, preserving the first failure. This cannot recover from process death or a broken process group. Validate full-size save/reload on the target cluster and measure per-node memory; CPU tests do not establish multi-node GPU correctness.

### Diagnosing Train/Rollout Differences

`examples/models/kimi-k3/tools/probe_mxfp4_mismatch_floor.py` compares prompt logprobs for native MXFP4 and BF16-dequantized copies, using identical token IDs and the same SGLang engine. Supply `--mxfp4-dir`, `--bf16-dir`, `--data` and optionally `--n-prompts`. It uses TP1, so each tested checkpoint must fit on one GPU. This is a diagnostic reference, not a proof that an online weight push is correct: also check reload storage identity, finite losses/gradients and repeated updates in the target image. CPU tests do not establish CUDA-graph, quantization-kernel or multi-node save/reload correctness.

## Limits

- MTP, dynamic CP, all-gather CP and VPP are not supported for Kimi K3. Fixed CP uses zigzag partitioning; TP greater than one requires sequence parallelism.
- Large context lengths, joint vision training and full-state checkpoint saves require separate capacity validation. These scripts do not establish 256k-context readiness.
- CPU unit tests and Gloo tests do not validate NCCL, multi-node Ray export, CUDA quantization or actual image serving. Run those checks in the target image and cluster before merging for production use.

## Next Steps

- [SFT Training](../../../docs/en/guide/sft-training.md)
- [Model Checkpoint Conversion](../../../docs/en/guide/model-conversion.md)
- [LoRA Training](../../../docs/en/guide/low-rank-adaptation-training.md)
