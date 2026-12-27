# SenseNova Image-Edit RL with ART

SenseNova ART image-edit reinforcement learning uses SGLang to generate and cache ODE trajectories, and an FSDP2 actor to replay those trajectories and update the SenseNova-U1.5 model.

The supported configuration is **single-node, 8-GPU synchronous colocation** (one SGLang replica per GPU) with full-parameter tuning of the generation branch, a frozen understanding branch, `CFG=1`, and thinking disabled. Image-edit SFT and GRPO continue to use their own entry points.

## Prerequisites and Data

### Runtime Image

Use the CUDA 13 image built from `docker/Dockerfile.cu13` (see [Docker Release Guidelines](../../../docker/README.md)), which includes SGLang v1.0.0 with SenseNova ART support. If you build SGLang separately in a custom environment, apply `docker/patch/sglang/v1.0.0.patch` to the matching SGLang source before installing.

### Reward Service (TextPecker Example)

The default launch script uses TextPecker as the reward scorer, which requires:

- Python packages: `openai` and `lpips`
- Offline AlexNet weights at `$TORCH_HOME/hub/checkpoints/alexnet-owt-7be5be79.pth` (or the equivalent path under `torch.hub.get_dir()/checkpoints`)
- A separately running OpenAI-compatible TextPecker service with its `/v1` endpoint and served model name

During training, OCR runs on the remote TextPecker service and LPIPS runs on the training host CPU.

### Model and Dataset

Provide a SenseNova-U1.5 checkpoint accessible to all workers and a JSONL prompt manifest. Use worker-accessible absolute paths for all images. Each JSONL line contains:

- `prompt`: the image-editing instruction.
- `metadata.images`: ordered list of conditioning image paths.
- `metadata.gt_path`: ground-truth target image path (must not duplicate any path in `metadata.images`).
- `metadata.target_texts`: expected OCR target strings.

Example:

```json
{"prompt":"Replace the sign text with NEW","metadata":{"images":["/data/source.png"],"gt_path":"/data/target.png","target_texts":["NEW"]}}
```

## Launch

Use an idle, dedicated Ray cluster (training shuts down Ray Serve applications on the cluster when it exits). Specify the model, dataset, reward service, and output paths explicitly via environment variables. Use fresh `ARTIFACT_ROOT` and `SAVE_DIR` directories separate from code, input data, and resume checkpoints.

The following example uses a 1024-pixel budget with 8 prompts and 8 candidates per prompt (64 candidates per rollout):

```bash
export MODEL_PATH=/models/SenseNova-U1.5
export PROMPT_SET=/data/train.jsonl
export REWARD_ENDPOINT=http://reward-host:8848/v1
export REWARD_MODEL_NAME=TextPecker
export ARTIFACT_ROOT=/runs/art-example/artifacts
export SAVE_DIR=/runs/art-example/checkpoints
export N_PROMPTS=8 N_SAMPLES=8 RESOLUTION=1024 STEPS=20
export NUM_ROLLOUT=100 SAVE_INTERVAL=50
export ART_TRAIN_STEP_INDICES='[0,10,19]'
export ART_MAX_CACHE_BYTES=34359738368 ART_MAX_REPLAY_BYTES=68719476736

# Point to your target Ray cluster
export RAY_ADDRESS=ray-head:6379
export RAY_DASHBOARD_ADDRESS=http://ray-head:8265

RAY_NO_WAIT=1 bash scripts/entrypoint/ray-job.sh \
  scripts/training/diffusion/run-sensenova-i2i-art-full-8xgpu.sh
```

Key options:

- **Batch geometry**: On 8 GPUs, `N_SAMPLES` must be an even integer (`>= 2`) and `N_PROMPTS * N_SAMPLES` must be divisible by 16.
- **Cache limits**: `ART_MAX_CACHE_BYTES` and `ART_MAX_REPLAY_BYTES` act as upper bounds rather than preallocations; size them according to image resolution and host RAM.
- **Inference config**: Defaults to `scripts/training/diffusion/configs/sglang-sensenova-art-8xgpu.yaml` (eight single-GPU engines). Set `SGLANG_CONFIG_PATH` to use another config.
- **Submission and cleanup**: Set `RAY_NO_WAIT=1` to return immediately after submission, or omit it to follow logs. To skip pre-submission worker cleanup on an already prepared cluster, set `RELAX_SKIP_CLUSTER_CLEANUP=1` (this does not make sharing Serve applications across concurrent jobs safe).
- **Extra training flags**: Additional training flags can be appended directly to the command, for example `--use-clearml --use-metrics-service --tb-project-name <project> --tb-experiment-name <exp>`.

Before submitting, make sure input images, offline AlexNet weights, the reward service, and sufficient output disk space are all ready.

## Resume and Evaluation

### Resuming from a Checkpoint

To resume training from an existing checkpoint:

1. Point `LOAD_DIR` to the previous checkpoint root directory.
2. Choose fresh `ARTIFACT_ROOT` and `SAVE_DIR` directories.
3. Set `NUM_ROLLOUT` higher than the restored rollout count.

Only fully committed checkpoints can be resumed. Resuming restores model weights, optimizer and LR state, RNG state, and dataset progress together. Keep the prompt manifest, referenced media files, and tokenizer unchanged when resuming; otherwise resume aborts during validation.

### Held-Out Evaluation

Held-out evaluation requests only the final ODE output images and uses deterministic initial noise per dataset and candidate across rounds, keeping evaluation rounds comparable while training noise continues to vary per round.

## Limitations

- **Dataset**: ART requires an eager data source with `max_staleness=0`; streaming data sources and stale async rollouts are not supported.
- **Failure handling**: A reward scoring failure skips the current rollout; a failure partway through a training update requires resuming from the latest committed checkpoint.
- **Unsupported features**: SenseNova-specific LoRA, TP/SP/distributed CFG, and optional FA3 adapters are not supported in this profile.
