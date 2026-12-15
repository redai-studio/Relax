# MiMo-V2.6-Pro RL

Run these commands from the repository root on a Ray cluster with eight GPUs per node. Set `RAY_ADDRESS` to the cluster GCS address and `RAY_DASHBOARD_ADDRESS` to the Ray Jobs URL. Use absolute paths visible at the same locations on all nodes. Both recipes use the same 70-layer BF16 Hugging Face checkpoint with separate Q, K and V projections for training and rollout. Set `ROLLOUT_MODEL_DIR` only if the SGLang hosts have an identical local copy.

Use a Relax image with the [SGLang 0.5.21 patch](../../../docker/patch/sglang/v0.5.21.patch) and NIXL with UCX. Each rollout engine uses TP8 and PP5, with 14 layers per stage. Both recipes use CUDA graphs for decode and eager execution for prefill. Set `DRY_RUN=1` to print the training command without submitting a job.

## OpenR1MM on 160 GPUs

Convert the training split with the [OpenR1MM converter](../../../scripts/tools/process_openr1.py). Each row contains a `prompt` message list, an `image` list of encoded image bytes and a `label`. The built-in `openr1mm` reward checks the final answer in `<answer>` tags.

```bash
python3 scripts/tools/process_openr1.py --input-dir "$RAW_PARQUET" --output-dir "$TRAIN_PARQUET"
bash examples/models/mimo-v2.6-pro/scripts/run-mimo-v2.6-pro-openr1mm-160xgpu.sh \
    "$BF16_CHECKPOINT" "$TRAIN_PARQUET" "$OUTPUT_DIR"
```

The example runs 200 GRPO updates by default. Each rollout generates eight responses per prompt for 32 prompts and runs one update with a global batch of 256. The prompt and response limits are 2,048 tokens each. The actor trains the full language model using TP8, PP5, EP32 and CP1 with the vision tower and projection frozen. Four rollout engines share all 160 GPUs with the actor.

The script saves every 50 updates and keeps the latest two checkpoints in `$OUTPUT_DIR/$EXP_NAME/checkpoints`. It starts from the Hugging Face weights when the directory is empty and resumes from the latest checkpoint on subsequent launches. Use a new output directory or experiment name for a fresh run. The submission log goes to `$OUTPUT_DIR/log`.

For a short run without checkpoint loading or saving, prefix the training command with `NUM_ROLLOUT=2 ROLLOUT_BATCH_SIZE=8 N_SAMPLES_PER_PROMPT=4 SAVE_INTERVAL=0`. The global batch size follows the product of the prompt count and responses per prompt.

## 128K agentic RL on 224 GPUs

The [128K recipe](../../../scripts/training/multimodal/run-mimo-v2.6-pro-rl-128k-224xgpu.sh) expects JSONL with `messages`, `images`, `label` and `metadata`. Provide your own agent and reward implementation, sample conversion function, loss function and YAML configuration. Install the Python hooks on the workers and set the two function paths to importable dotted names.

```bash
export AGENT_COMMAND='python3 -m my_agent.run'
export AGENT_CWD="$AGENT_ROOT"
export CUSTOM_CONVERT_SAMPLES_TO_TRAIN_DATA_PATH=my_agent.training.convert_samples
export CUSTOM_LOSS_FUNCTION_PATH=my_agent.training.loss
export CUSTOM_CONFIG_PATH="$AGENT_ROOT/training.yaml"
bash scripts/training/multimodal/run-mimo-v2.6-pro-rl-128k-224xgpu.sh \
    "$BF16_CHECKPOINT" "$PROMPTS_JSONL" "$CHECKPOINT_DIR"
```

The script writes the rollout layout to `$CHECKPOINT_DIR/.relax/sglang-224xgpu.yaml` on shared storage, including during a dry run. The submission log goes to `$CHECKPOINT_DIR/log`.

The agent returns rewards. Pass additional agent settings with `--agent-env KEY=VALUE`. If your hooks use answer spans, set `HARNESS_RESPONSE_SPANS` to the extractor for visible answers. The converter and loss must support CP4 and the same reward and token-mask conventions.

The actor uses TP8, CP4, PP7, EP32 and DP1 with the vision tower and projection frozen. Five rollout engines share 200 GPUs with the actor. The remaining 24 GPUs run training only. Each update samples four responses per prompt for 64 prompts, with up to 122,880 prompt tokens and 8,192 response tokens. The default is 332 rollouts. The recipe saves every ten updates, retains two checkpoints and resumes from the supplied checkpoint directory when available.
