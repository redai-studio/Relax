# MiMo-V2.6-Flash GRPO

Run the commands from the repository root with a BF16 Hugging Face checkpoint that has separate Q, K and V projections. Use a Relax image with the [SGLang 0.5.21 patch](../../../docker/patch/sglang/v0.5.21.patch). Set `DRY_RUN=1` to inspect the training command before submitting a job.

## OpenR1MM on 128 GPUs

Use a running Ray cluster with 16 nodes of eight GPUs each. Set `RAY_ADDRESS` to the GCS address and `RAY_DASHBOARD_ADDRESS` to the Ray Jobs URL. Use absolute paths available on every node. The 48-layer checkpoint must include the vision weights, processor and model code. Keep both vision and audio configurations in the checkpoint because SGLang v0.5.21 checks both to enable multimodal inputs. Set `ROLLOUT_MODEL_DIR` if each rollout host has an identical local copy.

The two multimodal recipes train the language model on 64 GPUs with TP2, PP4 and EP16. They freeze the vision encoder and projection. Four TP16 SGLang engines run on the other 64 GPUs. Each rollout produces one optimizer update and the actor sends fresh weights to the engines before the next rollout.

Convert the raw training parquet into rows with `prompt`, `image` and `label`. The built-in `openr1mm` reward scores the final answer in `<answer>` tags. This example needs no external agent or reward server.

```bash
python3 scripts/tools/process_openr1.py --input-dir "$RAW_PARQUET" --output-dir "$TRAIN_PARQUET"
bash examples/models/mimo-v2.6-flash/scripts/run-mimo-v2.6-flash-openr1mm-128xgpu.sh \
    "$BF16_CHECKPOINT" "$TRAIN_PARQUET" "$OUTPUT_DIR"
```

The default run uses CP1, 2,048 prompt tokens and 2,048 response tokens. It runs 200 updates with 32 prompts and eight completions per prompt. It saves every 50 updates and retains the two most recent checkpoints in `$OUTPUT_DIR`. Use a fresh directory for a new run. For a short run without checkpoint loading or saving, prefix the training command with `NUM_ROLLOUT=2 SAVE_INTERVAL=0`.

Both multimodal scripts derive the global batch size from the final sampling arguments. For example, appending `--n-samples-per-prompt 2` to the OpenR1MM command gives 64 samples per update with the default 32 prompts.

## 128K agentic RL on 128 GPUs

Use a JSONL dataset with `messages`, `images`, `label` and `metadata`. Install your resident agent on every worker. The agent supplies trajectory rewards. Keep application-specific parsing, sample conversion and loss hooks in your own package. Pass any extra training flags after the output directory.

```bash
export AGENT_COMMAND='python3 -m my_agent.run'
export AGENT_CWD="$AGENT_ROOT"
bash scripts/training/multimodal/run-mimo-v2.6-flash-agentic-grpo.sh \
    "$BF16_CHECKPOINT" "$PROMPTS_JSONL" "$OUTPUT_DIR"
```

This example uses TP2/CP8 with static zigzag THD packing and all-to-all communication. Each update uses 64 prompts and four completions per prompt. The default is two updates. Set `NUM_ROLLOUT` and `SAVE_INTERVAL` for a longer run. The agentic and text examples enable routing replay and require a compatible SGLang runtime and router.

## Text smoke test on eight GPUs

Use a reduced four-layer checkpoint and a JSONL file containing `prompt` chat messages and a reference `label`. This example colocates training and rollout on one node. It defaults to the math reward and a small entropy bonus to exercise the optimizer even when all responses in a group receive equal rewards.

```bash
bash scripts/training/text/run-mimo-v2.6-flash-grpo.sh \
    "$FOUR_LAYER_CHECKPOINT" "$MATH_JSONL" "$OUTPUT_DIR" --rm-type dapo --reward-key score
```
