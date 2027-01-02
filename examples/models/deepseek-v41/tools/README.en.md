# DeepSeek V4.1 Flash multimodal checkpoint conversion (1017 and 1214)

[中文](./README.md)

**Relax supports DeepSeek-V4.1-Flash-1214.** Both 1214 and 1017 use the same checkpoint conversion and launch procedures and the same training settings for SFT and OpenR1 GRPO.

The examples below use 1017. For 1214, replace `1017` with `1214` in model directory names and run `export HF_CKPT="$MODEL_DIR/DeepSeek-V4.1-Flash-1214-bf16-vision"` before launching training. Both launch scripts keep `1017` in their filenames. When switching versions, use a new `EXP_NAME` or `SAVE_DIR` to avoid resuming from a checkpoint for the previous version.

Relax freezes the vision head on both versions by default, including the vision encoder (ViT) and the aligner. Training the vision head is currently unsupported.

Both 128-GPU recipes use the full multimodal model for BF16 training on Hopper with CUDA 13. OpenR1 GRPO also uses BF16 for rollout. To serve the official 1017 model separately as a GenRM judge, point the judge's `model_path` at the original mixed-precision HF snapshot. [Hopper images](../../../../docker/README.md) · [SFT](../scripts/run-deepseek-v4.1-flash-1017-sft-128xh800.sh) · [OpenR1 GRPO](../scripts/run-deepseek-v4.1-flash-1017-openr1mm-128xh800.sh)

For SFT, set `PROMPT_DATA` and optionally `VAL_DATA` to multimodal JSONL files with `messages`, `images`, and optional `tools` fields. For OpenR1, convert the source data to Parquet with `prompt`, `image`, and `label` columns. Split it into disjoint training and validation sets and pass them as `PROMPT_DATA` and `EVAL_DATA`. [OpenSearch-VL data preparation](../../../opensearch_vl/data-preparation.md) · [OpenR1 converter](../../../../scripts/tools/process_openr1.py)

## Prepare the BF16 training base

Run from the Relax repository root in the training environment. Set `SOURCE_1017` to the complete `deepseek-ai/DeepSeek-V4.1-Flash-1017` snapshot and choose a new output directory accessible to every training node. [BF16 converter](./convert_to_bf16.py)

```bash
export MODEL_DIR=/path/to/models
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
TOOLS="$PWD/examples/models/deepseek-v41/tools"
SOURCE_1017="$MODEL_DIR/DeepSeek-V4.1-Flash-1017"
BASE_1017="$MODEL_DIR/DeepSeek-V4.1-Flash-1017-bf16-vision"
convert=(python "$TOOLS/convert_to_bf16.py" --model-dir "$SOURCE_1017" --save-dir "$BASE_1017")
"${convert[@]}" --check-only
"${convert[@]}"
```

`--check-only` validates source shard headers and required assets and estimates the output size. By default, the converter keeps all 40 language layers, the frozen vision tower, aligner, image markers, image router biases and image processor. It dequantizes FP8 dense weights and FP4 routed experts to BF16 and preserves the original bytes of the frozen Engram embeddings and their scales.

When the source specifies `dspark_target_layer_ids`, full multimodal conversion writes the MTP weights to `dspark/` under the output directory. The main weight index excludes MTP. With DSpark enabled, SGLang versions that support subfolder discovery can load the draft directly from this layout. Text-only and reduced-depth conversions skip the draft.

To resume an interrupted conversion, append `--resume` to the same command. The converter sets `complete` to `true` in `conversion.json` when it finishes. Both training scripts default to `BASE_1017` as set above. For a custom directory, set `export HF_CKPT="$BASE_1017"`.

## Launch on a 128-GPU Ray cluster

Run the appropriate command from the repository root on the head node with `MODEL_DIR` set as above. SFT reads `DATA_DIR/train.jsonl` by default and enables validation when `val.jsonl` is present. To resume an existing SFT run, set `EXP_NAME` to its original checkpoint directory name.

OpenR1 GRPO uses low reasoning effort, a 2,048-token prompt limit, a 6,144-token response limit and CP2. The [reward function](../rewards/openr1mm.py) scores only the single nonempty `<answer>...</answer>` block after `</think>`. By default, it saves a training checkpoint every 50 steps in `${SAVE_DIR}/${EXP_NAME}/checkpoints/` and keeps the two most recent checkpoints.

New runs train the MoE router weights by default. To resume an SFT or GRPO checkpoint trained with frozen routers, append `--freeze-params-name-list '\.mlp\.router\.weight$'` to the launch command so the trainable parameters match the saved optimizer state. This applies to both 1017 and 1214.

Both scripts reuse the experiment directory. Keep `SAVE_DIR` and `EXP_NAME` unchanged to resume from an existing training checkpoint. Change either value to start a new experiment. Each launch adds a timestamp to the ClearML task name and writes logs to `${SAVE_DIR}/${EXP_NAME}/logs/submit-<timestamp>.log`.

By default, both scripts follow the logs until the job finishes. Set `RAY_NO_WAIT=1` to return immediately after submission. In this mode, the log file contains only the submission output. Unset the variable or leave it empty to restore blocking mode. Any nonempty value, including `0`, enables nonblocking submission.

```bash
SCRIPTS=examples/models/deepseek-v41/scripts
DATA_DIR=/path/to/sft-jsonl SAVE_DIR=/path/to/sft-runs \
  bash scripts/entrypoint/ray-job.sh "$SCRIPTS/run-deepseek-v4.1-flash-1017-sft-128xh800.sh"

DATA_DIR=/path/to/openr1 SAVE_DIR=/path/to/rl-runs \
  PROMPT_DATA=/path/to/openr1/train.parquet EVAL_DATA=/path/to/openr1/eval.parquet \
  bash scripts/entrypoint/ray-job.sh "$SCRIPTS/run-deepseek-v4.1-flash-1017-openr1mm-128xh800.sh"
```

## Export a full-parameter DCP to BF16 HF

Select a DCP iteration directory. The CPU exporter restores the trained weights from DCP and fills in the frozen vision assets and Engram tables from the exact BF16 base used for training. Keep that base and preserve shard modification times when moving it so the checkpoint's base identity check succeeds. [HF exporter](../../../../scripts/tools/convert_checkpoint_to_hf_cpu.py)

The exporter preserves the dtypes of the trained tensors in the DCP. Some normalization weights and Engram projections may be FP32. The `dtype_changes` field in the `--dry-run` output lists differences from the BF16 base.

```bash
DCP_ITER=/path/to/checkpoints/iter_0000100
HF_EXPORT="$MODEL_DIR/DeepSeek-V4.1-Flash-1017-trained-bf16"
export_hf=(python scripts/tools/convert_checkpoint_to_hf_cpu.py
  --input-dir "$DCP_ITER" --origin-hf-dir "$BASE_1017" --output-dir "$HF_EXPORT"
  --allow-base-fallback vision --allow-base-fallback engram)
"${export_hf[@]}" --dry-run
"${export_hf[@]}"
```

## Merge a LoRA-only DCP into a complete BF16 HF model

For a 1017 checkpoint saved with `--save-lora-only`, point `--adapter-dir` at the training iteration directory and `--base-hf-dir` at the BF16 base used for training. The tool merges the trained attention and MoE adapters and preserves the vision tower, Engram tables and image processor files. Load the output directly as a standalone HF model. [LoRA merge tool](../../../../scripts/tools/merge_lora_adapter_to_hf.py)

```bash
LORA_ITER=/path/to/lora-checkpoints/iter_0000100
HF_EXPORT="$MODEL_DIR/DeepSeek-V4.1-Flash-1017-lora-merged-bf16"
merge=(python scripts/tools/merge_lora_adapter_to_hf.py
  --base-hf-dir "$BASE_1017" --adapter-dir "$LORA_ITER"
  --output-dir "$HF_EXPORT")
"${merge[@]}" --dry-run
"${merge[@]}"
```

## Requantize trained weights to native HF format (optional)

To deploy a trained model in the original 1017 mixed-precision format, pass the BF16 HF export from the previous step and the matching official snapshot to `convert_to_native.py`. It writes the original shard layout, requantizes changed blocks to FP8 for dense weights and MXFP4 for routed experts, verifies frozen assets byte for byte, and restores the untrained MTP weights from the official snapshot. [Native converter](./convert_to_native.py)

Directly requantizing the trained BF16 weights to the native mixed-precision format may reduce the gains from training.

Run on an existing Ray GPU cluster. Every worker needs access to the paths and must be able to import modules from the tools directory, Relax and Megatron Bridge. Choose an output directory that does not yet exist. Set `PROVENANCE` to a separately verified record of the BF16 export. The JSON record must supply `model_path` (pointing to `HF_EXPORT`), `hashes_verified` (set to `true` after verification), `files_sha256["model.safetensors.index.json"]`, `completed_updates` and `verification.weights_sha256`.

```bash
PROVENANCE=/path/to/verified-bf16-provenance.json
python "$TOOLS/convert_to_native.py" \
  --native "$SOURCE_1017" --trained "$HF_EXPORT" --source-provenance "$PROVENANCE" \
  --output "$MODEL_DIR/DeepSeek-V4.1-Flash-1017-trained-native"
```
