# DeepSeek V4.1 Flash-1017 multimodal checkpoint conversion

[中文](./README.md)

Both 128-GPU recipes use a BF16 base with the full vision tower. Vision SFT uses it for training, and OpenR1 GRPO uses it for training and rollout. To serve the official 1017 model as a GenRM judge, point the judge's `model_path` directly at the original mixed-precision HF snapshot. [Vision SFT](../scripts/run-deepseek-v4.1-flash-1017-vision-sft-128xh800.sh) · [OpenR1 GRPO](../scripts/run-deepseek-v4.1-flash-1017-openr1mm-128xh800.sh)

## Prepare the BF16 training base

Run from the Relax repository root in the training environment. Set `SOURCE_1017` to the complete `deepseek-ai/DeepSeek-V4.1-Flash-1017` snapshot and choose a new output directory accessible to every training node. [BF16 converter](./convert_to_bf16.py)

```bash
export MODEL_DIR=/path/to/models
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
TOOLS="$PWD/examples/models/deepseek-v4.1/tools"
SOURCE_1017="$MODEL_DIR/DeepSeek-V4.1-Flash-1017"
BASE_1017="$MODEL_DIR/DeepSeek-V4.1-Flash-1017-bf16-vision"
convert=(python "$TOOLS/convert_to_bf16.py" --model-dir "$SOURCE_1017" --save-dir "$BASE_1017")
"${convert[@]}" --check-only
"${convert[@]}"
```

`--check-only` validates source shard headers and required assets and estimates the output size. By default, the converter keeps all 40 language layers, the frozen vision tower, aligner, image markers, image router biases and image processor. It dequantizes FP8 dense weights and FP4 routed experts to BF16 and preserves the original bytes of the frozen Engram embeddings and their scales. The training base omits the MTP/DSpark speculative decoding components.

To resume an interrupted conversion, append `--resume` to the same command. The converter sets `complete` to `true` in `conversion.json` when it finishes. Both training scripts default to `BASE_1017` as set above. For a custom directory, set `export HF_CKPT="$BASE_1017"`.

## Export a training checkpoint to HF

Select a DCP iteration directory. The CPU exporter restores the trained weights from DCP and fills in the frozen vision assets and Engram tables from the exact BF16 base used for training. Keep that base and preserve shard modification times when moving it so the checkpoint's base identity check succeeds. [HF exporter](../../../../scripts/tools/convert_checkpoint_to_hf_cpu.py)

```bash
DCP_ITER=/path/to/checkpoints/iter_0000100
HF_EXPORT="$MODEL_DIR/DeepSeek-V4.1-Flash-1017-trained-bf16"
export_hf=(python scripts/tools/convert_checkpoint_to_hf_cpu.py
  --input-dir "$DCP_ITER" --origin-hf-dir "$BASE_1017" --output-dir "$HF_EXPORT"
  --allow-base-fallback vision --allow-base-fallback engram)
"${export_hf[@]}" --dry-run
"${export_hf[@]}"
```

## Requantize trained weights to native HF format (optional)

To deploy a trained model in the original 1017 mixed-precision format, pass the BF16 HF export from the previous step and the matching official snapshot to `convert_to_native.py`. It writes the original shard layout, requantizes changed blocks to FP8 for dense weights and MXFP4 for routed experts, verifies frozen assets byte for byte, and restores the untrained MTP weights from the official snapshot. [Native converter](./convert_to_native.py)

Run on an existing Ray GPU cluster. Every worker needs access to the paths and must be able to import modules from the tools directory, Relax and Megatron Bridge. Choose an output directory that does not yet exist. Set `PROVENANCE` to a separately verified record of the BF16 export. The JSON record must supply `model_path` (pointing to `HF_EXPORT`), `hashes_verified` (set to `true` after verification), `files_sha256["model.safetensors.index.json"]`, `completed_updates` and `verification.weights_sha256`.

```bash
PROVENANCE=/path/to/verified-bf16-provenance.json
python "$TOOLS/convert_to_native.py" \
  --native "$SOURCE_1017" --trained "$HF_EXPORT" --source-provenance "$PROVENANCE" \
  --output "$MODEL_DIR/DeepSeek-V4.1-Flash-1017-trained-native"
```
