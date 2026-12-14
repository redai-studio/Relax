# InSight-doc multimodal CPT

A CPU-only preparation and verification recipe for Qwen4. It downloads one pinned public Parquet shard, converts historical tool calls, and runs Relax's real multimodal CPT dataset and the checkpoint's tokenizer/processor. It does not execute the recorded tools or start training.

The first [InSight-doc shard](https://huggingface.co/datasets/m-Just/InSight-doc-SFT-18k/blob/18fe1e79c0d1e66dc0a5c29ba8da50cea3308f7f/data/train-000000.parquet) is 243,988,220 bytes and contains **45 trajectories**, not hundreds. Forty contain tool calls. This recipe uses those complete trajectories, including all original pages and tool-returned crops; it does not duplicate rows to inflate the count.

## One command

Run from a Relax checkout in its existing training environment. Provide a Qwen4 checkpoint with its native tokenizer and processor; model weights are not loaded. Dependencies are already part of the Relax environment (`huggingface_hub`, `pyarrow`, Pillow, PyTorch and Transformers).

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
PYTHONPATH="$PWD:${PYTHONPATH:-}" \
python examples/insight_doc_cpt/prepare.py \
  --model /path/to/Qwen4-35B-A3B \
  --output /path/to/insight-doc-cpt
```

The output directory contains the pinned source shard, original image files, `train.jsonl`, `report.json`, and the first complete expanded input in `sample.txt`. Keep generated data outside the Git checkout or under ignored `outputs/`. No private dataset, model, endpoint or credential is bundled.

## Data and objective

```text
system → user(original pages) → assistant(analysis + tool_call)
       → tool_response(crop) → assistant(answer)
```

Inline `<tool_call>` JSON becomes a `tool_call` record; Relax merges it into the preceding assistant turn. The top-level `tools` list is injected by the native Qwen4 encoder. Original assistant text, arguments, tool results, image order and final answers are preserved.

Training uses next-token prediction over all text, including system instructions, tool schemas, user requests, assistant analysis, calls, observations and answers. With `image=1`, expanded image placeholders and visual boundary tokens are targets too: this is token cross-entropy, not pixel reconstruction. The recipe checks the input contract, not model quality or a CPT benefit.

## What is verified

- Every retained tool trajectory passes the real image processor. Image counts and grid-derived visual token counts agree.
- On the first complete user-image/tool-image trajectory, input IDs match direct checkpoint encoding plus processing.
- Default/empty masks, all-on, all-off, and each of the seven switches disabled separately are checked. Changing a mask never changes input IDs. Text from every role and the full visual spans are checked, including `image × containing_role`.
- The tool schema is present exactly once. Both assistant turns are checked. Next-token alignment excludes the nonexistent final target.
- Images are capped at 256 tokens each; whole trajectories over 16,384 tokens are omitted from `train.jsonl` and recorded in the report. There is no text/image truncation. This resolution is a small pipeline example, not a document-reading quality recommendation.

The existing synthetic Qwen4 regression tests additionally cover literal special-token text and framework configuration propagation. This recipe's verification uses actual public images and traces.

## Optional training

After the CPU command succeeds, reuse the existing two-node Qwen4 CPT launcher on an available 16-GPU Ray cluster. Use shared model/data/output paths visible to both nodes and the same Relax checkout on both. This command is separate from preparation and has not been executed as part of the CPU verification.

```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B \
DATA_PATH=/path/to/insight-doc-cpt/train.jsonl \
SAVE_DIR=/path/to/insight-doc-cpt/checkpoints \
NUM_STEPS=10 GLOBAL_BATCH_SIZE=8 SEQ_LENGTH=16384 IMAGE_MAX_TOKEN_NUM=256 \
RAY_NO_WAIT=1 \
bash scripts/training/cpt/run-qwen4-35B-A3B-vl-cpt-16xgpu.sh \
  --sft-cpt-loss-mask '{"system":1,"tools":1,"user":1,"assistant":1,"tool_call":1,"tool_response":1,"image":1}'
```

Set any key to `0` to disable its targets while retaining the context. Both assistant turns share `assistant`; images also require their containing role to be enabled. Omitted text keys default to `1`, and omitted `image` defaults to `0`. Padding and nonexistent next-token targets remain excluded. Different masks change the loss denominator, so their scalar losses are not directly comparable.

The tiny training subset has no independent quality evaluation split. A short run can validate training integration; it cannot demonstrate improved document QA.

## License

The dataset's added annotations, trajectories and packaging use Apache-2.0. Original document images and derived source content retain upstream terms; consult the [dataset card](https://huggingface.co/datasets/m-Just/InSight-doc-SFT-18k). The recipe downloads the public release rather than redistributing images in this repository.
