# Continued Pretraining (CPT)

Relax provides CPT for text documents and multimodal conversations through the existing SFT pipeline. It reuses the existing model configuration and checkpoint conversion flow without introducing a separate training service.

```bash
--loss-type sft \
--sft-training-mode cpt \
--sft-cpt-template qwen3_5 \
--prompt-data /path/to/train.jsonl \
--input-key text \
--use-dynamic-batch-size \
--max-tokens-per-gpu 8192 \
--sft-oversize-strategy truncate_right
```

`--sft-training-mode` defaults to `sft`, so existing SFT and RL scripts do not need to change. CPT still uses the `causal_lm` objective; do not set `--task-type` or `--loss-type` to `cpt`.

For Qwen3.5-35B-A3B, you can use the provided launcher directly:

```bash
CPT_ROOT=/path/to/Relax-CPT \
HF_CHECKPOINT=/path/to/Qwen3.5-35B-A3B \
PROMPT_DATA=/path/to/cpt.jsonl \
bash scripts/training/cpt/run-qwen3.5-35B-A3B-cpt-8xgpu.sh
```

For a two-node, 16-GPU run, use `run-qwen3.5-35B-A3B-cpt-16xgpu.sh` from the same directory and provide the existing Ray cluster's `RAY_ADDRESS` and the rank-0 GPU node's `MASTER_ADDR`. The delivery image loads Megatron from `/root/Megatron-LM` by default and checks the expert grad norm fix before launch; no additional runtime patch mount is required.

## Text Documents and Supervision

Each row represents one document. Existing JSONL and Parquet readers are supported. For example:

```json
{"text": "This is a complete domain document."}
```

The ms-swift pretraining data format is also supported by setting `--input-key messages`:

```json
{"messages": [{"role": "assistant", "content": "This is a complete domain document."}]}
```

If `--input-key` is omitted and the row does not contain the default `input` field, Relax tries `text` and then `messages`. An explicitly specified custom column name does not fall back. Each `messages` value must contain exactly one plain-text assistant message.

- Text is passed directly to the tokenizer without applying a chat template or adding system, user, assistant, or thinking prefixes.
- `--sft-cpt-template raw` (the default) preserves source whitespace and reasoning content, and supervises every token.
- `--sft-cpt-template qwen3_5` matches ms-swift's generative preprocessing for Qwen3.5: it trims surrounding whitespace, normalizes newlines around `<think>`, and uses `all+ignore_empty_think` to mask an empty thinking prefix and the whitespace immediately following it. Non-empty reasoning remains supervised; `<thinking>` is treated as ordinary text and is not equivalent to `<think>`.
- `raw` preserves the tokenizer's default special-token behavior and appends EOS when missing. `qwen3_5` splits text by loss weight, merges adjacent spans with the same weight, encodes each span separately, and appends EOS at the end. It does not append EOS again when the input already ends with EOS or `<|endoftext|>`, and it does not add BOS for Qwen3.5 text encoding.
- The data layer creates a mask with the same length as the tokens. Megatron shifts it left once within each sample and masks the final position, preventing the first token of the next document from becoming a prediction target. The first position of the Qwen3.5 template mask is 0, matching ms-swift's `labels[0] = -100` behavior.
- Training, an explicit validation set, and an automatically split validation set all use CPT encoding. PPL evaluation reuses SFT's token-weighted metric.

Text-only CPT does not accept images, video, audio, tool calls, multi-turn conversations, classification labels, custom dataset classes, or selective-loss settings. Empty text, a tokenizer without EOS, an invalid column name, and similar invalid input cause an error. `--sft-predict-interval` is intended for conversational generation evaluation and is not supported in this mode; use loss and PPL evaluation instead.

## Multimodal Conversations and Tools

`--sft-cpt-template multimodal` keeps the conversation template, tool definitions and processor-expanded images. By default, all text roles and their chat delimiters contribute to loss; media tokens and padding do not. Tool calls are historical targets: preprocessing does not execute tools or interact with an environment.

Use `--input-key messages --tool-key tools --multimodal-keys '{"image":"images"}'` for rows such as:

```json
{
  "messages": [
    {"role":"system","content":"Use the available evidence."},
    {"role":"user","content":"Describe <image> and check the record."},
    {"role":"tool_call","content":"{\"name\":\"lookup\",\"arguments\":{}}"},
    {"role":"tool_response","content":"The record is available."},
    {"role":"assistant","content":"Here is the result."}
  ],
  "tools": [{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}],
  "images": ["/path/to/image.png"]
}
```

The existing reader also accepts `tools` as a JSON string and canonical assistant `tool_calls` / `tool` messages. Qwen4 uses its checkpoint-native encoder and passes token IDs directly to its processor, preserving literal control-token strings in ordinary text.

For Qwen4 image/text CPT, one optional JSON argument controls supervision:

```bash
--sft-cpt-loss-mask '{"system":1,"tools":1,"user":1,"assistant":1,"tool_call":1,"tool_response":1,"image":1}'
```

- Each key accepts `0` or `1`. Omitted text roles default to `1`; `image` defaults to `0`. Omitting the argument preserves the existing full-text mask.
- `tools` controls the injected tool definitions and instructions; `tool_call` controls calls, and `tool_response` controls replies. `assistant` includes reasoning and answers across all assistant turns. There are no per-turn overrides.
- Images require both their message role and `image` to be enabled. `image=1` supervises expanded image placeholder and boundary tokens with next-token cross entropy; it does not reconstruct pixels or unfreeze the vision model.
- Masking changes targets, not input context. Padding and positions without a next-token target remain excluded. Training and validation use the same configuration; changing it changes the loss denominator, so losses with different masks are not directly comparable.
- Configurable masks require `cpt + multimodal` and the native Qwen4 encoder. They currently support text and images, not video or audio expansion.

The Qwen4 launcher reuses the existing two-node SFT setup:

```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B DATA_PATH=/path/to/train.jsonl \
bash scripts/training/cpt/run-qwen4-35B-A3B-vl-cpt-16xgpu.sh \
  --sft-cpt-loss-mask '{"image":1}'
```

This launcher skips whole oversized samples; malformed media remains an error by default. Choose image resolution and sequence capacity from processor-expanded lengths. Do not truncate image placeholders independently of their media. A public-dataset recipe can use these same framework arguments without dataset-specific branches.

For a public image/tool example with one-command CPU preparation and role/image mask verification, see the [InSight-doc recipe](../../../examples/insight_doc_cpt/README.md).

## Relationship to the ms-swift Baseline

The implementation follows `PretrainArguments` and the generation template in the adjacent ms-swift repository: CPT disables the chat template. Qwen3.5 argument initialization also changes `all` to `all+ignore_empty_think` automatically. Select the `qwen3_5` template to match this default behavior. The Relax training runtime does not require ms-swift to be installed.

Current implementation boundaries:

| Capability | Relax CPT |
| --- | --- |
| Full-parameter training and existing Qwen3.5 model support | Reuses SFT/Megatron |
| Streaming reads, prefetching, and deterministic shuffling | Reuses the SFT dataset |
| Packing, CP, and other parallel configurations | Reuses the Megatron SFT data path and its limitations |
| Oversized documents | Supports the existing `keep`, `skip`, `truncate_left`, and `truncate_right` strategies |
| ms-swift `truncation_strategy=split` | Not implemented; split long documents offline, with one segment per row |
| ms-swift `cached_dataset` export format | Not read directly; use JSONL or Parquet supported by Relax |
| Multimodal CPT | Chat/processor layout with full-text supervision; configurable Qwen4 image/text masks |

`capacity = max_tokens_per_gpu × context_parallel_size`. The example uses right truncation, so an oversized document loses its tail and may also lose its final EOS. To preserve the complete corpus, split documents offline and reserve space for EOS. `keep` can exceed dynamic-batching capacity; `skip` changes the number of rows actually consumed and may cause some data to be reread or skipped after checkpoint recovery. For stable continued training, use pre-split data with one training sample per row.

An explicit single-message `loss_scale=1` overrides empty-think masking according to ms-swift semantics; other non-unit weights remain unsupported. Qwen3.5 truncation preserves native image and video pad tokens and resets the first label after truncation. This is encoding-boundary compatibility only and does not enable media input for the `qwen3_5` template; use `multimodal` for conversations with media.

Use the Qwen3.5 template only with the corresponding models. Do not apply Gemma's thinking scaffold or SFT's assistant-only mask directly to CPT. The current compatibility implementation also preserves ms-swift's boundary behavior: text before `<think>` may be dropped during normalization, and consecutive empty think blocks may also mask the following answer. These behaviors result from splitting on the first closing tag and matching the regular-expression segments a second time; check for them during data preparation.
