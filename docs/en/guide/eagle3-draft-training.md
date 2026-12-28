# EAGLE-3 Draft Training

This guide covers standalone EAGLE-3 draft model training in Relax: extracting frozen target features, training a single-layer EAGLE-3 draft with recurrent TTT distillation, exporting a standalone draft asset, and measuring greedy speculative acceptance.

## Scope

- **Target feature source**: debug feature fixtures produced by `relax.entrypoints.extract_eagle3_features` from a local HuggingFace target checkpoint. The online TransferQueue/SGLang capture source (`--eagle3-feature-source tq`) is reserved and currently fails closed.
- **Trainer**: single-process PyTorch trainer (`--draft-train-backend local`). An FSDP2 draft backend is not wired yet.
- **Supported options**: single-layer draft, full target vocabulary (a pruned `--draft-vocab-size` is rejected), target cache `logits`/`lazy`, losses `forward_kl`/`lk_alpha`/`lk_lambda`, target embedding seeding (always frozen), and optional frozen target-seeded LM head (`--draft-freeze-lm-head`).
- **Feature storage dtype**: `float32` or `float16` debug fixtures.

## Data format

Training data is JSONL. Each line must contain either `prompt` and `response`, or `text`:

```json
{"prompt": "What is 2 plus 2?\nAnswer:", "response": "4."}
```

Evaluation uses prompts only; each line contains `prompt` or `text`:

```json
{"prompt": "What is 2 plus 2?\nAnswer:"}
```

## Quick start

```bash
export MODEL_DIR=/path/to/Qwen3-4B
export DATA_DIR=/path/to/data          # train.jsonl + eval_prompts.jsonl
export SAVE_DIR=/path/to/output

bash scripts/training/draft/run-eagle3-dev.sh
```

The dev recipe uses GPU 0 for feature extraction and GPU 1 for training/evaluation; set `GPU_EXTRACT` and `GPU_TRAIN` when using different devices (for a single GPU set both to `0`). A pre-existing feature fixture is rejected unless `REUSE_FEATURES=1` is set explicitly. It runs:

1. **Extract features** (`relax.entrypoints.extract_eagle3_features`): runs the frozen target forward pass, captures the selected intermediate layer hidden states (default `[1, L // 2 - 1, L - 4]`), uses the model's final-normalized hidden states as teacher hidden states, and writes a debug feature fixture.
2. **Train draft** (`relax.entrypoints.train_draft`): seeds the frozen draft token embedding from the target (and optionally the frozen LM head), runs the recurrent TTT distillation loss, and exports the draft asset.
3. **Evaluate acceptance** (`relax.entrypoints.eval_eagle3_draft`): runs greedy draft proposals verified by the target and reports micro acceptance metrics.

### Running stages manually

```bash
# 1) Feature fixture (one GPU)
python -m relax.entrypoints.extract_eagle3_features \
  --target-checkpoint "${MODEL_DIR}" \
  --data-path "${DATA_DIR}/train.jsonl" \
  --output-dir "${SAVE_DIR}/features" \
  --max-seq-length 256 --contract-dtype float16 --model-dtype bfloat16 --device cuda

# 2) Draft training + export (one GPU)
python -m relax.entrypoints.train_draft \
  --draft-algorithm eagle3 \
  --draft-target-checkpoint "${MODEL_DIR}" \
  --eagle3-feature-source debug \
  --eagle3-debug-feature-dir "${SAVE_DIR}/features" \
  --eagle3-ttt-length 3 --eagle3-ploss-weights 1.0 0.8 0.64 \
  --draft-freeze-lm-head \
  --num-steps 800 --batch-size 4 --learning-rate 3e-4 \
  --output-dir "${SAVE_DIR}/draft" --device cuda

# 3) Acceptance evaluation
python -m relax.entrypoints.eval_eagle3_draft \
  --target-checkpoint "${MODEL_DIR}" \
  --draft-asset "${SAVE_DIR}/draft" \
  --data-path "${DATA_DIR}/eval_prompts.jsonl" \
  --ttt-length 3 --max-new-tokens 32 --model-dtype bfloat16 --device cuda \
  --metrics-out "${SAVE_DIR}/metrics.json"
```

## Stage details

### Target feature extraction

- `--aux-layer-ids` selects 0-based decoder layers; the default heuristic is `[1, L // 2 - 1, L - 4]`. Hidden states are read from HuggingFace `outputs.hidden_states[layer_id + 1]` and concatenated along the feature dimension.
- Teacher hidden states are HuggingFace `outputs.hidden_states[-1]`, which is already the final-normalized LM-head input; do not apply the target final norm again. The feature contract records `teacher_hidden_normed=true`.
- The fixture contains `index.json`, `safetensors` shards, and a feature identity contract (`target_checkpoint_hash`, `target_layer_ids`, hidden size, aux layer count, dtype). The target LM head is not duplicated by default; training loads it from the target checkpoint (`lm_head.weight`, falling back to tied token embeddings).

### Draft training and TTT alignment

- Draft position `t` combines the projected target aux feature `aux_hidden_states[t]` with the embedding of token `t + 1`; depth `k` predicts the teacher distribution of token `t + k + 2`. `loss_mask` is a token-level mask shifted by `k + 2`, which keeps dataset padding and sequence-tail positions unsupervised.
- Supported objectives: `forward_kl`, `lk_alpha` (`-log(acceptance_rate)`), `lk_lambda` (`lambda * KL + (1 - lambda) * TV` with `lambda = exp(-eta * mean_alpha)`).
- Per-depth losses are weighted by `--eagle3-ploss-weights`.
- On CUDA with Triton available, training uses a fused loss kernel (`relax/models/eagle3/fused_loss.py`) that computes `forward_kl` in one pass over draft/target logits and the LK losses in two passes without materializing full-vocabulary probability or intermediate loss tensors. With `--eagle3-target-cache logits`, target log-probabilities and argmax are precomputed once per forward and sliced across TTT depths. CPU runs use the eager PyTorch reference path.
- The draft token embedding is always copied from the target checkpoint and frozen. `--draft-freeze-lm-head` also seeds and freezes the draft LM head from the target; otherwise the LM head is trained from scratch.

### Export and acceptance evaluation

`train_draft` exports `config.json` (`LlamaForCausalLMEagle3`-compatible), `model.safetensors`, and `eagle3_provenance.json` (feature contract identity, TTT/loss settings, final loss).

`eval_eagle3_draft` reports:

- **micro accept rate**: `sum(accepted_draft_tokens) / sum(drafted_tokens)`
- **micro accept length**: `sum(completion_tokens) / sum(verify_rounds)`, where completion tokens include accepted draft tokens and one target bonus token per round.

## Key flags

| Flag | Description |
| --- | --- |
| `--eagle3-ttt-length` | Number of recurrent TTT depths (default `3`). |
| `--eagle3-ploss-weights` | Per-depth loss weights; length must equal `--eagle3-ttt-length`. |
| `--eagle3-loss-type` | `forward_kl` (default), `lk_alpha`, or `lk_lambda`. |
| `--eagle3-lk-eta` | Schedule `eta` for `lk_lambda` (default `3.0`). |
| `--eagle3-target-cache` | `logits` (default) or `lazy`. |
| `--draft-freeze-lm-head` | Seed the draft LM head from the target checkpoint and freeze it. |
| `--eagle3-aux-layer-ids` | Override the default target capture layers. |

## Limitations

- Online TransferQueue/SGLang feature streaming and `--eagle3-materialize-debug` are not implemented yet and fail closed.
- A pruned draft vocabulary is not supported; `--draft-vocab-size` must match the target vocabulary.
- The dev trainer is single-process and does not implement distributed FSDP2 training yet.

## Tests

```bash
pytest tests/cpu/engine/draft tests/cpu/models/eagle3 tests/cpu/utils/test_arguments_draft_main.py
pytest tests/models/test_eagle3_fused_loss_cuda.py   # requires CUDA and Triton
```
