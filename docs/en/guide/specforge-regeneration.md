# SpecForge regeneration and feature capture

The SpecForge example Ray Job can regenerate target responses and capture hidden states before it allocates the training GPUs. Qwen DFlash uses the target tokenizer’s template. DeepSeek-V4 DSpark uses the reference encoder from the target snapshot. The example driver starts SGLang on its existing Ray cluster and releases the resources for each stage when it finishes.

## Start from conversations

From the repository root, convert the input on a filesystem shared by the driver and workers.

```bash
python -m examples.specforge.prepare_data \
  --input-format openai-chat --data-path /shared/data/chat.jsonl \
  --output-file /shared/data/chat_prepared.jsonl
```

Copy the matching `examples/specforge/configs/recipes/*-offline.yaml` and fill in absolute paths for the model, draft configuration and output. Add the following section inside its existing `specforge_workflow` and set `data.hidden_states_path` to a fresh feature directory.

```yaml
data_preparation:
  source: /shared/data/chat_prepared.jsonl
  target_revision: model-snapshot-v1
  regen:
    server: {tp_size: 1, num_replicas: 1}
    sampling: {temperature: 0.0, max_new_tokens: 512}
```

Set `target_revision` to the model revision you are using. Keep the recipe’s `capture.aux_layer_ids` and size `capture.tp_size` and `capture.num_replicas` for the target and available GPUs. Set `regen.concurrency` to at least the number of regeneration replicas. Each capture replica runs tensor parallelism on one node. Set the training GPU count with topology.nnodes and topology.nproc_per_node.

Set `RAY_JOB_ADDRESS` to the Ray Jobs HTTP address and submit from the repository root.

```bash
ray job submit --address "$RAY_JOB_ADDRESS" --working-dir . \
  --runtime-env-json '{"env_vars":{"RAY_JOB_STOP_WAIT_TIME_S":"65"}}' \
  -- python3 -m examples.specforge.train --config /shared/config/offline.yaml
```

## Use existing artifacts or resume

- For JSONL containing `text`, `loss_spans` and `tokens`, set `data_preparation.source` to that file and omit `regen`. Capture validates the supervision spans and token counts with the target tokenizer. For existing hidden states, omit `data_preparation` and set `data.hidden_states_path` directly.
- Under the run directory, `regen/<input-stem>_regen.jsonl` holds the generated text and its supervision boundaries. `regen/regen_state/` contains the SQLite ledger, errors and completion report. Its `dataset.jsonl` is the canonical audit copy. The feature directory contains `features_manifest.json`, and the run’s `features.json` records sample counts and lengths.
- After an interruption, retain the complete run directory and set `data_preparation.resume: true` with the same source, target revision and output. Enable `regen.retry_errors: true` to retry recorded errors. The driver reuses completed generation events and verifies provenance and file metadata before reusing features. Resume the training checkpoint separately with `training.resume_from`.
