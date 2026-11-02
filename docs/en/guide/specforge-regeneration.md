# SpecForge Dataset Regeneration

Use `python -m examples.specforge.regen` between data preparation and offline feature capture to replace supervised assistant responses with responses from the target model. The command starts and owns the target through Relax’s shared Ray/SGLang engine lifecycle. The `qwen-dflash` profile uses the local Qwen tokenizer template; `deepseek-v4-dspark` uses the target snapshot's official DeepSeek-V4 encoder. Both call SGLang's native `/generate` endpoint with locally encoded token IDs. No OpenAI SDK or server reasoning parser is required.

Each supervised assistant turn is an independent generation event. Its original history remains fixed, all historical messages have `learn=false`, and only the new response has `learn=true`. Later events use the original history, not earlier regenerated responses. The output ends at the current response.

## Prepare the source and target

Run these commands from the Relax repository root in the existing training environment, with Ray, SGLang and kernels compatible with the target model and GPUs. Set `TARGET_MODEL` to an absolute local model/tokenizer snapshot path and `TARGET_REVISION` to its immutable checkpoint revision or content identifier. The revision is recorded, not downloaded or checked against the weight contents. Use a new revision and output directory after changing the snapshot.

Set `DATA_DIR`, `CAPTURE_SERVER`, `DRAFT_CONFIG`, and `FEATURE_DIR` to your data directory, dedicated server for subsequent feature capture, matching draft configuration, and feature output directory. `CAPTURE_SERVER` must include `http://` or `https://`, without an API path. Generation needs no separate server: remove `--server-url` and `--served-model-path` from old regen commands and supply `--sglang-tp-size` instead. Capture continues to use its own server.

Normalize raw data with the existing entrypoint:

```bash
python -m examples.specforge.prepare_data \
  --input-format openai-chat \
  --data-path "$DATA_DIR/raw.jsonl" \
  --output-file "$DATA_DIR/canonical.jsonl" \
  --split-eval
```

Use `alpaca` or `sharegpt` when appropriate. Supply stable source IDs; `--id-key` selects an existing field. Each `(metadata.source_dataset, id)` pair must be unique. Split source conversations before regeneration so events from the same conversation cannot cross train/eval boundaries. Run regeneration separately for `canonical.jsonl` and `canonical_test.jsonl`, with separate output directories.

## Generate Qwen DFlash data

For Qwen3.5-9B, select the local `Qwen3.5-9B` target snapshot and set
`DRAFT_CONFIG=examples/specforge/configs/qwen3.5-9b-dflash.json` for subsequent
capture. This recipe derives from SpecForge's official 4B configuration: five
full-attention draft layers, block size 16, mask token ID 248070, and target
layers `[1, 8, 15, 22, 29]`. It uses hidden size 4096, intermediate size 12288,
and independent target embedding/head weights. The target's own tokenizer
and chat template are used for regeneration.

Keep 9B generation output and captured features in separate directories from
other models. Set `FEATURE_DIR` to `${DATA_DIR}/qwen3.5-9b/data` when using the
training script `examples/specforge/train/scripts/run-qwen3.5-9b-dflash-offline.sh`.
That script defaults to 4096 tokens: use `--max-length 4096 --max-new-tokens auto` for regeneration
and `--max-length 4096` for capture, or increase the training limit to cover the complete saved
records. The general example below uses a maximum of 32768 new tokens. The 9B recipe
uses full-context features and requires a matching five-layer draft checkpoint
for a weights-only warm start.

This example uses one visible GPU and TP=1. Point `TARGET_MODEL` at the Qwen snapshot used for DFlash and choose a GPU with enough memory for the model, context and concurrency. Larger models can use more visible GPUs and a matching TP size.

```bash
CUDA_VISIBLE_DEVICES=0 \
python -m examples.specforge.regen \
  --sglang-tp-size 1 \
  --profile qwen-dflash \
  --target-model-path "$TARGET_MODEL" \
  --model-revision "$TARGET_REVISION" \
  --data-path "$DATA_DIR/canonical.jsonl" \
  --output-dir "$DATA_DIR/regen-train" \
  --reasoning save \
  --max-new-tokens 32768
```

Qwen defaults to removing historical reasoning while retaining historical visible answers. `--history-reasoning preserve` also enables `preserve_thinking` in the local template. `--reasoning disable` selects the model's non-thinking template mode and requires a response without reasoning. The model template must support the selected mode. Per-row template overrides that conflict with the profile are rejected.

## Generate DeepSeek-V4 DSpark data

This example requests eight GPUs on one node. The `deepseek-v4-dspark` profile defaults to `marlin`; `qwen-dflash` defaults to `auto`. Use a checkpoint and GPU/kernel combination compatible with the backend. An explicit `--sglang-moe-runner-backend` overrides the profile default, including an explicit `auto`.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python -m examples.specforge.regen \
  --sglang-tp-size 8 \
  --profile deepseek-v4-dspark \
  --target-model-path "$TARGET_MODEL" \
  --model-revision "$TARGET_REVISION" \
  --data-path "$DATA_DIR/canonical.jsonl" \
  --output-dir "$DATA_DIR/regen-train" \
  --reasoning save --reasoning-effort high \
  --max-new-tokens 32768
```

This profile loads `encoding/encoding_dsv4.py` from the target snapshot. `--encoding-path` selects another copy of the same model's encoder. The file must provide the capture encoder API plus `eos_token` and `parse_message_from_completion_text`. Its hash is included in the run identity. Effort defaults to `high`; `max` is also supported. DSv4 defaults to preserving historical reasoning; `--history-reasoning drop` explicitly removes historical reasoning fields, without removing developer messages. This is distinct from the reference encoder's broader `drop_thinking` transformation.

For both profiles, `save` requires nonempty `reasoning_content` and visible answer text. Original inline `<think>…</think>` history is converted to structured reasoning before applying the history policy. `disable` requires no generated reasoning. Multimodal content is unsupported. Historical tool calls and text tool results are retained; a text response after tool results can be regenerated. Tool-call targets, newly generated tool calls, and unsupported turn boundaries are recorded in `skipped.jsonl`. The utility does not execute tools or reuse old tool results after changing a call.

## Managed target lifecycle

`RegenManager` reuses `MultiEngineManager` and `SGLangEngine`. It starts one or more target replicas with real checkpoint weights, skips Router and DCS registration, and sends bounded HTTP requests directly to the engine. The output lock and complete source/resume validation happen before resource allocation. A completed resume or entirely skipped input does not start Ray or load the model.

By default, `--ray-address local` starts a separate local Ray runtime, even if `RAY_ADDRESS` points elsewhere. `CUDA_VISIBLE_DEVICES` selects the GPUs available to that local runtime. Every engine actor reserves all GPUs in its node bundle; Ray manages its device visibility. The command releases its engines and placement group when done. When connecting to an existing cluster, it disconnects its own client without stopping the cluster or other jobs. Invoke regen in a fresh Python process rather than inside a process already connected to Ray.

| Option | Default | Meaning |
| --- | --- | --- |
| `--sglang-tp-size` | Required | Total tensor parallel size per target replica |
| `--sglang-nnodes` | `1` | Nodes per target replica; must divide TP evenly |
| `--sglang-num-replicas` | `1` | Independent target replicas; 1–3333, subject to GPU/CPU and node capacity |
| `--ray-address` | `local` | Owned local Ray runtime, or an explicit existing cluster address such as `auto` |
| `--sglang-startup-timeout` | `1800` | Startup budget in seconds, checked while waiting for GPU placement, ports and engine readiness |
| `--sglang-shutdown-timeout` | `30` | Seconds allowed for each owned SGLang server and its workers to exit during cleanup |
| `--sglang-mem-fraction-static` | `0.85` | Static memory fraction for model weights and KV cache |
| `--sglang-chunked-prefill-size` | `4096` | Tokens per prefill chunk |
| `--sglang-moe-runner-backend` | DeepSeek-V4: `marlin`; Qwen: `auto` | SGLang MoE backend; explicit values take precedence |

Each server defaults to the model context length; an explicit standalone `--max-length` overrides it. `--concurrency` is the total request limit across replicas and must be at least the replica count; each engine permits at most ceil(concurrency / replicas) running requests. PP and DP are fixed to one. TP must be valid for the model. For an existing two-node cluster, for example, `--ray-address "$RAY_ADDRESS" --sglang-nnodes 2 --sglang-tp-size 16` reserves eight GPUs and one CPU on each of two distinct nodes. Multi-node mode cannot use `--ray-address local`. All workers need the same Relax/SGLang environment and the same target snapshot at `TARGET_MODEL`; the driver must reach the head engine’s HTTP address and workers must reach each other. Data and SQLite remain on the driver. Ray connection/bootstrap uses Ray’s own connection timeouts; the regen startup deadline is checked again after it returns.

Startup failures, runtime engine failures, Ctrl+C and SIGTERM trigger cleanup of this run’s servers, actors and placement group. Engine startup is cancellable, including while loading a model. Owned SGLang process groups are terminated through the shared engine cleanup, including follower nodes and remaining workers after a leader exits. There is no automatic in-run engine rebuild: correct the resource/model issue and rerun with `--resume`. Ray forwards engine startup logs to the command; inspect those logs if allocation or readiness times out. Host failure or uninterruptible OS processes can prevent immediate cleanup.

Startup ports are probed in bounded windows within 20000–29999. Replicas in the same run use disjoint windows and independent TP rendezvous addresses. Probing does not reserve a socket, so another process can still take a port before startup. Before warmup or cache operations, the command verifies that model information requires this run's API key and rejects anonymous access. A conflicting service causes startup to fail; rerun with `--resume` after resolving the conflict. Cleanup errors are logged alongside the original failure rather than replacing it.

## Multiple replicas on an existing Ray cluster

Use `--ray-address auto` inside an existing cluster node, or a GCS address such as
`host:6379`. The Dashboard HTTP URL accepted by `ray job submit --address` is not a
Ray Core address. For a model that fits on one GPU, add these options to the
command above to use eight GPUs with four concurrent requests per replica:

```bash
--ray-address auto --sglang-tp-size 1 --sglang-num-replicas 8 --concurrency 32
```

For two eight-GPU nodes and a model requiring TP=8, use nnodes=1, replicas=2 and
concurrency=8. A model spanning both nodes instead uses TP=16, nnodes=2 and
replicas=1. Total GPU demand is replicas × TP; increasing concurrency alone does
not create replicas. Unsatisfiable node shapes fail before allocation; waiting
for occupied resources is bounded by the startup timeout.

Each replica owns a placement group. Its TP followers use distinct nodes;
multi-node replica pools plan node combinations before allocation to avoid
stranding later groups through fragmentation. Per-endpoint workers dynamically
claim events from a single driver ledger, so faster replicas process more work.
Only the driver writes SQLite. Do not point multiple regen processes at the same
output directory. Replica count and concurrency can change on resume without
changing sample identity.

Failure of any replica stops the stage and preserves successful events. All
shutdown RPCs are submitted first and share one shutdown timeout + 10 second
budget, followed by actor removal and up to 10 seconds waiting for placement
group removal. Other cluster jobs remain untouched. For Ray Jobs, set
`RAY_JOB_STOP_WAIT_TIME_S` in the job runtime env to at least shutdown timeout +
45 seconds so JobSupervisor permits cleanup. The QS adaptor sets this itself.

## Sampling and capacity

| Option | Default | Meaning |
| --- | --- | --- |
| `--temperature` | `0` | Sampling temperature; match the intended serving workload |
| `--top-p` / `--top-k` | `1.0` / `-1` | Nucleus and top-k sampling; `-1` disables top-k |
| `--repetition-penalty` | `1.0` | Native SGLang repetition penalty |
| `--presence-penalty` | `0.0` | Separate presence penalty |
| `--seed` | `42` | Base for stable per-event sampling seeds |
| `--max-new-tokens` | `32768` | Maximum new tokens per reply, including reasoning; input length is not deducted. Legacy `auto` requires an explicit `--max-length` |
| `--max-length` | `auto` | Model context by default; an explicit integer retains a standalone total sequence budget |
| `--concurrency` | `4` | Total concurrent requests across all replicas; at least the replica count |
| `--request-timeout` | `600` | HTTP timeout in seconds |
| `--max-attempts` | `3` | Request attempts for retryable transport/HTTP failures |

Requests are bounded by concurrency; successful results are saved as they finish. Seeds support repeatable request identities, but do not guarantee bitwise-identical generations across serving configurations.

The tokenizer must be fast. Each reply defaults to at most 32768 new tokens, without deducting the input length. The engine uses the model context and rejects requests that exceed its actual window, without truncating inputs or reducing the requested budget; errors retain the server's explanation. Standalone callers can still explicitly set `--max-length`, including with `--max-new-tokens auto`, to retain the legacy total budget and eight-token margin.

Nonempty `finish_reason=length` replies retain the exact `prompt + completion` text and generated supervision span, even during unfinished reasoning. No EOS or closing marker is added. Audit metadata records `truncated=true`; the partial reply's content in `regen_state/dataset.jsonl` is raw completion text for auditing, so capture must use the main preformatted output. Normally stopped replies retain the existing structured parsing and template checks. Both paths require matching server prompt counts, an unchanged input token prefix, and at least two consecutive supervised tokens.

## Resume and inspect results

`--output-dir` is optional and defaults to the input file directory. When supplied, both generated data and `regen_state/` are placed there. Keep the same input and output locations and add `--resume` to the same command after interruption. Successful and skipped events are retained; interrupted events are retried by identity. Add `--retry-errors` with `--resume` to retry recorded request or validation errors. HTTP 408/409/425/429 and 5xx responses and transport errors receive bounded retries; other HTTP errors are recorded immediately. If a server dies or retryable requests exhaust their attempts, the run exits without a completion report. Interrupted events stay resumable with `--resume`; successful events are not regenerated.

The SQLite ledger in the selected output directory's `regen_state/` is the source of truth. One process locks both the run directory and its data output. Different output directories isolate results for the same input. Each directory holds one data run; use separate output directories for different inputs or generation settings. Use a filesystem that supports SQLite transactions and POSIX file locks. Keep the entire `regen_state/` directory, including `state.sqlite3` and its associated SQLite recovery files, after an interruption.

Resume accepts reordered input rows, but rejects duplicate identities, changed content, added/removed sources, or changed generation/tokenizer/encoder settings. Use a fresh directory for those changes. Ray addresses, concurrency, timeouts and serving topology do not change the sample identity. Keep TP and kernel settings consistent when numerical comparability matters. Exports retain the first run's source and turn ordering regardless of completion order.

Manifest version 2 prevents reusing skips produced by the old completion policy. Resume older ledgers with the original program or use a fresh output directory. Changing the generation budget also requires a new directory.

| Output | Use |
| --- | --- |
| `<output-directory>/regen_state/dataset.jsonl` | Successful canonical messages, explicit `learn` flags and source metadata |
| `<output-directory>/<input-stem>_regen.jsonl` | Capture-ready text, exact generated-region `loss_spans`, and token counts |
| `<output-directory>/regen_state/errors.jsonl` | Failed requests or validation errors, with attempt counts |
| `<output-directory>/regen_state/skipped.jsonl` | Unsupported targets, invalid responses and outputs without usable supervision |
| `<output-directory>/regen_state/manifest.json` | Target, sampling, tokenizer and renderer identity |
| `<output-directory>/regen_state/report.json` | Source/event counts and completion status, plus output absolute path and SHA256 on success; published last |
| `<output-directory>/regen_state/state.sqlite3` | Durable source and event ledger |

The output directory above is `--output-dir`, or the input file directory when omitted:

| Input | output-dir | Capture input | State directory |
| --- | --- | --- | --- |
| `/data/train_prepared.jsonl` | Omitted | `/data/train_prepared_regen.jsonl` | `/data/regen_state/` |
| `/data/train_prepared.jsonl` | `/runs/regen` | `/runs/regen/train_prepared_regen.jsonl` | `/runs/regen/regen_state/` |

The output filename is always `<input-stem>_regen.jsonl`. The standalone CLI and adaptor use the same naming rule and capture-ready text/loss_spans/tokens format. New runs do not export dataset/rendered files at the output-directory root. The capture input is published atomically only when there are no errors and at least one success; failed or entirely skipped runs preserve any previous file. Temporary files and atomic replacement prevent partially written capture inputs. The report follows replacement, and interrupted publication can be resumed by re-exporting from the ledger without loading the target model.

Resume legacy ledgers at the output-directory root or in `state/` with the original command plus `--resume`. Under the original writer lock, SQLite recovery completes before the ledger and known exports move into `regen_state/`, then the data file is published in the selected output directory. Event identity is unchanged and successes are not regenerated. Multiple ledgers across the root, `state/`, and `regen_state/` are rejected.

The same input can use different output-dir values to retain data and state for multiple models. Without output-dir, inputs in one directory share a single `regen_state/`; ledgers are not automatically separated by filename. Legacy sibling data files are retained; capture should consume the new output location.

Accounting is by generation event: a multi-turn source can create several events; a source with no supervised assistant gets one skipped record. Exit status is `2` when errors remain or no sample succeeded. Inspect skipped/error distributions before training even when the exit status is zero. A stale report is removed when a resumed run starts work; an interrupted run must finish before exports are republished.

Error and skipped records retain source identity, rejection reason, attempt count, and the parsed generation response when available, so rejected reasoning or incomplete responses can be inspected without entering the training corpus.

Use the original program for older ledgers, or choose a new output directory. Startup failure and engine failure exit nonzero. Ctrl+C and SIGTERM return `130` and `143` after cleanup. The ledger is retained, and only a completed run republishes the output JSONL files and report.

## Capture the regenerated data

Use `*_regen.jsonl` in the selected output directory with the existing `--preformatted` path. It excludes the already supplied thinking scaffold and template-only post-EOS whitespace from supervision. Re-rendering `regen_state/dataset.jsonl` retains per-message supervision but does not retain this exact generation-boundary mask.

Check the artifact on CPU first:

```bash
python -m examples.specforge.capture \
  --target-model-path "$TARGET_MODEL" \
  --data-path "$DATA_DIR/regen-train/canonical_regen.jsonl" \
  --preformatted --validate-only
```

Then collect features with the dedicated capture server and matching draft configuration:

```bash
python -m examples.specforge.capture \
  --target-model-path "$TARGET_MODEL" \
  --data-path "$DATA_DIR/regen-train/canonical_regen.jsonl" --preformatted \
  --output-path "$FEATURE_DIR" --draft-model-config "$DRAFT_CONFIG" \
  --server-url "$CAPTURE_SERVER"
```

Point the existing offline training configuration's `data.hidden_states_path` at the resulting feature directory. Keep feature directories separate for each target/draft configuration and ensure the trainer's `data.max_length` covers the stored records. DSpark still requires final target hidden states in addition to the selected layer features. Regeneration does not replace feature capture.
