# Delta Weight Synchronization

BF16 Megatron Bridge → SGLang can publish changed weights after an initial FULL load. This guide covers measured results, configuration and the supported execution layouts.

## Measured results

Historical measurements recorded in [PR #780](https://github.com/redai-studio/Relax/pull/780), using 8 training and 8 rollout GPUs. Steady time is the arithmetic mean of five real optimizer updates at the training rank-0 Actor publication boundary; reduction is `1 - Delta / FULL`. This measures weight-sync blocking time. The 8-layer and 5-layer rows describe those tested assets. Results retain their original runtime revisions and have not been rerun on the current documentation commit.

| Model / tested layers | FULL steady mean (s) | Delta steady mean (s) | Steady time reduction | First publication (F0) reduction |
|---|---:|---:|---:|---:|
| Qwen3.5-35B-A3B / 40L | 36.965191 | 8.594407 | 76.75% | 43.38% |
| Qwen3.5-27B / 64L | 10.865063 | 4.610695 | 57.56% | 87.38% |
| Gemma4-31B / 42L asset | 6.857007 | 3.178385 | 53.65% | 57.35% |
| Qwen3.5-122B-A10B / 8L | 8.593005 | 3.407749 | 60.34% | 78.53% |
| Qwen3.8-Flash-Next / 8L | 17.788475 | 5.516825 | 68.99% | 52.64% |
| DeepSeek V4 Flash / 5L, 256E | 8.549551 | 1.780018 | 79.18% | 60.21% |

- The 35B row is a historical comparison with different response/training token totals across its arms; its source change rate was not measured. F0 uses the rank-0 Actor API for 35B and Q122, and the group-call boundary for the other rows.
- Q27, Gemma, Q122 and Qwen3.8 completed all five ordinary updates, with source change rates between 0% and 5%. Qwen3.8 uses matched 256-token responses and the same 128 frozen PLE shards in both arms.
- DeepSeek timings are observations from Socket FULL `300f0000` and ordinary Delta `3b100000`: F0 was 83.696345 s / 33.306790 s. The Delta job subsequently failed on an Advantages TransferQueue ACK timeout, and final-step change-rate records are missing. The separate corrected-source audit (`8abfdc7d`, job `18100000`) passed **48/48** byte comparisons across F0 and five updates on eight TP ranks, plus both CUDA row-gap cases. The performance job remains incomplete; the audit establishes correctness for its recorded runtime.

## Supported configurations

| Area | Delta support |
|---|---|
| Training mode | Fully async, BF16, Megatron Bridge; hybrid and Megatron FSDP use native FULL |
| Training parallelism | TP/PP/EP mappings supported by the exporter; rollout DP restrictions below concern the inference engine |
| Single-node rollout engine | TP ≥ 1, PP ≥ 1, internal DP = 1; TP × PP equals the engine GPU count |
| Cross-node rollout engine | Broadcast TP via `nccl_socket`, PP = 1, internal DP = 1; whole-node engine placement and evenly partitioned TP; rollout offload disabled |
| Multiple rollout engines | Supported; each engine must satisfy the layout requirements |
| Other rollout modes | Quantized, LoRA, speculative/draft, external or multi-model DCS publication uses native FULL |

Use the matching Relax SGLang dependency patch; the receiver loader and native installation hooks must match the Relax source. Layout admission describes implementation support; physical correctness evidence is specific to the tested model and topology above.

## Enable Delta

For a BF16 policy in fully asynchronous mode, Bridge can compare each contributing training shard against the last acknowledged version. The first publication sends all weights. Later publications gather changed HF coordinates and values from the training ranks and install them on the rollout workers. Each rollout rank expands the sparse entries on its GPU and passes them to the model’s native weight loader. The mask preserves existing weights at NaN positions during both tensor copies and indexed assignments. Consequently a change to a real NaN, including its payload bits, takes effect on the next full publication. This NaN deferral applies to ordinary masked sparse entries. A changed native dependency group containing NaN or infinity is rejected, including a nonfinite value in an unchanged peer. Loaders that transform destination values after copying require a comparison against a native full load.

Pass `--fully-async --bf16 --megatron-to-hf-mode bridge --custom-config-path training.yaml` and add the following entry to the YAML file. Store both configuration files where all training and rollout processes can read them.

Set the absolute path below to your own JSON file. This example uses NCCL Socket and the budgets validated with the complete 64-layer Qwen3.5-27B: 8 training GPUs (TP4/PP2) and 8 rollout GPUs (four TP2 engines). It sends deltas after the initial full publication.

```yaml
memory_weight_sync_config: /shared/config/delta.json
```

```json
{
  "stream": "policy",
  "transport": "nccl_socket",
  "bucket_bytes": 536870912,
  "gpu_budget_bytes": 38654705664,
  "host_budget_bytes": 51539607552,
  "receiver_gpu_budget_bytes": 25769803776,
  "staging_budget_bytes": 3221225472,
  "sync_timeout_s": 600,
  "sender_pipeline": true,
  "compact_positions": true,
  "anchor_interval": 0,
  "verify_every": 0,
  "receive_overlap": false
}
```

## Memory budgets

The example reserves 3 GiB of staging, 24 GiB of receiver GPU memory, 36 GiB of source GPU workspace and 48 GiB of host memory per training rank. These are synchronization budgets in addition to the model and other training/inference allocations. The Qwen3.5-27B BF16 embedding alone is 2,542,796,800 bytes, so the default 512 MiB staging arena cannot hold its initial FULL frame. For other models and layouts, size staging for the largest complete native loader group. A changed native dependency group must also fit `bucket_bytes` and, with `nccl_socket`, `gpu_budget_bytes // 8`; its effective limit is the smallest of these three budgets. Receiver workspace is `receiver_gpu_budget_bytes - staging_budget_bytes`; the host snapshot allowance is `host_budget_bytes - 2 * staging_budget_bytes - 16777216` and must hold both pending and acknowledged local shards (subtract another 16 MiB when `receive_overlap` is enabled). Increasing staging therefore also consumes receiver workspace and host snapshot allowance. Set `receive_overlap` to `true` to stage eligible immutable deltas during generation. Installation still takes place after generation pauses.

## Automatic FULL / Delta selection

Set `auto_select: true` in the JSON to choose between native DCS FULL and Delta once per job. The initial publication uses native FULL and establishes the Delta baseline. The next two updates measure native FULL and then Delta at the complete Actor synchronization call, including snapshot maintenance and publication confirmation. Starting with the third update, all training ranks use the faster path; a tie selects FULL. Failed publications and recovery FULL seeds do not count as Delta samples. A recovery seed during calibration restarts the two probes. Auto checks that every training rank can hold both mutable shard snapshots before allocating them or connecting receivers; the check includes pinned-bank padding when the sender pipeline is eligible. Insufficient host snapshot budget retains native FULL without probing Delta. A known unsupported streamed mapping also selects FULL permanently after the native publication completes. When FULL wins or a mapping is unsupported, Auto releases the Delta snapshots and transport after publication confirmation; subsequent updates use native DCS directly. Auto receivers start on demand after admission. `auto_select` defaults to `false` and cannot be combined with `full_only: true`. With auto enabled, `anchor_interval` must be zero or at least 3 to allow both probes to complete.

## PLE and frozen weights

Use the existing [weight-sync parameter filter](./weight-sync-filter.md) for frozen PLE tables. They are installed in the initial FULL and when receivers are rebuilt, then omitted from normal updates. Delta reuses this filter and excludes recognized frozen host PLE from snapshot copies and change scans. Freezing in the optimizer and filtering weight publication are separate settings.

For a Bridge row-streamed embedding such as the Qwen3.8 PLE table, training ranks compare bounded windows in the native HF shards. They apply the mapping's TP sum to changed words before sending them. If the full stream cannot establish the row partition and one complete TP owner group, subsequent publications use native full weights. The publication report records `unsupported_streamed_layout` and the source ranks' reason.

## FULL anchors and optional byte verification

Both `anchor_interval` and `verify_every` default to zero. An explicit `anchor_interval` of 3 sends full weights on updates 3, 6 and so on. A positive `verify_every` of K appends a native full load to every Kth installed steady-state delta. Each receiver compares the raw bytes of all registered parameters and buffers before acknowledging the version. Empty deltas count. Initial, periodic and recovery full publications leave the delta counter unchanged. When verification is enabled, each receiver needs temporary disk space for one copy of its installed local state. Set `RELAX_DELTA_VERIFY_TMPDIR` to choose the directory. The receiver releases the space when verification ends. If a delta skipped a new or changed real NaN and verification runs before the next full anchor, the appended native FULL writes that NaN, then the byte comparison fails. The publication is not acknowledged and the receiver version remains at the last acknowledged value, although the model has already been modified by the FULL load. This failure requires recovery through a full publication; verification does not silently accept the NaN change.


## Transport selection

Set `transport` in the JSON to `tcp` (default), `nccl` (normal NCCL network selection), or `nccl_socket` (NCCL Socket). The measured example above uses `nccl_socket`. `compact_positions` optionally compresses changed positions as bitmaps; its default is `false`. These settings do not change the frozen-weight filter.
