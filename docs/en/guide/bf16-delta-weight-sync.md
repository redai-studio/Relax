# BF16 Sharded Delta Weight Synchronization

BF16 sharded delta weight synchronization transfers only the BF16 elements whose bit patterns changed between consecutive RL optimizer steps from Megatron training workers to SGLang rollout engines. In typical low-update-ratio RL steps (often `< 5%` changed elements), this cuts disaggregated weight-update latency by 2×–5× while preserving exact bit-for-bit parity with Relax's native full-weight sync.

## Architecture Overview

- **In-process SGLang receiver**: SGLang workers receive delta frames directly inside their TP worker processes through the `delta_loader` control entrypoints (`relax/backends/sglang/delta_weight_sync/delta_loader.py`), avoiding any dedicated proxy subprocess or extra custom TCP daemon.
- **Per-shard bit-exact snapshot & diff**: Each Megatron rank tracks only its owned parameter shards in chunked pinned-memory snapshot banks (`relax/distributed/delta_weight_sync/snapshot.py`). On the first sync (`seed`), full weights establish the baseline; on subsequent steps (`delta`), bitwise diffs are projected through Megatron Bridge (`relax/backends/megatron/weight_update/delta_weight_sync/projection.py`), packed as `int32` indices and native values into coalesced `WireBucket` frames (`codec.py`), and pipelined with NCCL broadcast.
- **Receiver NaN-mask scatter**: Each SGLang TP worker receives the coalesced broadcast frame, expands sparse updates into NaN-masked tensors (`nan_mask.py`), and calls the model's native `load_weights` backed by Triton masked-copy kernels (`masked_copy_kernel.py`).
- **Deterministic safety invariants**:
  - Every SGLang TP worker completes metadata validation and staging allocation, then runs a `tp_cpu_group` readiness vote before entering `dist.broadcast`, preventing collective hangs if any TP rank fails preparation.
  - Process-group environment parity (`NCCL_CUMEM_ENABLE`, `NCCL_NET`, and deterministic inference `NCCL_MIN_NCHANNELS` / `NCCL_MAX_NCHANNELS`) is aligned and verified across sender and receiver ranks.
  - Unsupported topologies, incompatible runtime environments, or `NativeFullFallback` conditions fall back rank-uniformly to Relax's native full-weight sync path; hard runtime or `verify_every` mismatch errors surface immediately rather than being silently masked.

## Enabling via `--custom-config-path`

Delta weight synchronization is opt-in and introduces no new CLI flags. Enable it by adding `memory_weight_sync_config` to your YAML file passed to `--custom-config-path`:

```yaml
memory_weight_sync_config:
  stream: actor
  transport: nccl_socket
  bucket_bytes: 536870912
  gpu_budget_bytes: 17179869184
  host_budget_bytes: 8589934592
  receiver_gpu_budget_bytes: 12884901888
  staging_budget_bytes: 536870912
  sync_timeout_s: 120
  anchor_interval: 0
  full_only: false
  sender_pipeline: true
  coalesce_delta_frames: true
  verify_every: 0
  auto_select: true
```

Alternatively, `memory_weight_sync_config` may point to a JSON file path containing the same fields.

### Key Configuration Fields

| Field | Default | Description |
| --- | --- | --- |
| `stream` | `"actor"` | Logical weight stream identifier. |
| `transport` | `"nccl_socket"` | Broadcast transport (`"nccl_socket"`, `"nccl"`, or `"gloo"` for CPU tests). |
| `bucket_bytes` | `512 MiB` | Maximum BF16 staging bucket size per sync frame. |
| `gpu_budget_bytes` | `16 GiB` | Sender GPU working-set budget used to size H2D prefetch windows during diffing. |
| `host_budget_bytes` | `8 GiB` | Sender pinned host memory budget shared across the chunked `acknowledged` and `pending` snapshot banks (after control reserve). |
| `receiver_gpu_budget_bytes` | `12 GiB` | Receiver GPU budget for staging buffers. |
| `staging_budget_bytes` | `512 MiB` | Per-frame receiver staging buffer budget (must be `<= receiver_gpu_budget_bytes`). |
| `sync_timeout_s` | `120` | Control RPC and collective timeout in seconds. |
| `anchor_interval` | `0` | Periodic full-seed refresh interval (`0` disables periodic reseeding). |
| `full_only` | `false` | Force full-frame transport through the delta pipeline for diagnostics. |
| `sender_pipeline` | `true` | Overlap sender-side diff/pack with NCCL broadcast. |
| `coalesce_delta_frames` | `true` | Coalesce small shard deltas into packed `WireBucket` frames. |
| `verify_every` | `0` | Verification cadence: when `> 0`, every N-th delta step compares all installed SGLang weights byte-for-byte against a native full reload and raises on any mismatch. |
| `auto_select` | `true` | Automatically benchmark outer publication latency over 4 steps (native SEED → native PROBE_FULL → Delta PROBE_DELTA → lock faster; ties pick native FULL and retire the delta group safely in the next pause window). Disabled automatically when `full_only: true` or `verify_every > 0`. |

## Supported Models & Current Scope

- **Supported**: Dense and MoE Megatron-to-SGLang models converted through `BridgeConverter` (verified on Qwen3.5 dense/MoE, DeepSeek V4 Flash, Gemma4, Qwen3.8-Flash-Next, and Qwen4-35B-A3B).
- **Frozen & trainable PLE tables**: Models with host-offloaded frozen PLE embeddings (`QWEN38_PLE_CPU_OFFLOAD=1` or `--qwen-ple-skip-frozen-sync`) automatically skip frozen PLE parameters across all PP stages. When PLE is trainable (`QWEN38_PLE_CPU_OFFLOAD=0`, unfrozen), `BridgeShardSource` streams full HF PLE shards in deterministic TP-coordinated order via `BridgeConverter.iter_ple_shards()` using bounded slices and reassembles each complete shard on the receiver before invoking `model.load_weights`, while all other parameters remain on sparse delta.
- **Verification**: Set `verify_every: 1` during bring-up to validate 100% bit-exact parity across every rollout GPU, then set `verify_every: 0` for production training.
