# BF16 Sharded Delta Weight Synchronization

BF16 sharded delta weight synchronization transfers only the BF16 elements whose bit patterns changed between consecutive RL optimizer steps from Megatron training workers to SGLang rollout engines, preserving bit-for-bit parity with Relax's native full-weight sync.

## Architecture Overview

- **In-process SGLang receiver**: SGLang TP workers receive delta frames directly via `delta_loader` (`relax/backends/sglang/delta_weight_sync/delta_loader.py`) without any extra proxy subprocess.
- **Per-shard bit-exact snapshot & diff**: Each Megatron rank tracks owned non-frozen shards in chunked pinned-memory snapshot banks (`snapshot.py`). Step 1 (`seed`) loads full weights; steady steps (`delta`) project bitwise diffs locally through Megatron Bridge (`projection.py`), adaptively encode `int32` indices or `bitmap` bitsets into `WireBucket` frames (`codec.py`), and pipeline next-frame packing with the previous frame's receiver install and HTTP ACK.
- **Receiver NaN-mask scatter & safety**: Each TP worker validates metadata, runs a `tp_cpu_group` readiness vote before `dist.broadcast`, expands sparse updates into NaN-masked tensors (`nan_mask.py`), and applies them through native `load_weights` backed by Triton masked-copy kernels (`masked_copy_kernel.py`). Unsupported topologies or runtime env conflicts fall back rank-uniformly to native FULL sync.

## Enabling via `--custom-config-path`

### Prerequisites

Delta sync activates only when all conditions below hold; aside from `fully_async` inference `pp_size > 1`, `tp_size != num_gpus_per_engine` with `dp_size == 1` (unsupported by native distributed weight sync), or `dp_size > 1` (rejected by SGLang engine startup), Relax stays on native FULL whenever any other condition is unmet:

- Pure `--fully-async` disaggregated training (not `--hybrid` or colocate);
- Megatron backend with `--bf16` and `--megatron-to-hf-mode bridge` (non-FSDP);
- No quantization, LoRA, MTP, speculative decoding (e.g. EAGLE), or incompatible in-place weight reorders (e.g. FlashInfer TRT-LLM MoE);
- Pure-TP SGLang topology (`pp_size == 1`, `dp_size == 1`, `attn_dp_size == 1`).

### Configuration Example

Add `memory_weight_sync_config` (inline mapping or JSON file path) to `--custom-config-path` YAML:

```yaml
memory_weight_sync_config:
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

| Field | Default | Description |
| --- | --- | --- |
| `transport` | `"nccl_socket"` | Broadcast transport (`"nccl_socket"`, `"nccl"`, or `"gloo"` for CPU tests). |
| `bucket_bytes` | `512 MiB` | Max BF16 staging bucket size per sync frame. |
| `gpu_budget_bytes` | `16 GiB` | Sender GPU budget for H2D prefetch windows. |
| `host_budget_bytes` | `8 GiB` | Per-rank sender pinned host budget shared across `acknowledged` and `pending` banks (must satisfy `host_budget_bytes >= 2 * max_rank(charged) + 16 MiB`, where `charged` is the second return value of `shard_bank_layout(...)` summed after power-of-2 slab rounding; falls back rank-uniformly to native FULL if insufficient). |
| `receiver_gpu_budget_bytes` | `12 GiB` | Receiver GPU budget for staging buffers and dense/atomic frames. |
| `staging_budget_bytes` | `512 MiB` | Receiver sparse-frame staging budget (`<= receiver_gpu_budget_bytes`). |
| `sync_timeout_s` | `120` | Shared per-round deadline in seconds across setup, broadcast/RPCs, and `finalize`. |
| `anchor_interval` | `0` | Periodic full-seed refresh interval (`0` disables). |
| `full_only` | `false` | Force full-frame transport through the delta pipeline for diagnostics. |
| `sender_pipeline` | `true` | Overlap next-frame diff/pack with previous frame install and HTTP ACK. |
| `coalesce_delta_frames` | `true` | Coalesce small shard deltas into packed `WireBucket` frames. |
| `verify_every` | `0` | When `> 0`, every N-th delta step verifies installed SGLang weights byte-for-byte: ordinary sparse parameters against an independent native full reload, and trainable PLE against the same `iter_ple_shards()` export plan to verify streaming reassembly and install consistency. |
| `auto_select` | `true` | Automatically benchmark outer latency over 4 steps (native SEED → PROBE_FULL → Delta PROBE_DELTA → lock faster; ties pick native FULL and retire safely in the next pause window). Disabled when `full_only: true`, `verify_every > 0`, or `anchor_interval == 1`. |

## Scope & Verification

- **Per-rank pinned snapshot sizing (`host_budget_bytes`)**: The `8 GiB` default assumes higher sharding. To stay on Delta instead of triggering `NativeFullFallback`, size `host_budget_bytes >= 2 * max_rank(charged) + 16 MiB` (covering both `acknowledged` and `pending` BF16 pinned banks plus the `16 MiB` reserve, where `charged` is the second return value of `shard_bank_layout(trackable, bucket_bytes)`—the sum of power-of-2 rounded slab capacities, which exceeds raw BF16 parameter bytes) and verify that `ranks_per_node * host_budget_bytes` fits within host pinned-memory limits. For example, when per-rank `charged` reaches `8 GiB` (such as `TP=1` 4B dense or `EP=8` 35B MoE recipes), set `host_budget_bytes` strictly above `16 GiB + 16 MiB` (e.g., `17–20 GiB`); otherwise budget checks safely fall back to native FULL (`Double snapshot requirement ... exceeds host budget`).
- **Frozen & trainable PLE tables**: Host-offloaded frozen PLE (`QWEN38_PLE_CPU_OFFLOAD=1` with `--qwen-ple-skip-frozen-sync`) is excluded after the initial `seed`. When PLE is trainable (`QWEN38_PLE_CPU_OFFLOAD=0`, unfrozen), `seed`, steady delta steps, and `verify_every` replay stream full HF PLE shards in deterministic TP-coordinated order via `BridgeConverter.iter_ple_shards()` in bounded dense slices and reassemble each complete shard on the receiver before invoking `model.load_weights` (`verify_every` validates shard streaming, reassembly, and install consistency under that shared export plan, while shard-mapping accuracy is asserted independently by unit tests). All other parameters remain on sparse delta (`summary["ple_full_elems"]` is reported separately and excluded from the `change_pct` denominator).
- **Verification**: Enable `verify_every: 1` during bring-up to validate bit-exact parity across all rollout GPUs, then set `verify_every: 0` for production runs.
