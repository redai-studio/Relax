# Shard P2P Colocate Weight Sync

In colocated Megatron + SGLang RL training, native weight synchronization wakes training NCCL process groups, runs full-parameter AllGathers to assemble Hugging Face tensors, broadcasts them to all Rollout engines, and reshard-loads them on every receiver. At tens-of-billions to trillion-parameter scale or under heterogeneous multi-node topologies, sync latency and sync-window memory spikes become major bottlenecks.

**Shard P2P** intersects Actor and Rollout shard layouts directly in a unified Hugging Face logical coordinate space and streams only overlapping bytes through **fixed double-buffered GPU staging rings** (single-handle CUDA IPC intra-node and NIXL RDMA Write cross-node). Only a tiny set of unadapted parameters (`<1%` on standard BF16 models) falls back on demand to native GPU Bridge export.

- **Disabled by default**: When the flag is off, the existing weight-sync path has zero behavior change.
- **Prerequisites**: CUDA GPUs, Megatron backend (`--train-backend megatron`), colocate mode (`--colocate`), Bridge export (`--megatron-to-hf-mode bridge`), and a CUDA runtime image with `nixl` (including its `UCX` backend plugin) installed.

## How to Enable

Add `--use-shard-p2p-weight-sync` to an existing CUDA Megatron colocate launch command:

```bash
# 1. Minimal opt-in (recommended default)
--colocate \
--megatron-to-hf-mode bridge \
--use-shard-p2p-weight-sync

# 2. Memory-tight jobs: shrink the fixed per-slot staging buffer (default 128 MiB/slot; try 64 or 32)
--shard-p2p-staging-buffer-size 64

# 3. Recommended once when onboarding a new model or topology: bitwise audit on step v=1
--check-shard-p2p-weight-consistency
```

### CLI Options

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `--use-shard-p2p-weight-sync` | flag | `False` | Enable Colocate Shard P2P weight sync. If admission checks fail, Relax logs a warning and falls back to native weight sync automatically. |
| `--shard-p2p-staging-buffer-size` | int | `128` | Per-slot staging buffer size in MiB (clamped to `>= 1`). Resident staging footprint is roughly `4 × slot_size` intra-node (2-slot `h2d_buf` + 2-slot `rx_buf`) and `6 × slot_size` cross-node (adds 2-slot `tx_buf`). |
| `--check-shard-p2p-weight-consistency` | flag | `False` | On initial sync (`v=1`) only, captures 64-bit bitwise fingerprints from native Bridge export, releases non-essential NCCL groups before P2P transfer to avoid memory stacking, and verifies zero bit mismatches across all parameters; switches to the pure hot path from `v=2` onward. Recommended once per new model/topology, then disable for steady-state runs. |

### Verifying Activation in Logs

- **Active**:
  - Communicator plan: `Weight sync communicator plan (Shard P2P): retain <N> groups (requested=...)`
  - Per-step timing: `[Shard P2P] step v=<ver> direct=<t1>s fallback=<t2>s total=<t3>s`
  - Consistency check pass: `[Shard P2P] consistency_check PASSED: checked=<N> mismatches=0 direct_triton_verify=PASS`
- **Automatic fallback triggered**:
  - Startup admission rejected: `Shard P2P disabled by admission check (<reason>); falling back to native weight sync`
  - Connect / reconnect check rejected: `Shard P2P disabled: <reason>; falling back to native weight sync`

## Measured Performance

### H20 Single/Two-Node End-to-End A/B Benchmarks

Same hardware and training recipe, toggling only `--use-shard-p2p-weight-sync`, reporting steady-state `perf/update_weights_time` and memory (all runs verified with `--check-shard-p2p-weight-consistency`, zero mismatches):

| Model & Scale | Topology (Actor → Rollout) | `perf/update_weights_time` | Sync Speedup | Memory During Sync | Full-Step NVML Peak | Bitwise Audit |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-35B MoE** (8×H20) | `TP2·EP8·DP4` → `2×TP4` | `1.672 s` → **`0.904 s`** | **1.85×** | `33.24` → **`25.80 GB`** (`−7.44 GB`) | `55.10` → **`54.68 GiB`** (`−0.42`) | Pass |
| **Qwen3.5-27B Dense** (8×H20) | `TP4·DP2` → `4×TP2` | `5.000 s` → **`1.215 s`** | **4.12×** | `48.28` → **`33.52 GB`** (`−14.76 GB`) | `64.78` → `64.78 GiB` (`0.00`) | Pass |
| **Qwen3.5-122B MoE** (16×H20 cross-node) | `TP8·EP16` → `2×TP8` | `18.513 s` → **`2.155 s`** | **8.59×** | `50.94` → **`40.45 GB`** (`−10.49 GB`) | `78.30` → **`77.53 GiB`** (`−0.77`) | Pass |
| **Gemma-4-31B Dense** (8×H20) | `TP8` → `1×TP8` | `4.454 s` → **`1.818 s`** | **2.45×** | `29.75` → **`17.49 GB`** (`−12.26 GB`) | `38.68` → **`35.94 GiB`** (`−2.74`) | Pass |

### Multi-Hundred-GPU H800 Production Cluster Steady-State Results

Steady-state **pure weight-sync medians** (native `[Bridge Fast]` vs Shard P2P, excluding ~`10–13 s` of outer framework fixed overhead; additional multi-hundred-GPU cold-start planning optimizations are tracked separately as follow-up work):

| Model & Scale | Topology (Actor → Rollout) | Native Baseline | Shard P2P | Sync Speedup | End-to-End Step Speedup | Direct Volume & Bandwidth | Memory During Sync |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MiMo-V2.6-Pro (1.02T)** (448×H800) | `PP7·TP8·CP4·EP32·DP2` → `11×(TP8·PP5)` | `378.1 s` (25.4% of step) | **`18.57 s`** (**1.6%** of step) | **20.4×** | **1.32×** (`−24.2%`) | `20.43 TiB` (99.91%) / `1.42 TB/s` | `67.89` → **`57.24 GB`** (`−10.65 GB`) |
| **MiniMax-M3.1-Flash (427B)** (256×H800) | `PP4·TP4·CP8·EP32·DP2` → `16×(TP16·EP16)` | `143.0 s` (8.8% of step) | **`13.10 s`** (**0.9%** of step) | **10.9×** | **1.09×** (`−8.0%`) | `12.43 TiB` (99.73%) / `1.49 TB/s` | `75.26` → **`63.89 GB`** (`−11.37 GB`) |

> Note: Including outer framework fixed overhead, MiMo-V2.6-Pro end-to-end sync drops from `389.3 s` to `32.2 s` (**12.1×**) with 0 mismatches across 363,968 audited shards. MiniMax-M3.1-Flash was run without the consistency audit flag and aligned with baseline training accuracy.

::: warning Memory Savings vs. Resident Footprint Trade-Off
- The `7.4–14.8 GB/GPU` reduction above applies **only during the weight-sync window** (by avoiding full training communicator reload and full-parameter AllGathers). It **does not guarantee lower full-step peak GPU memory**.
- The fixed double buffers (at default `128 MiB/slot`: `~516 MiB` intra-node, `≤772 MiB` cross-node) plus NIXL/UCX and CUDA IPC contexts remain **resident across both training and Rollout without offloading**. If a job's full-step memory peak already occurs during Actor training or Rollout, enabling Shard P2P can raise peak memory by roughly **`+0.5–1.5 GiB/GPU`**.
- For memory-constrained jobs, lower `--shard-p2p-staging-buffer-size` to `64` or `32` (`64 MiB/slot` saves ~`384 MiB/GPU` cross-node compared to default).
:::

## Recommended Scenarios

| Scenario | Recommendation | Rationale |
| --- | --- | --- |
| **Multi-node / large-scale BF16 Colocate RL** (especially 30B+ dense or 100B+ MoE) | **Strongly recommended** | Native cross-node AllGather and broadcast scale poorly with model and replica count; Shard P2P achieves `4×–20×` sync speedups. |
| **Highly heterogeneous Actor/Rollout parallelism** (e.g., `PP/CP/TP/EP/ETP` on Actor vs. multi-replica different `TP/EP/PP` on Rollout) | **Strongly recommended** | Transfers only intersecting logical intervals and eliminates receiver-side discard of irrelevant shards. |
| **OOM-prone or memory-tight sync windows** | **Recommended** | Avoids waking all training NCCL groups and full-parameter AllGathers, cutting sync-window memory by `7–15 GB/GPU`. |
| **Small single-node models (e.g., ≤7B on 8 GPUs) or jobs right at the Actor-training OOM ceiling** | **Evaluate case by case** | Native sync is already fast on small models, while the `0.5–1.5 GiB/GPU` resident staging footprint can tighten training headroom; try `--shard-p2p-staging-buffer-size 32` or `64` if needed. |

## Conflicts, Unsupported Scenarios, and Fallback Behavior

### Whole-Job Unsupported Cases (Automatic Fallback to Native Sync)

When any condition below holds, Shard P2P logs a warning during startup admission or engine connect/reconnect and **automatically falls back to native weight sync** without aborting the job:

| Conflict / Unsupported Condition | Detection Point | Details |
| --- | --- | --- |
| **Non-CUDA accelerators** (Ascend NPU, AMD ROCm, KLX, XPU, PPU, CPU) | Startup admission & receiver probe | Requires CUDA IPC and NIXL GPU staging buffers. |
| **Non-colocate mode** (without `--colocate`, e.g., disaggregated / fully async), **`--rollout-external`**, or **mixed remote + colocated engines** | Startup admission & connect | Targets colocated deployments only; use [DCS](./distributed-checkpoint.md) for non-colocated engines. |
| **Non-Megatron backends** (`--train-backend fsdp` / `fsdp_turbo`) | Backend scope | Wired only in Megatron Colocate `UpdateWeightFromTensor`; ignored by FSDP / FSDPTurbo backends. |
| **Non-Bridge export mode** (`--megatron-to-hf-mode != bridge`, e.g., `raw`) | Startup admission | Logical coordinate extraction and fallback export depend on Megatron Bridge. |
| **Quantized weight sync** (`quantization_config` enabled, e.g., FP8, MXFP4, compressed-tensors) | Startup admission | Direct path targets BF16 weights; quantized sync falls back to native path. |
| **LoRA training** (merge or adapter mode) | Startup admission | LoRA uses its own merge/incremental sync protocol. |
| **Megatron FSDP** (`--use-megatron-fsdp`) | Startup admission | Direct shard transfer does not yet support Megatron FSDP parameter sharding. |
| **SGLang DP Attention** (`--sglang-enable-dp-attention` or `enable_dp_attention: true` in `--sglang-config` YAML) | Startup admission & receiver probe | Rejected whether configured via CLI flags or YAML overrides. |
| **Speculative decoding / draft runners** (`--sglang-speculative-algorithm` or draft model in `--sglang-config` YAML) | Startup admission & receiver probe | Rejected whether configured via CLI flags or YAML overrides. |
| **MTP training** (`--enable-mtp-training`) | Startup admission | Automatically falls back to native sync when MTP training is enabled. |
| **Receiver layout query failure on reconnect** | Reconnect | Disables Shard P2P, clears restricted group retention, reloads destroyed Megatron NCCL process groups, and restores native sync cleanly. |

### Interaction with Other Weight-Sync Options

| Option / Setting | Relationship | Behavior |
| --- | --- | --- |
| `--use-direct-gpu-weight-sync` | **Mutually exclusive (Shard P2P takes precedence)** | They do not run together; when Shard P2P is admitted, `actor_weight_retention_requested` is set to `False`. |
| `--colocate-expert-weight-routing` / automatic BF16 expert routing | **Mutually exclusive (superseded by Shard P2P)** | Shard P2P handles both dense TP and BF16 routed experts directly and suppresses native expert routing when active. |
| `--qwen-ple-skip-frozen-sync` | **Compatible** | Shard P2P honors `param_filter`; frozen PLE tables use native Bridge sharded fallback (`iter_ple_shards`) on the first sync and are skipped afterward. |
| `--update-weight-buffer-size` | **Fallback chunks only** | Caps only native GPU Bridge fallback chunks (`min(128 MiB, --update-weight-buffer-size)`); direct P2P slot size is controlled by `--shard-p2p-staging-buffer-size`. |
| `UCX_*` environment variables | **No manual override needed** | Shard P2P passes scoped `RCACHE_ENABLE=n,CUDA_IPC_CACHE=n,TLS=^rc_gda` to NIXL's UCX backend without mutating `os.environ`, preventing UCX `rc_gda` from retaining ~`3.5 GiB/GPU` of cross-GPU primary CUDA contexts in multi-GPU colocate runs. |

### Per-Parameter Automatic Fallback (Job Stays on Shard P2P)

While a job runs on Shard P2P, individual unadapted parameters automatically fall back to native GPU Bridge export (waking only the exact `tp / pp / ep / etp` NCCL dimensions they require), while all other weights remain on the direct P2P path:

- Non-BF16 parameters, non-contiguous tensors, and quantized / transposed / biased expert weights
- Routed experts when **EPLB** (dynamic expert load balancing) is enabled (dense parameters still use direct P2P; fallback share increases accordingly)
- VLM vision towers (`vision_tower` / `visual` / `vision_model`) and specialized operators (e.g., `attention_k_eq_v`, non-Qwen3 gated QKV, Qwen PLE n-gram tables)
- Any fused parameter group (e.g., QKV, `gate_up`) whose connected component has incomplete target coverage falls back atomically as a whole group to preserve cross-rank consistency

## Related Guides

- [Update Weights Pipeline](./update-weights-pipeline.md) — Native colocate sync pipelining, communicator retention, and automatic BF16 expert routing
- [Weight Sync Parameter Filtering](./weight-sync-filter.md) — Skipping frozen Qwen PLE tables during weight synchronization
- [Distributed Checkpoint](./distributed-checkpoint.md) — DCS weight sync for non-colocated and fully async deployments
- [Configuration](./configuration.md) — Complete training and weight-update CLI reference
