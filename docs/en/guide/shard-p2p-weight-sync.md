# Shard P2P Weight Sync

In both **Colocate** and **Fully Async / Hybrid** Megatron + SGLang RL training, native weight synchronization runs full-parameter AllGathers to assemble Hugging Face tensors, broadcasts them to all Rollout engines, and reshard-loads them on every receiver (and in Colocate mode also wakes all training NCCL process groups). At tens-of-billions to trillion-parameter scale or under heterogeneous multi-node topologies, sync latency and sync-window memory spikes become major bottlenecks.

**Shard P2P** intersects Actor and Rollout shard layouts directly in a unified Hugging Face logical coordinate space and streams only overlapping bytes through **fixed double-buffered GPU staging rings** — combining single-handle intra-node CUDA IPC, **Host-IPC Relay** intra-node deduplicated fan-out, and cross-node NIXL RDMA Write. Only a tiny set of unadapted parameters (`<1%` on standard BF16 models) falls back on demand to the native weight-sync path.

- **Disabled by default**: When the flag is off, the native weight-sync path remains the default (note: the native Fully Async path now flushes engine caches concurrently and propagates sync errors in lockstep within each PP stage).
- **Prerequisites**: CUDA GPUs, Megatron backend (`--train-backend megatron`), Bridge export (`--megatron-to-hf-mode bridge`), and a CUDA runtime image with `nixl` (including its `UCX` backend plugin) installed. Supports both **Colocate** (`--colocate`) and **Fully Async / Hybrid** (`DeviceDirectBackend`), as well as **SGLang DP Attention** and major multimodal/specialized architectures.

## How to Enable

Add `--use-shard-p2p-weight-sync` to an existing CUDA Megatron (Colocate or Fully Async / Hybrid) launch command:

```bash
# 1. Minimal opt-in (works for Colocate, Fully Async, and Hybrid)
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
| `--use-shard-p2p-weight-sync` | flag | `False` | Enable Shard P2P weight sync (supports Colocate, Fully Async, and Hybrid). If admission checks fail, Relax logs a warning and falls back to native weight sync automatically. |
| `--shard-p2p-staging-buffer-size` | int | `128` | Per-slot staging buffer size in MiB (clamped to `>= 1`). Colocate resident staging footprint is roughly `4 × slot_size` intra-node (2-slot `h2d_buf` + 2-slot `rx_buf`) and `6 × slot_size` cross-node (adds 2-slot `tx_buf`); pure cross-node live-GPU sources (no same-host IPC writes) omit `h2d_buf` and pure Host-IPC Relay followers omit `rx_buf`, further reducing per-GPU footprint. |
| `--check-shard-p2p-weight-consistency` | flag | `False` | On initial sync (`v=1`) only, captures 64-bit bitwise fingerprints from native Bridge export across all CUDA parameters (hybrid-device models skip host CPU tables untouched by direct P2P), releases non-essential NCCL groups before transfer to avoid memory stacking, and verifies zero bit mismatches; switches to the pure hot path from `v=2` onward. Recommended once per new model/topology, then disable for steady-state runs. |

### Advanced Tuning Environment Variables (Optional)

All knobs below use adaptive defaults and generally require no manual configuration unless tuning or debugging specialized cluster topologies:

| Environment Variable | Default | Description |
| --- | --- | --- |
| `RELAX_SHARD_P2P_HOST_IPC_RELAY` | Enabled on CUDA | Set to `0`/`false`/`off` to disable Host-IPC Relay and let every Rollout rank receive cross-node RDMA directly. |
| `RELAX_SHARD_P2P_WAVE_STRATEGY` | `auto` | Multi-wave scheduling strategy for high fan-in clusters: `auto`, `latin`, or `sender_grouped`. `auto` picks `sender_grouped` when CPU-offloaded H2D dominates remote RDMA TX (`max_local_h2d > max_remote_tx`, keeping each Actor at 1.0× H2D), and prefers `latin` (host-level Latin-square staggering that keeps all NICs active) otherwise. |
| `RELAX_SHARD_P2P_MIN_LANE_MIB` | Auto (`min(8, slot_size / 4)` for large slots) | Minimum target adaptive RX lane size in MiB. Set to `0` to disable multi-wave splitting and run all senders in a single wave. |
| `RELAX_SHARD_P2P_MAX_INFLIGHT_WRITES` | `4` | Per-buffer cap on concurrent in-flight cross-node RDMA Writes to bound fan-out bursts while saturating high-speed NIC BDP; set to `0` for unlimited. |

### Verifying Activation in Logs

- **Active**:
  - Colocate communicator plan: `Weight sync communicator plan (Shard P2P): retain <N> groups (requested=...)`
  - Schedule bind & coverage (including cold-start stage breakdown and Relay link count):
    - Driver: `Shard P2P bound schedule fp=<fp> direct=<N> fallback=<M> direct_gib=<G> direct_pct=<P>% local_gib=<L> remote_gib=<R> waves=<W> relay_links=<K> (init=... plan=... prep=... setup=... bind=...)`
    - Colocate: `[Shard P2P] bound fp=<fp> direct_hf=<N> direct_megatron=<M> direct_pct=<P>% ...`
    - Fully Async / Hybrid: `[Shard P2P async] bound fp=<fp> direct_hf=<N> direct_megatron=<M> fallback_hf=<F> direct_gib=<G> direct_pct=<P>% ... live_gpu=<bool> ... waves=<W>`
  - Uncovered fallback parameter summary (Top 8 by size): `[Shard P2P] fallback_params=<N> fallback_mib=<M> top8=[...]` (or `[Shard P2P async]`)
  - Per-step timing:
    - Colocate: `[Shard P2P] step v=<ver> direct=<t1>s fallback=<t2>s total=<t3>s`
    - Fully Async / Hybrid: `[Shard P2P async] v=<ver> total=<t1>s direct=<t2>s fallback=<t3>s direct_megatron=<N>`
  - Consistency check pass: `[Shard P2P] consistency_check PASSED: checked=<N> mismatches=0 direct_triton_verify=PASS audit_s=<t>` (Fully Async also logs `[Shard P2P async] consistency_check native baseline captured in <t>s` on `v=1`)
- **Automatic fallback triggered**:
  - Startup admission rejected:
    - Colocate: `Shard P2P disabled by admission check (<reason>); falling back to native weight sync`
    - Fully Async / Hybrid: `Shard P2P disabled in DeviceDirectBackend by admission check (<reason>); falling back to native weight sync`
  - Connect / reconnect probe rejected:
    - Colocate: `Shard P2P disabled: <reason>; falling back to native weight sync`
    - Fully Async / Hybrid: `Shard P2P disabled in DeviceDirectBackend: <reason>; falling back to native sync`

## Key Optimizations

### 1. Fully Async / Hybrid Integration & Live-GPU Zero-H2D Path

- **Shared driver with zero steady-state replanning**: `DeviceDirectBackend` integrates the shared `ColocateShardP2PDriver`, binds once per Actor/Rollout topology fingerprint, and reuses the cached schedule with zero planning overhead on steady-state steps. `actor_fwd` and `reference` remain decoupled on the native direct path, while topology changes or elastic reconnects automatically retire old receiver state and rebind.
- **Live-GPU zero-H2D path**: When Actor weights remain resident on GPU (e.g., disaggregated Fully Async training) with no same-host IPC writes, Shard P2P skips `h2d_buf[2]` allocation and CPU→GPU copies entirely, packing directly from live GPU tensors into double-buffered `tx_buf[2]` via Triton 2D kernels.

### 2. Host-IPC Relay (1× Cross-Node RDMA Deduplication + Intra-Node NVLink Fan-Out)

- **Cross-node traffic decoupled from replica count**: When multiple Rollout replicas or ranks on the same host need the same cross-node weight slice (e.g., multi-replica `TP2` or `DP Attention`), the planner elects one balanced Relay Leader per `(src_rank, dst_host)`. Cross-node NIXL RDMA Write transfers **only 1 copy** to the Leader, which then fans out over intra-node NVLink to same-host Followers via **zero-extra-VRAM** permanent CUDA IPC handles on `rx_buf[2]` and multiplexed POSIX SHM ring slots (`MultiplexedIpcSignalChannel`).
- **Lower Follower footprint**: Pure Follower ranks that receive all remote weights via same-host Relay defer and skip their own `rx_buf[2]` and NIXL Agent allocations.

### 3. Fast Multi-Node Cold Start & Congestion-Aware Multi-Wave Scheduling

- **Fast binding & uniform coverage verification**: Unified planning verifies gap-free coverage per `(replica_id, pp_rank)`, deduplicates homogeneous Rollout replica layouts, packs per-source slots in parallel across all Actor ranks from compact rank-0 `int64` write arrays, and accelerates cold-start binding via compact binary slot encoding and parallel async control RPCs.
- **Adaptive RX lanes & multi-wave Incast staggering**: Partitions `rx_buf` into non-overlapping demand-weighted RX lanes so light senders do not waste receiver buffer capacity. On high fan-in clusters, splits cross-node transfers into staggered waves (`latin` host-level Latin square or `sender_grouped` H2D batching for Colocate) and caps per-buffer in-flight RDMA writes to prevent many-to-one Incast.
- **Cross-rank deadlock prevention & error propagation**: Control-plane RPCs use bounded timeouts and broadcast errors across ranks; admission rejection or mode switches actively call `retire_rollout_engines` to release receiver buffers and SHM; upon detecting a sync error, Shard P2P resets bindings and raises (if a receiver fails before completing scatter and drops a slot ACK, senders may first wait up to the no-progress timeout — `120 s` by default — before errors propagate across ranks); native PP-source conversion errors propagate at lockstep sync points to prevent cluster hangs.

### 4. SGLang DP Attention & VLM / Architecture Adapters

- **SGLang DP Attention**: Supports `--sglang-enable-dp-attention` on Rollout (`PP=1`), validating `(attn_tp_rank, attn_tp_size)` against global `(tp_rank, tp_size)` according to each parameter's actual parallel group.
- **Expanded operator coverage**: Adds direct transfer for Qwen3.5 Vision Attention QKV (`ConcatenatedQKVMapping`), Gemma-4 `attention_k_eq_v`, disjoint fused GDN projections, and `packed_modules_mapping`-driven `gate_up_proj` slice ordering.

## Measured Performance

### Fully Async & Hybrid H20 End-to-End A/B Benchmarks

Same hardware and training recipe, toggling only `--use-shard-p2p-weight-sync`, reporting full-boundary steady-state medians (`perf/update_weights_fully_async_time`, excluding the `v=1` audit step for Shard P2P; all verified with `--check-shard-p2p-weight-consistency` with zero mismatches; note: the DP Attention native baseline comes from the `v=1` audit baseline capture, which includes parameter zeroing, fingerprinting, and sync barrier, so its speedup is an estimate):

| Mode & Model | Topology (Actor → Rollout) | Native Baseline | Shard P2P Steady-State (Core Push) | Speedup | Direct Coverage / Bitwise Audit | Rollout NVML Peak (Opt vs Base) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Fully Async · Qwen3.5-35B-A3B** (16×H20 cross-node) | `TP4·DP2·EP8` → `4×TP2` | `6.294 s` | **`0.932 s`** (`0.711 s`) | **6.75×** | `99.92%` / `7,248` items, 0 errors | **`44.82`** vs `46.33 GiB` (`−1.51`) |
| **Fully Async + DP Attn · Qwen3.5-35B-A3B** (16×H20 cross-node) | `TP4·DP2·EP8` → `2×TP4 (DP2·EP4)` | `9.59 s` (`v=1` audit baseline) | **`0.894 s`** (`0.675 s`) | **~10× (est.)** | `99.92%` / `7,248` items, 0 errors | `73.72 GiB` (with audit) |
| **Fully Async · Qwen3.5-27B** (16×H20 cross-node) | `TP4·DP2` → `4×TP2` | `1.923 s` | **`0.751 s`** (`0.549 s`) | **2.56×** | `99.97%` / `7,936` items, 0 errors | **`63.94`** vs `65.45 GiB` (`−1.51`) |
| **Fully Async · Gemma-4-31B-it** (16×H20 cross-node) | `TP8` → `1×TP8` | `2.293 s` | **`0.871 s`** (`0.411 s`) | **2.63×** | `99.64%` / `4,816` items, 0 errors | **`31.50`** vs `35.25 GiB` (`−3.75`) |
| **Hybrid VLM · Qwen3.5-27B** (8×H20 single-node) | `TP2·PP3` → `1×TP2` | `2.516 s` | **`0.642 s`** (`0.428 s`) | **3.92×** | `99.97%` / `1,984` items, 0 errors | **`69.50`** vs `70.42 GiB` (`−0.92`) |

### Colocate H20 Single/Two-Node End-to-End A/B Benchmarks

Same hardware and training recipe, toggling only `--use-shard-p2p-weight-sync`, reporting steady-state `perf/update_weights_time` and memory (all runs verified with `--check-shard-p2p-weight-consistency`, zero mismatches):

| Model & Scale | Topology (Actor → Rollout) | `perf/update_weights_time` | Sync Speedup | Memory During Sync | Full-Step NVML Peak | Bitwise Audit |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-35B MoE** (8×H20) | `TP2·EP8·DP4` → `2×TP4` | `1.672 s` → **`0.904 s`** | **1.85×** | `33.24` → **`25.80 GB`** (`−7.44 GB`) | `55.10` → **`54.68 GiB`** (`−0.42`) | Pass |
| **Qwen3.5-27B Dense** (8×H20) | `TP4·DP2` → `4×TP2` | `5.000 s` → **`1.215 s`** | **4.12×** | `48.28` → **`33.52 GB`** (`−14.76 GB`) | `64.78` → `64.78 GiB` (`0.00`) | Pass |
| **Qwen3.5-122B MoE** (16×H20 cross-node) | `TP8·EP16` → `2×TP8` | `18.513 s` → **`2.155 s`** | **8.59×** | `50.94` → **`40.45 GB`** (`−10.49 GB`) | `78.30` → **`77.53 GiB`** (`−0.77`) | Pass |
| **Gemma-4-31B Dense** (8×H20) | `TP8` → `1×TP8` | `4.454 s` → **`1.818 s`** | **2.45×** | `29.75` → **`17.49 GB`** (`−12.26 GB`) | `38.68` → **`35.94 GiB`** (`−2.74`) | Pass |

> Note: With Gemma-4 `attention_k_eq_v` direct transfer and Host-IPC Relay enabled, 8×H20 `Gemma-4-31B` Colocate improves further to **`1.352 s`** (**3.29×**, `100.00%` direct, NVML peak `34.17 GiB`), and 16×H20 two-node 8-replica `Qwen3.5-35B-A3B` (`TP2·DP8·EP16` → `8×TP2`) drops from `4.376 s` to **`1.986 s`** (**2.20×**, core push `0.744 s`).

### Multi-Hundred-GPU H800 Production Cluster Steady-State Results

Steady-state **pure weight-sync medians** (native `[Bridge Fast]` vs Shard P2P, excluding ~`10–13 s` of outer framework fixed overhead):

| Model & Scale | Topology (Actor → Rollout) | Native Baseline | Shard P2P | Sync Speedup | End-to-End Step Speedup | Direct Volume & Bandwidth | Memory During Sync |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MiMo-V2.6-Pro (1.02T)** (448×H800) | `PP7·TP8·CP4·EP32·DP2` → `11×(TP8·PP5)` | `378.1 s` (25.4% of step) | **`18.57 s`** (**1.6%** of step) | **20.4×** | **1.32×** (`−24.2%`) | `20.43 TiB` (99.91%) / `1.42 TB/s` | `67.89` → **`57.24 GB`** (`−10.65 GB`) |
| **MiniMax-M3.1-Flash (427B)** (256×H800) | `PP4·TP4·CP8·EP32·DP2` → `16×(TP16·EP16)` | `143.0 s` (8.8% of step) | **`13.10 s`** (**0.9%** of step) | **10.9×** | **1.09×** (`−8.0%`) | `12.43 TiB` (99.73%) / `1.49 TB/s` | `75.26` → **`63.89 GB`** (`−11.37 GB`) |

> Note: Including outer framework fixed overhead, MiMo-V2.6-Pro end-to-end sync drops from `389.3 s` to `32.2 s` (**12.1×**) with 0 mismatches across 363,968 audited shards. MiniMax-M3.1-Flash was run without the consistency audit flag and aligned with baseline training accuracy.

::: warning Memory Savings vs. Resident Footprint Trade-Off
- The Colocate `7.4–14.8 GB/GPU` reduction above applies **only during the weight-sync window** (by avoiding full training communicator reload and full-parameter AllGathers). It **does not guarantee lower full-step peak GPU memory**.
- The fixed double buffers (at default `128 MiB/slot`: Colocate `~516 MiB` intra-node, `≤772 MiB` cross-node) plus NIXL/UCX and CUDA IPC contexts remain **resident across both training and Rollout without offloading**. If a job's full-step memory peak already occurs during Actor training or Rollout, enabling Shard P2P can raise peak memory by roughly **`+0.5–1.5 GiB/GPU`**.
- In **Fully Async / Hybrid** mode, staging allocation follows the general rule: only **pure cross-node** live-GPU sources (with no same-host IPC writes) omit `h2d_buf[2]` (single-node Hybrid or sender ranks with both local IPC and remote writes still allocate `h2d_buf[2]` and `tx_buf[2]` as needed), and pure Host-IPC Relay followers omit `rx_buf[2]`. Because Shard P2P also avoids large native receive buffers and broadcast spikes, measured Rollout NVML peaks in the table above dropped by **`0.9–3.8 GiB/GPU`** (with ~`+0.2–0.3 GB/GPU` measured Actor resident overhead).
- For memory-constrained jobs, lower `--shard-p2p-staging-buffer-size` to `64` or `32` (`64 MiB/slot` saves ~`384 MiB/GPU` cross-node compared to default).
:::

## Recommended Scenarios

| Scenario | Recommendation | Rationale |
| --- | --- | --- |
| **Multi-node / large-scale BF16 Colocate, Fully Async, or Hybrid RL** (especially 30B+ dense or 100B+ MoE) | **Strongly recommended** | Native cross-node AllGather and broadcast scale poorly with model and replica count; Shard P2P with Host-IPC Relay and multi-wave scheduling achieves `2.5×–20×` sync speedups. |
| **Highly heterogeneous Actor/Rollout parallelism or SGLang DP Attention** (e.g., `PP/CP/TP/EP/ETP` on Actor vs. multi-replica different `TP/EP/DP` on Rollout) | **Strongly recommended** | Transfers only intersecting logical intervals with `1×` cross-node RDMA deduplication per host, eliminating redundant traffic and resharding overhead (~`10×` estimated speedup vs. `v=1` audit baseline under DP Attention). |
| **OOM-prone or memory-tight sync windows** | **Recommended** | Cuts Colocate sync-window memory by `7–15 GB/GPU` (no full training NCCL reload or full-parameter AllGathers) and lowers Fully Async Rollout NVML peaks by `0.9–3.8 GiB/GPU`. |
| **Small single-node models (e.g., ≤7B on 8 GPUs) or jobs right at the Actor-training OOM ceiling** | **Evaluate case by case** | Native sync is already fast on small models, while the `0.5–1.5 GiB/GPU` resident staging footprint can tighten training headroom; try `--shard-p2p-staging-buffer-size 32` or `64` if needed. |

## Conflicts, Unsupported Scenarios, and Fallback Behavior

### Whole-Job Unsupported Cases (Automatic Fallback to Native Sync)

When any condition below holds, Shard P2P logs a warning during startup admission or engine connect/reconnect and **automatically falls back to native weight sync** without aborting the job:

| Conflict / Unsupported Condition | Detection Point | Details |
| --- | --- | --- |
| **Non-CUDA accelerators** (Ascend NPU, AMD ROCm, KLX, XPU, PPU, CPU) | Startup admission & receiver probe | Requires CUDA IPC and NIXL GPU staging buffers. |
| **External engines / mixed remote + colocated engines in Colocate** (`--rollout-external` or mixing colocated and remote engines under `--colocate`) | Startup admission & connect | Mixed remote/colocated engines or external engines fall back to native sync; pure disaggregated / Fully Async / Hybrid deployments enable Shard P2P directly through `DeviceDirectBackend`. |
| **Non-Megatron backends** (`--train-backend fsdp` / `fsdp_turbo`) | Backend scope | Wired only in Megatron (Colocate `UpdateWeightFromTensor` and Fully Async / Hybrid `DeviceDirectBackend`); ignored by FSDP / FSDPTurbo backends. |
| **Non-Bridge export mode** (`--megatron-to-hf-mode != bridge`, e.g., `raw`) | Startup admission | Logical coordinate extraction and fallback export depend on Megatron Bridge. |
| **Quantized weight sync** (`quantization_config` enabled, e.g., FP8, MXFP4, compressed-tensors) | Startup admission | Direct path targets BF16 weights; quantized sync falls back to native path. |
| **LoRA training** (merge or adapter mode) | Startup admission | LoRA uses its own merge/incremental sync protocol. |
| **Megatron FSDP** (`--use-megatron-fsdp`) | Startup admission | Direct shard transfer does not yet support Megatron FSDP parameter sharding. |
| **Speculative decoding / draft runners** (`--sglang-speculative-algorithm` or draft model in `--sglang-config` YAML) | Startup admission & receiver probe | Rejected whether configured via CLI flags or YAML overrides. |
| **SGLang DP Attention + PP > 1** (`--sglang-enable-dp-attention` combined with `--sglang-pp-size > 1`, including YAML overrides) | Startup admission & receiver probe | DP Attention is supported when Rollout `PP=1`; combining it with Rollout `PP>1` falls back to native sync (standalone Rollout `PP>1` follows baseline admission and is not guaranteed on current upstream SGLang). |
| **MTP training** (`--enable-mtp-training`) | Startup admission | Automatically falls back to native sync when MTP training is enabled. |
| **Receiver layout query failure on reconnect** | Reconnect | Disables Shard P2P, retires old receiver state (and in Colocate clears restricted group retention and reloads destroyed Megatron NCCL process groups), and restores native sync cleanly. |

### Interaction with Other Weight-Sync Options

| Option / Setting | Relationship | Behavior |
| --- | --- | --- |
| `--use-direct-gpu-weight-sync` | **Mutually exclusive (Shard P2P takes precedence)** | They do not run together; when Shard P2P is admitted, `actor_weight_retention_requested` is set to `False`. |
| `--colocate-expert-weight-routing` / automatic BF16 expert routing | **Mutually exclusive (superseded by Shard P2P)** | Shard P2P handles both dense TP and BF16 routed experts directly and suppresses native expert routing when active. |
| `--qwen-ple-skip-frozen-sync` | **Compatible** | Shard P2P honors `param_filter`; frozen PLE tables use native sharded fallback (`iter_ple_shards`) on the first sync and are skipped afterward. |
| `--update-weight-buffer-size` | **Fallback chunks only** | Caps only fallback chunk sizes (`min(128 MiB, --update-weight-buffer-size)` in Colocate, configured value directly in Fully Async); direct P2P slot size is controlled by `--shard-p2p-staging-buffer-size`. |
| `UCX_*` environment variables | **No manual override needed** | Shard P2P passes scoped `RCACHE_ENABLE=n,CUDA_IPC_CACHE=n,TLS=^rc_gda` to NIXL's UCX backend without mutating `os.environ`, preventing UCX `rc_gda` from retaining ~`3.5 GiB/GPU` of cross-GPU primary CUDA contexts in multi-GPU colocate runs. |

### Per-Parameter Automatic Fallback (Job Stays on Shard P2P)

While a job runs on Shard P2P, individual unadapted parameters automatically fall back to the native export path (waking only the exact `tp / pp / ep / etp` NCCL dimensions they require in Colocate), while all other weights remain on the direct P2P path:

- Non-BF16 parameters, non-contiguous tensors, and quantized / transposed / biased expert weights
- Routed experts when **EPLB** (dynamic expert load balancing) is enabled (dense parameters still use direct P2P; fallback share increases accordingly)
- Remaining unadapted VLM vision-tower weights (Qwen3.5 Vision QKV, Gemma-4 `attention_k_eq_v`, and disjoint fused GDN projections are supported directly) as well as Qwen PLE n-gram tables
- Any fused parameter group (e.g., QKV, `gate_up`) whose connected component has incomplete target coverage falls back atomically as a whole group to preserve cross-rank consistency

## Related Guides

- [Update Weights Pipeline](./update-weights-pipeline.md) — Native colocate sync pipelining, communicator retention, and automatic BF16 expert routing
- [Fully Async Training Pipeline](./fully-async-training.md) — Disaggregated Fully Async architecture and DCS weight distribution
- [Hybrid Training Mode](./hybrid-training.md) — Hybrid training reusing DCS and Shard P2P weight sync
- [Weight Sync Parameter Filtering](./weight-sync-filter.md) — Skipping frozen Qwen PLE tables during weight synchronization
- [Distributed Checkpoint](./distributed-checkpoint.md) — DCS weight sync for non-colocated and fully async deployments
- [Configuration](./configuration.md) — Complete training and weight-update CLI reference
