# Shard P2P Weight Sync

In both **Colocate** and **Fully Async / Hybrid** Megatron + SGLang RL training, native weight synchronization runs full-parameter AllGathers to assemble Hugging Face tensors, broadcasts them to all Rollout engines, and reshard-loads them on every receiver (and in Colocate mode also wakes all training NCCL process groups). At tens-of-billions to trillion-parameter scale or under heterogeneous multi-node topologies, sync latency and sync-window memory spikes become major bottlenecks.

**Shard P2P** intersects Actor and Rollout shard layouts directly in a unified Hugging Face logical coordinate space and streams only overlapping bytes through **fixed double-buffered GPU staging rings** — combining single-handle intra-node CUDA IPC, **Host-IPC Relay** intra-node deduplicated fan-out, and cross-node NIXL RDMA Write. It supports **BF16** as well as online **FP8 blockwise / MXFP4** quantized weight sync and **EPLB** dynamic redundant experts, leaving only a tiny set of unadapted parameters (`<1%` on standard models) to fall back on demand to the native weight-sync path.

- **Disabled by default**: When the flag is off, the native weight-sync path remains the default (note: the native Fully Async path now flushes engine caches concurrently and propagates sync errors in lockstep within each PP stage).
- **Prerequisites**: CUDA GPUs, Megatron backend (`--train-backend megatron`), Bridge export (`--megatron-to-hf-mode bridge`), and a CUDA runtime image with `nixl` (including its `UCX` backend plugin) installed. Supports both **Colocate** (`--colocate`) and **Fully Async / Hybrid** (`DeviceDirectBackend`), online **FP8 blockwise / MXFP4 quantization**, **SGLang EPLB**, **SGLang DP Attention**, and major multimodal/hybrid architectures.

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

- **Logical coordinate intersection & fixed double buffering**: On step 1, intersects Actor and Rollout shards in the unified HF logical coordinate space, verifies full coverage, and caches a static plan reused across steady-state steps. Steady-state transfers reuse pre-allocated 2-slot GPU staging buffers and `static_meta`, using locality-first single-handle CUDA IPC intra-node, NIXL RDMA Write cross-node, and lossless Triton 2D scatter, with `<1%` unadapted weights falling back on demand.
- **Colocate bounded CPU backup & zero-reload communicators**: Packs `actor` snapshots into `512 MiB`-capped flat pinned CPU slabs and streams direct weights without waking full `EP / ETP / DP` training NCCL groups (retaining/reloading only minimal fallback dimensions) alongside deferred port cooldown, cutting sync-window memory by `7.4–14.8 GB/GPU`.
- **Fully Async / Hybrid integration & pure cross-node zero-H2D**: `DeviceDirectBackend` reuses the same driver bound per topology fingerprint (keeping `actor_fwd` / `reference` decoupled and rebinding cleanly on reconnects); pure cross-node live-GPU sources (no same-host IPC writes) pack straight from GPU weights into `tx_buf[2]` and omit `h2d_buf[2]`.
- **Host-IPC Relay & multi-wave congestion control**: When multiple replicas on one Rollout host share a cross-node slice, a Relay Leader receives `1×` cross-node RDMA and fans out over intra-node NVLink via zero-extra-VRAM CUDA IPC (pure followers skip `rx_buf[2]` and NIXL Agent allocations); demand-weighted adaptive RX lanes and staggered waves mitigate many-to-one Incast.
- **Online quantized direct sync (FP8 Blockwise / MXFP4)**: Fused Triton kernels quantize FP8 blockwise weights (supporting both float32 and UE8M0 scale layouts) and MXFP4 (E2M1 + UE8M0) experts directly inside the sender packing pipeline, streaming quantized payloads and scales over multi-dtype IPC (`bf16/fp16/fp8/uint8/fp32`) straight into SGLang (`Fp8LinearMethod`, `Fp8MoEMethod`, `Mxfp4MoEMethod`) without full-parameter AllGathers or receiver resharding.
- **Dynamic EPLB & near-zero-fallback coverage**: Maps every redundant physical expert slot via receiver `physical_to_logical_map` directly over P2P and checks EPLB layout fingerprints each step to rebind automatically after rebalancing (fail-closed on incomplete probes). Extends direct coverage to 1D–5D plain tensors, replicated parameters, tied embeddings (keeping `PP_last` owning `lm_head` on native sync for dual-stage consistency), DeepSeek-V4 fused projections, and Kimi-K3 / K3.1 layouts (`99.8%–100%` direct byte coverage on both BF16 and quantized models).
- **Large-scale cluster transport & planning optimizations**: Async pinned H2D/quant/meta rings, compressed `target_regions_blob` with parallel planning, host-affine replica routing, multicast TX buffer deduplication (with mixed-dtype alignment), quant-mode/relay slot grouping, `NCCL_IB_*` RoCEv2 QoS inheritance with PIX-local RDMA HCA affinity, and demand-weighted relay leader election.
- **Extended architecture support & error propagation**: Supports SGLang DP Attention (`PP=1`), Qwen3.5 Vision QKV, Gemma-4 `attention_k_eq_v`, disjoint fused GDN projections, and uneven-PP VLM Hybrid stacks (such as `Qwen35VLHybridModel`). Upon sync failures, Shard P2P resets bindings and propagates errors across ranks (if a receiver fails before completing scatter and drops a slot ACK, senders may wait up to the default `120 s` no-progress timeout first).

## Measured Performance

### Fully Async & Hybrid H20 End-to-End A/B Benchmarks

Same hardware and training recipe, toggling only `--use-shard-p2p-weight-sync`, reporting full-boundary steady-state medians (`perf/update_weights_fully_async_time`, excluding the `v=1` audit step for Shard P2P; all verified with `--check-shard-p2p-weight-consistency` with zero mismatches):

| Mode & Model | Topology (Actor → Rollout) | Native Baseline | Shard P2P Steady-State (Core Push) | Speedup | Direct Coverage / Bitwise Audit | Rollout NVML Peak (Opt vs Base) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Fully Async · Qwen3.5-35B-A3B** (16×H20 cross-node) | `TP4·DP2·EP8` → `4×TP2` | `6.294 s` | **`0.932 s`** (`0.711 s`) | **6.75×** | `99.92%` / `7,248` items, 0 errors | **`44.82`** vs `46.33 GiB` (`−1.51`) |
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

### Online Quantization (FP8 / MXFP4) & EPLB Benchmarks (16×H20 / SGLang v1.0.0)

Same hardware and quantization recipe, toggling only `--use-shard-p2p-weight-sync`, reporting steady-state medians (`perf/update_weights_time` or `perf/update_weights_fully_async_time`, excluding `v=1`; all verified with `--check-shard-p2p-weight-consistency` with zero mismatches):

| Mode & Model (Layer-Shrunk Validation) | Topology (Actor → Rollout) | Native Baseline | Shard P2P Steady-State (Core Push) | Speedup | Direct Coverage / Bitwise Audit |
| --- | --- | :---: | :---: | :---: | :---: |
| **Colocate · Kimi-K3.1** (7L 896E MXFP4 Marlin, 16×H20) | `TP2·EP16` → `TP16·DP2·EP16` | `29.84 s`\* | **`19.71 s`**\* (`1.40 s`) | **1.51×** (core ~9.5×) | `99.99%` / `5,776` items, 0 errors |
| **Fully Async · Kimi-K3.1** (4L 896E MXFP4 Marlin, 16×H20) | `8A TP2·EP8` → `8R TP8·EP8` | `9.180 s` | **`1.119 s`** (`0.674 s`) | **8.21×** | `99.99%` / `2,216` items, 0 errors |
| **Colocate · DeepSeek-V4-Flash** (20L 256E FP8, 16×H20) | `TP1·PP2·EP8` → `2×(DP8·EP8)` | `10.172 s` | **`3.404 s`** (`2.130 s`) | **2.99×** | `99.87%` / `11,424` items, 0 errors |
| **Fully Async · DeepSeek-V4-Flash** (10L 256E FP8, 16×H20) | `8A TP1·PP2·EP4` → `8R DP8·EP8` | `5.421 s` | **`1.531 s`** (`1.063 s`) | **3.54×** | `99.87%` / `2,832` items, 0 errors |

> \*Note: The Kimi-K3.1 Colocate validation recipe runs with `--disable-weights-backuper`, so both arms include ~`16.5 s` of shared CPU weight-hash overhead; excluding it, core push drops from `~13.3 s` to **`~1.4 s`**.
>
> **EPLB redundant-expert direct sync**: On 8×H20 `Qwen3.5-35B-A3B` Colocate with `--sglang-ep-size 4 --sglang-enable-eplb --sglang-ep-num-redundant-experts 8`, all redundant physical expert slots transfer directly (**`100.00%`** direct, `fallback_mib=2.51`), achieving **`1.692 s`** steady-state `perf/update_weights_time` (core push **`0.446 s`** vs. `10.25 s` native baseline capture) with `7,248` items audited and zero mismatches.

::: warning Memory Savings vs. Resident Footprint Trade-Off
- The Colocate `7.4–14.8 GB/GPU` reduction above applies **only during the weight-sync window** (by avoiding full training communicator reload and full-parameter AllGathers). It **does not guarantee lower full-step peak GPU memory**.
- The fixed double buffers (at default `128 MiB/slot`: Colocate `~516 MiB` intra-node, `≤772 MiB` cross-node) plus NIXL/UCX and CUDA IPC contexts remain **resident across both training and Rollout without offloading**. If a job's full-step memory peak already occurs during Actor training or Rollout, enabling Shard P2P can raise peak memory by roughly **`+0.5–1.5 GiB/GPU`**.
- In **Fully Async / Hybrid** mode, staging allocation follows the general rule: only **pure cross-node** live-GPU sources (with no same-host IPC writes) omit `h2d_buf[2]` (single-node Hybrid or sender ranks with both local IPC and remote writes still allocate `h2d_buf[2]` and `tx_buf[2]` as needed), and pure Host-IPC Relay followers omit `rx_buf[2]`. Because Shard P2P also avoids large native receive buffers and broadcast spikes, measured Rollout NVML peaks in the table above dropped by **`0.9–3.8 GiB/GPU`** (with ~`+0.2–0.3 GB/GPU` measured Actor resident overhead).
- For memory-constrained jobs, lower `--shard-p2p-staging-buffer-size` to `64` or `32` (`64 MiB/slot` saves ~`384 MiB/GPU` cross-node compared to default).
:::

## Recommended Scenarios

| Scenario | Recommendation | Rationale |
| --- | --- | --- |
| **Multi-node / large-scale BF16 or FP8/MXFP4 quantized RL** (Colocate, Fully Async, or Hybrid, including EPLB-enabled MoE) | **Strongly recommended** | Native cross-node AllGather, quantization, and broadcast scale poorly with model and replica count; Shard P2P with online quantization, Host-IPC Relay, direct EPLB transfer, and multi-wave scheduling achieves `2×–8.6×` measured sync speedups (with larger gains at higher scale). |
| **Highly heterogeneous Actor/Rollout parallelism or SGLang DP Attention** (e.g., `PP/CP/TP/EP/ETP` on Actor vs. multi-replica different `TP/EP/DP` on Rollout) | **Strongly recommended** | Transfers only intersecting logical intervals with `1×` cross-node RDMA deduplication per host, eliminating redundant traffic and resharding overhead. |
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
| **Unsupported quantization schemes** (`quantization_config` other than FP8 blockwise or MXFP4 `compressed-tensors`, e.g., INT4/AWQ/GPTQ) | Startup admission | Online FP8 blockwise (`quant_method="fp8"`) and MXFP4 (`compressed-tensors` `mxfp4-pack-quantized`) are supported directly; other quantization formats fall back to native sync. |
| **LoRA training** (merge or adapter mode) | Startup admission | LoRA uses its own merge/incremental sync protocol. |
| **Megatron FSDP** (`--use-megatron-fsdp`) | Startup admission | Direct shard transfer does not yet support Megatron FSDP parameter sharding. |
| **Speculative decoding / draft runners** (`--sglang-speculative-algorithm` or draft model in `--sglang-config` YAML) | Startup admission & receiver probe | Rejected whether configured via CLI flags or YAML overrides. |
| **SGLang DP Attention + PP > 1** (`--sglang-attn-dp-size > 1` combined with `--sglang-pp-size > 1`, including YAML overrides) | Startup admission & receiver probe | DP Attention is supported when Rollout `PP=1`; combining it with Rollout `PP>1` falls back to native sync (standalone Rollout `PP>1` follows baseline admission and is not guaranteed on current upstream SGLang). |
| **MTP training** (`--enable-mtp-training`) | Startup admission | Automatically falls back to native sync when MTP training is enabled. |
| **Receiver layout query failure on reconnect** | Reconnect | Disables Shard P2P, retires old receiver state (and in Colocate clears restricted group retention and reloads destroyed Megatron NCCL process groups), and restores native sync cleanly. |

### Interaction with Other Weight-Sync Options

| Option / Setting | Relationship | Behavior |
| --- | --- | --- |
| `--use-direct-gpu-weight-sync` | **Mutually exclusive (Shard P2P takes precedence)** | They do not run together; when Shard P2P is admitted, `actor_weight_retention_requested` is set to `False`. |
| `--colocate-expert-weight-routing` / automatic expert routing (BF16 / FP8) | **Mutually exclusive (superseded by Shard P2P)** | Shard P2P handles both dense TP and BF16 / blockwise FP8 routed experts directly and suppresses native expert routing when active. |
| `--qwen-ple-skip-frozen-sync` | **Compatible** | Shard P2P honors `param_filter`; by default, frozen PLE tables use native sharded fallback (`iter_ple_shards`) on the first sync and are skipped afterward. For a colocated local same-source native Qwen4 (`qwen4_moe` / `qwen4_moe_text`) checkpoint with frozen CPU PLE tables, `--sglang-load-format dummy`, and `--sglang-qwen4-preload-ple`, the first sync is skipped as well (see [Weight Sync Parameter Filtering](./weight-sync-filter.md)). |
| `--update-weight-buffer-size` | **Fallback chunks only** | Caps only fallback chunk sizes (`min(128 MiB, --update-weight-buffer-size)` in Colocate, configured value directly in Fully Async); direct P2P slot size is controlled by `--shard-p2p-staging-buffer-size`. |
| `UCX_*` environment variables | **No manual override needed** | Shard P2P passes scoped `RCACHE_ENABLE=n,CUDA_IPC_CACHE=n,TLS=^rc_gda` to NIXL's UCX backend without mutating `os.environ`, preventing UCX `rc_gda` from retaining ~`3.5 GiB/GPU` of cross-GPU primary CUDA contexts in multi-GPU colocate runs. |

### Per-Parameter Automatic Fallback (Job Stays on Shard P2P)

While a job runs on Shard P2P, individual unadapted parameters automatically fall back to the native export path (waking only the exact `tp / pp / ep / etp` NCCL dimensions they require in Colocate), while all other weights remain on the direct P2P path:

- Non-contiguous tensors, unadapted quantized kernel layouts, and transposed / biased expert weights
- Tied embeddings (`embed_tokens` / `word_embeddings`) on `PP_last` owning `lm_head`, which remain on native sync so both PP endpoints stay consistent
- Remaining unadapted VLM vision-tower weights (Qwen3.5 Vision QKV, Gemma-4 `attention_k_eq_v`, disjoint fused GDN projections, DeepSeek-V4 fused projections, and Kimi-K3 / K3.1 layouts are supported directly) as well as Qwen PLE n-gram tables
- Any fused parameter group (e.g., QKV, `gate_up`) whose connected component has incomplete target coverage falls back atomically as a whole group to preserve cross-rank consistency

## Related Guides

- [Update Weights Pipeline](./update-weights-pipeline.md) — Native colocate sync pipelining, communicator retention, and automatic expert routing
- [Fully Async Training Pipeline](./fully-async-training.md) — Disaggregated Fully Async architecture and DCS weight distribution
- [Hybrid Training Mode](./hybrid-training.md) — Hybrid training reusing DCS and Shard P2P weight sync
- [Weight Sync Parameter Filtering](./weight-sync-filter.md) — Skipping frozen Qwen PLE tables during weight synchronization
- [Distributed Checkpoint](./distributed-checkpoint.md) — DCS weight sync for non-colocated and fully async deployments
- [Configuration](./configuration.md) — Complete training and weight-update CLI reference
