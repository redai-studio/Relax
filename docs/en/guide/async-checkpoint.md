# Asynchronous Checkpoint Saving

Asynchronous saving moves checkpoint writes to the background, reducing training waits. This guide covers native Megatron async saving and the optimized path enabled through a Relax initialization hook. `--save` and `--save-interval` still control the destination and save frequency.

## How it works

Synchronous saving waits for the CPU snapshot, disk writes and commit. Native async saving prepares a snapshot, then lets a background worker write it. The optimized path also reuses save plans and pinned CPU buffers, and defers eligible Adam state copies:

1. Copy model weights and state that cannot be deferred to CPU before returning.
2. Resume training while the background thread finishes copying the remaining Adam state from GPU to CPU, then writes the checkpoint.
3. Before the next parameter update, wait for any unfinished copy so training cannot modify state still being saved.

This Adam-copy overlap applies when the training Actor stays on GPU. With training offload enabled, all required GPU-to-CPU copies finish before offload; background disk writes can still overlap subsequent work.

The optimization does not create an extra GPU weight snapshot; its main capacity cost is host memory. A returned save call does not mean the checkpoint is recoverable. It becomes a recovery point only after writing and framework commit complete. The next save and normal shutdown can still wait for pending work.

## Enable saving

Use the Relax image and matching Megatron patches from the [installation guide](./installation.md). Add these options to an existing Megatron training recipe for native async saving:

```bash
--ckpt-format torch_dist \
--async-save \
--use-persistent-ckpt-worker \
--async-strategy nvrx
```

Add the following options for the optimized path:

```bash
--ckpt-assume-constant-structure \
--dist-ckpt-workers 1 \
--custom-megatron-init-path relax.backends.megatron.async_checkpoint.install
```

Leave `--async-ckpt-use-cpu-shm` disabled, which is the default. Save-plan reuse requires model and optimizer structure to remain constant within a run. If a recipe already has a custom initialization hook, call `install(args)` from that hook rather than replacing it with another argument.

### CPU buffer pool

By default, no pool is reserved; pinned CPU memory is allocated as needed. To reuse buffers between saves, pass settings to all training ranks with `--train-env-vars`:

```bash
--train-env-vars '{"RELAX_CHECKPOINT_PINNED_POOL_GIB":"8","RELAX_CHECKPOINT_PINNED_WARM_GIB":"0","RELAX_CHECKPOINT_PINNED_PACK":"1"}'
```

This example allows an 8 GiB reusable pool per rank, with no startup prewarm and growth on demand. Merge these fields into any existing `--train-env-vars` settings.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `RELAX_CHECKPOINT_PINNED_POOL_GIB` | `0` | Reusable pool budget per rank in GiB; `0` disables the pool. |
| `RELAX_CHECKPOINT_PINNED_WARM_GIB` | Pool budget | Amount reserved at startup; cannot exceed the budget. |
| `RELAX_CHECKPOINT_PINNED_PACK` | Disabled | Place larger tensors first and allow pool growth on demand; must be `1` when prewarm is smaller than the budget. |

Data that does not fit falls back to foreground copies into pageable CPU memory. The pool budget does not cap total host memory: allow space for other snapshots, training state and file cache. Pool storage stays allocated for later saves rather than returning to the system after each write. If startup prewarm fails, all ranks fall back to pageable CPU staging.

## 35B reference performance

These measurements come from an earlier implementation of the same approach: BF16 Qwen3.5-35B-A3B on one node with eight H20-3e GPUs, saving weights and full Adam state to a shared mounted filesystem. The Colocate Actor stayed on GPU while Rollout was offloaded. Fully Async used six Actor GPUs and two Rollout GPUs, without Actor offload.

Each cell shows **first / later average** in seconds; the later average uses saves two and three. Blocking spans entry into the training group's save call through the return of every training rank, including previous-checkpoint finalization. **It excludes any later copy wait before a parameter update and is not disk-write duration.**

| Scenario and training parallelism | Synchronous | Native async | Optimized async | Optimized pool budget / prewarm per rank (GiB) |
| --- | ---: | ---: | ---: | ---: |
| CPT, 8 GPUs, TP4 / EP8 / PP1 / CP1 | 318.71 / 288.98 | 102.40 / 24.21 | 11.77 / 8.08 | 60 / 60 |
| RL Colocate, 8 GPUs, TP4 / EP8 / PP1 / CP1 | 543.91 / 272.69 | 184.43 / 47.05 | 11.97 / 6.75 | 60 / 60 |
| RL Fully Async, 6 Actor GPUs, TP1 / EP1 / PP6 / CP1 | 323.82 / 264.40 | 121.66 / 20.04 | 12.79 / 8.01 | 84 / 76 |

Later save-call blocking was about 7–8 seconds in this experiment, roughly 97% less than synchronous saving. This is not a 97% training throughput gain: the full checkpoint still needs to be written. Benefits depend on save frequency, training and Rollout time, storage bandwidth and any wait before updates.

These pool settings are not defaults. CPT and Colocate prewarmed 480 GiB per node; Fully Async prewarmed 456 GiB. Prewarming happens at startup and is outside the reported save-call blocking. Size the pool for available host memory, and do not treat these latencies as guarantees for default settings, other models or other storage.

### TMS training offload

The same 35B model was also tested with TMS 0.0.10 and NVRx 0.6.0 in a matching image, using eight H20-3e GPUs, TP4 / EP8 / PP1 / CP1 and a shared mounted filesystem. With `--offload-train` enabled, `--selective-offload` disabled and the optimization hook installed, saving, native restore and continued training completed. The table uses the same first / later-average definition, with a 60 GiB pool budget and prewarm per rank in the optimized group only:

| Save mode | First / later average (seconds) |
| --- | ---: |
| Synchronous | 458.04 / 478.56 |
| Optimized async | 19.10 / 12.92 |

The native NVRx persistent worker encountered a CUDA IPC error with this TMS and CPU-SHM-disabled combination, so it has no successful save timing. Use the optimization hook for async saving with these TMS versions; its compatibility result does not establish support for the native async configuration.

## Scope and limitations

- **Backend and format:** the optimized path requires CUDA Megatron, `torch_dist`, NVRx, a persistent worker, one filesystem writer thread per rank and CPU SHM disabled. It does not apply to the FSDP backend or HF export.
- **Training offload:** the optimized path supports TMS `--offload-train` without requiring `--selective-offload`. You can also use `--offload-train --selective-offload`. Both modes finish the required snapshot in the foreground and write in the background; Adam copies do not overlap the next computation. See the TMS section for reference versions and results.
- **Optimizer and hooks:** only recognized, eligible Adam state is deferred; other state is copied in the foreground. Optimizer CPU offload, custom before-step hooks and optimizer-state resets also disable this overlap.
- **ModelOpt-converted models:** the optimization hook does not currently support converted ModelOpt models. All ranks reject the save before staging. Remove the optimization hook and choose a native save path supported by your image for these models.
- **Incompatible options:** `--save-lora-only` does not support async saving. Megatron also rejects `--async-save` with chunked optimizer state offload when the actual offload fraction is greater than zero and optimizer state is saved.

The CPT measurements are not a separate instruction-SFT benchmark. After changing model, precision or parallel layout, check host/GPU memory peaks and complete a save, native restore and continued training. Resume still uses `--load` with a committed Megatron checkpoint. These settings do not automatically make `--save-hf` exports asynchronous.
