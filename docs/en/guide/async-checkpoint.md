# Asynchronous Checkpoint Saving

Asynchronous saving moves checkpoint writes to the background, reducing training waits. This optimization reuses save plans and CPU buffers without creating an extra GPU weight snapshot.

## Enable saving

Use the Relax image and matching Megatron patches from the [installation guide](./installation.md). Add this block after the existing `CKPT_ARGS` definition in a Megatron training script. Keep only one occurrence of options already present:

```bash
CKPT_ARGS+=(
    --ckpt-format torch_dist
    --async-save                           # Enable asynchronous saving.
    --use-persistent-ckpt-worker
    --async-strategy nvrx
    --ckpt-assume-constant-structure         # Keep model and optimizer structure constant within a run.
    --dist-ckpt-workers 1
    --custom-megatron-init-path relax.backends.megatron.async_checkpoint.install

    # Optional: an 8 GiB reusable CPU pool per rank, with no startup prewarm and growth on demand.
    # Remove this option to use pinned CPU allocations on demand without reserving a pool.
    --train-env-vars '{"RELAX_CHECKPOINT_PINNED_POOL_GIB":"8","RELAX_CHECKPOINT_PINNED_WARM_GIB":"0","RELAX_CHECKPOINT_PINNED_PACK":"1"}'
    # Merge these fields into any existing --train-env-vars JSON; preserve its other settings.
    # Pool storage stays allocated between saves. Budgets add across ranks and do not cap total host memory.
    # Data that does not fit is copied into pageable CPU memory in the foreground.
)

# No launch change is needed if the command already includes "${CKPT_ARGS[@]}".
# Keep the existing --save, --save-interval and --load settings.
# Leave --async-ckpt-use-cpu-shm disabled, which is the default.
# If an initialization hook already exists, import and call install(args) there instead of replacing it.
# Keep --offload-train for TMS; --selective-offload is not required.
```

If the script does not use `CKPT_ARGS`, append `"${CKPT_ARGS[@]}"` to its existing `python relax/entrypoints/train.py` command.

## Limitations

The optimization above applies only to CUDA Megatron `torch_dist` saving. The table distinguishes existing framework constraints from the scope of this implementation. An unsupported configuration does not imply that the features are inherently incompatible.

| Configuration | Source | Current requirement and reason |
| --- | --- | --- |
| `--save-lora-only` with `--async-save` | Existing Relax constraint | The LoRA-only save path does not support asynchronous saving. Do not enable both. |
| `--chunked-optimizer-state-offload` (deprecated alias: `--offload-optimizer-states`) with `--async-save` | Existing constraint in the bundled Megatron | With a positive offload fraction and optimizer state included, reusable CPU buffers cannot be passed directly to the background writer. `--optimizer-state-offload-fraction 0` or `--no-save-optim` avoids this restriction; the latter omits optimizer state. |
| `--async-ckpt-use-cpu-shm` | Scope of this optimization | CPU snapshots are managed separately; the native SHM allocation and reuse path is not integrated. Leave this option disabled. |
| `--enable-msc` | Scope of this optimization | Data writes use ordinary filesystem interfaces; MSC is not integrated. Leave this option disabled. |
| `--dist-ckpt-workers` | Scope of this optimization | The implementation uses one writer and requires `1`; it does not split writes according to this option. A larger value has not been shown to necessarily corrupt a save. |
| `--async-strategy`, `--use-persistent-ckpt-worker` | Scope of this optimization | Only the NVRx writer and queue are integrated, and thread cleanup relies on the persistent queue lifecycle. Use `--async-strategy nvrx` and enable `--use-persistent-ckpt-worker` and `--async-save`. |
| `--ckpt-format` | Scope of this optimization | Only the `torch_dist` snapshot and write path is implemented. Set this option to `torch_dist`. |
| `--train-backend` | Scope of this optimization | Only CUDA Megatron is integrated. Do not use this initialization hook with `fsdp` or `fsdp_turbo`. |
| ModelOpt-converted models | Compatibility guard in this optimization | Their additional synchronous save flow has not been integrated with this optimization's collective and commit ordering. These models are rejected before saving. |

Megatron here means the version bundled with the Relax image, including patches. When using the example hook directly, static requirements are checked during argument validation. A custom hook calling `install(args)` is still checked at installation. ModelOpt conversion is detected from the actual model before saving.

Tasks that need MSC should remove this optimization hook and use the native checkpoint path supported by their image.

- `--offload-train`, `--optimizer-cpu-offload`, `--custom-megatron-before-train-step-hook-path` and `--reset-optimizer-states` **remain supported**: the required CPU snapshot completes before background writing. When the Actor stays on GPU without these settings, eligible Adam state copies can overlap the next forward/backward pass.
- A returned save call does not mean the checkpoint is recoverable; framework commit must complete first. Resume with `--load` pointing to a committed checkpoint. These settings do not make `--save-hf` exports asynchronous.

## 35B reference results

Measurements use an earlier implementation of the same approach: BF16 Qwen3.5-35B-A3B on one node with eight H20-3e GPUs, saving full weights and Adam state to a shared mounted filesystem. Values are **steady-state save averages in seconds**, using saves two and three. Timing starts when saving is triggered and ends when all training ranks return. It includes previous-checkpoint finalization and excludes first-save warmup and any copy wait after returning, before an update. It is not disk-write duration or overall training speedup.

| Scenario | Synchronous | Native Megatron async | Optimized |
| --- | ---: | ---: | ---: |
| Colocate, Actor stays on GPU, TP4 / EP8 / PP1 / CP1 | 272.69 | 47.05 | 6.75 |
| Fully Async, 6 Actor GPUs (TP1 / EP1 / PP6 / CP1) + 2 Rollout GPUs | 264.40 | 20.04 | 8.01 |
| CPT, 8 GPUs, TP4 / EP8 / PP1 / CP1 | 288.98 | 24.21 | 8.08 |

::: info Note
A separate TMS offload check used TMS 0.0.10 / NVRx 0.6.0, independently of the table above. This optimization saved and committed checkpoints in that environment; native Megatron async saving encountered CUDA IPC errors with NVRx persistent workers and CPU SHM disabled. The native worker shares GPU tensors with a child process through CUDA IPC; the failure occurred while exporting the memory handle. This optimization writes CPU snapshots from a thread in the training process, avoiding that IPC path.
:::

The experiments used a pool budget / prewarm of 60 / 60 GiB per rank (84 / 76 GiB for Fully Async), prewarming 480 GiB per node (456 GiB for Fully Async). These are not performance guarantees for the 8 / 0 GiB example above. Size buffers for host capacity, and verify saving, restore and continued training after changing model, precision or parallel layout.
