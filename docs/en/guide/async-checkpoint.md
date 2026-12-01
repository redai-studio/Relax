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
# Keep --offload-train for TMS; --selective-offload is not required. Tested with TMS 0.0.10 / NVRx 0.6.0.
```

If the script does not use `CKPT_ARGS`, append `"${CKPT_ARGS[@]}"` to its existing `python relax/entrypoints/train.py` command.

## Limitations

The optimization above applies only to CUDA Megatron `torch_dist` saving. Remove these conflicting settings:

| Incompatible flag or value | Restriction |
| --- | --- |
| `--async-ckpt-use-cpu-shm` | This optimization uses in-process CPU snapshots, not the SHM writer. |
| `--enable-msc` | Only the standard filesystem writer is supported. |
| `--dist-ckpt-workers` other than `1` | Only one writer per rank is supported. |
| `--async-strategy` other than `nvrx`; `--ckpt-format` other than `torch_dist` | Use the strategy and format in the example, and keep `--async-save` and `--use-persistent-ckpt-worker` enabled. |
| `--train-backend fsdp` / `--train-backend fsdp_turbo` | These backends cannot use this Megatron initialization hook. |
| `--save-lora-only` | Cannot be combined with `--async-save`. |
| `--chunked-optimizer-state-offload` (deprecated alias: `--offload-optimizer-states`) | Cannot use `--async-save` when `--optimizer-state-offload-fraction > 0` and optimizer state is saved. A fraction of `0` or `--no-save-optim` avoids this restriction; the latter omits optimizer state. |

When using the hook path from the example directly, argument validation rejects conflicting settings before launch. A custom hook calling `install(args)` is still checked at installation. ModelOpt-converted models are also unsupported; their actual model state is checked before saving.

- `--offload-train`, `--optimizer-cpu-offload`, `--custom-megatron-before-train-step-hook-path` and `--reset-optimizer-states` **remain supported**: the required CPU snapshot completes before background writing. When the Actor stays on GPU without these settings, eligible Adam state copies can overlap the next forward/backward pass.
- A returned save call does not mean the checkpoint is recoverable; framework commit must complete first. Resume with `--load` pointing to a committed checkpoint. These settings do not make `--save-hf` exports asynchronous.

## 35B reference results

Measurements use an earlier implementation of the same approach: BF16 Qwen3.5-35B-A3B on one node with eight H20-3e GPUs, saving full weights and Adam state to a shared mounted filesystem. Values are **steady-state save averages in seconds**, using saves two and three. Actor blocking includes previous-checkpoint finalization and excludes any copy wait after returning, before an update. It is not disk-write duration or overall training speedup.

| Scenario | Synchronous | Native Megatron async | Optimized |
| --- | ---: | ---: | ---: |
| Colocate, Actor stays on GPU, TP4 / EP8 / PP1 / CP1 | 272.69 | 47.05 | 6.75 |
| Fully Async, 6 Actor GPUs (TP1 / EP1 / PP6 / CP1) + 2 Rollout GPUs | 264.40 | 20.04 | 8.01 |
| CPT, 8 GPUs, TP4 / EP8 / PP1 / CP1 | 288.98 | 24.21 | 8.08 |

::: info Note
Native Megatron async saving can encounter CUDA IPC errors with TMS offload (observed with NVRx persistent workers and CPU SHM disabled). The native worker shares GPU tensors with a child process through CUDA IPC; the observed failure occurred while exporting the memory handle. This optimization writes CPU snapshots from a thread in the training process, avoiding that IPC path.
:::

The experiments used a pool budget / prewarm of 60 / 60 GiB per rank (84 / 76 GiB for Fully Async), prewarming 480 GiB per node (456 GiB for Fully Async). These are not performance guarantees for the 8 / 0 GiB example above. Size buffers for host capacity, and verify saving, restore and continued training after changing model, precision or parallel layout.
