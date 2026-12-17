# TransferQueue source pin

The [pinned TransferQueue revision](https://github.com/redai-studio/TransferQueue/commit/806f2167578cc4572df631bcc77a1c3b50bfc9d9) includes the sampler, lifecycle, replay and readiness changes used by Relax. CUDA, ROCm and NPU images install this Git commit directly with pip. Rebuild the training image when upgrading from an older wheel.

## Required behavior

- Allow a sampler to replace equal-count KK with an optional `partition_fn` before the existing assignment transform. The callback takes group token counts and DP size and returns one nonempty list of group offsets per rank. The sampler validates full coverage before expanding the groups and caching the assignment. SFT LPT needs this hook. Rebuild the training image when upgrading from the assignment-transform-only wheel.
- Reuse one logical insert ID across client socket retries, returning the original indices after a lost reply. Reusing an ID with different arguments is rejected.
- Reuse the replay write ticket and its ACK state when a retried KV create names the same live batch in the same order. Reject overlapping writes before allocating new rows. Reclaimed rows require a fresh ticket.
- Forward replay write tickets through both SimpleStorage and MooncakeStore. If an ACK is lost, query the ticket before retrying the readiness notification. The payload is written only once.
- Preserve completed tasks' drain status after partition cleanup, including across checkpoints. Unknown/future partitions and unfinished tasks stay incomplete.
- Return empty metadata immediately for empty token-budget polling requests, so the Controller request thread can acknowledge production notifications. Non-polling callers retain their bounded wait.
- Scan readiness only over partition member rows and requested fields, preserving global-index order without copying sparse global-ID holes. Missing consumption entries remain unconsumed. Preallocated rows without production storage remain pending. Neither case pads the global-ID range.
- Evaluate force-fetch readiness in bounded row batches with vectorized Torch reductions, preserving requested-index order and existing field/boundary behavior.
- Maintain nested-field shape counts incrementally. Clearing a few replay bodies no longer scans every surviving body's shape. Overwrites, nested-to-regular conversion, empty-field reset and independent snapshots retain their semantics. Legacy checkpoints rebuild the derived counts once on first use.

## Long-running controllers

There is no lifetime insert or partition-creation quota. Cleared insert requests retain only their IDs with `None` tombstones. Their metadata and signatures are released. A late retry remains rejected even after a same-name partition is recreated. Completed-task sets are retained per cleared partition and reset on recreation. Both histories are checkpointed, and older checkpoints remain readable.

History is owned by the Controller and released when it exits. It grows with the number of distinct logical inserts and cleared partitions. It is not silently evicted because that would let an arbitrarily late retry allocate again. CPU validation measured approximately 98 MiB per million retired 32-character IDs and 282 MiB per million retired partitions with one completed task on CPython 3.12. Allocator overhead and active metadata can increase memory usage.

Consumers must back off between empty polls. TransferQueue preserves the production notification ACK contract and does not retry an ambiguous data write.

## Installation and upgrades

Use the same Git requirement as the training images in an environment with the runtime dependencies installed.

```bash
python -m pip install --no-cache-dir --no-deps --force-reinstall "transferqueue @ git+https://github.com/redai-studio/TransferQueue.git@806f2167578cc4572df631bcc77a1c3b50bfc9d9"
```

Update the full commit in the CUDA, ROCm and NPU Dockerfiles and the Harbor overlay together. The package version alone can refer to multiple commits. Harbor checks the resolved Git commit in pip's `direct_url.json` before installation.
