# Hot-Tuning

A faster kernel in isolation may save little time in a training step once communication, recomputation and batch packing are included. Relax lets you measure the original operator, try a candidate and switch back, all in the same Megatron supervised fine-tuning (SFT) job. During reinforcement learning, you can also try a different SGLang replica layout on the same inference GPUs and measure both the cost of the switch and the performance of the new layout.

## Choose the job mode

When enabling Hot-Tuning, set `hot_tune.mode` in the top-level YAML passed to `--custom-config-path`. Missing or invalid modes prevent startup. The mode is fixed for the job. Both modes reject `--use-fault-tolerance` and `--use-health-check` to prevent automatic restarts.

- Use `runtime` for training. Only `rollout.request_concurrency` can change at the existing weight synchronization boundary. Each replica's concurrency must be a positive integer at or below its launch value. Changes without a guarantee of correct, uninterrupted training are rejected before queuing with HTTP 409 and `detail.code` set to `RUNTIME_GUARANTEE_UNAVAILABLE`.
- Use `benchmark` to measure MFU or other performance metrics. The operator, topology, and role restart experiments below require this mode. Results and checkpoints may be incorrect. Start training from scratch with the selected settings.

## Three residency tiers

Residency describes which parts of a running job stay in place during an update. The same online API handles all three tiers. The scope of the change determines its tier.

| Tier | What you can change | What stays in place |
| --- | --- | --- |
| **Tier 1 · Online settings** | Adjust the per-GPU token budget for SFT packing, rollout request concurrency, or the number of samples to refill in a new Hybrid rollout window. | The processes, weights and operators stay in place. The new setting changes how subsequent batches are packed or requests are dispatched. |
| **Tier 2 · Operator hot-swap at fixed topology** | Replace cross-entropy or Gated DeltaNet (GDN) at an exposed call site, or try SwiGLU fusion. | The training processes, model weights and optimizer stay resident. The change is local to an operator. Some candidates require compilation, warmup or local CUDA Graph capture. Rolling back restores the operator and preserves completed optimizer updates. |
| **Tier 3 · Parallel layouts and replica reconfiguration** | Change tensor (TP), context (CP) or expert parallelism (EP) in training. On the inference side, change SGLang TP or an engine setting that requires replica replacement. | The job and its GPUs stay allocated. Training can reuse workers or switch entire groups. The examples compare layouts from fixed initial weights. Rollout drains and replaces replicas as needed, then synchronizes weights before returning them to service. |

Two changes to numeric settings illustrate the distinction. Adjusting `rollout.request_concurrency` updates the client's dispatch budget in place (Tier 1). Changing `chunked_prefill_size` rebuilds inference replicas even at the same TP width (Tier 3). Resident CP and EP switches also fall under Tier 3 because they change the training layout while reusing processes.

Job startup determines which changes are available. Enable SFT updates with the `sft_updates` training configuration. For rollout, use `hot_tune: {mode: runtime, directory: ./updates, rollout: {}}` in the same YAML. The rollout control directory is `./updates/rollout` relative to this file. For SFT, `GET /actor/sft/call-sites` lists the registered operator call sites and their calling conventions (ABIs). For rollout, check `targets` in `GET /rollout/updates`. The four-GPU TP example requires [Fully Async](./fully-async-training.md) or [Hybrid](./hybrid-training.md) Megatron training and a fixed allocation of four consecutively numbered SGLang GPUs on one node.

## How does SFT decide whether to keep a candidate?

For a cross-entropy trial, first collect at least three comparable baseline steps with the original implementation. Place the reviewed candidate source in the job's trusted artifact directory. Register its call site, ABI and SHA-256 digest, then submit a plan using the returned artifact ID. The training workers execute this Python source, so only trusted publishers should have write access to the directory. Registration leaves the original operator in place. Once you apply a supported plan, the ranks switch implementations at a training-step boundary.

Choose the acceptance rule to match your goal. You can measure the candidate without requiring a speedup, set a minimum throughput gain, or require a minimum reduction in peak memory while limiting the throughput drop. All three options check loss and gradient norm. Warmup steps are excluded from timing. Training throughput is the total number of tokens in the measurement window divided by the total training time in that window. A passing trial returns `verified` and leaves the candidate active. The cross-entropy example client then requests a rollback so you can measure the original implementation again. If loss or gradient norm falls outside the bounds before an optimizer update, the session restores the prior operator and random number generator states, then reruns the current batch. If the candidate misses the performance threshold at the end of the window, the session restores the operator. **Completed optimizer updates remain in effect.**

To use a selected operator in a new job, keep its source, digest and call site. Collect a baseline with the native operator in the new job, register the same source there and apply it through the online API. Artifact registrations, plans and receipts belong to the job that created them. A startup setting cannot activate this candidate for the first training step.

Two OpenSearch-VL experiments on eight H20 GPUs illustrate these decisions. The first reproduced a gain in a second run. The second shows when it was worth keeping the previous implementation.

| Trial | Measurements | Interpretation |
| --- | --- | --- |
| Change how GDN exchanges tokens in Qwen3.5-35B-A3B at TP2, CP2 | End-to-end throughput rose from 17,270 to 18,399 tokens/s (+6.54%). An independent repeat went from 19,104 to 20,568 tokens/s (+7.66%). | Each run alternated the original and candidate implementations in the same job. The windows used successive batches with different token counts, so the gains apply to those windows. |
| Try compiled linear cross-entropy in Qwen3.5-9B, then add CUDA Graph | Against the native implementation, compilation raised full-step throughput from 14,108 to 14,618 tokens/s and mean training model FLOPs utilization (MFU) from 67.05% to 69.49%. CUDA Graph added another 0.37%. | The second trial used the compiled implementation as its baseline. The additional gain fell below the threshold, so the job switched back to the compiled version. |

Training **layout** trials handle state differently. A whole-group switch starts or reuses the target training group. In the examples, both whole-group switches and in-process changes to context parallelism (CP) or expert parallelism (EP) compare layouts from fixed initial weights. To continue from an existing point in training, resume from a training checkpoint.

## How long does a rollout layout switch take?

In a Fully Async Qwen3-4B run on DAPO Math, four of the eight GPUs trained the model and four served inference. The pool started with four single-GPU replicas (TP1) and switched to two replicas with two GPUs each (TP2). The inference GPU budget stayed the same.

After a switch request, Relax waits for weight synchronization. In this example it then drains and replaces the old replicas in batches. The switch completes after the new replicas receive the expected weights, pass a generation probe and rejoin routing. The server measured **170.8 seconds** from accepting the TP2 switch to issuing the `applied` receipt. The rollback to TP1 took **123.8 seconds** on the same basis. Both measurements include the wait for synchronization and the time to return replicas to service. To compare generation speeds, measure comparable request workloads once each layout is stable. Changing only the request concurrency limit does not require replacing replicas.

Synchronous Megatron jobs can also [move replicas between colocated Rollout and GenRM pools](https://github.com/redai-studio/Relax/blob/main/examples/hot_tune/rollout-updates/colocate.md). When only the replica counts change, new replicas can warm up during sampling and join at the next weight sync.

## Hot-Tuning and role restarts {#role-lifecycle}

If the operator or setting you want to change appears in `targets`, submit that target directly. To edit the Megatron training loop or SGLang engine source, use `role.lifecycle` to stop and rebuild the role in the same job. SFT operator call sites require the corresponding SFT executor. A GRPO job that supports Actor restarts may have no SFT call sites.

Check the [role restart requirements](./inference-recovery.md#role-restart). Set a private shared directory dedicated to this launch and a cluster-unique maintenance ID in the training YAML.

```yaml
hot_tune:
  mode: benchmark
  directory: ./hot-tune
  maintenance_id: grpo-dev-01
```

To also enable rollout updates, add `rollout: {}` under `hot_tune`. Wait for each operation to finish before submitting another change.

The job's `/hot-tune` endpoint stays available while a role is stopped. Use the `token` field in `./hot-tune/http-token.json` for Bearer authentication. Query `GET /hot-tune/roles`, then `GET /hot-tune/roles/{role}`. Only roles that list `role.lifecycle` in `targets` support a full restart.

1. For Actor, let `U=/hot-tune/roles/actor/updates`. Send `role.lifecycle` with candidate `{"action":"stop"}` and the current `active_revision` as `expected_revision` to `POST U/plan`. Once the plan is `planned`, send its ID and the same revision to `POST U`.
2. Poll `GET U/{id}` with the apply ID. Wait for `stopped` before editing the source. Save the **stop apply ID** as `stop_id`.
3. Read the new revision and repeat plan, apply and status with `{"action":"start","stop_id":"<stop-apply-id>"}`. Check for `running` and a new `generation`. A successful stop and a successful start each advance the revision once. Lifecycle operations do not support `rollback`.

For Rollout, replace `actor` with `rollout` in the path. New engines restore replayable settings such as the active TP layout. Roll back any active GDN operator replacement before stopping Rollout. After restarting, check the layout and revision. For an update that still supports rollback, use the original apply ID and the current revision. See the [HTTP request examples](https://github.com/redai-studio/Relax/blob/main/examples/hot_tune/http-api.md).

## Online update architecture

Tiers describe the impact on the job. In an SFT plan receipt, `plan.level` is an implementation level assigned by the executor. A resident CP switch reports `level: 1` and changes the parallel layout, making it a Tier 3 update.

The unified API and the original endpoints share the same executors, revisions and receipts. Existing clients can continue to submit SFT changes to `/actor/sft/updates` and rollout changes to `/rollout/updates`. For in-process changes, `SFTUpdateSession` applies the operator or setting at a training-step boundary. The Actor's `SFTTopologySwitch` handles changes to the entire training group. Both use the same job state. Rollout has its own endpoint, directory and revision counter.

```mermaid
flowchart TB
    C["User or tuning client"]
    C --> A["Actor · SFTControl<br/>/actor/sft/updates"]
    C --> R["Rollout · UpdateControl<br/>/rollout/updates"]
    A --> S[("SFT job directory<br/>Requests, revisions, receipts")]
    R --> D[("Rollout job directory<br/>Requests, revisions, receipts")]
    S -->|In-process update| W["SFTUpdateSession<br/>Rank 0 broadcasts before the step"]
    S -->|Tier 3 group topology| T["Actor · SFTTopologySwitch<br/>Start or reuse the target group"]
    W --> V["Tier 1 packing · Tier 2 operator<br/>Tier 3 resident CP / EP<br/>Verify on real training steps"]
    T --> G["Take an optimizer step<br/>Check training metrics"]
    D --> M["RolloutManager<br/>Drives RolloutUpdateSession"]
    M -->|Tier 3 TP switch| P["Replace replicas at weight sync<br/>Check weights, generation and routing"]
```

For both SFT and rollout, a successful submission acknowledges the request. Use its ID to read the receipt. The `expected_revision` field ties the plan to a specific job revision so a stale change cannot be applied after another update. For in-process SFT changes, check `plan.supported` even when the plan receipt says `planned`. An operator trial marked `verified` passed the checks you specified. A rollout update marked `applied` completed the requested change. Neither status alone establishes a throughput gain.

## Custom Python candidates in a dedicated SFT job

Enable this factory explicitly in the job YAML. Candidates run with training process privileges. Review code before publishing it. The training user must own the directory and files, with no group or other write access. Relative paths resolve from the YAML directory.

```yaml
trusted_candidate_dir: candidates
hot_tune:
  mode: benchmark
sft_updates:
  directory: updates
  target_factory: relax.hot_tune.sft.candidate.register
  capture_model_inputs: true
```

Compute `hashlib.blake2b(source, digest_size=20).hexdigest()` over the source bytes. Publish up to 1 MiB at `candidates/<digest>.py` on all ranks. Use the plan/apply API with target `sft.candidate` and the digest as the candidate. Planning parses the source without executing it. Apply checks the bytes again.

Define `prepare(args, model)` returning `relax.hot_tune.sft.protocol.PreparedUpdate`. Leave the model untouched until commit. Supply rollback and preferably a `verify_rollback` callback that confirms restoration. Each rank must report `executed=True` and a positive integer `calls` from `witness()` or the session rolls back. Check `execution_ranks` for the PID, digest and calls, and `seconds` for boundary wait, cutover and first verification. Assess correctness and performance separately. Rollback retains completed optimizer updates.

For a separate cold run, keep `trusted_candidate_dir`, omit `sft_updates`, set top-level `initial_candidate` to the same digest and use `--custom-megatron-before-train-step-hook-path relax.hot_tune.sft.candidate.before_step`. Installation happens on the first local step even on resume. Run at least two steps to check and log execution at the next boundary.

To compare inputs, send `{"step": 12, "digest_only": true}` to `POST /sft/captures` for a future step with capture enabled. Compare `model_inputs` and `loss_inputs` in `artifact.blake2b_160` by rank and microbatch. This mode stores no raw tensors and excludes weights, optimizer state and RNG state. Exclude capture steps from performance measurements because they copy tensors to CPU.

## Where to start

- [Run the SFT cross-entropy example](https://github.com/redai-studio/Relax/tree/main/examples/hot_tune/sft-operator-updates) to compare the original operator, the candidate and the original again. In the same directory, `configuration.md` covers other call sites and layouts, and `results.md` lists the measurement windows, throughput and MFU.
- [Run the rollout TP example](https://github.com/redai-studio/Relax/tree/main/examples/hot_tune/rollout-updates) to switch from TP1 to TP2 and back. Use one terminal for training and another for the client. Check the layout, revision and elapsed time in each receipt.
- [Browse the examples and HTTP reference](https://github.com/redai-studio/Relax/tree/main/examples/hot_tune) when writing your own client. The directory's `http-api.md` describes authentication, candidate fields and receipt states.
