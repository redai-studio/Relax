# Hot-Tuning

A faster kernel in isolation may save little time in a training step once communication, recomputation and batch packing are included. Relax lets you measure the original operator, try a candidate and switch back, all in the same Megatron supervised fine-tuning (SFT) job. During reinforcement learning, you can also try a different SGLang replica layout on the same inference GPUs and measure both the cost of the switch and the performance of the new layout.

## Three residency tiers

Residency describes which parts of a running job stay in place during an update. The same online API handles all three tiers. The scope of the change determines its tier.

| Tier | What you can change | What stays in place |
| --- | --- | --- |
| **Tier 1 · Online settings** | Adjust the per-GPU token budget for SFT packing, rollout request concurrency, or the number of samples to refill in a new Hybrid rollout window. | The processes, weights and operators stay in place. The new setting changes how subsequent batches are packed or requests are dispatched. |
| **Tier 2 · Operator hot-swap at fixed topology** | Replace cross-entropy or Gated DeltaNet (GDN) at an exposed call site, or try SwiGLU fusion. | The training processes, model weights and optimizer stay resident. The change is local to an operator. Some candidates require compilation, warmup or local CUDA Graph capture. Rolling back restores the operator and preserves completed optimizer updates. |
| **Tier 3 · Parallel layouts and replica reconfiguration** | Change tensor (TP), context (CP) or expert parallelism (EP) in training. On the inference side, change SGLang TP or an engine setting that requires replica replacement. | The job and its GPUs stay allocated. Training can reuse workers or switch entire groups. The examples compare layouts from fixed initial weights. Rollout drains and replaces replicas as needed, then synchronizes weights before returning them to service. |

Two changes to numeric settings illustrate the distinction. Adjusting `rollout.request_concurrency` updates the client's dispatch budget in place (Tier 1). Changing `chunked_prefill_size` rebuilds inference replicas even at the same TP width (Tier 3). Resident CP and EP switches also fall under Tier 3 because they change the training layout while reusing processes.

Job startup determines which changes are available. Enable SFT updates with the `sft_updates` training configuration. For rollout, set `RELAX_ROLLOUT_UPDATE_DIR` to the absolute path of a control directory dedicated to the job. For SFT, `GET /actor/sft/call-sites` lists the registered operator call sites and their calling conventions (ABIs). For rollout, check `targets` in `GET /rollout/updates`. The four-GPU TP example requires [Fully Async](./fully-async-training.md) or [Hybrid](./hybrid-training.md) Megatron training and a fixed allocation of four consecutively numbered SGLang GPUs on one node.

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

Synchronous Megatron jobs can also [move replicas between colocated Rollout and GenRM pools](../../../examples/hot_tune/rollout-updates/colocate.md). When only the replica counts change, new replicas can warm up during sampling and join at the next weight sync.

## Online update architecture

Tiers describe the impact on the job. In an SFT plan receipt, `plan.level` is an implementation level assigned by the executor. A resident CP switch reports `level: 1` and changes the parallel layout, making it a Tier 3 update.

Online SFT changes are submitted to the Actor endpoint at `/actor/sft/updates`. For in-process changes, `SFTUpdateSession` applies the operator or setting at a training-step boundary. The Actor's `SFTTopologySwitch` handles changes to the entire training group. Both use the same job state. Rollout has its own endpoint, directory and revision counter.

```mermaid
flowchart TB
    C["User or RedRSI-RL client"]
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

## Tuning with RedRSI-RL

RedRSI-RL agents can propose candidates, arrange evaluations and use the workload's objective to choose the next experiment. For the GDN exchange example, RedRSI-RL can register a candidate that implements the call site's ABI, submit a plan to the running SFT job and read the trial receipt. Relax loads the candidate on the training ranks, measures it on real batches and returns the result. RedRSI-RL can use that evidence to shortlist candidates, then run its own evaluation before deciding whether to keep the code change. The manual examples use the same API.

## Where to start

- [Run the SFT cross-entropy example](https://github.com/redai-studio/Relax/tree/feat/rsi-hot-tuning/examples/hot_tune/sft-operator-updates) to compare the original operator, the candidate and the original again. In the same directory, `configuration.md` covers other call sites and layouts, and `results.md` lists the measurement windows, throughput and MFU.
- [Run the rollout TP example](https://github.com/redai-studio/Relax/tree/feat/rsi-hot-tuning/examples/hot_tune/rollout-updates) to switch from TP1 to TP2 and back. Use one terminal for training and another for the client. Check the layout, revision and elapsed time in each receipt.
- [Browse the examples and HTTP reference](https://github.com/redai-studio/Relax/tree/feat/rsi-hot-tuning/examples/hot_tune) when writing your own client. The directory's `http-api.md` describes authentication, candidate fields and receipt states.
