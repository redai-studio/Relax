# Replay Manager

Replay Manager delivers three kinds of rollout data to Megatron: MoE expert routes (`moe`, R3), frozen visual embeddings (`mm_embedding`) and vocabulary sampling support (`sampling`, Sampling Replay). The diagram follows online **reference delivery** from one generation request to the training microbatch that consumes it. For offline reproduction of a training step, see [Trajectory Replay](./trajectory-replay.md).

## Architecture and ownership

```mermaid
flowchart TB
    S["SGLang capture<br/>MoE routes · visual embeddings · sampling support"]
    P["SGLangProducer<br/>publish immutable bodies, then return references"]
    S --> P
    P -->|references| N["Native rollout<br/>one request may return several rows"]
    S -->|kept vocabulary IDs per token| N
    P -->|references| A["Agentic Session<br/>accepted token spans and selected branches"]
    N --> W["Shared sample write<br/>put_rollout_batch / ReplayRegion.put"]
    A -->|selected exports and image leases| W
    W -->|attach / commit| I["ReplayInventory<br/>publisher, partition and reader holds"]
    I -->|collect released bodies| B
    C -->|acquire / release reader| I
    D["Training schedule<br/>colocated · hybrid · fully async"] -->|binding time and model chunk| C
    subgraph TQ["TransferQueue"]
        B["Replay body storage"]
        Q["Training partition<br/>sample fields and rollout_replay_refs"]
    end
    P -->|body blocks| B
    W -->|sampling CSR chunks| B
    W -->|attach to partition, then enqueue| Q
    Q -->|sample references| C["MegatronConsumer"]
    B -->|leased reads| C
    C --> R["Local MoE layers<br/>route rows in microbatch token order"]
    C --> M["Input pipeline stage<br/>frozen visual outputs"]
    C --> V["Actor output stage<br/>score tokens on recorded support"]
    K["ReplayKind registration<br/>QSA / DSA indexer · unimplemented"]
    K -. future capture adapter .-> P
    K -. future model binding .-> C
```

SGLang captures expert IDs by token and layer, and captures visual embeddings after the vision merger. The producer publishes a reference once the body writes finish. A training sample carries its normal training fields and a compact replay manifest in `rollout_replay_refs`. Replay Manager tracks publisher ownership, partition holds and active readers so that retiring a training partition can reclaim bodies after the last holder releases them. Global recovery starts a new replay run.

**Sample selection.** Native rollout can export several training rows from a custom R3 generator. Rows from one request keep its sample index, and dropping one row releases only its share of a route. Default GRPO counts each request once and assigns its normalized reward to every row of that request. If those rows have different rewards, supply a `--custom-reward-post-process-path` to define how to process them. In Agentic rollout the Session determines which tokens were accepted and which branches enter training. Across turns or resumed requests it preserves the route spans for the accepted prefix. The manager transfers the selected route records and the lease for each selected image occurrence to the exported group. Rejected branches release their holdings.

**Queue handoff.** Both rollout paths use `put_rollout_batch`. Replay Manager attaches the selected bodies to the training partition before sending the samples. A failure known to precede dispatch releases the unsent holds. Once dispatch begins, a missing acknowledgement leaves the bodies available because a trainer may already see the samples. Acknowledged writes complete the handoff to the partition.

**Training schedule.** `MegatronConsumer` selects the queue fields and resolves the references. For R3, it maps the packed microbatch tokens to recorded rows for each local MoE layer. For MM, the input pipeline stage reads the frozen outputs and shares them within its tensor-parallel group.

| Schedule | When the consumer binds replay |
| --- | --- |
| Colocated | Prepare the routes and visual inputs before training from the collected batch. |
| Hybrid | Prepare R3 for the scheduled microbatches. After merging sub-batches, rebind the visual inputs to the merged batch. |
| Fully async | When the schedule fetches the actual microbatch, bind the routes for the current model chunk and the visual inputs where needed. MM has the PP restrictions below. |

### Sampling support delivery

With `--use-rollout-sampling-replay`, native rollout records one CSR row per response token: `offsets` (`int64`, response length + 1) index the flattened vocabulary `ids` (`int32`). Before queueing a completed sample, the producer writes the offsets followed by the IDs to `ReplayRegion` in chunks of up to 1 MiB (262,144 int32 words). The queue row carries `rollout_replay_refs["sampling"]`; it can carry a `moe` reference in the same manifest.

The Actor resolves the references after dynamic batching determines the microbatch order. It batch-reads whole chunks for the distinct references and rebuilds the CPU CSR tensors in sample order, including on the CPU prepack path. The Critic does not request sampling references. The training partition and reader leases govern when the bodies can be reclaimed.

Sampling Replay and R3 share the default delivery policy. With `RELAX_REPLAY_REFERENCES` unset, supported online Megatron recipes use references (colocated, hybrid or fully async, with packed THD, static CP and no combined 1F1B MoE overlap). For standard internal SGLang rollout with Sampling Replay, automatic reference selection also requires SGLang PP=1. Set `RELAX_REPLAY_REFERENCES=0` to fall back to inline delivery. The queue then carries `rollout_sampling_mask_ids` and `rollout_sampling_mask_offsets`. See [Sampling Replay](../examples/algorithms.md#sampling-replay) for the sampling settings.

### How reference R3 differs from the original path

1. **What travels with the sample.** The original SGLang rollout decoded the full route array into `Sample.rollout_routed_experts` and sent that field through the training queue. Reference R3 stores the immutable body separately. Multiple selected rows can refer to the same record, and each rank can read the rows for its own layers and token layout.
2. **Who decides when to replay and release.** The original Megatron Actor reshaped the queued arrays and filled router replay state itself. The training schedule now chooses the binding point, while Replay Manager owns the readers and the lifetime of the underlying records. This also gives Agentic branch selection and uncertain queue writes explicit ownership rules. The full-tensor R3 delivery path remains available in compatible configurations.

### Engine publication with P/D and attention DP

Managed P/D engines publish R3 bodies directly to replay storage in reference mode. `routed_experts` in HTTP carries a versioned `replay_pd` manifest with at most three records; the router merges metadata without decoding, concatenating or re-encoding route arrays. P owns prompt rows and D owns only subsequent generated rows. The final prompt row is a separate P record so a zero-token completion can omit and reclaim it. One-token completions need no D body. `routed_experts_start_len` remains an absolute token offset, including resumed Agentic requests.

Scheduler subprocesses use an authenticated metadata connection to the existing replay registry; they do not initialize independent Ray drivers. The registry handles socket and Ray requests on the same event loop, preserving ownership and cancellation ordering. Each scheduler shares one lazy connection across its publication threads; bodies continue to go directly through TQ. Lost replies are not automatically retried by this transport.

Each attention-DP replica publishes on its response rank (`attn_tp_rank=0`, `attn_cp_rank=0`, `pp_rank=0`), including replicas whose global TP rank is nonzero. P and D can have different selected DP ranks. Capture collectives still execute on all participating ranks. Publication requires PP1; MM embedding replay remains unsupported with P/D.

Both engines bind every record to the same unique wire RID. The receiver checks phase, row coverage, run/owner, record membership in that attempt and token digests before accepting the spans. Cancellation closes the attempt, reclaims delivered and unused records, and fences late seals. Scheduler aborts also drain writers in P bootstrap/inflight and D preallocation/transfer/retracted queues. Accepted references retain the existing Session, selected-output, training-partition and reader ownership rules.

Deploy a router wheel whose `_relax_build.json` declares `pd_replay_manifest_v1`; older wheels with the same version number are insufficient. The managed router checks this capability before startup. See the [router build guide](../../../docker/patch/sglang-router/README.md). External/unpatched engines and explicit full delivery retain the native array path.

### Extension point for QSA and DSA indexer replay

The dotted edges show where a future indexer would capture its decisions and bind them to the consuming model. Register a `ReplayKind` with `ReplayManager.register_kind` before installing engine hooks. The definition names the replay field, producer and consumer adapters, and optional engine patch hooks. An indexer implementation must supply its capture format, token/layout validation and model-specific read and binding logic. **QSA and DSA indexer reference replay are unimplemented in this PR.** The separate draft explores the Qwen3.8 QSA and Keye DSA layouts. [Draft PR #730](https://github.com/redai-studio/Relax/pull/730)

## Enable R3 and MM replay

Add these flags to an online Megatron recipe:

```bash
--use-rollout-routing-replay
--use-routing-replay
--optimize-routing-replay
--use-rollout-mm-embedding-replay
--freeze-vision-model
--freeze-vision-projection
```

The first three flags control rollout route capture, training replay, and routing optimizations. Supported online R3 recipes default to references. When rollout dumps are enabled, the producer copies MoE routes before sending the batch to training so the dump remains readable after partition cleanup. MM embedding references are local to the run. Baselines remove the four replay flags while keeping the vision encoder and projection frozen.

MM supports Qwen3.5 MoE and multimodal Qwen3.8 checkpoints with visual widths of 2048 and 2560 respectively, spatial merge size 2, and no DeepStack. It requires BF16, packed THD, CP1, and frozen vision encoder and merger/projection. Colocated, hybrid, and fully async modes support built-in SGLang and Agentic rollout. Asynchronous MM requires PP1 without interleaving; fully async additionally requires dynamic token batching and inline actor log-probabilities, without a separate reference policy. MM does not support Critic, partial rollout, MTP, speculative decoding, hierarchical cache, custom generation, Slime router, or OPD.

Capture occurs after the visual merger. Training loads BF16 outputs on the input PP stage and broadcasts within the TP group, without quantization. Reference R3 requires static CP and excludes combined 1F1B MoE overlap. Use an image with matching SGLang and Megatron patches; these experiments used SGLang 0.5.21.

## Split-branch experiment record (2026-11-22)

Model: **Qwen3.5-35B-A3B**. Each experiment uses **8 × 280G Blackwell GPUs on one node**. Replay is **R3+MM reference**, without QSA/DSA. Each run has 10 steps and saves no model checkpoint. Values below are arithmetic means over steps 1–9, excluding step 0. Rewards are omitted.

| Task / mode | Baseline s/step | Replay s/step | Time change | Mismatch KL: baseline → replay | Status |
| --- | ---: | ---: | ---: | --- | --- |
| DeepEyes fully async, TQ fixed | 70.98 | 62.72 | −11.6%* | 0.003724 → 0.000825 | Both completed 10 steps |
| DeepEyes hybrid | 69.61 | 68.55 | −1.5% | 0.004220 → 0.001261 | Both completed 10 steps |
| DeepEyes colocated | 124.03 | 121.57 | −2.0%† | 0.003942 → 0.000634 | Replay completed 10 steps |
| OpenR1MM colocated | 129.71 | 119.80 | −7.6% | 0.001488 → 0.000296 | Both completed 10 steps |

\* Fully async is a diagnostic comparison across two machines, each using eight GPUs independently, with an additional sealer change. Its timing difference cannot be attributed entirely to replay. The current-branch confirmation without that change or profiling also completed 10 steps: **59.09 s/step, mismatch KL 0.001119**. It is recorded separately rather than mixed into this pair.

† DeepEyes colocated uses a historical baseline. Hybrid OFF/ON ran on the same machine. Trajectory lengths and token counts vary during these short runs.

### Key configuration

| Setting | DeepEyes fully async / hybrid | DeepEyes / OpenR1MM colocated |
| --- | --- | --- |
| GPU allocation | Actor 4 + Rollout 4, separate GPUs | Actor and Rollout time-share 8 GPUs |
| Training TP / PP / CP / EP / ETP | 2 / 1 / 1 / 4 / 1 | 2 / 1 / 1 / 8 / 1 |
| Sequence parallel | Enabled | Enabled |
| Rollout engines | 2 engines, TP2 each | 4 engines, TP2 each |
| Staleness | 2 | 0 |
| Prompt batch × samples per prompt | 16 × 8 | 16 × 8 |
| Global batch size | 128 | 128 |
| Micro batch / dynamic token budget | micro-batch-size=1; dynamic batching, max-tokens-per-gpu=16384 | Same |
| Prompt / response / context limits | 4096 / 2048 / 16384 tokens | Same |
| SGLang context / max running / max total tokens | 16384 / 32 / 131072 per engine | Same |
| SGLang static memory fraction | 0.75 | 0.75 |
| Precision / attention | BF16 / Flash | BF16 / Flash |
| Vision model / projection | Both frozen | Both frozen |
| Optimizer | Adam, lr=1e-6; CPU offload, D2H/H2D overlap, precision-aware optimizer enabled | Same |
| Algorithm | GRPO + TIS, mismatch metrics enabled | Same |

DeepEyes uses agentic concurrency 8 and timeout 1200 seconds, with a separate CPU Qwen2.5-1.5B-Instruct judge on each node. OpenR1MM uses the built-in `openr1mm` reward path without agentic rollout. Communication uses Socket + IPv4 with IB, network plugins, and NVLS disabled; all experiments are single-node.

For a runnable colocated R3 example, see the [OpenR1MM training script](../../../scripts/training/multimodal/run-qwen35-35B-A3B-8xgpu-openr1mm-r3.sh).

## DAPO-Math 50k long-response stress test (2026-11-23)

This stress test compared R3 storage and training time for long responses. Every sample generated exactly 50,000 tokens. All three runs used the same model, dataset and parallel configuration, with MM replay disabled. Each run completed one optimizer step.

| Parameter | Configuration |
| --- | --- |
| Model / dataset | Qwen3.5-35B-A3B / DAPO-Math-17k |
| Hardware / mode | 2 nodes, 16 Blackwell GPUs, colocated Actor and rollout |
| Training TP / PP / CP / EP / ETP | 2 / 1 / 2 / 8 / 1 |
| Rollout | 8 TP2 engines, at most 16 requests per engine |
| Prompts × samples per prompt / GBS | 32 × 16 / 512 |
| Micro-batch / dynamic token budget per GPU | 1 / 65,536 |
| Response length / context limit | 50,000 / 65,536 tokens |
| MTP | NEXTN, draft steps=2, draft tokens=3, top-k=1 |
| Precision / optimizer | BF16 / Adam, lr=1e-6, CPU offload |
| Total output per run | 25,600,000 tokens |

| Configuration | End-to-end s | Training s | End-to-end change vs baseline | Mismatch KL | R3 foreground wait s | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| R3 disabled | 1382 | 501.16 | — | 0.000701 | — | Completed |
| R3 uint8 | 1595 | 674.42 | +15.4% | 0.000491 | 117.76 | Completed |
| R3 uint8 + CPU cache reclamation and progressive prefetch | 1445 | 522.06 | +4.6% | 0.000494 | 0.048 | Completed |

End-to-end time runs from rollout start through training data cleanup for that step, including checkpoint saving and final weight synchronization. Training time is `perf/train_time`, and R3 foreground wait is `perf/replay_consumer_wait_time`. Using the values in the table, the optimized R3 run took 4.2% longer to train than the replay-disabled run and had about 29.5% lower mismatch KL.

The table shows replay storage and memory for the uint8 run with CPU cache reclamation and progressive prefetch.

| Metric | Size |
| --- | ---: |
| Actual uint8 route replay size | 7.65 GiB |
| Estimated int32 size for the same routes | 30.61 GiB |
| Route capture buffer | 2.50 GiB per process |
| Peak training CPU cache | 120.53 MiB per rank |
| Peak managed budget for training cache and prefetch | 256 MiB per rank |

Storing each expert ID in one byte instead of four reduces route storage by 75% relative to int32. The 256 MiB per rank includes cached data and space reserved for prefetch.
