---
title: "Relax Shared Teacher: Hot-Swapping Weights and Shared Scheduling for MOPD"
date: '2026-11-18'
pageClass: no-section-dividers
cover:
  src: /images/blog/mopd-shared-teacher/cover.webp
  alt: "Relax Shared Teacher: Hot-Swapping Weights and Shared Scheduling for MOPD"
author:
  name: 伊优
  github: DrRyanHuang
co_authors:
  - name: 孙火
    github: yuanlehome
---

In MOPD, dedicating separate GPUs to each teacher leaves substantial compute idle because request peaks across teachers are staggered within a single batch. To address this, Relax introduces the **Shared Teacher** design, resolving multi-teacher sharing and throughput bottlenecks with two core techniques. The first is **ADTS (AdaptiveDelta Teacher Switching) for in-place weight hot-swapping**, which generates reversible weight delta packages offline and updates target weights directly in GPU memory online, achieving **sub-second switching** with **100% lossless accuracy**. The second is **replica-level asynchronous shared scheduling**, which enables inference replicas in the shared pool to serve different teachers concurrently, take on requests dynamically based on per-teacher load, and hot-swap weights independently. This eliminates synchronization stalls from pool-wide switching, significantly reduces switch counts, and improves parallel utilization across the pool. Across 30 measured batches of a real-world 27B three-teacher distillation workload with 40 student GPUs held constant, this approach uses just **8 shared GPUs** to take over the three-teacher scoring workload previously requiring **24 dedicated GPUs**. During the rollout phase, teacher inference GPU-hours drop by **62.1%**, delivering a net **14.7%** saving in total rollout GPU-hours.

## 1. Introduction

This report originates from a **64-GPU** multi-teacher on-policy distillation (MOPD) workload, where **40 GPUs** host the student to generate trajectories and **24 GPUs** are allocated to three 27B full-parameter teachers (A / B / C), with 8 dedicated GPUs each for online scoring. Because interaction turns and generation lengths differ widely across the three workloads, their request peaks are clearly staggered within each batch. Teacher B handles mostly fast single-turn tasks and Teacher C sees lightweight short bursts, both concentrated in the early-to-middle part of the batch, while Teacher A focuses on long multi-turn trajectories that only arrive in force during the second half.

The figure below uses a measured batch of **512 problems** to compare within-batch load timelines between 24 dedicated GPUs and 8 shared GPUs:

![Measured single-batch time-sharing: workload cadence across the three teachers and GPU concurrency by group](/images/blog/mopd-shared-teacher/timeline.webp)

- **24 dedicated GPUs (8 each)**: Across the **181-second** batch, Teachers B / C / A are actively computing for only **43.1% / 30.4% / 70.2%** of the time (average concurrency **21.7% / 6.9% / 37.0%**). For nearly a minute in the second half, only Teacher A is computing while the remaining 16 GPUs sit idle.
- **Relax Shared Teacher (8 shared GPUs, 4×TP2)**: As soon as the peaks for B and C pass, the engine immediately switches over to absorb A's queued requests, raising the 8-GPU pool's active compute window to **83.8%** (average concurrency **58.9%**) and finishing full-batch scoring in **222 seconds**.

Handling all three workloads with 1/3 of the GPUs without sacrificing accuracy comes down to solving two problems: whether the engine can perform **lossless sub-second weight switching**, and whether replicas in the shared pool can be **scheduled independently without blocking one another**.

## 2. Method

### 2.1 ADTS: In-Place Weight Hot-Swapping

Sharing GPUs across multiple teachers requires the inference engine to switch teachers in place, both quickly and losslessly. Reloading directly from disk is not viable. On a 27B TP4 benchmark with 54.73 GB of BF16 parameters, a single reload takes a median of **5.802 seconds** (and up to **25.79 seconds** in the worst case). Because multi-teacher distillation uses independent full-parameter models, switching cannot rely on mounting LoRA adapters. Computing diffs directly from Hugging Face files on disk also fails, since the engine fuses QKV / Gate-Up projections, shards weights by TP, and generates derived parameters at load time. The resulting GPU memory layout is completely different from disk, making online recomputation of fusion and sharding both compute-intensive and slow.

ADTS takes a different approach: **it exports the actual GPU memory shards offline to build bidirectional reversible delta packages, and performs in-place additive or subtractive overwrites at the original GPU memory addresses online** (illustrated below for switching between Teacher A and Teacher B):

![How can a single GPU switch from Teacher A to Teacher B and still produce identical scores?](/images/blog/mopd-shared-teacher/delta-switch.webp)

1. **Offline shard export with TP layout**: Launch the engine with the same TP configuration used online, load the models, and export each GPU's actual weight shards directly from GPU memory. After comparing A and B and skipping identical tensors and all-zero regions, each GPU stores a single bidirectional delta package (packed pairwise as needed for multiple teachers).
2. **Lossless integer adaptive encoding**: Take the direct difference of a model pair's BF16 weights as uint16, apply **ZigZag encoding** to map small positive and negative offsets to compact unsigned integers, and adaptively choose the minimum bit width per block (skipping all-zero blocks, using 4/8-bit for small deltas, and keeping 16-bit for large deltas). The same delta package works in both directions. Online, decoding and adding the delta in place to the existing weights in GPU memory completes the forward switch, while subtracting it switches back exactly with **100% lossless accuracy**. For 27B TP4, per-switch transfer volume drops from 54.73 GB to 21.91–28.11 GB.
3. **Double-buffered streaming overwrite**: Delta packages reside in pinned CPU memory. During a switch, two small buffers on the GPU alternate so that transferring the next delta chunk from CPU overlaps with decoding and updating the previous chunk's weights in place. Because in-place updates leave parameter pointers unchanged, CUDA Graphs can continue to be reused without recapture.

### 2.2 SharedTeacherManager: Replica-Level Asynchronous Shared Scheduling

Once individual replicas can switch weights rapidly, the simplest way to schedule a multi-teacher shared pool (and Relax's early baseline implementation) is **pool-wide synchronous round-robin switching**. The entire pool serves only a single teacher at any moment and must wait for every request in the current wave to finish before switching the whole pool or dispatching further work. Whenever a few slow requests lag behind, all other already-idle replicas are forced to wait idly.

To replace this early baseline, Relax implements **SharedTeacherManager** using **replica-level asynchronous shared scheduling**. Requests for the same teacher can be dispatched continuously without waiting for in-flight tasks to drain, while individual replicas independently hot-swap weights on demand when other teachers build up a backlog. The scheduler maintains an independent queue per teacher, calculates each replica's load by total token count (including images), and follows four rules:

![Shared Teacher asynchronous scheduling: multi-weight parallelism, on-demand switching, and safe handover](/images/blog/mopd-shared-teacher/scheduler.webp)

1. **Sticky Weight-Affinity Routing**: New requests are routed first to replicas **already serving the same teacher and below their load cap**, allowing immediate computation without switching. Only when all replicas holding that weight are saturated are other idle replicas reassigned to switch and share the load, preventing a few sporadic requests from disrupting steadily running replicas.
2. **Anti-Starvation Switching**: When idle replicas are available, the scheduler first prioritizes any teacher that has waited too long without an active replica to prevent starvation, then assigns remaining replicas by per-teacher queue backlog. When selecting a replica, it prefers reusing one already holding the same weights and avoids pulling away the only available replica serving another active queue.
3. **Non-Blocking Single-Instance Drain**: When the entire pool is busy and a teacher has no available replica, the scheduler selects only a single replica—either one whose weights are also served by another replica or the lowest-load replica—to stop accepting new requests, finish its in-flight work, and switch over on its own, while all other replicas continue serving normally.
4. **Colocated Lifecycle Handover**: Before returning colocated GPUs to actor training, the pool stops accepting new requests and waits for all in-flight scoring requests to return before freeing GPU memory. When switching back to inference, it copies the initial weights back from CPU memory and applies delta packages as needed to restore the target weights, while a restarted replica reloads to reinitialize. Weight consistency is verified after every switch or recovery, and any anomaly triggers an immediate pool-wide circuit breaker to prevent mismatched weights from corrupting training gradients.

## 3. Experiments

### 3.1 Hot-Swap Latency and Asynchronous Scheduling Gains

Under the **4×TP2** 8-shared-GPU configuration, we verify the shared pool's multi-weight parallelism and asynchronous scheduling gains:

![Core Shared Teacher mechanisms: fast weight switching with ADTS and independent per-replica scheduling](/images/blog/mopd-shared-teacher/mechanism.webp)

- Median hot-swap latency for 27B weights is **0.349 seconds**, a **16.6×** speedup over disk reload. In the continuous **21-second** window from 84 to 105 seconds of the batch shown above, the 4 replicas serve weights for A, B, and C simultaneously, completing 46 Teacher C, 28 Teacher B, and 11 Teacher A requests concurrently. During the roughly **0.35 seconds** it takes one replica to switch, the other 3 replicas continue running inference normally.
- In a 20-batch comparison of scheduling policies, replica-level asynchronous scheduling reduces per-replica switches from 804 under the pool-wide synchronous round-robin baseline down to **366**, a **54.5%** reduction. Mean teacher tail time drops from **14.18 seconds to 5.86 seconds**, a **58.7%** reduction.
- During backlogged periods across 30 batches, the 4 replicas spend **97.13%** of scheduled time actively scoring, while draining and switching take only **2.35%** and **0.52%**, respectively.

### 3.2 Shared Pool Capacity Sizing

Holding 40 student GPUs fixed and configuring teachers with TP2, we run **30 consecutive batches** of online rollouts from the same starting point to compare latency and GPU-hour savings across 8, 12, and 16 shared GPUs against the 24-dedicated-GPU baseline:

![What shared pool size is most cost-effective? Measured over 30 batches of 27B TP2 online rollouts (including 40 student GPUs)](/images/blog/mopd-shared-teacher/capacity.webp)

> Note: Teacher tail time refers to the interval from the last scoring submission to the return of the last result. GPU-hours in the table count only the rollout inference phase.

| Teacher Configuration | Mean Rollout | Median Rollout | Mean Teacher Tail Time | Teacher GPU-Hours (vs. Baseline) | Student GPU-Hours (40 GPUs Fixed) | Total GPU-Hours (vs. Baseline) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 dedicated GPUs (3 full nodes, 8/8/8) | **199.63 s** | **195.0 s** | 4.47 s | 39.93 GPU·h (baseline) | 66.54 GPU·h (baseline) | 106.47 GPU·h (baseline) |
| **8 shared GPUs ★ (1 full node, saves 16 GPUs)** | 226.93 s | 226.0 s | 32.00 s | **15.13 GPU·h (-62.1%)** | 75.64 GPU·h (+13.7%) | **90.77 GPU·h (-14.74%)** |
| 12 shared GPUs (half-node knee-point comparison) | 210.50 s | 197.5 s | **2.94 s** | 21.05 GPU·h (-47.3%) | 70.17 GPU·h (+5.4%) | 91.22 GPU·h (-14.33%) |
| 16 shared GPUs (2 full nodes, saves 8 GPUs) | 205.43 s | 199.5 s | 3.11 s | 27.39 GPU·h (-31.4%) | 68.48 GPU·h (+2.9%) | 95.87 GPU·h (-9.96%) |

Given the cluster convention of allocating GPUs in **full 8-GPU nodes**, **a single 8-GPU shared node is the most cost-effective default choice**:

- **8 shared GPUs as the top choice**: This directly saves **16 GPUs** on the teacher side and reduces teacher GPU-hours by **62.1%**. Although tail queuing increases waiting overhead on the 40 student GPUs by 13.7%, total GPU-hours still see a net saving of **14.74%** (90.77 vs. 106.47 GPU·h), while occupying a single full node with no fragmentation. The 16 freed GPUs can be released directly or reallocated to the student to speed up sampling.
- **Why not 12 or 16 GPUs**: While 12 GPUs bring tail time back down to 2.94 seconds, half-node granularity tends to leave fragmentation in the cluster. Scaling to 16 GPUs speeds up the batch by only 5.07 seconds over 12 GPUs, yet total GPU-hour savings fall to **9.96%**, sharply reducing cost-effectiveness.

## 4. Conclusion

Through **ADTS in-place weight hot-swapping** and **replica-level asynchronous shared scheduling**, Relax consolidates three 27B teachers that previously required 8 dedicated GPUs each into a single shared pool. Median per-replica hot-swap latency drops to **0.349 seconds** (a **16.6×** speedup), and asynchronous scheduling cuts switch counts by **54.5%**. With zero scoring error and 40 student GPUs unchanged, **8 shared GPUs** replace **24 dedicated GPUs**, achieving **-62.1%** teacher GPU-hours and **-14.74%** total rollout GPU-hours during the rollout phase. This approach applies to multiple teachers with matching architectures and parallelism layouts (supporting dense full-parameter, MoE, and multimodal models) and can be enabled directly once delta packages are generated offline in advance, with no modifications required to upper-level training or distillation code.
