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

In multi-teacher on-policy distillation (MOPD), demand for each teacher peaks at a different point in the batch. As a result, dedicated GPUs often sit idle. Relax’s **Shared Teacher** uses two techniques to share GPUs efficiently. **AdaptiveDelta Teacher Switching (ADTS)** prepares reversible weight deltas offline and applies them in place in GPU memory at runtime. This lets each replica switch models **in under a second** while preserving **every bit of the target weights**. With **asynchronous scheduling per replica**, replicas in the pool can serve different teachers concurrently. Each replica accepts requests and switches weights independently as demand changes. This eliminates synchronization stalls from pool-wide switching, significantly reduces switch counts, and improves parallel utilization across the pool. We measured 30 batches in a production workload with three 27B teachers and 40 student GPUs. With the student allocation unchanged, **8 shared GPUs** handled the scoring that previously required **24 dedicated GPUs**. Teacher inference GPU-hours fell by **62.1%** and total rollout GPU-hours by **14.7%**.

## 1. Introduction

In our **64-GPU** MOPD workload, **40 GPUs** host the student to generate trajectories and **24 GPUs** are allocated to three 27B full-parameter teachers (A / B / C), with 8 dedicated GPUs each for online scoring. Because interaction turns and generation lengths differ widely across the three workloads, their request peaks are clearly staggered within each batch. Teacher B handles mostly fast single-turn tasks and Teacher C sees lightweight short bursts, both concentrated in the early-to-middle part of the batch, while Teacher A focuses on long multi-turn trajectories that only arrive in force during the second half.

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

1. **Offline shard export with TP layout**: Launch the engine with the same TP configuration used online, load the models, and export each GPU's actual weight shards directly from GPU memory. Compare A and B, skip identical tensors and all-zero regions, and save one bidirectional delta package per GPU shard. For multiple teachers, prepare packages for each pair as needed.
2. **Adaptive lossless integer encoding.** Interpret the BF16 weight bit patterns as unsigned 16-bit integers. Compute their difference modulo 2¹⁶ and express it as a signed 16-bit offset. **ZigZag encoding** maps small positive and negative offsets to small unsigned integers. Skip all-zero blocks and choose the most compact encoding for each remaining block, using 4 or 8 bits for small deltas and 16 bits for large ones. The same delta package works in both directions. At runtime, the engine decodes the delta and adds it to the weights in GPU memory to switch from A to B. Subtracting the same delta **restores A’s weights bit for bit**. For 27B TP4, per-switch transfer volume drops from 54.73 GB to 21.91–28.11 GB.
3. **Double-buffered streaming overwrite**: Delta packages reside in pinned CPU memory. During a switch, two small buffers on the GPU alternate so that transferring the next delta chunk from CPU overlaps with decoding and updating the previous chunk's weights in place. Because in-place updates leave parameter pointers unchanged, CUDA Graphs can continue to be reused without recapture.

### 2.2 SharedTeacherManager: Replica-Level Asynchronous Shared Scheduling

Once individual replicas can switch weights rapidly, the simplest way to schedule a multi-teacher shared pool (and Relax's early baseline implementation) is **pool-wide synchronous round-robin switching**. The entire pool serves only a single teacher at any moment and must wait for every request in the current wave to finish before switching the whole pool or dispatching further work. A few slow requests can leave the other replicas idle.

To replace this early baseline, Relax implements **SharedTeacherManager** using **replica-level asynchronous shared scheduling**. Requests for the same teacher can be dispatched continuously without waiting for in-flight tasks to drain, while individual replicas independently hot-swap weights on demand when other teachers build up a backlog. The scheduler maintains an independent queue per teacher, calculates each replica's load by total token count (including images), and follows four rules:

![Shared Teacher asynchronous scheduling: multi-weight parallelism, on-demand switching, and safe handover](/images/blog/mopd-shared-teacher/scheduler.webp)

1. **Sticky Weight-Affinity Routing**: New requests are routed first to replicas **already serving the same teacher and below their load cap**, allowing immediate computation without switching. Only when all replicas holding that weight are saturated are other idle replicas reassigned to switch and share the load, preventing a few sporadic requests from disrupting steadily running replicas.
2. **Anti-Starvation Switching**: When idle replicas are available, the scheduler first prioritizes any teacher that has waited too long without an active replica to prevent starvation, then assigns remaining replicas by per-teacher queue backlog. When selecting a replica, it prefers reusing one already holding the same weights and avoids pulling away the only available replica serving another active queue.
3. **Non-Blocking Single-Instance Drain**: When the entire pool is busy and a teacher has no available replica, the scheduler selects only a single replica—either one whose weights are also served by another replica or the lowest-load replica—to stop accepting new requests, finish its in-flight work, and switch over on its own, while all other replicas continue serving normally.
4. **Colocated Lifecycle Handover**: Before returning colocated GPUs to the student (actor) for training, the pool stops accepting new requests and waits for all in-flight scoring requests to return before freeing GPU memory. When switching back to inference, it copies the initial weights back from CPU memory and applies delta packages as needed to restore the target weights, while a restarted replica reloads to reinitialize. Weight consistency is verified after every switch or recovery, and any anomaly triggers an immediate pool-wide circuit breaker to prevent mismatched weights from corrupting training gradients.

## 3. Experiments

### 3.1 Hot-Swap Latency and Asynchronous Scheduling Gains

We used 8 shared GPUs (**4×TP2**) to measure how replicas serve different teachers concurrently and how asynchronous scheduling affects performance.

![Core Shared Teacher mechanisms: fast weight switching with ADTS and independent per-replica scheduling](/images/blog/mopd-shared-teacher/mechanism.webp)

- The median hot-swap time for 27B weights was **0.349 seconds**. The TP4 disk reload in Section 2.1 took **16.6×** as long. During the **21-second** window from 84 to 105 seconds in the figure, the 4 replicas served all three teachers concurrently. They completed 46 requests for Teacher C, 28 for Teacher B, and 11 for Teacher A. While one replica switched weights in about **0.35 seconds**, the other 3 continued scoring.
- In the 20-batch comparison, the number of individual replica switches fell from 804 with synchronous pool-wide switching to **366** with asynchronous scheduling, a **54.5%** reduction. Mean teacher tail time (from the last scoring submission to the last result) fell from **14.18 seconds to 5.86 seconds**, a **58.7%** reduction.
- During backlogged periods across 30 batches, the 4 replicas spent **97.13%** of scheduled time scoring. Draining and switching accounted for **2.35%** and **0.52%**, respectively.

### 3.2 Shared Pool Capacity Sizing

Holding 40 student GPUs fixed and configuring teachers with TP2, we run **30 consecutive batches** of online rollouts from the same starting point to compare latency and GPU-hour savings across 8, 12, and 16 shared GPUs against the 24-dedicated-GPU baseline:

![What shared pool size is most cost-effective? Measured over 30 batches of 27B TP2 online rollouts (including 40 student GPUs)](/images/blog/mopd-shared-teacher/capacity.webp)

> GPU-hours in the table cover only the rollout inference phase.

| Teacher Configuration | Mean Rollout | Median Rollout | Mean Teacher Tail Time | Teacher GPU-Hours (vs. Baseline) | Student GPU-Hours (40 GPUs Fixed) | Total GPU-Hours (vs. Baseline) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 dedicated GPUs (3 full nodes, 8/8/8) | **199.63 s** | **195.0 s** | 4.47 s | 39.93 GPU·h (baseline) | 66.54 GPU·h (baseline) | 106.47 GPU·h (baseline) |
| **8 shared GPUs ★ (1 full node, saves 16 GPUs)** | 226.93 s | 226.0 s | 32.00 s | **15.13 GPU·h (-62.1%)** | 75.64 GPU·h (+13.7%) | **90.77 GPU·h (-14.74%)** |
| 12 shared GPUs (half-node knee-point comparison) | 210.50 s | 197.5 s | **2.94 s** | 21.05 GPU·h (-47.3%) | 70.17 GPU·h (+5.4%) | 91.22 GPU·h (-14.33%) |
| 16 shared GPUs (2 full nodes, saves 8 GPUs) | 205.43 s | 199.5 s | 3.11 s | 27.39 GPU·h (-31.4%) | 68.48 GPU·h (+2.9%) | 95.87 GPU·h (-9.96%) |

Given the cluster convention of allocating GPUs in **full 8-GPU nodes**, **a single 8-GPU shared node is the most cost-effective default choice**:

- **Why choose 8 shared GPUs?** This configuration freed **16 GPUs** and reduced teacher GPU-hours by **62.1%**. The longer wait for scores increased rollout GPU-hours for the 40 student GPUs by 13.7%. Even so, total rollout GPU-hours fell by **14.74%** (90.77 vs. 106.47 GPU·h). The shared pool occupies one full node without fragmentation. The 16 freed GPUs can be released directly or reallocated to the student to speed up sampling.
- **Why not 12 or 16 GPUs?** While 12 GPUs bring tail time back down to 2.94 seconds, half-node granularity tends to leave fragmentation in the cluster. Scaling to 16 GPUs speeds up the batch by only 5.07 seconds over 12 GPUs, yet total GPU-hour savings fall to **9.96%**, sharply reducing cost-effectiveness.

## 4. Conclusion

Through **ADTS in-place weight hot-swapping** and **replica-level asynchronous shared scheduling**, Relax consolidates three 27B teachers that previously required 8 dedicated GPUs each into a single shared pool. The median switch took **0.349 seconds** per replica (**16.6×** faster than the disk reload benchmark), and asynchronous scheduling reduced the number of switches by **54.5%**. With the student allocation fixed at 40 GPUs, **8 shared GPUs** replaced **24 dedicated GPUs** without changing the scores. Teacher GPU-hours fell by **62.1%** and total rollout GPU-hours by **14.74%**. The teachers must share the same architecture and parallel sharding layout. Supported models include full-parameter dense models, MoE models, and multimodal models. Once the delta packages are prepared offline, the pool can be enabled without changing the training or distillation code.
