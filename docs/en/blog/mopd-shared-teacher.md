---
title: "Relax Shared Teacher: Hot-swapping weights and shared scheduling for MOPD"
date: '2026-11-18'
cover:
  src: /images/blog/mopd-shared-teacher/cover.webp
  alt: "Relax Shared Teacher: Hot-swapping weights and shared scheduling for MOPD"
author:
  name: 伊优
  github: DrRyanHuang
co_authors:
  - name: 孙火
    github: yuanlehome
---

## Abstract

In MOPD, dedicating GPUs to each teacher leaves substantial compute idle because requests for different teachers peak at different times within a batch. Relax addresses this with **Shared Teacher**, using two techniques to share GPUs and improve throughput. **ADTS (AdaptiveDelta Teacher Switching)** generates reversible weight deltas offline and updates the target weights in place in GPU memory, allowing **subsecond switching** with **100% lossless weight reconstruction**. **Asynchronous scheduling at the replica level** lets replicas in the pool serve different teachers simultaneously. Each replica takes requests according to load and switches weights independently, avoiding the waits caused by switching the entire pool together. This reduces the number of switches and increases parallel utilization. In 30 measured batches of a production distillation workload with three 27B teachers, **eight shared GPUs** took over the scoring work that previously required **24 dedicated GPUs**, with the student allocation unchanged at 40 GPUs. During rollout, teacher inference GPU-hours fell by **62.1%** and total rollout GPU-hours by **14.7%**.

______________________________________________________________________

## 1. Introduction

This report comes from a **64-GPU** multi-teacher on-policy distillation (MOPD) workload. The student generates trajectories on **40 GPUs**. Three full-parameter 27B teachers (A, B and C) each use eight dedicated GPUs for online scoring, for a total of **24 GPUs**. The three streams differ considerably in their number of interaction turns and generated lengths, so their peaks fall at different times within a batch. B handles mostly short, single-turn tasks. C sees brief, light bursts of traffic. Both peak early or midway through the batch. A handles long, multi-turn trajectories that arrive mainly in the second half.

The timeline below compares 24 dedicated GPUs with eight shared GPUs in one measured batch of **512 prompts**.

![Measured GPU sharing within a batch, showing the three workloads over time and GPU concurrency in each group](/images/blog/mopd-shared-teacher/timeline.webp)

- **Eight dedicated GPUs per teacher (24 total).** During the **181-second** batch, teachers B, C and A were active for just **43.1%, 30.4% and 70.2%** of the time, respectively. Average concurrency was **21.7%, 6.9% and 37.0%**. For nearly a minute in the second half, only A was computing and the other 16 GPUs were idle.
- **Relax Shared Teacher (eight shared GPUs, 4×TP2).** Once the peaks for B and C passed, engines switched immediately to help clear A’s queue. The eight-GPU pool was active **83.8%** of the time, with **58.9%** average concurrency. The batch finished scoring in **222 seconds**.

Handling all three workloads with one third of the GPUs while preserving accuracy depends on two things. Can the engine **switch weights losslessly in under a second**? Can the shared replicas **schedule work independently without blocking one another**?

______________________________________________________________________

## 2. Method

### 2.1 ADTS in-place weight switching

Sharing GPUs across teachers requires the inference engine to switch teachers quickly and losslessly in place. Reloading from disk is impractical. In a 27B TP4 benchmark, reloading the 54.73 GB of BF16 parameters took a median of **5.802 seconds** and up to **25.79 seconds**. Each teacher in the distillation workload is an independent full-parameter model, so switching LoRA adapters cannot switch teachers. Computing differences directly from Hugging Face files on disk is also impractical. At load time the engine fuses QKV and Gate/Up projections, shards tensors across TP ranks and generates derived parameters. Its GPU layout differs from the layout on disk, and repeating the fusion and sharding online is costly and slow.

ADTS **exports the actual in-memory shards offline to build a reversible delta package for both directions. Online, it applies the delta by addition or subtraction at the original GPU addresses**. Consider switching between teachers A and B.

![How can a GPU switch from A to B and still produce exactly the same scores?](/images/blog/mopd-shared-teacher/delta-switch.webp)

1. **Export shards using the serving TP layout.** Load each model in an engine with the production TP configuration and export the actual weight shards from each GPU. Compare A and B, skipping identical tensors and all-zero regions. Each GPU stores one delta package for both directions. For multiple teachers, build packages for the pairs that need them.
2. **Use adaptive, lossless integer encoding.** Subtract the BF16 weight bit patterns as unsigned 16-bit integers. **ZigZag encoding** maps small positive and negative offsets to compact unsigned values. Each block uses the smallest bit width that fits. All-zero blocks are skipped, small differences use 4 or 8 bits, and larger differences use 16 bits. The same package works in both directions. The GPU decodes and adds the delta to the resident weights to switch forward, then subtracts it to recover the original weights exactly. The switch is **100% lossless**. For 27B at TP4, transfer volume fell from 54.73 GB to 21.91–28.11 GB per switch.
3. **Stream updates with two buffers.** Keep the package in pinned host memory. Two small GPU buffers alternate so the engine can transfer the next chunk from the CPU while decoding the previous chunk and applying it in place. Parameter pointers remain unchanged, so the engine can reuse its CUDA graphs without recapturing them.

### 2.2 SharedTeacherManager and asynchronous scheduling per replica

Once an individual replica can switch quickly, the simplest scheduling scheme is **synchronized switching across the pool**, the baseline used by early versions of Relax. The entire pool serves one teacher at a time. It must wait for all requests in a wave to finish before switching or dispatching more work. A few slow requests can leave the other replicas waiting idle.

Relax implements **SharedTeacherManager** with **asynchronous scheduling per replica**. Requests for the current teacher can continue to be dispatched while earlier requests are in flight. When another teacher’s queue grows, individual replicas switch as needed. The scheduler maintains a queue per teacher, measures replica load in tokens (including image tokens) and applies four rules.

![Shared Teacher asynchronous scheduling, with multiple weights served concurrently, independent draining and safe handover](/images/blog/mopd-shared-teacher/scheduler.webp)

1. **Sticky Weight-Affinity Routing.** Prefer a replica already serving the requested teacher that is below its load limit. It can start computing without switching. Only when all replicas with those weights are full should another idle replica switch to help. This avoids disrupting a busy replica for a few isolated requests.
2. **Anti-Starvation Switching.** When a replica becomes available, first serve a teacher that has waited too long without a replica, then allocate remaining capacity according to each queue’s backlog. Prefer a replica with matching weights and avoid taking the only replica serving another active queue.
3. **Non-Blocking Single-Instance Drain.** If the entire pool is busy and a teacher has no available replica, stop sending requests to just one replica. Choose one whose current teacher has another replica, or choose the least-loaded replica. Once its in-flight requests finish, it switches teachers. The other replicas continue inference.
4. **Colocated Lifecycle Handover.** Before returning colocated GPUs to the actor for training, stop accepting scoring requests and wait for all outstanding results, then release GPU memory. When inference resumes, restore the initial weights from host memory and apply the delta to the target weights as needed. A restarted replica reloads its initial state. Verify the active weights after every switch or restore. A failure at any step stops the whole pool to keep scores from mismatched weights out of the training gradients.

______________________________________________________________________

## 3. Experiments

### 3.1 Switching time and the benefits of asynchronous scheduling

We tested concurrent serving of multiple weights and asynchronous scheduling with **4×TP2** on eight shared GPUs.

![Shared Teacher switches weights in place with ADTS and schedules each replica independently](/images/blog/mopd-shared-teacher/mechanism.webp)

- The median weight switch for 27B took **0.349 seconds**, a **16.6×** speedup over reloading from disk. During the continuous **21-second** window from seconds 84 to 105 of the batch shown above, four replicas served the weights of A, B and C simultaneously, completing 46 requests for C, 28 for B and 11 for A. While one replica switched for about **0.35 seconds**, the other three continued inference.
- Over 20 batches, asynchronous scheduling reduced individual replica switches from 804 with synchronized pool switching to **366**, a **54.5%** reduction. The mean teacher tail fell from **14.18 seconds to 5.86 seconds**, a **58.7%** reduction.
- Across 30 batches, while requests were queued, the four replicas spent **97.13%** of their scheduled time scoring, **2.35%** draining and **0.52%** switching.

### 3.2 Choosing the shared pool capacity

With the student fixed at 40 GPUs and the teachers using TP2, we ran **30 consecutive online rollout batches** from the same starting point. We compared rollout times and GPU-hours for eight, 12 and 16 shared GPUs against a baseline of 24 dedicated GPUs.

![Sizing the shared pool across 30 online rollout batches with 27B TP2 teachers and 40 student GPUs](/images/blog/mopd-shared-teacher/capacity.webp)

> The teacher tail is the time from the last scoring submission to the last result. GPU-hours in the table cover only the rollout inference phase.

| Teacher configuration | Mean rollout | Median rollout | Mean teacher tail | Teacher GPU·h (vs. baseline) | Student GPU·h (fixed at 40 GPUs) | Total GPU·h (vs. baseline) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 dedicated GPUs (three nodes, 8/8/8) | **199.63 s** | **195.0 s** | 4.47 s | 39.93 (baseline) | 66.54 (baseline) | 106.47 (baseline) |
| **8 shared GPUs ★ (one node, 16 GPUs freed)** | 226.93 s | 226.0 s | 32.00 s | **15.13 (−62.1%)** | 75.64 (+13.7%) | **90.77 (−14.74%)** |
| 12 shared GPUs (half-node increment for comparison) | 210.50 s | 197.5 s | **2.94 s** | 21.05 (−47.3%) | 70.17 (+5.4%) | 91.22 (−14.33%) |
| 16 shared GPUs (two nodes, eight GPUs freed) | 205.43 s | 199.5 s | 3.11 s | 27.39 (−31.4%) | 68.48 (+2.9%) | 95.87 (−9.96%) |

For a cluster allocated in **whole eight-GPU nodes**, **one shared eight-GPU node is the most economical default**.

- **Prefer eight shared GPUs.** This frees **16 GPUs** and cuts teacher GPU-hours by **62.1%**. Waiting for the teacher tail increases the waiting overhead for the 40 student GPUs by 13.7%, but total GPU-hours still fall by **14.74%** (90.77 vs. 106.47 GPU·h). The pool occupies one whole node without fragmentation. The 16 GPUs can be released or used by the student to speed up sampling.
- **Why not 12 or 16 GPUs?** Twelve GPUs reduce the teacher tail to 2.94 seconds, but half-node allocations can leave unused fragments in the cluster. With 16 GPUs, the batch is only 5.07 seconds faster than with 12, while the total GPU-hour savings fall to **9.96%**, making this option less cost-effective.

______________________________________________________________________

## 4. Conclusion

With **ADTS in-place weight switching** and **asynchronous scheduling per replica**, Relax brings three 27B teachers that previously occupied eight GPUs each into one shared pool. Median switching time per replica falls to **0.349 seconds** (a **16.6×** speedup), and asynchronous scheduling reduces the switch count by **54.5%**. With zero scoring error and the student allocation unchanged at 40 GPUs, **eight shared GPUs** replace **24 dedicated GPUs**, cutting teacher GPU-hours by **62.1%** and total rollout GPU-hours by **14.74%** during rollout. The approach applies to teachers with matching architectures and parallel sharding layouts, including full-parameter dense models, MoE models and multimodal models. Preparing the delta packages offline is enough to enable it, without changes to the higher-level training or distillation code.
