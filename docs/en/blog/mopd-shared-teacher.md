---
title: "Relax Shared Teacher: Hot-swapping weights and scheduling replicas for MOPD"
date: '2026-12-04'
cover:
  src: /images/blog/mopd-shared-teacher/cover.webp
  alt: Shared Teacher switches weights and schedules replicas independently
author:
  name: 伊优
  github: DrRyanHuang
co_authors:
  - name: 孙火
    github: yuanlehome
---

Each of our three 27B teachers had eight GPUs, but they rarely needed them at the same time. We gave them **eight GPUs to share** and kept the student on 40 GPUs. Over 30 batches, rollout took an extra 27.3 seconds per batch on average. Teacher GPU-hours fell by **62.1%** and total rollout GPU-hours by **14.74%**.

<!-- more -->

In multi-teacher on-policy distillation (MOPD), Shared Teacher uses **AdaptiveDelta Teacher Switching (ADTS)** to update weights in place on the GPU. An **asynchronous scheduler** lets each inference replica take requests and switch teachers independently. The measurements below come from the [original report](https://github.com/redai-studio/Relax/pull/901) and cover rollout inference only.

## 1. When the teachers need GPUs

We started with 64 GPUs. The student generated trajectories on 40 of them. Three independently fine-tuned 27B teachers, A, B and C, each scored responses on eight dedicated GPUs. Their requests peaked at different times. B handled mostly short, single-turn tasks. C saw brief bursts of traffic. Both peaked early or midway through a batch. A scored long, multi-turn trajectories that arrived mostly in the second half.

The timeline compares the two allocations for one batch of **512 prompts**.

![Work arriving at each teacher and GPU concurrency over one batch with dedicated and shared GPUs](/images/blog/mopd-shared-teacher/timeline.webp)

- **24 dedicated GPUs, eight per teacher.** The batch took **181 seconds**. B, C and A were active for **43.1%, 30.4% and 70.2%** of that time, respectively. Their average concurrency was **21.7%, 6.9% and 37.0%**. For nearly a minute toward the end, A was the only teacher working and 16 GPUs sat idle.
- **Eight shared GPUs, four replicas with two-way tensor parallelism (TP2).** Once demand for B and C subsided, replicas switched to A to work through its queue. The pool was active **83.8%** of the time, with **58.9%** average concurrency. Scoring finished in **222 seconds**.

Using a third of the GPUs raised two questions. Could a replica switch weights in under a second while preserving every bit? Could the other replicas keep scoring during the switch?

## 2. How the pool works

### 2.1 Switching weights in place with ADTS

Reloading 54.73 GB of BF16 weights from disk took a median of **5.802 seconds** and up to **25.79 seconds** in a 27B TP4 benchmark. Each teacher had a full set of fine-tuned weights, so swapping LoRA adapters was not an option. Computing differences between Hugging Face checkpoint files would also leave substantial work for the engine. During loading, it fuses QKV and gate/up projections, shards tensors across TP ranks and derives additional parameters. The resulting GPU layout differs from the checkpoint layout.

ADTS builds a reversible delta offline from the shards as they actually appear in GPU memory. The engine can then add or subtract that delta at the original addresses. Consider a switch between A and B.

![A reversible delta converts teacher A’s weights into B’s and restores A’s original bits](/images/blog/mopd-shared-teacher/delta-switch.webp)

1. **Export the loaded shards.** Load each model using the same TP configuration as the serving engine and export the weights from each GPU. Compare A and B, skipping identical tensors and all-zero regions. Each GPU needs one package for both directions. With more teachers, build packages for the pairs that need to switch.
2. **Encode the differences losslessly.** Interpret BF16 bit patterns as unsigned 16-bit integers and subtract them modulo 2¹⁶. ZigZag encoding maps small signed differences to small unsigned values. Each tile uses the most compact representation available, skipping zero tiles and choosing between 4, 8 and 16 bits. Adding the decoded delta switches to B. Subtracting it restores A bit for bit. For 27B at TP4, transfer volume fell from 54.73 GB to 21.91–28.11 GB per switch.
3. **Overlap transfers and updates.** Keep the package in pinned host memory. Two small GPU buffers alternate roles so the engine can copy the next chunk while decoding and applying the previous one. Parameter addresses stay fixed, so the engine can reuse its captured CUDA graphs.

### 2.2 Scheduling each replica with SharedTeacherManager

Our first scheduler switched the whole pool together. All replicas served one teacher and waited for every request in a wave to finish before taking another wave or switching teachers. A single slow request could leave the rest of the pool idle.

With **SharedTeacherManager**, replicas can accept more requests for the current teacher while earlier requests are still running. When another queue builds up, individual replicas can switch to help. The manager keeps a queue per teacher and measures replica load in tokens, including image tokens.

![Replicas serve multiple teachers concurrently, drain independently and hand GPUs back to training](/images/blog/mopd-shared-teacher/scheduler.webp)

1. **Prefer resident weights.** Route a request to a replica that already has the right weights and enough token capacity. If those replicas fill up, an idle replica can switch to help. This avoids switching for isolated requests.
2. **Prevent starvation.** Give idle capacity first to teachers that have waited too long without a replica. Account for queue backlog when distributing the remaining capacity. Prefer a replica with matching weights and try to preserve the only replica available to another active queue.
3. **Drain one replica at a time.** If every replica is busy and a teacher has no coverage, stop sending new requests to one replica. Prefer one with another replica serving the same teacher, or choose the lightest load. Once its outstanding requests finish, switch that replica while the others keep scoring.
4. **Hand GPUs back to training safely.** In colocated runs, stop accepting requests and wait for all scores before releasing GPU memory to the actor. When inference resumes, restore the initial weights from host memory and apply the required delta. A restarted replica loads its initial state again. Check the active weights after each switch or restore. A failure stops the pool so that scores from the wrong teacher cannot affect training.

## 3. Measurements

### 3.1 Switch latency and scheduling overhead

The shared pool ran four TP2 replicas on eight GPUs.

![Four TP2 replicas score requests for A, B and C during a 21-second window](/images/blog/mopd-shared-teacher/mechanism.webp)

- The median switch took **0.349 seconds** for a 27B teacher. The earlier disk reload took **16.6 times** as long, though that benchmark used TP4 and this one used TP2. Between seconds 84 and 105 of one batch, the four replicas completed 46 requests for C, 28 for B and 11 for A. While one replica switched for about 0.35 seconds, the other three kept scoring.
- Over 20 batches, asynchronous scheduling reduced individual replica switches from 804 to **366**, a **54.5%** drop from the synchronized baseline. The mean time from the last scoring submission to the last result fell from **14.18 to 5.86 seconds**, down **58.7%**.
- Across 30 batches, while requests were queued, replicas spent **97.13%** of their time scoring, **2.35%** draining and **0.52%** switching.

### 3.2 Sizing the pool

We kept the student on 40 GPUs and the teachers at TP2. Starting from the same point, we ran **30 consecutive online rollout batches** for each allocation.

![Rollout duration and total GPU-hours for 8, 12 and 16 shared teacher GPUs versus 24 dedicated GPUs](/images/blog/mopd-shared-teacher/capacity.webp)

The teacher tail runs from the last scoring submission to the last result. GPU-hours cover all 30 rollouts, including time spent waiting. Percentages compare each allocation with the dedicated baseline.

| Teacher GPUs | Mean rollout | Median rollout | Mean teacher tail | Teacher GPU·h | Student GPU·h (40 GPUs) | Total GPU·h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 dedicated (8/8/8) | **199.63 s** | **195.0 s** | 4.47 s | 39.93 | 66.54 | 106.47 |
| **8 shared (one node)** | 226.93 s | 226.0 s | 32.00 s | **15.13 (−62.1%)** | 75.64 (+13.7%) | **90.77 (−14.74%)** |
| 12 shared | 210.50 s | 197.5 s | **2.94 s** | 21.05 (−47.3%) | 70.17 (+5.4%) | 91.22 (−14.33%) |
| 16 shared (two nodes) | 205.43 s | 199.5 s | 3.11 s | 27.39 (−31.4%) | 68.48 (+2.9%) | 95.87 (−9.96%) |

For a cluster allocated in whole eight-GPU nodes, **one shared node** gave us the lowest total GPU-hours.

- **Eight GPUs** freed 16 GPUs and cut teacher GPU-hours by **62.1%**. Waiting for scores raised student GPU-hours by 13.7%, but total usage still fell **14.74%**, from 106.47 to 90.77 GPU-hours. The two free nodes could return to the cluster or generate more student samples.
- **Twelve GPUs** cut the teacher tail to 2.94 seconds and used almost the same total GPU-hours as eight. The trade-off was a half-node allocation that could leave GPUs stranded. **Sixteen GPUs** saved only 5.07 seconds per batch over twelve, and total savings relative to the baseline fell to **9.96%**.

## 4. What we learned

In this workload, three 27B teachers shared eight GPUs with no observed scoring discrepancy. In-place switching took a median of **0.349 seconds** and asynchronous scheduling reduced switches by **54.5%**. With 40 student GPUs, the eight-GPU pool cut teacher GPU-hours by **62.1%** and total rollout GPU-hours by **14.74%**.

Before sharing replicas, check that the teachers use the same model configuration, tokenizer, input processing and parallel layout. For dense, MoE and multimodal models, build the delta packages offline with the serving TP layout. See the [MOPD example](https://github.com/redai-studio/Relax/tree/main/examples/on_policy_distillation/mopd) for setup instructions.
