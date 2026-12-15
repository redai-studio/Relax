---
title: 'Sampling Replay in Relax: Stabilizing RL Training under Truncated Sampling with Sparse Transfers'
date: '2026-12-10'
author:
  name: 聂宇旋
  github: Echo-Nie
co_authors:
  - name: 孙火
    github: yuanlehome
cover:
  src: /images/blog/sampling-replay/cover-en.webp
  alt: Sampling Replay in Relax
---

**Relax now supports Sampling Replay for both text-only and vision-language reinforcement learning.**

Inspired by the Keep Sampling Mask approach in the **[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)** technical report, Sampling Replay addresses training-inference mismatch under truncated sampling by replaying the exact rollout sampling support set during training. In Relax, we have integrated this mechanism across the SGLang and Megatron RL pipeline, featuring sparse support-set transfers, distributed training compatibility, and multimodal sequence alignment.

<!-- more -->

In our RL experiments with the Qwen3.5-35B-A3B multimodal MoE model, we observed:

- **Training Stability:** Under BF16 training and FP8 rollout, R3 + Sampling Replay prevents the late-stage collapse seen in Vanilla and R3-only runs, reaching **57.72%** final-stage accuracy—matching R3 + Score Centering.
- **Sparse Transfers:** At a 4k output budget, Sampling Replay slashes per-step candidate payload from 1,324.43 MiB to 19.04 MiB compared to Relax’s Score Centering implementation—a **69.5×** reduction.
- **System Efficiency:** Sample packing and TP broadcast achieve **3.8×** and **54×** local speedups, respectively, while keeping standard GRPO/PPO policy loss formulations intact.

With Sampling Replay, Relax expands its suite of training-inference consistency techniques, offering a lightweight and robust approach for RL workflows relying on truncated sampling.

## Why Sampling Replay: From Routing Alignment to Sampling Alignment

Maintaining training-inference consistency is a core challenge in large-scale RL. This is particularly acute for MoE models running FP8 rollouts alongside BF16 training, where small numerical discrepancies compound across policy updates and destabilize training.

Previously, Relax introduced two mechanisms to address this mismatch:

- **[Rollout Routing Replay (R3)](https://arxiv.org/abs/2510.11370):** Replays expert routing decisions from the rollout phase to eliminate routing divergence in MoE models.
- **[Score Centering](https://arxiv.org/abs/2609.20807):** Applies a policy gradient correction term to counteract bias introduced by training-inference distribution shifts.

With R3 and Score Centering already in place, why add Sampling Replay?

When rollouts use top-p or top-k truncated sampling, tokens are drawn exclusively from a filtered subset of candidates, whereas the training pass typically computes probabilities over the full vocabulary. Even when expert routing is aligned via R3, the active probability support sets between inference and training still diverge.

Sampling Replay addresses this directly: it records the active candidate set retained by the sampler during rollout and reuses that exact support set to normalize probabilities during training.

Unlike Relax’s Score Centering implementation, Sampling Replay requires neither per-candidate probability transfers nor modifications to the policy gradient objective. By exploiting the natural sparsity of truncated support sets, it significantly cuts communication and data-processing overhead without altering existing loss formulations.

**Rather than replacing Score Centering, Sampling Replay gives Relax users an alternative built specifically for truncated sampling—balancing training stability with minimal system overhead.**

## Sampling Replay in Relax

To integrate Sampling Replay seamlessly into our RL pipeline, we introduced three key system capabilities in Relax:

**Sparse Support-Set Transfer.** Truncated sampling produces highly sparse candidate sets. Relax encodes these support sets using Compressed Sparse Row (CSR) format, eliminating the padding overhead of fixed-width candidate matrices. In our 4k efficiency benchmarks, each generated token position contained an average of just 1.67 active candidates.

**Distributed Training Compatibility.** We integrated support-set replay directly into the Megatron Actor’s distributed execution path. It supports both Tensor Parallelism (TP) and Context Parallelism (CP), computing probabilities over the support set without gathering full-vocabulary logits, and works out of the box with existing GRPO and PPO pipelines.

**Native Multimodal Support.** Relax aligns support-set token positions between rollout and training across vision-language inputs, enabling Sampling Replay for both text-only and standard multimodal RL tasks.

## Validating Training Stability on a 35B Multimodal MoE

We evaluated on-policy GRPO on Qwen3.5-35B-A3B using the OpenR1MM dataset, pairing Megatron BF16 training with SGLang W8A8 Block FP8 rollouts (BF16 KV Cache, FP32 GDN SSM State).

Sampling was configured with `temperature=1.0`, `top_p=0.95`, and `top_k=64`, using a batch of 64×8 rollouts per step, a 2k response length cap, and `lr=1e-6`. We compared four setups: Vanilla, R3, R3 + Sampling Replay, and R3 + Score Centering.

![Training Stability under Truncated Sampling](/images/blog/sampling-replay/training-stability-en.webp)

All four runs progressed similarly during early and mid-training, steadily climbing past 50% accuracy. Later in training, however, their stability diverged sharply.

Both Vanilla and R3-only runs suffered late-stage collapse, marked by surging full-vocabulary entropy, widening training-inference divergence, and plummeting accuracy. Vanilla dropped to 8.98% average accuracy over its final four steps, while the R3-only run had to be terminated early due to instability.

In contrast, **both R3 + Sampling Replay and R3 + Score Centering remained stable** through the entire training schedule.

![OpenR1MM Truncated Sampling Results](/images/blog/sampling-replay/openr1mm-results-en.webp)

R3 + Sampling Replay reached **57.72%** final-stage accuracy—on par with R3 + Score Centering (**57.44%**) —while keeping full-vocabulary entropy steady around 0.33.

Furthermore, R3 + Sampling Replay avoided the late-stage spikes in gradient norm and training-inference divergence seen in the collapsed baselines. (Note: because each method normalizes probabilities differently, divergence metrics are primarily used to track relative stability within each run.)

In this multimodal MoE benchmark, Sampling Replay matches the training stability of Score Centering while preserving the standard GRPO policy loss.

## Cutting System Overhead via Sparse Support Sets

Beyond stability, Sampling Replay substantially reduces the overhead of transferring and processing candidate token data.

Relax’s Score Centering implementation uses a fixed-width candidate representation, requiring both candidate token IDs and their corresponding probabilities to be transferred. By pairing Sampling Replay with CSR sparse encoding, Relax transmits only the active support set—scaling communication cost with the actual number of retained candidates rather than a fixed matrix width.

To quantify these gains, we benchmarked Score Centering against Sampling Replay at 2k and 4k output budgets on identical code revisions and hardware.

![Candidate Transfer and End-to-End Step Latency](/images/blog/sampling-replay/system-overhead-en.webp)

At the 4k output budget, both methods generated an average response length of roughly 2,650 tokens. Under this comparable workload, Sampling Replay delivered substantial data-handling improvements:

- **69.5× Candidate Payload Reduction:** Dropped from 1,324.43 MiB to 19.04 MiB per step.
- **54× Faster TP Broadcast:** Reduced from 926.71 ms to 17.19 ms.
- **3.8× Faster Sample Packing:** Cut from 6.33 s to 1.67 s.

![Candidate Transfer and System Efficiency under Identical Environment](/images/blog/sampling-replay/system-efficiency-en.webp)

As response lengths grow, the absolute overhead gap widens further.

With 512 rollouts per step, normalizing by average response length shows that every additional 1,000 generated tokens per response adds **500.49 MiB** of candidate payload per step under Score Centering, compared to just **7.14 MiB** with Sampling Replay.

For Long-CoT reasoning and long-horizon agentic RL tasks, sparse support-set transfers offer a clear path to relieving communication and memory bottlenecks on long sequences.

It is worth noting that these local speedups do not yet translate into end-to-end step-time reductions: at the 4k budget, total step times for R3 + Score Centering and R3 + Sampling Replay were 562.08 s and 569.93 s, respectively. Optimizing the rollout data-processing pipeline to unlock end-to-end gains from sparse transfers is a key focus of our upcoming work.

## What's Next

With Routing Replay, Score Centering, and Sampling Replay now integrated, Relax offers flexible alignment strategies across diverse model architectures, inference precisions, and sampling regimes. For workflows using top-p or top-k truncated sampling, Sampling Replay provides a low-overhead alignment path; for untruncated full-vocabulary sampling, Score Centering remains a viable option for mitigating training-inference mismatch.

Next, we will focus on optimizing the end-to-end execution efficiency of Sampling Replay and exploring emerging consistency techniques such as [Hidden-State Sampler Replay](https://arxiv.org/pdf/2611.41862v1) to further strengthen Relax for large-scale RL.

**Sampling Replay is now available on Relax’s public feature branch. We invite the community to try it out, share feedback, and contribute.**

- **GitHub:** [Relax: An Asynchronous Reinforcement Learning Engine for Omni-Modal Post-Training at Scale](https://github.com/redai-studio/Relax)
- **Implementation:** [SGLang Rollout](../../../relax/utils/sampling_replay.py) · [Megatron Training](../../../relax/backends/megatron/sampling_replay.py)
- **Documentation:** [Sampling Replay Guide](../examples/algorithms.md#sampling-replay)

## Acknowledgments

We thank the DeepSeek team, the Score Centering authors, and the Miles community for their pioneering work on training-inference consistency, as well as the SGLang and Megatron communities for their foundational infrastructure.

We look forward to continuing to build open-source RL infrastructure alongside the community.
