---
title: "Sampling Replay in Relax: Stable RL with truncated sampling and sparse transfers"
date: '2026-12-10'
author:
  name: 聂宇旋
  github: Echo-Nie
co_authors:
  - name: 孙火
    github: yuanlehome
cover:
  src: /images/blog/sampling-replay/cover.webp
  alt: Score Centering sends fixed-width candidates and probabilities from rollout to training. Sampling Replay sends sparse token IDs and offsets.
---

On OpenR1MM, a Qwen3.5-35B-A3B run that replayed the sampler’s surviving tokens finished all 100 updates with **57.72% training accuracy** over the final 20. In a separate experiment with a 4k response budget, the candidate payload fell from **1,324.43 MiB to 19.04 MiB per step**. Packing and communication got faster, but the full training step did not.

<!-- more -->

## Why replay sampling after replaying expert routes?

Before SGLang generates a token, top-k and top-p filtering narrow the set of words it can select. If only one word survives, the sampler selects it with probability one. If Megatron then scores that word over the full vocabulary, the denominator includes words the sampler had already ruled out. The two probabilities can differ even when both engines select the same MoE experts.

[Rollout Routing Replay (R3)](https://arxiv.org/abs/2510.11370) replays expert choices to address routing differences. [Score Centering (SC)](https://arxiv.org/abs/2609.20807) uses rollout candidate probabilities to correct policy-gradient drift. **Sampling Replay (SR)** follows the *Keep Sampling Mask* approach from [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556). SGLang records the vocabulary IDs that survive filtering at each position. Megatron normalizes the actor’s logits over those same IDs to obtain the conditional log-probability of the sampled token. GRPO and PPO keep their existing advantage estimators and clipped objectives.

## What travels from the sampler to the trainer?

- **Sparse candidate IDs and offsets.** Rollout packs two arrays per response. One holds the IDs of all surviving candidates. The other marks where each position’s candidates begin and end. This compressed sparse row (CSR) representation requires no padding to a fixed width and no separate probability for each candidate. In the 4k benchmark, only 1.67 candidates survived per generated position on average.
- **Probabilities computed across shards.** Each Megatron context-parallel (CP) shard selects the candidate rows for its positions. The trainer computes the conditional normalization across tensor-parallel (TP) vocabulary shards without gathering the full vocabulary.
- **Alignment for image prompts.** An image can expand to many prompt tokens. The standard SGLang rollout path checks the expanded prefix against the training processor so that the first candidate row lines up with the first response token.

The transfer measurements below used direct delivery of CSR data. The [implementation in PR #952](https://github.com/redai-studio/Relax/pull/952) also supports storing that data in Replay Manager and passing references in TransferQueue rows. The 19.04 MiB figure measures the candidate payload itself. A reference descriptor measures only how much the queue needs to identify it.

## Four training runs on OpenR1MM

We trained Qwen3.5-35B-A3B with on-policy GRPO. Megatron used BF16 training and SGLang used W8A8 block FP8 rollout, a BF16 KV cache and FP32 GDN SSM state. Each update used 64 prompts with eight responses per prompt and a 2k-token cap per response. We set temperature to 1.0, top-p to 0.95, top-k to 64 and the learning rate to `1e-6`. The four runs used Vanilla, R3 alone, R3 + SR and R3 + SC.

![Training accuracy, full-vocabulary entropy, gradient norm, mismatch K3 KL, absolute log-probability difference and response length across the four runs](/images/blog/sampling-replay/training-stability.webp)

Steps are zero-indexed. R3 stopped after 96 updates, so its final-window statistics use only the completed steps. All four runs averaged over 50% training accuracy in steps 60–79. Later, full-vocabulary entropy and the difference between training and rollout probabilities rose sharply for Vanilla. Its accuracy averaged 8.98% over its last four steps. R3 alone also degraded late in training.

![OpenR1MM updates, accuracy and entropy for four methods. Over steps 80–99, training accuracy was 57.72% with R3 + Sampling Replay and 57.44% with R3 + Score Centering.](/images/blog/sampling-replay/openr1mm-results.webp)

::: details View training results in English

| Method | Completed updates | Training accuracy, steps 60–79 | Training accuracy, steps 80–99 | Full-vocabulary entropy, steps 80–99 |
| --- | ---: | ---: | ---: | ---: |
| Vanilla | 100 | 55.39% | 37.64% | 5.81 |
| R3 | 96 | 53.33% | 15.50% | 8.32 |
| R3 + Sampling Replay | 100 | 55.43% | **57.72%** | 0.33 |
| R3 + Score Centering | 100 | 55.93% | **57.44%** | 0.33 |

:::

R3 + SR and R3 + SC both finished the planned updates, with late full-vocabulary entropy around 0.33. Accuracy here is measured on training samples. The mismatch metrics also need care when comparing runs. SR normalizes the actor probability over the sampling support, while the corresponding SC log uses the entire vocabulary. The trajectories show how each run evolves, but their absolute heights have different denominators.

## A 69.5-fold smaller payload. What happened to step time?

Using the same code version and hardware, we compared R3 + SC with R3 + SR at response caps of 2k and 4k tokens. Each step generated 512 responses. After warm-up, we averaged steps 1–5 for the 2k runs and steps 1–3 for the 4k runs. Times and payload sizes in the table are per training step.

![Candidate bytes, sample packing time, TP broadcast time and full step time under 2k and 4k response budgets](/images/blog/sampling-replay/system-cost.webp)

Both 4k runs averaged about 2,650 generated tokens per response. At that load, SR used about **1/69.5** of the candidate bytes, packed samples about **3.8×** faster and completed TP broadcast about **54×** faster. A complete step still took **569.93 seconds** with SR and **562.08 seconds** with SC. The savings were local to candidate handling.

![System efficiency at 2k and 4k response caps. At 4k, Sampling Replay reduced the candidate payload by a factor of 69.5 and took 569.93 seconds per full step.](/images/blog/sampling-replay/system-efficiency.webp)

::: details View system efficiency data in English

| Method | Response cap | Mean tokens per response | Candidate payload (MiB) | Sample packing (s) | TP broadcast (ms) | Full step (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R3 + SC | 2k | 1,635.16 | 818.38 | 3.80 | 671.78 | 439.66 |
| R3 + SR | 2k | 1,642.12 | 11.79 | 1.20 | 15.59 | 440.49 |
| R3 + SC | 4k | 2,646.27 | 1,324.43 | 6.33 | 926.71 | 562.08 |
| R3 + SR | 4k | 2,658.53 | 19.04 | 1.67 | 17.19 | 569.93 |
| Ratio at 4k (SC / SR) | 4k | — | 69.5× | 3.8× | 54× | — |

:::

We also normalized the change between the two budgets by the change in actual mean response length. For each additional 1,000 tokens per response, SC added **500.49 MiB** of payload, **2.51 seconds** of packing and **252.13 milliseconds** of TP broadcast per step. SR added **7.14 MiB**, **0.46 seconds** and **1.57 milliseconds**, respectively. These increments describe the two measured points. Long reasoning traces and agentic trajectories would need their own benchmarks.

## Trying the feature branch

As of December 10, 2026, both the implementation and the guide are under public review. See the [Sampling Replay implementation](https://github.com/redai-studio/Relax/pull/952) and the [English usage guide](https://github.com/Echo-Nie/Relax/blob/d1bebb4fe7bd395ab76e028433b93bfb1fce2332/docs/en/examples/algorithms.md#sampling-replay). The implementation covers standard SGLang text and image rollouts with the PyTorch sampler and a positive top-k. For full-vocabulary sampling without truncation, see [Score Centering](../examples/algorithms.md#score-centering-sc).

Future work includes improving end-to-end execution time and exploring [Hidden-State Sampler Replay](https://arxiv.org/pdf/2611.41862v1). We thank DeepSeek, the authors of Score Centering, the Miles community, and the SGLang and Megatron communities.
