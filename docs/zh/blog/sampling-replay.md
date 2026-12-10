---
title: "Sampling Replay：截断采样下的 RL 训练稳定性与稀疏传输"
date: '2026-12-10'
author:
  name: 聂宇旋
  github: Echo-Nie
co_authors:
  - name: 孙火
    github: yuanlehome
cover:
  src: /images/blog/sampling-replay/cover.webp
  alt: 在 SGLang 与 Megatron 之间传输采样候选，Score Centering 传递定宽候选及概率，Sampling Replay 传递稀疏索引和偏移。
---

在 Qwen3.5-35B-A3B 的 OpenR1MM 实验中，让训练端重放采样器实际保留的候选 token 后，模型完成了 100 步更新，末 20 步训练正确率为 **57.72%**。另一组 4k 输出预算对照中，每步候选净载荷从 **1,324.43 MiB 降到 19.04 MiB**。传输和打包变快了，但完整训练步没有提速。

<!-- more -->

## 为什么专家路由对齐之后，还要对齐采样？

SGLang 生成一个 token 前，会按 top-k 和 top-p 筛选候选词，再在保留下来的集合内采样。假设某个位置只剩一个词，采样器选中它的概率就是 1。但如果 Megatron 在完整词表上重新计算这个词的概率，分母里还包括采样器已经排除的词。即使两端选择了相同的 MoE 专家，这两个概率也可能不同。

[Rollout Routing Replay（R3）](https://arxiv.org/abs/2510.11370)重放专家选择，解决的是 MoE 路由差异。[Score Centering（SC）](https://arxiv.org/abs/2609.20807)利用生成端的候选概率修正策略梯度。**Sampling Replay（SR）**沿用 [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) 的 *Keep Sampling Mask* 思路。SGLang 记录每个生成位置真正留下的词表 ID，Megatron 在同一组 ID 上归一化 Actor 的 logits，再计算所选 token 的条件对数概率。GRPO 和 PPO 可以继续使用各自的优势估计与裁剪目标。

## 从采样器到训练端，传什么、怎样对齐？

- **按位置记录稀疏支持集。** Rollout 为每条回答打包两个数组。一个连续存放候选 token ID，另一个记录各生成位置在数组中的起止偏移。这种 CSR 表示无需填充到固定宽度，也无需为每个候选额外传递概率。在这次 4k 预算测试中，每个生成位置平均只保留 1.67 个候选。
- **在分片上计算概率。** Megatron 按上下文并行（CP）分片取出对应位置的候选，在张量并行（TP）的词表分片上完成条件归一化，无需聚合完整词表。
- **对齐图像提示词。** 含图像的提示词会展开成更多 token。标准 SGLang rollout 路径会校验展开后的提示词与训练端处理结果，让第一行候选恰好对应回答的第一个 token。

本文的传输测量使用 CSR 直传。公开的[实现 PR #952](https://github.com/redai-studio/Relax/pull/952) 还提供引用交付方式：支持集存在 Replay Manager 中，TransferQueue 样本行只携带引用。下文的 19.04 MiB 指候选数据本身，不能把引用描述符的大小当作这些数据的大小。

## OpenR1MM 上的四组训练

我们在 Qwen3.5-35B-A3B 上运行 on-policy GRPO。Megatron 以 BF16 训练，SGLang rollout 使用 W8A8 Block FP8，KV cache 为 BF16，GDN SSM 状态为 FP32。每步包含 64 个提示词，每个生成 8 条回答，回答上限 2k token。采样温度为 1.0，top-p 为 0.95，top-k 为 64，学习率为 `1e-6`。四组实验比较 Vanilla、仅 R3、R3 + SR 和 R3 + SC。

![四组方法的训练正确率、全词表熵、梯度范数、训推失配 K3 KL、对数概率绝对差与回答长度随更新步的变化](/images/blog/sampling-replay/training-stability.webp)

步数从 0 开始。R3 在 96 次更新后提前结束，第 80–99 步的统计只含已完成的步骤。第 60–79 步，四组训练正确率都超过了 50%。Vanilla 随后出现熵和训推概率差异快速增长，最后四步平均正确率降到 8.98%。R3 单独使用时也出现了后期退化。

![OpenR1MM 四组训练的更新数、正确率和熵。第 80–99 步，R3 + Sampling Replay 和 R3 + Score Centering 的训练正确率分别为 57.72% 和 57.44%。](/images/blog/sampling-replay/openr1mm-results.webp)

::: details 查看训练结果数据表

| 方法 | 完成更新数 | 第 60–79 步训练正确率 | 第 80–99 步训练正确率 | 第 80–99 步全词表熵 |
| --- | ---: | ---: | ---: | ---: |
| Vanilla | 100 | 55.39% | 37.64% | 5.81 |
| R3 | 96 | 53.33% | 15.50% | 8.32 |
| R3 + Sampling Replay | 100 | 55.43% | **57.72%** | 0.33 |
| R3 + Score Centering | 100 | 55.93% | **57.44%** | 0.33 |

:::

R3 + SR 和 R3 + SC 都完成了计划中的更新，后段全词表熵约为 0.33。这里的正确率来自训练样本。观察失配指标时也要区分归一化口径：SR 的 Actor 概率按采样支持集归一化，SC 的对应日志按全词表归一化。曲线适合用来观察各自随时间的变化，不宜直接比较两条曲线的绝对高度。

## 候选净载荷缩小了 69.5 倍，完整训练步用了多久？

在相同的代码版本和硬件环境下，我们分别用 2k 和 4k 的回答上限，对比了 R3 + SC 与 R3 + SR。每步生成 512 条回答。排除预热后，2k 组取第 1–5 步的均值，4k 组取第 1–3 步的均值。以下时间和净载荷均按训练步统计。

![两档输出预算下的候选净载荷、样本打包、TP 广播与完整训练步耗时对比](/images/blog/sampling-replay/system-cost.webp)

4k 组的实际平均回答长度都约为 2,650 token。在这个负载下，SR 的候选净载荷约为 SC 的 **1/69.5**，样本打包约快 **3.8 倍**，TP 广播约快 **54 倍**。但一步训练仍需要 **569.93 秒**，SC 为 **562.08 秒**。这组结果支持稀疏传输降低局部开销，还不能据此预期端到端加速。

![在 2k 和 4k 输出预算下的系统效率。4k 时，Sampling Replay 的候选净载荷缩小 69.5 倍，完整训练步耗时 569.93 秒。](/images/blog/sampling-replay/system-efficiency.webp)

::: details 查看系统效率数据表

| 方法 | 输出预算 | 平均 token / 回答 | 候选净载荷（MiB） | 样本打包（s） | TP 广播（ms） | 完整训练步（s） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R3 + SC | 2k | 1,635.16 | 818.38 | 3.80 | 671.78 | 439.66 |
| R3 + SR | 2k | 1,642.12 | 11.79 | 1.20 | 15.59 | 440.49 |
| R3 + SC | 4k | 2,646.27 | 1,324.43 | 6.33 | 926.71 | 562.08 |
| R3 + SR | 4k | 2,658.53 | 19.04 | 1.67 | 17.19 | 569.93 |
| 输出预算为 4k 时的比值（SC / SR） | 4k | — | 69.5× | 3.8× | 54× | — |

:::

两档预算也能帮助估计长度带来的额外开销。按各自实际平均回答长度的差值折算，每条回答多生成 1,000 个 token，SC 每步增加约 **500.49 MiB** 候选数据、**2.51 秒**打包和 **252.13 毫秒** TP 广播；SR 的相应增量为 **7.14 MiB**、**0.46 秒**和 **1.57 毫秒**。这是两个实测点之间的增量，长思维链和 Agentic 轨迹上的收益仍需单独验证。

## 如何试用

截至 2026 年 12 月 10 日，实现和指南均在公开 PR 中评审。可查看 [Sampling Replay 实现](https://github.com/redai-studio/Relax/pull/952)与[中文使用指南](https://github.com/Echo-Nie/Relax/blob/d1bebb4fe7bd395ab76e028433b93bfb1fce2332/docs/zh/examples/algorithms.md#sampling-replay)。该实现针对标准 SGLang 的文本与图像 rollout，需使用 PyTorch 采样后端和正整数 top-k。对未做截断的全词表采样，可参阅 [Score Centering](../examples/algorithms.md#score-centering-sc)。

后续工作包括优化端到端执行效率，以及探索 [Hidden-State Sampler Replay](https://arxiv.org/pdf/2611.41862v1)。感谢 DeepSeek、Score Centering 作者、Miles 社区，以及 SGLang 和 Megatron 社区。
