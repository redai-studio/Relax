---
title: "Relax 支持 Sampling Replay：截断采样下的 RL 训练稳定性与稀疏传输"
date: '2026-12-10'
author:
  name: 聂宇旋
  github: Echo-Nie
co_authors:
  - name: 孙火
    github: yuanlehome
cover:
  src: /images/blog/sampling-replay/cover-zh.webp
  alt: Sampling Replay in Relax
---

**Relax 支持 Sampling Replay，包括纯文本与图像多模态强化学习训练。**

Sampling Replay 延续了 **[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)** 技术报告中 Keep Sampling Mask 的思路，通过重放 Rollout 阶段的采样支持集，缓解截断采样带来的训推失配。在 Relax 中，我们将这一技术集成到 SGLang 与 Megatron 的 RL 训练链路中，并实现了稀疏支持集传输、分布式训练适配以及多模态序列对齐。

<!-- more -->

在 Qwen3.5-35B-A3B 多模态 MoE 的强化学习实验中，我们观察到：

- **稳定训练：** 在 BF16 训练与 FP8 Rollout 设置下，R3 + Sampling Replay 避免了 Vanilla 和单独使用 R3 时出现的训练后期崩盘，末段训练正确率达到 **57.72%**，与 R3 + Score Centering 的表现相近。
- **稀疏传输：** 在 4k 输出预算下，相比 Relax 中的 Score Centering 实现，Sampling Replay 将每步候选净载荷从 1,324.43 MiB 降至 19.04 MiB，约为原来的 **1/69.5**。
- **系统效率：** 样本打包与 TP 广播环节分别实现约 **3.8×** 和 **54×** 的局部加速，同时复用现有 GRPO / PPO 的策略损失形式。

Sampling Replay 的支持进一步丰富了 Relax 在训推一致性方面的技术支持，为截断采样场景提供了一条稳定、轻量的实现路径。

## 为什么需要 Sampling Replay：从路由对齐到采样对齐

训推一致性是大规模强化学习训练中的重要挑战之一。尤其是在 MoE 模型采用 FP8 Rollout 与 BF16 训练的场景下，训练与推理之间的差异可能随着策略更新不断累积，进而影响训练稳定性。

此前，Relax 已经支持了两项训推一致性技术：

- **[Rollout Routing Replay（R3）](https://arxiv.org/abs/2510.11370)：** 重放 Rollout 阶段的专家路由决策，缓解 MoE 模型在训练与推理之间的路由失配。
- **[Score Centering](https://arxiv.org/abs/2609.20807)：** 通过修正策略梯度，缓解训推分布差异引起的梯度偏移。

那么，在已经支持 R3 和 Score Centering 的基础上，为什么 Relax 仍然需要 Sampling Replay？

当 Rollout 使用 top-p 或 top-k 截断采样时，模型实际上只在经过筛选的候选 token 集合中进行采样，而训练端通常仍然基于完整词表计算概率。即使专家路由已经通过 R3 对齐，训练与推理使用的概率支持集仍然可能存在差异。

Sampling Replay 提供了一种直接的处理方式：在 Rollout 时记录采样器实际保留的候选集合，并在训练端复用相同的支持集进行概率归一化。

与 Relax 中现有的 Score Centering 实现相比，Sampling Replay 无需传输逐候选概率，也不需要额外引入策略梯度修正项。这使得 Sampling Replay 能够充分利用截断支持集的稀疏性，在保留现有策略损失形式的同时，降低候选数据的传输与处理开销。

**对 Relax 而言，支持 Sampling Replay 并不是为了替代 Score Centering，而是希望在截断采样场景下，为用户提供一种兼顾训练稳定性与系统效率的选择。**

## Sampling Replay in Relax

为了让 Sampling Replay 高效融入现有 RL 训练流程，我们在 Relax 中完成了三个方面的工程适配。

**稀疏支持集传输。** 截断采样后的有效候选集合通常具有较高的稀疏性。Relax 采用 CSR 稀疏表示进行支持集传输，避免定宽候选矩阵带来的冗余开销。在我们的 4k 系统效率测试中，每个生成位置平均仅包含 1.67 个有效候选。

**分布式训练适配。** Relax 将支持集重放集成到 Megatron Actor 的分布式计算流程中，支持 Tensor Parallelism（TP）与 Context Parallelism（CP），无需聚合完整词表即可完成支持集上的概率计算，并与现有 GRPO / PPO 训练流程兼容。

**原生多模态支持。** Relax 实现了图像多模态场景下 Rollout 与训练端的支持集位置对齐，使 Sampling Replay 能够同时应用于纯文本与标准图像输入的 RL 任务。

## 在 35B 多模态 MoE 上验证训练稳定性

我们在 Qwen3.5-35B-A3B 上进行了 OpenR1MM 的 on-policy GRPO 实验，采用 Megatron BF16 训练与 SGLang W8A8 Block FP8 Rollout，KV Cache 为 BF16，GDN SSM State 为 FP32。

采样设为 `temperature=1.0`、`top_p=0.95`、`top_k=64`，每步 64×8 条、回答上限 2k、`lr=1e-6`，对比 Vanilla、R3、R3 + Sampling Replay 和 R3 + Score Centering 四组方案。

![截断采样下的训练稳定性](/images/blog/sampling-replay/training-stability-zh.webp)

四组方案在训练前中期表现相近，训练正确率均逐步提升至 50% 以上。然而，随着训练推进，不同方案开始呈现明显的稳定性差异。

Vanilla 与单独使用 R3 的实验均在训练后期出现全词表熵快速增长、训推概率差异扩大以及训练正确率下降。其中，Vanilla 最后四步的平均正确率降至 8.98%，R3 则因训练不稳定而提前结束。

相比之下，**R3 + Sampling Replay 与 R3 + Score Centering 均保持了稳定的训练过程**，并完成了计划内的训练更新。

![OpenR1MM 截断采样训练结果](/images/blog/sampling-replay/openr1mm-results-zh.webp)

R3 + Sampling Replay 的末段训练正确率达到 **57.72%**，与 R3 + Score Centering 的 **57.44%** 表现相近，两组末段全词表熵均维持在约 0.33。

与此同时，R3 + Sampling Replay 的梯度范数与训推差异指标在训练后段未出现与崩盘基线相似的快速增长。由于不同方案的概率计算口径存在差异，相关训推差异指标主要用于观察各方案自身的训练趋势。

在本组多模态 MoE 实验中，Sampling Replay 展现了与 Score Centering 相近的训练稳定性，同时保留了现有 GRPO 的策略损失形式。

## 利用稀疏支持集降低系统开销

除了训练稳定性，Sampling Replay 在 Relax 中的另一项重要价值，是降低候选数据的传输与处理开销。

Relax 中的 Score Centering 实现采用定宽候选表示，需要传递候选 token ID 及其对应的概率信息。相比之下，Sampling Replay 结合 CSR 稀疏表示，仅需传递实际参与采样的支持集，使候选数据开销能够随有效候选数量变化，而不再依赖固定的候选矩阵宽度。

为了量化这一收益，我们在相同代码版本与硬件环境下，对 Score Centering 与 Sampling Replay 进行了 2k 和 4k 两档输出预算的系统效率测试。

![候选数据传输与端到端步耗时](/images/blog/sampling-replay/system-overhead-zh.webp)

在 4k 输出预算下，两组方案的实际平均回答长度均约为 2,650 token。在相近的生成负载下，Sampling Replay 带来了显著的候选数据处理收益：

- **69.5× 候选净载荷压缩：** 从 1,324.43 MiB 降至 19.04 MiB。
- **54× TP 广播加速：** 从 926.71 ms 降至 17.19 ms。
- **3.8× 样本打包加速：** 从 6.33 s 降至 1.67 s。

![同版训练环境下的候选传输与系统效率](/images/blog/sampling-replay/system-efficiency-zh.webp)

随着实际生成长度增加，两种实现之间的绝对开销差距进一步扩大。

在每步生成 512 条回答的实验设置下，按实际平均回答长度进行归一化，每条回答平均多生成 1,000 个 token，Score Centering 的每步候选净载荷增加约 **500.49 MiB**，而 Sampling Replay 仅增加约 **7.14 MiB**。

对于 Long CoT 和具有长轨迹的 Agentic RL 任务，稀疏支持集传输有望进一步减轻长序列带来的通信与数据处理压力。

值得注意的是，目前这些局部收益尚未转化为端到端训练加速。在 4k 输出预算下，R3 + Score Centering 与 R3 + Sampling Replay 的完整训练步耗时分别为 562.08 s 和 569.93 s，整体表现接近。后续我们将继续优化 Rollout 数据处理链路，进一步释放稀疏传输带来的系统收益。

## What's Next

随着 Routing Replay、Score Centering 和 Sampling Replay 的陆续集成，Relax 为不同模型架构、推理精度与采样策略提供了更加灵活的训练方案。对于采用 top-p / top-k 截断采样的任务，Sampling Replay 提供了一条具有较低候选数据开销的对齐路径；对于无截断的全词表采样场景，Score Centering 仍然是缓解训推失配的重要选择。

接下来，我们将继续优化 Sampling Replay 的端到端执行效率，并探索包括 [Hidden-State Sampler Replay](https://arxiv.org/pdf/2611.41862v1) 在内的其他训推一致性技术，为更大规模、更复杂的强化学习任务提供稳定而高效的基础设施支持。

**Sampling Replay 现已在 Relax 的公开功能分支中提供。欢迎社区体验、反馈并参与贡献。**

- **GitHub：** [Relax: An Asynchronous Reinforcement Learning Engine for Omni-Modal Post-Training at Scale](https://github.com/redai-studio/Relax)
- **功能实现：** [SGLang Rollout](../../../relax/utils/sampling_replay.py) · [Megatron Training](../../../relax/backends/megatron/sampling_replay.py)
- **使用指南：** [Sampling Replay Guide](../examples/algorithms.md#sampling-replay)

## 致谢

感谢 DeepSeek、Score Centering 作者以及 Miles 社区在训推一致性方向上的探索，也感谢 SGLang 和 Megatron 社区提供的基础设施支持。

我们期待与开源社区共同推动强化学习基础设施的发展。
