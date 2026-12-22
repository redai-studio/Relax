# GPU 转 NPU 的显存预算与选参

仅在确认同模型和目标后端后使用。跨后端时重新核算分片和实际驻留。保留源任务的有效全局 batch、学习率和更新次数、最长输入与输出、每条 prompt 采样数、精度、训练范围和 MTP 等语义。把设备相关参数从目标 NPU 脚本重新推导，禁止按 GPU 和 NPU 标称容量比例缩放序列长度或 token 预算。

## 1. 确定每个逻辑设备有多少可用显存

1. 在可访问的目标环境核对每节点的 `npu-smi info`、调度分配、可见设备与 Ray 资源。对照[设备分配说明](../../../.github/actions/acquire-devices/README.md)，双芯片 910C 的两个逻辑设备各自核算显存，不能把整张物理卡的容量当作单个逻辑设备的上限。记录源 GPU 和目标 NPU 的型号、单设备总量及启动前可用量，统一到 GiB。没有目标机器时标记「可用 HBM 未知」，列出启动前检查命令，继续生成有依据的配置。
2. 建立角色和设备的对应关系。独占角色各自核算，共卡按同一时刻实际驻留的部分核算。逐阶段检查初始化和加载、rollout 预填充与解码、参考模型和 log-prob 前向、训练前反向、优化器更新、权重同步、评测及保存。检查卸载与重新加载交接时新旧缓冲区是否共存。
3. 对每个设备和阶段计算 `余量 = 启动前可用 HBM − 任务新增峰值 − 预留`，取所有结果的最小值。预留依据同环境峰值波动和未计入开销说明，缺项标未知。若使用整机监控的单设备已用峰值，则改用同设备总量减去该峰值和预留，避免重复扣除背景占用。仅有常驻下界时，即使下界能放下也不能判定整步可跑。

| 部分 | 如何核算最重的 rank |
| --- | --- |
| 权重、梯度、主权重和优化器 | 从实际模型配置或权重索引按张量计数，各自乘 dtype 字节数并除以 2³⁰。按层分配、TP 分片、专家归属、复制与冻结、优化器分片和卸载分别计算。MoE 使用驻留专家总量，不能拿每 token 激活参数量估算。DP/CP 不一定切权重。FSDP 计入 all-gather 和预取峰值。 |
| 激活、logits 和临时空间 | 核对实际 token 数、padding、图像展开、MTP、重计算、PP 在途微批、MoE 分发和 HCCL 缓冲。CP 后仍有算子可能物化完整序列。没有同形状实测时把未知项单列。 |
| 推理 | 每个 engine 按最重分片核对推理权重、KV 或混合模型状态缓存、并发、prefill 和 graph 工作区。`--sglang-mem-fraction-static` 约束静态池，不能当作进程总峰值或在静态池上重复加已含的权重和缓存。 |
| 主机内存 | CPU offload 同时核对每节点所有 rank 的优化器、锁页内存、加载副本和数据预取总和与容器内存限制。缺少主机余量时不可盲目增加卸载比例。 |

**算例（仅估算）**：下表四机 MTP SFT 模板给出的专家参数量约为 120.796B。在专家均摊、EP 64、ETP 1、PP 1 且 BF16 权重和 FP32 梯度完整驻留本地分片的假设下，每个 rank 仅这两项就需要 `120.796 × 10⁹ ÷ 64 × (2 + 4) ÷ 2³⁰ ≈ 10.55 GiB`。还要另计非专家层、PLE 表、激活与工作区。若目标设备启动前只剩 10 GiB，即使微批降到 1 也无法按此布局训练。

**判定**：已知下界超过可用量或已有同配置 OOM 证据时，先按第 3 节调整并重新核算。约束仍冲突则说明卡数、分片或资源缺口，不把原配置作为可运行结果。无实测或存在未知项时交付标注「显存待验证」的候选脚本，说明最可能的峰值阶段和验证方法。只有在相同环境与负载下观测到的结果才标「实测」，写明覆盖范围。

## 2. 同模型 NPU 模板索引

下表取自 Relax `998ecfcd` 的脚本参数，均为**模板值，未提供可复核的完整设备峰值记录**。按当前分支的脚本、环境变量和最终 argv 复核，不能把表作为模型白名单。点击场景查看来源。卡数按逻辑设备和实际资源布局统计，Megatron 并行列依次为 TP/PP/CP/EP。组批列中「动态」给出每设备训练 token 预算，「固定」给出 micro batch size。SGLang 列依次为每引擎设备数和静态池比例。

| 模型 | 场景 | 逻辑 NPU | 并行 | 组批 | SGLang |
| --- | --- | ---: | --- | --- | --- |
| Qwen3-4B | [共卡](../../../scripts/training/text/run-qwen3-4B-4xnpu-colocate.sh) | 4 | 4/1/1/1 | 动态 20480 | 4 / 0.8 |
| Qwen3-4B | [异步](../../../scripts/training/text/run-qwen3-4B-4xgpu-async-npu.sh) | 4 | 1/1/1/1 | 固定 1 | 1 / 0.8 |
| Qwen3-4B | [异步](../../../scripts/training/text/run-qwen3-4B-8xgpu-async-npu.sh) | 8 | 2/1/1/1 | 动态 20480 | 2 / 0.75 |
| Qwen3.5-4B | [异步 CI](../../../scripts/training/text/run-qwen35-4B-4xnpu-async.sh) | 4 | 1/1/1/1 | 固定 1 | 1 / 0.8 |
| Qwen3.5-9B | [共卡 BSHD](../../../scripts/training/text/run-qwen35-9B-4xnpu-colocate.sh) | 4 | 4/1/1/1 | 固定 1 | 4 / 0.8 |
| Qwen3.5-9B | [异步](../../../scripts/training/text/run-qwen35-9B-8xnpu-async.sh) | 8 | 4/1/1/1 | 固定 1 | 2 / 0.8 |
| Qwen3.5-9B | [共卡 MTP](../../../scripts/training/text/run_qwen35_9B_mtp_8xnpu_thd.sh) | 8 | 4/1/1/1 | 动态 10240 | 4 / 0.6 |
| Qwen3.5-9B | [共卡 THD](../../../scripts/training/text/run-qwen35-9B-8xnpu-colocate.sh) | 16 | 4/1/1/1 | 动态 10240 | 4 / 0.85 |
| Qwen3.5-9B | [共卡 CP](../../../scripts/training/text/run-qwen35-9B-16xnpu-cp.sh) | 16 | 4/1/4/1 | 动态 8192，需修正对齐 | 4 / 0.8 |
| Qwen3.5-35B-A3B | [共卡 BSHD](../../../scripts/training/text/run-qwen35-35B-A3B-8xnpu-colocate.sh) | 8 | 4/1/1/8 | 固定 1 | 8 / 0.7 |
| Qwen3.5-35B-A3B | [异步](../../../scripts/training/text/run-qwen35-35B-A3B-16xnpu-async.sh) | 16 | 4/1/1/8 | 固定 1 | 4 / 0.7 |
| Qwen3.5-35B-A3B | [共卡 THD](../../../scripts/training/text/run_qwen35-35B-A3B-16xnpu-colocate-thd.sh) | 16 | 4/2/1/8 | 动态 10240 | 8 / 0.6 |
| Qwen3.5-35B-A3B | [共卡](../../../scripts/training/text/run-qwen35-35B-A3B-16xnpu-colocate.sh) | 32 | 8/2/1/16 | 动态 20480 | 8 / 0.7 |
| Qwen3.5-35B-A3B | [双机共卡](../../../scripts/training/text/run-qwen35-35B-2node910c-colocate.sh) | 32 | 8/2/1/16 | 动态 20480 | 8 / 0.7 |
| Qwen3.5-35B-A3B | [多模态 MTP SFT](../../../scripts/training/sft/run_qwen35-35B-pokemon-sft-mtp-8xnpu.sh) | 8 | 4/1/1/8 | 动态 20480 | — |
| Qwen3.8-Flash-Next | [数学共卡](../../../scripts/training/text/run-qwen38-flash-next-dapo-math-grpo-16xnpu-colocate.sh) | 16 | 8/1/1/16 | 动态 8192 | 8 / 0.45 |
| Qwen3.8-Flash-Next | [多模态共卡](../../../examples/models/qwen3.8-flash-next/scripts/run-qwen38-flash-next-openr1mm-grpo-910c-colocate.sh) | 64 | 4/1/1/64 | 动态 10240 | 16 / 0.8 |
| Qwen3.8-Flash-Next | [四机 MTP SFT](../../../scripts/training/sft/run-qwen38-flash-next-pokemon-mtp-64xnpu.sh) | 64 | 8/1/8/64 | 动态 4096，需修正对齐 | — |
| Qwen3.8-Flash-Next | [FSDP Turbo SFT](../../../scripts/training/sft/run-qwen3.8-flash-next-sft-fsdp-turbo-128xnpu.sh) | 128 | [分片配置](../../../configs/turbo_config/qwen3_8_flash_next.yaml) | Turbo 32768 | — |

**迁移示例**：Qwen3.5-35B-A3B 的 [8 GPU 共卡脚本](../../../scripts/training/text/run-qwen35-35B-A3B-8xgpu-colocate.sh) 使用动态组批 20480，log-prob 预算 40960。对应 8 NPU 模板使用 BSHD、固定微批 1、全重计算和优化器 CPU 卸载，保留 GBS 128、最长回复 8192。模板中还有 `--max-tokens-per-gpu 10240`，它在此处不代表动态组批上限。不要得出 NPU 显存只有 GPU 一半的结论。

## 3. 按峰值来源调整

- **训练激活**：固定组批先降低微批并重算梯度累积。动态组批在容纳最长样本的前提下降低 token 预算，单独核对 log-prob 前向。再按模型支持情况增加重计算。若单样本已经超限，继续降低微批没有帮助，检查 CP、分块 logits 和序列并行。
- **常驻权重或优化器**：加载就超限时优先检查分片、临时副本和 TP/PP/EP 或 FSDP mesh。优化器更新超限时检查 master 权重、优化器分片与 CPU offload。冻结参数仍可能占用设备内存。
- **推理与交接**：prefill 超限先调分块和并发，解码时检查 KV 容量与并发，静态池过大挤压工作区时再减小比例。共卡核对引擎休眠、释放和权重同步时序。降低同时在途请求数，保持总采样数和每次更新的数据量。
- **仍然不足**：重排并行或建议增加逻辑设备。每次只改变有依据的参数，重新核对布局、有效 batch 和最长样本。未经用户确认不缩短序列、过滤长样本、降低采样数或改动训练目标。

对照 [Relax 参数校验](../../../relax/utils/arguments.py) 和 [Megatron 动态 CP](../../../relax/backends/megatron/arguments.py) 检查新脚本：

1. 开启动态组批时，训练和 log-prob 的 token 预算都必须是 `TP × data_pad_size_multiplier` 的正整数倍，后者未指定时继承训练预算。静态 CP 下训练预算乘 CP 至少覆盖显式 `rollout_max_context_len`。未显式指定时核实实际最长样本，计入提示词、回复、媒体和模板开销。动态 CP 用容纳最长上下文所需的最小 2 的幂重新验算并行。
2. 表中两处旧默认值不满足当前对齐规则。9B CP 的 8192 不是 4 × 4096 的整数倍，四机 MTP SFT 的 4096 也未对齐 8 × 4096。优先核对算子允许的 padding 粒度，保持预算时分别可评估 2048 和 512 的 multiplier。两者只满足这条算术条件，仍需验证算子与后端，禁止直接放大 token 预算来绕过报错。
3. Megatron BSHD 不开动态组批。静态 BSHD SFT 额外核对微批 1、超长处理和 CP padding，不能静默设置跳过样本。FSDP Turbo SFT 按[后端组批实现](../../../relax/backends/fsdp_turbo/data_parallel.py)核对行数 × 最长样本、微批条数和单条超限风险。Ulysses 在模型内部切分，不能将组批预算直接乘以 Ulysses 大小。检查 YAML、模型脚本和各角色 JSON 中的覆盖项。

## 4. 实测记录

### Qwen3.5-35B-A3B 在 910C 上的 BF16 推理缓存

2026-12-22 用 [16 逻辑 NPU DAPO 共卡脚本](../../../scripts/training/text/run-qwen35-35B-A3B-16xnpu-dapo-colocate.sh)和 Relax `998ecfcd` 测试。镜像标签为 `relax-qwen38-megatron-dqa-dev-hdk26_1_3-12211700`，Megatron 使用带 FP32 保留和优化器分片修复的独立副本，见[镜像预检](runtime-checks.md)。单机 8 张物理卡，每个逻辑设备 64 GiB。训练 TP4、PP2、CP1、EP8，动态组批 10240，优化器 CPU 卸载。推理使用两个 8 卡引擎、静态内存比例 0.6、BF16 SSM 缓存，训练侧 GDN 的 `A_log` 保留 FP32。

用 `npu-smi info` 每 30 秒采样。初始最重设备已用 3180 MiB。训练前 AIME 评测开始解码时，两个引擎分别有 119 和 121 条在途请求，单设备最高观测值为 51843 MiB（50.6 GiB）。该次采样剩余 13.4 GiB，尚未扣除预留。这是评测初期的观测值，不能用于推断完整训练峰值或 8 逻辑卡配置的余量。

### 同一台 910C 上的短测

以下记录使用相同的 Relax 基线和镜像、[当前仓库的完整 Megatron 补丁](../../../docker/npu_patch/megatron.patch)以及独立实验目录。按[短测步骤](runtime-checks.md#短测与恢复)运行。设备已用量是每约 5 秒采一次的 `npu-smi info` 最大值。每个逻辑 NPU 总量 64 GiB，启动时最重设备已用约 3.1 GiB。分配器数字单独提取自各 rank 的 `Step-Memory-Peak`。表中余量按观测值计算，未扣除业务预留或采样间隔内的尖峰。

| 场景 | 设备已用最大值 / GiB | 观测余量 / GiB | 训练分配器峰值 / GiB | 说明 |
| --- | ---: | ---: | ---: | --- |
| [8 卡文本 SFT](../../../scripts/training/sft/run-qwen35-35B-A3B-8xnpu-text-sft.sh) | 49.1 | 14.9 | 27.22 | 短对话 GBS 8，动态组批，更新 1 步并保存模型和优化器 |
| [8 卡文本 SFT + MTP](../../../scripts/training/sft/run-qwen35-35B-A3B-8xnpu-text-sft.sh) | 50.0 | 14.0 | 27.97 | 单层 MTP，权重 0.2，GBS 8，更新 1 步并保存 |
| [16 卡共卡 GRPO](../../../scripts/training/text/run-qwen35-35B-A3B-16xnpu-dapo-colocate.sh) | 48.8 | 15.2 | 14.16 | 两个 8 卡引擎，TP4、PP2、EP8，动态组批，GBS 32，回复上限 128 |
| [16 卡全异步 GRPO](../../../scripts/training/text/run-qwen35-35B-A3B-16xnpu-dapo-async.sh) | 50.1 | 13.9 | 34.25 | 8 卡训练、两个 4 卡推理引擎，使用仓库指定的 SGLang 及补丁，动态组批，4 轮真实 DAPO，回复上限 6144 |
| 8 卡共卡 GRPO 初测 | 59.7 | 4.3 | 27.01 | 静态池 0.7，镜像默认并发 3602；组内同奖，零梯度，未验收 |
| [8 卡共卡 GRPO](../../../scripts/training/text/run-qwen35-35B-A3B-8xnpu-dapo-colocate.sh) | 49.7 | 14.3 | 27.01 | 静态池 0.6，并发上限 256，固定微批 1，GBS 32，回复上限 128 |

两次 8 卡 GRPO 的观测最高点都在采样阶段。两轮使用的题目和实际回复长度也有变化，差值不能单独归因于某个参数。不可将短测余量外推到正式的 8192 token 回复或 AIME 评测。

### 记录方法

在用户要求实跑且有目标环境时，用同一镜像、并行和精度覆盖初始化、典型批次、最长样本和一次完整更新。RL 另看长生成与同步交接。保存、恢复或评测未覆盖时单列。对比各设备同一时间窗口的监控和下列日志，保留最重 rank 及阶段。

```bash
rg -n 'Step-Memory-Peak|Memory-Usage|turbo-wsync-peak|out of memory|OOM' "$TRAIN_LOG"
```

[内存日志实现](../../../relax/utils/memory_utils.py) 中的 `peak_allocated_GB` 和 `peak_reserved_GB` 按 GiB 计，二者不能相加。训练分配器的峰值不含所有通信和其他进程开销，`Memory-Usage` 是瞬时值。缺失计数器时记录「不可用」，低频设备采样可能漏峰。必要时参考[显存诊断](../../../docs/zh/guide/performance-tuning.md)。

记录格式：`日期 / commit 与脚本 / 镜像 / 型号与逻辑拓扑 / 角色与并行 / 精度、长度、组批、重计算、卸载、推理并发 / 启动前可用 GiB / 各阶段最重设备与已用峰值 GiB、测量方式 / 余量 / 步数、结果、日志出处`。失败也记录触发阶段。只有跑通记录而没有显存观测时，标注「训练通过，峰值未知」。保留原始模板与实测记录的区别。
