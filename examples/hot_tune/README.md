# 热调优（Hot-Tuning）示例

本页实验使用 `hot_tune: {mode: benchmark}`，仅用于性能测量。训练结果和检查点可能不正确，选定参数后请从头启动正式训练。

## 热调优能力总表

三种 GRPO 模式指共卡（Colocate）、全异步（Fully Async）和 Hybrid。表中 **—** 表示该端未提供此能力。不同能力可能需要不同的启动配置，当前作业可用项以 [HTTP API](./http-api.md) 返回的 `targets` 和调用点为准。

| 能力                                | SGLang Rollout                                                                                      | RL Actor（含 ActorFwd）                                                    | Megatron SFT                                                   |
| ----------------------------------- | --------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- | -------------------------------------------------------------- |
| 控制与回退                          | 统一 HTTP、版本检查、幂等提交、可逆更新回退                                                         | 同左，独立 ActorFwd 与 Actor 一起切换和回退算子                            | 同左，支持按试验结果自动回退                                   |
| 完整启停与重新接入                  | 三种模式均可重启整个引擎，恢复路由和权重。共卡要求无 GenRM                                          | 三种模式均可重启训练组，恢复模型、优化器和权重同步。独立 ActorFwd 分开启停 | —                                                              |
| 自动发现、登记和替换模块方法        | 三种模式，固定 TP 组，支持 eager 和 decode CUDA Graph 重捕获                                        | 三种模式，按 PP 阶段发现，固定布局、eager                                  | 支持                                                           |
| CUDA 扩展、自定义算子、Triton JIT   | 可重绑定的 Python 入口                                                                              | 可重绑定的 Python 入口                                                     | 可重绑定的 Python 入口                                         |
| GDN                                 | Qwen3.5 解码专项，TP 组共同校验                                                                     | 递归核、门控、选择性重计算                                                 | 同 Actor，另支持 CP 交换                                       |
| QSA                                 | 预填充选块、索引展开                                                                                | 选块后的稀疏注意力、键池化                                                 | 同 Actor                                                       |
| DSA                                 | 非融合 TopK 页表转换、KPool 尾部内核                                                                | 稀疏注意力和索引器局部方法                                                 | 同 Actor                                                       |
| 其他稀疏或线性 Attention            | 无缓存副作用的兼容方法                                                                              | 无状态、无集合通信的本地方法                                               | 符合调用约定的模块方法                                         |
| 并行布局                            | Hybrid、全异步按实际 GPU 布局切 TP，联动副本数                                                      | 三种模式均可重建训练组，切 TP/CP/EP/ETP，固定卡数和 PP                     | 整组切 TP/CP/EP/ETP，DP 联动，PP 固定。进程内可单独切 CP 或 EP |
| 打包与每卡 token 预算               | —                                                                                                   | Hybrid 支持两项，全异步仅支持预算                                          | 支持两项                                                       |
| RoPE、Bias-Dropout-Add、SwiGLU 融合 | —                                                                                                   | 仅 Hybrid                                                                  | 支持，另有 CE、Linear CE、SwiGLU 专项试验                      |
| 优化器 `step` 替换                  | —                                                                                                   | 仅 Hybrid                                                                  | 支持，设备不变                                                 |
| 请求并发与引擎配置                  | Hybrid、全异步可调并发、请求上限、预填充、调度策略和显存比例。部分变更重建副本                      | —                                                                          | —                                                              |
| 模式专属调度                        | 共卡可调配 GenRM 副本、DP Attention 和分时切换。全异步支持路由灰度。Hybrid 可调补样量和权重同步间隔 | —                                                                          | —                                                              |
| 性能评估                            | 探测耗时                                                                                            | 本地算子耗时比上限                                                         | 多步吞吐、峰值显存门槛                                         |
| 同布局重置与重放                    | —                                                                                                   | —                                                                          | 常驻进程恢复初态，按缓存批次重放原生实现或候选                 |
| Torch、Straggler 与输入采集         | —                                                                                                   | 三种模式的 Actor 训练进程                                                  | 支持                                                           |
| Nsight Systems 按需采集             | —                                                                                                   | 三种模式仅 Actor，独立 ActorFwd 不参与                                     | 支持                                                           |

共卡和 Hybrid 的策略前向与训练共享 Actor。全异步按需部署独立 ActorFwd，独立部署的 Advantages 也支持[完整启停](./http-api.md#完整停止和重启角色)。角色重启须满足[恢复条件](../../docs/zh/guide/inference-recovery.md#role-restart)。SFT 整组布局试验从固定初始权重开始。

[Nsight Systems 采集](./http-api.md#在-grpo-actor-和-sft-中按需采集-nsight-systems)需要启动前指定 rank。GRPO 使用 `hot_tune.nsys_ranks`，SFT 使用 `sft_updates.nsys_ranks`。启动后可通过 HTTP 按训练步、算子和前反向发起采集、查询报告或取消。采集步不参与性能计分。

[SFT 同布局重放](./http-api.md#同布局-sft-从初态复验)仅用于 benchmark。重置会丢弃当前训练进度，要求从固定 HF 权重启动并预留 CPU 内存。

[内核替换](./http-api.md#发现并替换内核)只覆盖可重绑定的调用点，不能直接覆写已加载的动态库或全局 dispatcher 注册。涉及缓存写入、通信或工作区变化时需专门适配。Rollout 通用算子、GDN 专项、路由灰度、请求池预留和 TP 切换使用不同启动配置。共卡的通用算子更新与 GenRM 副本调配分开启用。

## 跑通一次更新

第一次运行可以先调每卡打包预算，再试算子或推理布局。三个 Tier 按变更时保留的运行状态划分，见[官网的三个驻留层级](../../docs/zh/guide/hot-tuning.md#三个驻留层级)。

下面的示例均使用单机八卡。请在空闲专用节点或进程隔离的容器里，从 Relax 仓库根目录运行命令。第一个终端启动训练，第二个终端在 Ray 头节点提交变更并查看回执。

| 示例                                                                                        | 准备材料                                            | 操作与预期结果                                                                                                                                                                                                                                                                           |
| ------------------------------------------------------------------------------------------- | --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Tier 1** · [调整打包预算](./sft-operator-updates/configuration.md#按实验编号运行固定对照) | 与下面的监督微调（SFT）算子示例使用同一份模型和数据 | 用[打包示例脚本](./sft-operator-updates/qwen3.5-9b-opensearch-vl-l0.sh)启动作业，再用[对照客户端](./sft-operator-updates/drive_fixed_trial.py)将每卡预算从 24,576 个 token 调到 32,768，再恢复原值。训练进程和算子不变。                                                                 |
| **Tier 2** · [SFT 期间替换交叉熵算子](./sft-operator-updates/README.md)                     | Qwen3.5-9B 权重、预处理好的 OpenSearch-VL 32K 数据  | 用[在线算子配置](./sft-operator-updates/qwen3.5-9b-opensearch-vl-runtime-l1.yaml)运行 [SFT 启动脚本](./sft-operator-updates/run-qwen3.5-9b-opensearch-vl.sh)。[试验客户端](./sft-operator-updates/drive_operator_trial.py)在真实训练步测量候选算子，检查损失和梯度范数，随后恢复原算子。 |
| **Tier 3** · [切换 Rollout 张量并行度并回退](./rollout-updates/README.md)                   | Qwen3-4B 权重、DAPO Math 的 JSONL 数据              | 启动[全异步训练作业](./rollout-updates/scripts/run-qwen3-4B-8xgpu.sh)，再运行 [TP 切换客户端](./rollout-updates/switch_tp.py)。查看回执，确认四个 TP1 副本切成两个 TP2 副本，回退后恢复为四个 TP1 副本。                                                                                 |

文件名里的 `l0`、`l1` 是既有脚本和配置的编号。上表的打包脚本带 `l0`，对应 Tier 1。交叉熵配置带 `runtime-l1`，对应 Tier 2。运行命令时按表中路径使用原文件名。

要试用方法替换、算子融合、重计算或其他并行布局，见 [SFT 配置示例](./sft-operator-updates/configuration.md)。编写自己的客户端时，可查 [HTTP 接口手册](./http-api.md)中的鉴权方式、候选字段、提交条件和回执状态。

若要修改 Megatron 训练实现或 SGLang 引擎源码，可在符合条件的 GRPO 作业中[完整停止和重启角色](./http-api.md#完整停止和重启角色)。一次只重建目标角色，其他服务保留实例并暂停消费。开始前请查看[适用条件和样本丢弃风险](../../docs/zh/guide/inference-recovery.md#role-restart)。

## 如何比较更新效果

- [SFT 算子对照](./sft-operator-updates/results.md)在同一作业中交替运行原生和候选实现。比较吞吐前，先核对损失、梯度范数和各 rank 的执行回执，排除预热、切换和性能采集步。
- [Rollout TP 切换](./rollout-updates/results.md)分别记录切换和回退的耗时。比较生成速度时，等新副本恢复服务后再计时。
