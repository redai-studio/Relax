# 热调优（Hot-Tuning）示例

[快速开始](./quickstart.md) · [SFT 配置](./sft-operator-updates/benchmark.yaml) · [GRPO 配置](./rollout-updates/benchmark.yaml) · [Swagger UI](https://redai-studio.github.io/Relax/zh/api/hot-tuning.html) · [HTTP API](./http-api.md) · [扩展 Tier 1、2、3](./extending.md)

启动前在 YAML 里选定 `hot_tune.mode`。正式训练选 `runtime`。用 `benchmark` 筛选配置后，请从头启动正式训练。

| 模式        | 开放范围                                                                                           | 训练状态与精度                                                                                   |
| ----------- | -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `runtime`   | **Tier 1**。SFT 和 GRPO 组批、Rollout 请求并发、Hybrid 补样量和推权间隔、SGLang 预留池内的调度上限 | 在批次或同步边界更新，不重启进程，保留模型、优化器和训练进度。保持全局批量和配置的策略滞后上限。 |
| `benchmark` | **Tier 1、2、3**。另可替换算子、重建训练组或推理副本、独立启停角色                                 | 用于性能试验，不保证训练精度或检查点正确性。                                                     |

实际开放项取决于后端和部署。参见 [Tier 1 启用方式与上限](./http-api.md#作业模式)。调整组批可能改变浮点累加顺序，调整采样或推权可能改变样本和策略版本，不能据此承诺不同配置的收敛曲线相同。

## 在线更新能力矩阵（Tier 1）

以下能力在 `runtime` 和 `benchmark` 中都可用。超出在线更新范围时，`runtime` 拒绝请求，不会自动重启角色。

| 目标                                    | 可调参数                  | 生效条件与限制                                                           |
| --------------------------------------- | ------------------------- | ------------------------------------------------------------------------ |
| SFT · `sft.packing`                     | 每卡 token 预算、打包策略 | 动态组批，训练步边界生效，预算不超过启动值                               |
| RL · `megatron.packing`                 | 每卡 token 预算、打包策略 | 训练与前向预算联动。全异步仅调预算，有独立 ActorFwd 时在推权边界共同切换 |
| Rollout · `rollout.request_concurrency` | 每副本请求并发            | 不超过启动上限，支持共卡、全异步、Hybrid 和 Rollout-only                 |
| Hybrid · `rollout.refill`               | 每次补样量                | 新采样窗口生效，至少覆盖一个 Rollout batch，训练批量不变                 |
| Hybrid · `rollout.weight_sync`          | 推权间隔                  | 仅限未卸载 Rollout 的作业，不超过 `max(1, max_staleness)`                |
| SGLang · `sglang.engine`                | `max_running_requests`    | 预留池内原地调整，支持 EAGLE 和按 DP 副本灰度、推全、回退                |

## 热调优能力总表

下表为 `benchmark` 的完整范围。Tier 2 在现有进程中替换局部计算，Tier 3 重建训练组或推理副本。

三种 GRPO 模式指共卡（Colocate）、全异步（Fully Async）和 Hybrid。表中 **—** 表示该端未提供此能力。不同能力可能需要不同的启动配置，当前作业可用项以 [HTTP API](./http-api.md) 返回的 `targets` 和调用点为准。

| 能力                                                                     | SGLang Rollout                                                                                      | RL Actor（含 ActorFwd）                                                                       | Megatron SFT                                                                                                                        |
| ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| 控制与回退                                                               | 统一 HTTP、版本检查、幂等提交、可逆更新回退                                                         | 同左，独立 ActorFwd 与 Actor 一起切换和回退算子                                               | 同左，支持按试验结果自动回退                                                                                                        |
| [按 DP 副本灰度、推全和回退](./http-api.md#按-rollout-dp-副本灰度和推全) | 固定池内按完整 TP 组切换调度参数、GDN、模块方法或内核。推全只切剩余副本，可一次回退整组             | —                                                                                             | —                                                                                                                                   |
| 完整启停与重新接入                                                       | 三种模式均可重启整个引擎，恢复路由和权重。共卡要求无 GenRM                                          | 三种模式均可重启训练组，恢复模型、优化器和权重同步。独立 ActorFwd 分开启停                    | —                                                                                                                                   |
| 自动发现、登记和替换模块方法                                             | 三种模式，固定 TP 组，支持 eager 和 decode CUDA Graph 重捕获                                        | 三种模式，按 PP 阶段发现，固定布局、eager                                                     | 支持                                                                                                                                |
| CUDA 扩展、自定义算子、Triton JIT                                        | 可重绑定的 Python 入口                                                                              | 可重绑定的 Python 入口                                                                        | 可重绑定的 Python 入口                                                                                                              |
| GDN                                                                      | Qwen3.5 解码专项，TP 组共同校验                                                                     | 递归核、门控、选择性重计算                                                                    | 同 Actor，另支持 CP 交换                                                                                                            |
| QSA                                                                      | 预填充选块、索引展开                                                                                | 选块后的稀疏注意力、键池化                                                                    | 同 Actor                                                                                                                            |
| DSA                                                                      | 非融合 TopK 页表转换、KPool 尾部内核                                                                | 稀疏注意力和索引器局部方法                                                                    | 同 Actor                                                                                                                            |
| 其他稀疏或线性 Attention                                                 | 无缓存副作用的兼容方法                                                                              | 无状态、无集合通信的本地方法                                                                  | 符合调用约定的模块方法                                                                                                              |
| [改配置并重启角色](./http-api.md#改配置并重启角色)（`role.reconfigure`） | Radix 缓存、调度重叠                                                                                | Actor 并行布局、重计算、通信重叠、优化器 CPU 卸载和 token 预算，独立 ActorFwd 前向 token 预算 | 开启 `sft_updates.parallel_topology` 后可组合修改并行布局、重计算、通信重叠、优化器 CPU 卸载和 token 预算，从固定 HF 权重重建训练组 |
| 并行布局                                                                 | Hybrid、全异步按实际 GPU 布局切 TP，联动副本数                                                      | 三种模式均可重建训练组，切 TP/PP/CP/EP/ETP，固定卡数                                          | 固定卡数切 TP/PP/CP/EP/ETP，DP 联动。保留启动时选择的 KK 或 LPT，按新布局重新计算 LPT 分组和容量                                    |
| 打包与每卡 token 预算                                                    | —                                                                                                   | Hybrid 和同步共卡支持两项，全异步仅支持预算                                                   | 支持两项                                                                                                                            |
| RoPE、Bias-Dropout-Add、SwiGLU 融合                                      | —                                                                                                   | 仅 Hybrid                                                                                     | 支持，另有 CE、Linear CE、SwiGLU 专项试验                                                                                           |
| 优化器 `step` 替换                                                       | —                                                                                                   | 仅 Hybrid                                                                                     | 支持，设备不变                                                                                                                      |
| 请求并发与引擎配置                                                       | 三种模式及 Rollout-only 可调并发。预留池支持下列调度参数，Hybrid、全异步还可重建调整显存比例        | —                                                                                             | —                                                                                                                                   |
| 模式专属调度                                                             | 共卡可调配 GenRM 副本、DP Attention 和分时切换。全异步可调请求并发。Hybrid 可调补样量和权重同步间隔 | —                                                                                             | —                                                                                                                                   |
| 性能评估                                                                 | 探测耗时                                                                                            | 本地算子耗时比上限                                                                            | 多步吞吐、峰值显存门槛                                                                                                              |
| 同布局重置与重放                                                         | —                                                                                                   | —                                                                                             | 原位重载 HF 权重，复用模型和优化器，按缓存批次重放，不写全量初态快照                                                                |
| Torch、Straggler 与输入采集                                              | —                                                                                                   | 三种模式的 Actor 训练进程                                                                     | 支持                                                                                                                                |
| Nsight Systems 按需采集                                                  | —                                                                                                   | 三种模式仅 Actor，独立 ActorFwd 不参与                                                        | 支持                                                                                                                                |

**预留池调度参数**。配置 `hot_tune.rollout.running_capacity`，核对快照的 `scheduler.fields`。下列原地更新支持固定 EAGLE，推测参数保持不变。

| 参数                       | 模式               | 验证方法                                                                                           |
| -------------------------- | ------------------ | -------------------------------------------------------------------------------------------------- |
| `max_running_requests`     | runtime、benchmark | 核对 `limit` 不超过实际请求池容量                                                                  |
| `schedule_policy`          | benchmark          | 在 `fcfs` 与 `lpm` 间切换，核对前缀缓存可用和实际策略                                              |
| `prefill_max_requests`     | benchmark          | 多请求并发，核对预填充批次的新增请求数                                                             |
| `chunked_prefill_size`     | benchmark          | 用超过分块大小的长请求核对分块，可与请求上限一起改                                                 |
| `cuda_graph_max_bs_decode` | benchmark          | 选择已捕获的批大小作为回放上限。用超限批次检查 `relax_autotune_graph_skips` 增长，确认捕获列表不变 |

**灰度验证**。在至少两个独立副本上，指定 `dp_ranks` 后检查 `canary` 和 `receipts[].dp_rank`。先直接回退一次，再重新灰度，用 `promote_id` 推全。确认灰度副本未重复切换，最后用推全 ID 回退，核对所有副本恢复原值。引擎内部 DP Attention、全局并发和重建类更新不适用。

提交后请查询[执行回执](./http-api.md#如何解读回执)。末轮若未向独立 ActorFwd 推权，尚未执行的配对请求标记为 `refused`，已切换但无法完成双端验证的更新标记为 `in_doubt`。SFT 重建后若末步验收异常，回执标记为 `failed`。仅凭版本号递增不能判断更新成功。

Hybrid 关闭 Rollout 卸载时可调整权重同步间隔，评估步和最后一步始终同步权重。启用 Rollout 热调优并卸载引擎时，Megatron 每批先补齐训练样本，等 Actor 推权恢复引擎后再生成下一批。此时仍可调整请求并发和补样量。

共卡和 Hybrid 的策略前向与训练共享 Actor。全异步按需部署独立 ActorFwd，独立部署的 Advantages 也支持[完整启停](./http-api.md#完整停止和重启角色)。角色重启须满足[恢复条件](../../docs/zh/guide/inference-recovery.md#role-restart)。RL 切换布局时只重建 Actor，从检查点恢复进度，Rollout 保留。改变 TP、PP、EP 或 ETP 需要在启动时设置 `--dist-ckpt-optim-fully-reshardable`。SFT 整组布局试验从固定初始权重开始。

[Nsight Systems 采集](./http-api.md#在-grpo-actor-和-sft-中按需采集-nsight-systems)需要启动前指定 rank。GRPO 使用 `hot_tune.nsys_ranks`，SFT 使用 `sft_updates.nsys_ranks`。启动后可通过 HTTP 按训练步、算子和前反向发起采集、查询报告或取消。采集步不参与性能计分。

[SFT 同布局重放](./http-api.md#同布局-sft-从初态复验)仅用于 benchmark。重置会丢弃当前训练进度。每次重放从原 HF 路径原位加载权重，复用模型和优化器，不写全量初态快照。请保持 HF 文件可读且不变，为缓存批次、持久缓冲区和 LoRA 适配器预留 CPU 内存。暂不支持已释放词表头的分类或奖励模型、FP8 参数存储或 FP8 Adam 动量。

[内核替换](./http-api.md#发现并替换内核)只覆盖可重绑定的调用点，不能直接覆写已加载的动态库或全局 dispatcher 注册。涉及缓存写入、通信或工作区变化时需专门适配。Rollout 通用算子、GDN 专项、请求池预留和 TP 切换使用不同启动配置。共卡的通用算子更新与 GenRM 副本调配分开启用。

## 跑通一次更新

每种作业只需一份 YAML。先用默认配置启动，再用第二个终端提交请求。试验所需的可选配置和互斥条件写在 YAML 的注释里。

| 场景              | 示例                                                                                                             | 客户端                       |
| ----------------- | ---------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| Tier 1 · 在线参数 | [SFT 打包预算](./quickstart.md#调整打包预算)或 [GRPO Rollout 并发](./quickstart.md#grpo)                         | `packing` 或 `--concurrency` |
| Tier 2 · 固定布局 | [替换交叉熵算子](./quickstart.md#替换交叉熵算子)、[动态发现模块方法](./quickstart.md#替换实例方法)或切换原生融合 | `operator` 或 `fusion`       |
| Tier 3 · 并行布局 | [重启训练组切换布局](./quickstart.md#切换并行布局)，或[调整 Rollout TP](./quickstart.md#grpo)                    | `layout` 或 `--tp`           |

比较吞吐前，确认候选实现已执行，核对损失、梯度范数和各 rank 的回执。排除预热、切换和采集步，等布局稳定后再计时。三个层级保留的状态见[热调优指南](../../docs/zh/guide/hot-tuning.md#三个驻留层级)。
