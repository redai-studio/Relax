# 从 Megatron 迁移到 NPU FSDP Turbo

当目标训练后端为 `fsdp_turbo` 时使用。源脚本提供训练意图，目标脚本和配置决定如何执行。即使卡数、任务相同，也要重新核对并行、内存、优化器和恢复方式。

## 1. 识别可用的模型与任务

在当前分支检索 `rg -n 'fsdp_turbo|--turbo-config' scripts/training examples configs/turbo_config`，核实实际配置引用和目标 NPU 镜像。Relax `998ecfcd` 中可配对的例子是 [Qwen3.8-Flash-Next 128 NPU SFT](../../../scripts/training/sft/run-qwen3.8-flash-next-sft-fsdp-turbo-128xnpu.sh) 和 [同模型 Turbo YAML](../../../configs/turbo_config/qwen3_8_flash_next.yaml)。确认 [统一 NPU 镜像](../../../docker/Dockerfile.npu) 或等效环境含匹配的 FSDPTurbo、算子和补丁。还需单独确认 FSDPTurbo 支持该模型和目标任务。

以 [Relax 参数解析](../../../relax/utils/arguments.py) 和 [Turbo 校验逻辑](../../../relax/backends/fsdp_turbo/turbo_config_utils.py) 为准。当前分支有下列约束：

- 必须传 `--train-backend fsdp_turbo`、`--turbo-config` 和 `--colocate`。不支持全异步、hybrid、LoRA、reference KL。遇到冲突保留用户要求并说明原因，不能为通过检查删除训练能力。
- SFT 使用 `--loss-type sft` 和 causal_lm。保留 sft 控制服务和 actor，不创建 rollout 引擎，不启用 SFT predict。即使是纯 SFT 也保留 `--colocate`。
- RL 的后端校验仅接受满足限制的共卡 GRPO。核实本地 policy 引擎、无 critic、无熵正则（`--entropy-coef 0`）、无 OPD、引擎 PP/DP 为 1、训练端 data/tensor 并行度为 1、每轮 prompt 数 × 每 prompt 采样数 = GBS 等条件。unpacked 与 packed GRPO（如 `configs/turbo_config/qwen3_8_flash_next_rl.yaml`）都允许 `ulysses_parallel_size > 1`，但 `--use-rollout-routing-replay` 仍要求 `relax_performance.use_packing: true`（仅装包路径按文档布局分片回放行）。还要确认模型级 NPU 推理、权重同步和奖励链路。不能把 SFT 的 Ulysses 配置直接照搬给 RL：SFT 允许的多副本布局在 RL 侧违反单副本约束。

## 2. 生成可一起使用的脚本与配置

从同模型配置派生独立 YAML，放在 `configs/turbo_config/` 或对应 example 内，以任务和拓扑命名。完全匹配时可直接引用已有配置。禁止覆盖共享 YAML。用脚本所在目录定位仓库，允许 `TURBO_CONFIG` 覆盖。确保提交端、Ray driver 和 actor 均能读到同一份文件，路径不同可按后端约定传内联 JSON。交付脚本、配置路径、启动命令和逐项映射。

| 源意图 | 目标位置与核对内容 |
| --- | --- |
| 数据与训练目标 | Relax CLI 保留 HF 权重、数据字段、媒体处理、聊天模板、loss mask、长度、样本过滤、有效 GBS、步数或 epoch。冻结正则按目标模块名重写，对照实际可训练参数范围。 |
| 架构和 MTP | 从 HF 配置核对 `model.num_hidden_layers`、`ple_layer_ids`、`mtp_num_layers`、loss scaling 和 detach 选项。不能直接传入 Megatron 的 MODEL_ARGS。 |
| 学习率和优化器 | 按 [actor 初始化](../../../relax/backends/fsdp_turbo/actor.py) 写入 YAML 的 `optimizer`，包括 `optimizer_type`、`lr`、`min_lr`、`weight_decay`、`adam_beta1`、`adam_beta2`、`adam_epsilon`、`clip_grad`。仅保留旧 CLI 的 `--lr` 等不会覆盖 Turbo 配置。 |
| 调度 | 对齐 `lr_scheduler_type`、总更新步数和 warmup。当前实现优先读 `warmup_steps`，无该属性才按 `warmup_ratio` 换算。若总步数已知，优先明确等价步数。核对 `run.max_steps` 与 Relax 实际步数，不能把任意调度器替换成 cosine。 |
| 并行与精度 | 重新规划 `distributed` 下的分片、TP、Ulysses 和专家组，核对 `fsdp_plan` 的参数、归约与输出 dtype，单独核对主权重和量化。Megatron PP、CP、EP 与目标分片没有通用的一一映射。 |
| 显存策略 | 重新评估 `distributed.fsdp_plan.cpu_offload`、预取、`memory.recompute`、`swap_activation` 和对应模块列表。分别计算分片常驻、临时聚合、重叠预取和主机内存。Megatron 的优化器卸载与 FSDP 的参数卸载作用不同。 |

例如现有 [Megatron 64 NPU SFT](../../../scripts/training/sft/run-qwen38-flash-next-pokemon-mtp-64xnpu.sh) 的 MTP 深度、Adam β₂、weight decay 分别为 1、0.999、0.01，而上述 Turbo YAML 分别是 0、0.98、0.1。迁移时按实际源任务改派生配置，不能直接接受这些差异。

## 3. 验证分片、显存与恢复

1. 令 W 为 actor 逻辑设备数，F、T、U 分别为 YAML 的 `fully_shard_parallel_size`、`tensor_parallel_size`、`ulysses_parallel_size`。按 `get_turbo_dp_size`，W 必须同时被 F × T 和 U × T 整除。输入数据组大小为 W / (U × T)，GBS 必须是其整数倍。专家组独立分片，W 还必须能被 `expert_parallel_size × expert_fully_shard_parallel_size` 整除。例如 32 张逻辑卡可用 EP=16、专家分片数=2，改为 4 份则需要 64 张逻辑卡的整数倍。词表分片与专家数量仍须按实际模型另验。
2. 128 NPU 示例中 F=128、T=1、U=4，输入数据组大小为 32，GBS=32 可整除。若改为 64 NPU，原 F=128 已不成立，要派生配置并复核专家布局、预取和显存。校验器只核对部分必要条件，无法证明模型构建或拓扑一定可用。
3. SFT 显式设置正的 `--max-tokens-per-gpu`。参考 [Turbo 组批](../../../relax/backends/fsdp_turbo/data_parallel.py)，预算约束的是 padding 后的位置数，单个超长样本仍可能独立成批。保留最长样本语义，按显存指南复算。
4. 使用独立稳定的 Turbo 保存目录。HF 初始化只加载模型，不能当成恢复优化器或训练进度。完整恢复按 [Turbo checkpoint](../../../relax/backends/fsdp_turbo/checkpoint.py) 核对格式、MTP 深度、优化器、调度与步数。用户要求续训但只有 Megatron 训练分片时，先查证兼容的转换与恢复路径，不能静默重启。
5. 按主流程校验 `--expect-backend fsdp_turbo`，使用 YAML 时需仓库已有的 PyYAML。对照最终 CLI 和 YAML 确认角色、目标模型、冻结范围及优化器。实跑时检查 [actor 初始化日志](../../../relax/backends/fsdp_turbo/actor.py) 中的 `[fsdp_turbo] actor initialized`，核对 dp、fsdp、tp、role 和 resume_rollout_id，再确认首步学习率、loss、显存及恢复进度。
