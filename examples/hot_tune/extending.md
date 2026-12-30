# 如何扩展热调优能力

先找到实际读取参数或执行算子的地方，再判断更新时哪些状态必须重建。下面用三个已有实现说明每类扩展需要改哪些代码。请求体用于 [HTTP API](./http-api.md) 的 `POST U/plan`，请用当前作业的 `active_revision` 替换示例中的 `0`。

| 判断依据                               | 示例                  | 主要改动                               |
| -------------------------------------- | --------------------- | -------------------------------------- |
| Tier 1，下一批可以直接读取新值         | Hybrid 补样量         | 候选校验、更新边界、消费新值和重启重放 |
| Tier 2，进程和并行组不变，切换局部计算 | SFT 原生 SwiGLU 融合  | 算子适配、兼容性检查、执行证据和撤销   |
| Tier 3，初始化时构造的状态必须重建     | Actor 优化器 CPU 卸载 | 后端字段声明、组合校验、状态恢复       |

三个示例都使用 `benchmark`。先确认快照的 `targets` 或算子目录开放了目标。沿用已有目标和执行边界时，通常无需修改 HTTP、Controller、Service 或角色生命周期。若要开放到正式训练的 `runtime`，还需证明训练语义和连续性不受影响，再同步修改 [准入与能力展示](../../relax/hot_tune/control.py) 并验证拒绝路径。`runtime` 开放训练和推理的 Tier 1 参数。对同一个目标可能触发不同执行路径的情况，还要在执行前再次检查，例如 `sglang.engine` 只能在预留容量内原地调度，不能退回副本重建。

## Tier 1 · Hybrid 补样量

```json
{"target":"rollout.refill","candidate":{"over_sampling_batch_size":6},"expected_revision":0}
```

1. 在 [rollout/targets.py](../../relax/hot_tune/rollout/targets.py) 定义目标和输入类型。在 [RolloutUpdateSession](../../relax/hot_tune/rollout/session.py) 的 `targets()` 声明可用模式，`plan()` 校验作业约束并记录旧值。这里要求正整数且至少覆盖一个 Rollout batch。
2. 在 `prepare()` 的权重同步边界切换值。[RolloutManager.\_generate_batch](../../relax/distributed/ray/rollout.py) 只给新批次传入修改后的参数副本。需要跨重启保留的值也要接入 [replay_settings](../../relax/hot_tune/rollout/__init__.py)。
3. 参考 [test_hybrid_refill_and_weight_sync_boundaries](../../tests/cpu/hot_tune/test_rollout_dispatch.py)。初始批量为 4 时，提交后、到边界前仍取 4，下一批取 6，回退后恢复 4。新增参数还应验证非法值不会改变当前批次。

## Tier 2 · SFT 原生 SwiGLU 融合

```json
{"target":"megatron.fusions","candidate":{"bias_swiglu_fusion":true},"expected_revision":0}
```

1. 在 [MegatronFusions](../../relax/hot_tune/megatron/operators/fusions.py) 扩展 `OPTIONS` 和实际模块筛选。检查正在运行的 MLP 是否为兼容的稠密 gated SiLU 实现、原生内核是否可调用、融合是否已开启。示例的实际开关是模块配置上的 `bias_activation_fusion`。
2. 在 `prepare()` 返回的 `PreparedUpdate` 中，提交时切换开关并记录真实内核调用，回退时还原开关和函数绑定。现有选项由 [SFT](../../relax/hot_tune/sft/session.py) 和 [Hybrid Actor](../../relax/hot_tune/grpo.py) 共享，新增选项时要分别检查两端是否适用。若只是给已登记的方法换实现，可直接走[算子替换流程](./quickstart.md#替换实例方法)。
3. SFT 使用 CP1 和 `sft_updates.megatron_fusions: true`，从关闭融合的基线开始。用 [示例客户端](./sft-operator-updates/update.py) 的 `fusion` 子命令提交试验，损失和梯度范围取自同条件基线。检查各 rank 的执行证据，并对照同一输入的前向结果和梯度。回退后验证原实现重新执行。已完成的优化器更新会保留。

## Tier 3 · Actor 优化器 CPU 卸载

```json
{"target":"role.reconfigure","candidate":{"optimizer_cpu_offload":true},"expected_revision":0}
```

1. 在 [megatron/reconfigure.py](../../relax/hot_tune/megatron/reconfigure.py) 的 `configurable_fields()` 按角色和后端能力声明字段，`_validate_settings()` 校验类型及配置组合。示例要求 Adam、分布式优化器和精度感知优化器。沿用 `role.reconfigure`，即使并行度不变也会重建训练组。
2. GRPO 在 `resolve()` 中校验恢复条件。示例由 `_resolve_optimizer_offload()` 检查 FP32 主权重和 BF16 余数表示，无法恢复时应在停服前拒绝。SFT 通过 `sft_changes()` 复用字段校验，由 [SFTTopologySwitch](../../relax/hot_tune/sft/topology_switch.py) 从固定 HF 权重重新初始化，回退时也会丢弃训练进度。
3. 分别覆盖 [GRPO 重建和失败恢复](../../tests/cpu/core/test_simple_inference_recovery.py) 与 [SFT 单字段及联合布局变更](../../tests/cpu/engine/sft/test_topology.py)。真机验证需检查首步优化器实际更新、损失和梯度范数有限。GRPO 还要核对训练进度与推权恢复，测试重启后用原配置的 apply ID 和最新版本回退。
