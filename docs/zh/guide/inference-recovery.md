# 推理服务局部自愈

**故障自愈会丢弃已经读取但尚未训练的样本，以及生成到一半的 Rollout 样本。恢复后的数据批次与策略版本可能变化，因此该功能应按 off-policy 场景使用，不保证严格 on-policy。对 on-policy 敏感的任务请不要在训练命令中添加 `--use-fault-tolerance`。**

Relax 支持在 Rollout 或独立 ActorFwd 运行时抛出异常后，仅重建出错的推理服务并继续训练。恢复期间，框架暂停新的数据生产和消费，等待旧操作结束，再将原训练 Actor 的当前权重同步到新实例。局部恢复成功时，训练 Actor、optimizer 和 scheduler 保持不变，Controller 不执行全局重启。

这项能力针对已经返回的明确异常，例如 HTTP 请求重试耗尽后抛出的错误。它不新增卡死检测，也不保证所有推理错误都能局部恢复；恢复不安全、失败或预算用尽时，会转回原全局重启流程。

## 配置

使用现有的 `--use-fault-tolerance` 开启容错，默认关闭。配置满足下方支持条件时，由 Controller 负责推理服务局部恢复，并停用旧引擎级健康监控和自动重建；不满足条件时，保留原有的 Rollout 引擎级容错行为。两种实现不会同时接管恢复。

以下两个环境变量只配置局部恢复的预算和等待时间，需要在启动训练入口前设置到 **Controller 所在的训练 Job** 中；只在 SGLang 子进程中设置不会生效。

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS` | `3` | 非负整数。Rollout 和 ActorFwd 共用的累计局部恢复尝试次数；`0` 表示第一次故障就转全局重启。负数在启用局部恢复时报错，非整数由启动时的环境校验拒绝。 |
| `RELAX_INFERENCE_RECOVERY_DRAIN_TIMEOUT` | `180` | 正数，单位秒。等待旧工作退出的时间上限，也用于局部恢复与全局重启的交接；不是整个恢复过程的总超时。 |

| 训练模式 | 开启 CLI 且满足支持条件时，可局部恢复的角色 |
|---|---|
| full-async（`--fully-async`） | Rollout；实际部署的独立 ActorFwd |
| hybrid-async（`--hybrid`） | Rollout。forward 在训练 Actor 内执行，没有独立 ActorFwd 服务。 |
| colocate（不含 hybrid） | Rollout |

同步训练使用独立的 Actor 和 Rollout GPU 时，沿用引擎级容错。

这两个变量遵循统一的环境配置规则：空值等同于未设置，使用默认值；无法转换为声明类型的数值会在启动校验时报错，即使局部恢复已关闭。

### 启用与关闭

将 `--use-fault-tolerance` 加入现有训练启动命令。需要调整局部恢复预算和等待时间时，在启动训练入口前设置：

```bash
export RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS=3
export RELAX_INFERENCE_RECOVERY_DRAIN_TIMEOUT=180
```

需要关闭自动容错时，从训练命令中移除 `--use-fault-tolerance`。配置在训练启动时读取；修改运行中进程外部的环境变量不会改变当前任务的行为。

使用 Ray Jobs 时，需要把变量传给远端训练入口。若启动脚本已经使用 `RUNTIME_ENV_JSON`，在提交前将配置合并到现有 `env_vars` 中，保留其他环境配置：

```bash
RUNTIME_ENV_JSON="$(python - <<'PY'
import json
import os

runtime_env = json.loads(os.environ["RUNTIME_ENV_JSON"])
runtime_env.setdefault("env_vars", {}).update({
    "RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS": "3",
    "RELAX_INFERENCE_RECOVERY_DRAIN_TIMEOUT": "180",
})
print(json.dumps(runtime_env))
PY
)"
export RUNTIME_ENV_JSON
```

保持原提交命令使用 `ray job submit --runtime-env-json="${RUNTIME_ENV_JSON}"`。`scripts/entrypoint/ray-job.sh` 会生成基础的 `RUNTIME_ENV_JSON`，因此应在它生成之后、实际提交 Job 之前合并；仅在提交端 shell 中 `export`，不能保证变量进入远端 Job。

### 模型加载后的 TP 屏障超时

`RELAX_MODEL_LOADING_TIMEOUT_S` 独立控制 SGLang 加载模型后等待其他 TP rank 的屏障超时。默认 `0` 保留 SGLang 原值；设置正整数可覆盖为对应秒数。它不是整个模型加载过程的截止时间，也不是 `RELAX_INFERENCE_RECOVERY_DRAIN_TIMEOUT`，无需开启局部恢复即可使用。

远程 Ray Job 还需要把这个值传到推理 engine。将以下片段放在训练脚本的 entrypoint 环境初始化之后、实际 `ray job submit` 之前，示例设置为 1800 秒。`ray-job.sh` 会重新生成 `RUNTIME_ENV_JSON`，不会合并调用它之前预设的 JSON；先在外部 shell 中设置 JSON 再运行 `bash scripts/entrypoint/ray-job.sh <run-script>` 会丢失这项配置。

```bash
RUNTIME_ENV_JSON="$(python - <<'PY'
import json
import os

runtime_env = json.loads(os.environ["RUNTIME_ENV_JSON"])
env_vars = runtime_env.setdefault("env_vars", {})
env_vars["RELAX_MODEL_LOADING_TIMEOUT_S"] = "1800"
propagate = [
    env_vars.get("RELAX_PROPAGATE_ENV_VARS", ""),
    os.environ.get("RELAX_PROPAGATE_ENV_VARS", ""),
    "RELAX_MODEL_LOADING_TIMEOUT_S",
]
env_vars["RELAX_PROPAGATE_ENV_VARS"] = ",".join(filter(None, propagate))
print(json.dumps(runtime_env))
PY
)"
export RUNTIME_ENV_JSON
```

提交时继续使用 `--runtime-env-json="${RUNTIME_ENV_JSON}"`。其中 `env_vars` 将超时值及传播列表送到远端训练 driver；driver 根据 `RELAX_PROPAGATE_ENV_VARS` 把值加入服务的 runtime env，再经 engine 传给其创建的 scheduler 子进程。传播列表保留示例执行前已有的条目，但它本身不会把提交端 shell 的变量发送到远端，所以两个键都要进入 Job 的 `env_vars`。启动日志 `Model loading barrier timeout: ... -> 1800s` 可确认 scheduler 已安装覆盖。

## 支持条件与回退

当前支持框架自行管理的静态资源、Megatron 训练后端、标准 SGLang Rollout 和 GRPO。训练 Actor、数据队列与恢复状态服务需要保持可用；局部恢复不负责修复训练 Actor 本身、节点丢失或 GPU 故障，也不负责在故障后迁移或减少资源。

| 条件 | 必须满足的配置 |
|---|---|
| 训练与算法 | `train_backend=megatron`、`advantage_estimator=grpo`、`kl_coef=0`；不启用 `--use-kl-loss`、Critic 或 OPD。 |
| 生成入口 | 使用默认 `relax.engine.rollout.sglang_rollout.generate_rollout`；不设置 `--custom-generate-function-path`、`--dynamic-sampling-filter-path`，不启用 Agentic Rollout。 |
| 模型与奖励 | 不设置 `--multimodal-keys`；不启用 `--lora-adapter-mode`，不配置 GenRM 实例。 |
| 资源和路由 | 不使用 `--rollout-external`、`--autoscaler-config`、`--sglang-config` 或 `--sglang-router-ip`；保留框架管理的引擎和路由。 |
| TransferQueue | 组件恢复需要 SimpleStorage。实际使用 MooncakeStore 时沿用引擎级容错。`--tq-rdma-mode=auto` 按初始化和挂载检查结束后实际选定的后端决定恢复模式。 |
| 其他执行选项 | 不启用 `--use-dynamic-global-batch-size`、`--debug-train-only` 或 `--debug-rollout-only`。 |
| colocate | 必须启用训练卸载、Rollout 卸载及权重备份：`offload_train=True`、`offload_rollout=True`、`enable_weights_backuper=True`。`--colocate` 的参数校验会自动启用卸载，权重备份应保持开启。 |
| hybrid | 不允许 `offload_train=True` 或 `offload_rollout=True`；不要与 `--offload`、`--offload-train`、`--offload-rollout` 搭配。 |
| 旧策略快照 | Colocate 和 hybrid 模式启用 `--keep-old-actor` 时，沿用引擎级容错，以保留训练所用的旧策略。 |
| 路由重放 | full-async 和 hybrid 的局部恢复均不支持 `--use-routing-replay`；hybrid 参数校验会自动设置 `fully_async=True`，同样受此限制。 各模式使用引用传递 rollout replay 时，沿用引擎级容错。 |

表中的字段是最终解析后的配置。不满足条件时，`--use-fault-tolerance` 继续使用原有引擎级容错；例如 `enable_weights_backuper=False` 时不会启用服务级局部恢复，可检查启动脚本中的 `--disable-weights-backuper`。完整训练模式配置见 [full-async](./fully-async-training.md) 和 [hybrid](./hybrid-training.md)。

`--partial-rollout` 本身不在冲突项中，但恢复时同样可能丢弃半成品和待处理样本，不保证续接故障前生成到一半的内容。

## 手动停止和重启角色 {#role-restart}

调试 Megatron 训练实现时，可以停止整个 Actor 训练组，改完代码再启动。调试推理引擎时，可以单独重建 Rollout。Controller 和 TransferQueue 保留原实例，其他角色暂停消费，作业继续占用原有 GPU 配额。一次只能维护一个角色。

::: warning 预取样本可能丢失
排空后，Controller 清理未训练的分区和生成缓冲，数据源游标不会回退。恢复后的训练步号可以连续，但样本序列和数值结果可能改变。请在能接受这种变化的开发作业上使用。
:::

### 选择角色

手动维护沿用上述布局和存储条件，要求 TransferQueue 使用 SimpleStorage，且目标角色独立部署。热调优禁止开启 `--use-fault-tolerance` 和 `--use-health-check`。角色故障时不会自动重启。

| 角色 | 停止和启动时发生什么 |
| --- | --- |
| `actor` | Hybrid 和 Fully Async 可在训练不卸载、`ckpt_format=torch_dist` 时重建整个 Megatron 训练组。多节点必须用 `--save` 指定所有训练节点可读写的共享目录。至少完成一个训练步后才能停止。 |
| `rollout` | 在 Hybrid、Fully Async 或符合条件的同步 Colocate 作业中，重建 Serve 部署、RolloutManager 和框架管理的 SGLang 引擎。原训练 Actor 重新绑定新管理器，向新引擎同步权重。 |
| `actor_fwd` | 仅适用于单独部署该服务的作业。等接收方退出权重同步后再停止。Hybrid 在训练 Actor 内执行前向计算。 |
| `advantages` | 重建独立的优势计算服务，从 Actor 的下一训练步重新消费。 |

假设下一训练步为 N。停止 Actor 时，旧组先把第 N−1 步的模型、优化器、学习率调度器和随机数状态写入临时检查点，并核对权重版本。随后断开权重传输连接，注销旧 rank，确认进程退出后移除部署。新组在原资源上以新身份注册，所有 rank 必须恢复到 N。Controller 重新绑定 RolloutManager，完成权重同步后才放行训练。修改时需保持模型、优化器状态和并行布局兼容。临时检查点只供本次维护使用，请继续保留常规训练存档。

### 停止、修改和启动

手动启停会暂停训练。在 `--custom-config-path` 指定的 YAML 顶层设置 `hot_tune: {mode: benchmark, directory: ./hot-tune, maintenance_id: grpo-dev-01}`。每个作业使用独占的共享目录和集群内唯一的维护标识。在同一 Ray 集群的可信终端中执行以下命令。用 `--address` 指定其他 Ray 地址。

```bash
python -m relax.entrypoints.service status actor --job grpo-dev-01
python -m relax.entrypoints.service stop actor --job grpo-dev-01 --timeout 720
```

等状态从 `draining` 变为 `stopped` 后再改源码。让 Controller 和所有目标节点看到同一版本。使用 Ray Jobs 打包快照时，只改提交端文件不会更新运行中的快照。启动时 Controller 会重新加载目标组件模块，新进程会导入后端代码。其他常驻进程已导入的模块不会自动刷新。

```bash
python -m relax.entrypoints.service start actor --job grpo-dev-01 --timeout 720
python -m relax.entrypoints.service status actor --job grpo-dev-01
```

将命令中的 `actor` 换成 `rollout` 即可维护推理服务。避开权重同步、故障恢复和最后一轮生成。客户端默认等待 600 秒，超时不会取消请求，请先查 `status`。部署失败且清理完成后，状态回到 `stopped`，可修正代码再启动。并发故障、排空超时或无法确认旧进程退出时，可能触发全局重启。

确认状态从 `starting` 回到 `running`，检查目标进程已更换、其他服务仍使用原实例，并在下一次训练或生成中确认新代码生效。需要通过 HTTP 操作或同时调整推理配置时，参见[热调优与角色重启](./hot-tuning.md#role-lifecycle)。

## 恢复流程

1. Controller 收到 Rollout 或独立 ActorFwd 的运行异常后，检查剩余恢复次数，并暂停新工作。
2. 等待在途训练和旧推理操作结束，避免旧实例继续写数据，或在权重同步尚未结束时拆除服务。
3. 以原训练 Actor 的下一训练位置为准，清理尚未训练的数据。默认数据源会丢弃缓冲区中的待处理样本，保留当前读取游标。通过 `--data-source-path` 指定的自定义数据源须实现 `discard_pending()`，清空待处理样本并保留游标。如果缺少该方法或调用抛出异常，Controller 会转入全局重启流程。
4. 确认旧推理子实例退出，在原资源组上重建出错的推理服务。健康的训练 Actor 和其他服务保留。
5. 将原训练 Actor 当前权重同步给替代实例，等待权重同步以及所需显存恢复完成，再恢复数据生产和训练。

替换 Rollout 前，旧实例停止受理新的评估请求，并等待每个已受理请求收尾。恢复时可以丢弃生成失败的评估。对于已生成结果的评估，旧实例会继续等待评分和上报。如果 Controller 在全局重启接管前收到评分或上报错误，作业报错退出。等待评估与等待旧操作退出共用 `RELAX_INFERENCE_RECOVERY_DRAIN_TIMEOUT`。超时会在清理训练分区前触发全局重启。启用组件恢复的训练在正常收尾时，优先报告已知的评分或上报错误。如果只有生成失败，作业会直接报告该错误，无需等待仍在运行的评分。

full-async 和 hybrid 模式下，如果 Actor 已提交最后一步，或重建未训练分区所需的消费组件已经退出，Rollout 故障会在清理分区前触发全局重启。加载已保存的游标时，数据集指纹不匹配会直接终止作业。

预算按尝试次数累计，成功恢复不会清零。例如预算为 `3` 时，Rollout 恢复一次、ActorFwd 恢复一次、Rollout 再恢复一次，就已经用完；下一次异常转全局重启。某次局部恢复本身失败也会直接升级，不会为了用满剩余预算而重复重建。全局重启重新创建恢复状态，局部预算重新计数。

::: warning 数据与训练策略
恢复允许丢弃生成一半的样本，以及已经生成完成但尚未训练的待处理批次；不承诺数据零丢失。恢复后的数据顺序、批次和策略版本可能变化，不保证严格 on-policy 或与无故障运行逐步一致。对这一点敏感的任务不应启用 `--use-fault-tolerance`。
:::

启用组件恢复后，Rollout 使用启动时的引擎池。通过 `POST /rollout/scale_out` 按 `num_replicas` 申请 Ray 引擎或按 `engine_urls` 注册外部引擎，均返回 HTTP 409。Controller 负责协调引擎恢复。手动调用 `GET /rollout/recover_rollout_engines` 也会返回 HTTP 409。

## 与健康检查、全局重启的关系

`--use-health-check` 控制原有的健康检查，不是局部恢复的启用条件。建议保留它作为兜底；本功能不增加对静默卡死的检测。

局部恢复与健康检查可能看到同一次故障。只有对应角色正在由局部恢复线程处理时，健康回调才会暂缓重复重启；否则仍走原重启路径。健康检查先接管故障时，也可能直接进入全局重启，不能理解为“开启后所有推理故障都必定局部恢复”。

以下情况会转回原全局重启流程：预算耗尽、局部重建或权重恢复失败、多个角色同时异常。如果旧工作无法安全退出，会终止任务，避免新旧实例同时操作资源。独立服务进程完全失联也不保证能完成局部停止和重建。

full-async 和 hybrid 模式启用组件恢复后，Actor 同步权重时需要确认接收方已就绪，并确认 Rollout 已恢复生成。任一握手失败，Actor 会报告训练错误并保留当前步的数据。启用健康检查时，由现有重启策略处理。关闭健康检查时，作业报错退出。

`--max-global-restart` 仍单独限制全局重启次数，默认 `3`，超过后任务结束；它与局部预算不是同一个计数。局部升级和健康检查触发的全局重启都受此限制。全局重启会重建训练状态，是否从已有 checkpoint 恢复取决于原有的保存、加载配置；局部恢复不额外保存 checkpoint，也不保证全局重启保住最近的训练进度。

排查时可查找日志 `Local recovery completed`，其中包含出错角色、累计尝试次数、替代实例代次、下一训练位置和耗时。预算耗尽会出现 `Local recovery budget (...) exhausted`；随后是否完成全局重启及继续训练，需要继续查看训练日志，不能只依据服务状态判断。健康检查的更多说明见 [健康检查管理器](./health-check-manager.md)。
