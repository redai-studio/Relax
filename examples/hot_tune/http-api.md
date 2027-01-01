# 热调优（Hot-Tuning）HTTP API

在 [Swagger UI](https://redai-studio.github.io/Relax/zh/api/hot-tuning.html) 按路径浏览接口和请求示例，或下载 [OpenAPI JSON](../../docs/public/openapi/hot_tune.json)。本页说明各目标的启用条件、执行边界和回执。第一次运行请先看 [监督微调（SFT）算子试验](./quickstart.md#sft)或 [Rollout 张量并行（TP）切换](./quickstart.md#grpo)。

## 作业模式

在 `--custom-config-path` 指定的 YAML 顶层设置 `hot_tune: {mode: runtime}` 或 `hot_tune: {mode: benchmark}`。启用热调优时必须显式选择。通过 `GET /hot-tune/roles` 查看 `mode`，请求不能改变模式。旧版 Actor、Rollout 入口和独立 SFT 服务沿用作业模式。

`runtime` 允许训练和推理的 Tier 1 在线更新。先查询 `GET /hot-tune/roles/{role}` 的 `targets`，再按当前版本生成计划。执行时保留进程、权重、优化器和训练进度，不能切换算子或重建副本。

| 目标                          | 启用条件与执行边界                                                                                                                                                                                    |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sft.packing`                 | 在 YAML 顶层配置 `sft_updates: {directory: ./updates}`，另设 `hot_tune: {mode: runtime}`。训练步边界调整 `max_tokens_per_gpu` 和 `packing_strategy`，每卡预算不超过启动值。                           |
| `megatron.packing`            | GRPO 在 `hot_tune` 下设置 `operator_roles: [actor]` 和 `directory`。此模式只注册动态组批。训练与前向预算联动，上限取两个初始预算的较小值。全异步只调预算，独立 ActorFwd 与 Actor 在推权边界协同更新。 |
| `rollout.request_concurrency` | `hot_tune.rollout: {}`。每副本请求并发不超过启动上限。                                                                                                                                                |
| `rollout.refill`              | Hybrid 的新采样窗口调整补样量，至少覆盖一个 Rollout batch，训练提交的目标批量不变。                                                                                                                   |
| `rollout.weight_sync`         | Hybrid 且未卸载 Rollout。在实际推权后更新间隔，不超过 `max(1, max_staleness)`，评估步与最后一步仍推权。                                                                                               |
| `sglang.engine`               | 配置 `hot_tune.rollout.running_capacity` 和有效的初始请求上限。只可单独调整预留容量内的 `max_running_requests`。排空在途请求后原地更新，核对各副本再恢复分发。                                        |

组批和采样调度可能改变数值累加顺序、样本或策略版本。正式训练仍应监测损失、梯度和验证指标。

例如，初始并发为 8 时，可以提交 `{"target":"rollout.request_concurrency","candidate":{"request_concurrency":4},"expected_revision":0}`，按计划回执的 `boundary` 生效。并发上限为快照的 `max_request_concurrency`。超出上限、试用算子、切换拓扑或手动启停角色等请求在入队前返回 HTTP 409 和 `{"detail":{"code":"RUNTIME_GUARANTEE_UNAVAILABLE","mode":"runtime"}}`。不会自动转为性能试验。

`benchmark` 沿用下方各目标的校验和试验规则。只用它测量 MFU 等性能指标，训练结果和检查点可能不正确。确定参数后从头启动正式训练。

原生 SGLang 的固定受管推理池可以保留 EAGLE 和 decode CUDA Graph 调并发。计划回执中，`weight_sync` 表示在 Megatron Hybrid 或全异步推权准备时执行，`before_generation` 表示在下一批生成前执行，适用于同步共卡、Rollout-only 等路径。后者的成功回执包含 `first_rollout_id`。只有客户端并发发生变化，推测步数和图配置保持原值。

两种模式均禁止开启 `--use-fault-tolerance` 和 `--use-health-check`。GRPO 并发调整的最小配置如下。

```yaml
hot_tune:
  mode: runtime
  directory: ./updates
  rollout: {}
```

每个作业使用独立的共享目录。相对路径以 YAML 所在目录为基准。下文的 `$CONTROL` 指 `hot_tune.directory` 的绝对路径，统一入口从该目录读取令牌，旧 Rollout 入口从 `$CONTROL/rollout` 读取令牌。

## 连接作业

| 服务           | 更新路径 `U`         | 如何取得当前版本                                                                        |
| -------------- | -------------------- | --------------------------------------------------------------------------------------- |
| Megatron SFT   | `/actor/sft/updates` | 读取作业 `sft_updates.directory` 下 `state.json` 的 `active_revision`。                 |
| SGLang rollout | `/rollout/updates`   | `GET /rollout/updates` 返回 `active_revision`、当前 `layout` 和该作业开放的 `targets`。 |

每个请求都要携带 `Authorization: Bearer <token>`。令牌取自相应作业控制目录下 `http-token.json` 的 `token` 字段。请限制该目录的访问权限。SFT 和 rollout 各用各的令牌和版本号，新会话从版本 0 开始。

## 计划、提交、查询与回退

下表的 `U` 代表上表中的更新路径。POST 请求体采用 JSON。表中三个 POST 请求受理后都返回 HTTP 202 和本次操作的 `id`。客户端用这个 ID 轮询回执。

| 请求                         | JSON 字段                                                       | 用法                                                                                                                 |
| ---------------------------- | --------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `POST U/plan`                | `target`、`candidate`、`expected_revision`                      | 请求执行器检查候选配置，核对计划回执后再提交。                                                                       |
| `POST U`                     | `plan_id`、`expected_revision`，要求试验的 SFT 目标还需 `trial` | 在生成计划时的版本上执行变更。保存返回的 **apply ID**。                                                              |
| `GET U/{id}`                 | 无                                                              | 查询计划、提交或回退操作的回执。等待执行时，返回值可能只有 `id` 和 `phase: queued`。                                 |
| `POST U/{apply_id}/rollback` | `expected_revision`                                             | 仅当该更新仍然生效且执行器仍保有回退状态时，才能恢复之前的设置。传入**当前版本号**，随后用新返回的回退 ID 查询结果。 |

[三个驻留层级](../../docs/zh/guide/hot-tuning.md#三个驻留层级)按变更时保留的状态划分。Tier 1 调整在线参数，Tier 2 在固定拓扑内热替换算子，Tier 3 调整并行布局或重建副本。SFT 回执中的 `plan.level` 是目标实现使用的编号，两套数字不能直接换算。例如，SFT 整组切换属于 Tier 3，该目标返回的 `plan.level` 为 6。客户端应按以下字段判断是否可以提交。

- **SFT 训练进程内更新。** 等到 `phase: planned` 后还要检查 `plan.supported`。即使各训练进程（rank）一致判定不支持候选配置，也会返回 `planned`。`plan.supported` 为 false 时，先读 `plan.reason`，再调整候选或作业配置。为 true 时，只有 `plan.requires_trial` 为 true 才在提交请求中附上 `trial`。
- **SFT 整组切换和 rollout 更新。** 这两类执行器在规划阶段就会拒绝无效计划。收到 `planned` 后，可在同一版本上提交。Rollout 回执直接给出已检查的 `target`、`candidate` 和原配置 `previous`。

例如，要在 rollout 作业中规划从 TP1 切换到 TP2，把 `RELAX_URL` 设为 Ray Serve 地址，`ROLLOUT_DIR` 设为该作业的 rollout 控制目录。以下命令使用 `curl` 和 `jq`。先确认作业快照中的 `targets` 包含 `sglang.parallel_topology`。

```bash
U="${RELAX_URL%/}/rollout/updates"
AUTH="Authorization: Bearer $(jq -r .token "$ROLLOUT_DIR/http-token.json")"
revision=$(curl -fsS -H "$AUTH" "$U" | jq -er .active_revision)
plan=$(curl -fsS -H "$AUTH" -H 'Content-Type: application/json' \
  -d "{\"target\":\"sglang.parallel_topology\",\"candidate\":{\"tp\":2},\"expected_revision\":$revision}" \
  "$U/plan" | jq -er .id)
curl -fsS -H "$AUTH" "$U/$plan"
```

计划、提交和回退都可携带 `Idempotency-Key`。若响应丢失，可以用相同的键重发完全相同的操作和请求体。已投递或已有回执时返回原 ID。若只写入了请求文件，重试会重新检查版本、计划和在途请求，通过后补投。下一次操作应换新键。遇到 HTTP 409，先核对进行中的请求、当前版本和计划。401 表示令牌无效，404 可能表示功能未开启或 ID 不存在，422 表示输入不合法，503 可能表示执行器还在初始化。

### 按 Rollout DP 副本灰度和推全

固定推理池可以先更新部分独立 SGLang 引擎，观察后由调用方决定推全或回退。按 `GET U` 返回的 `layout` 顺序展开各组的 `replicas`，从 0 连续编号。每个编号包含一个完整 TP 组。切换时仍排空整个池，恢复后沿用原路由策略，不指定请求流量比例。

预留池可按副本更新 `sglang.engine`。以快照的 `scheduler.fields` 为准，`runtime` 只开放请求上限。`benchmark` 还支持以下原地调度变更，以及已开放的 `sglang.gdn_decode`、`method.*` 和 `kernel.*`。

- `schedule_policy` 可选 `fcfs` 或 `lpm`，后者需要可用的前缀缓存且不支持优先级调度。`prefill_max_requests` 限制每个预填充批次的请求数。
- `chunked_prefill_size` 不能超过当前引擎启动时的分块大小 `scheduler.chunk_capacity`，须对齐 KV 页大小，且不能小于调度器的截断对齐长度（如有）。可与 `max_running_requests` 一起提交，例如 `{"chunked_prefill_size":512,"max_running_requests":4}`。
- `cuda_graph_max_bs_decode` 只限制目标模型的解码图回放。上限须为已捕获的批大小，超限批次走 eager。回退后恢复原回放策略，捕获列表和 EAGLE 步数保持不变。

核对每个副本的 `receipts[].settings`、`capacity` 和 `capture_batches`。引擎重建、TP 切换、引擎内部 DP Attention 和全池并发设置不支持按副本更新。

1. 假设当前版本为 0，有两个副本且已预留足够容量。向 `POST U/plan` 提交 `{"target":"sglang.engine","candidate":{"max_running_requests":7},"dp_ranks":[1],"expected_revision":0}`。`dp_ranks` 须非空、无重复且保留至少一个原副本。省略该字段仍更新整组。
2. 按常规流程提交 `plan_id`。回执为 `applied` 后，核对 `receipts[].dp_rank` 和 `GET U` 的 `canary`。灰度期间先完成推全或回退，再规划其他更新或重启 Rollout。
3. 确认效果符合预期后，向 `POST U` 提交 `{"promote_id":"<灰度 apply ID>","expected_revision":1}`。执行器复核灰度副本，只切换其余副本。若回执为 `recovered`，本次尝试已撤销，原灰度仍生效。重新查询版本后可重试或回退。若复核发现灰度算子输出校验失败或无法确认执行，推全会抛出 `UnsafeInferenceError` 并保持停流。此时需先排查故障，不能按 `recovered` 处理。
4. 灰度期间用灰度 apply ID 调用 `POST U/{id}/rollback`，仅恢复灰度副本。推全成功后改用推全操作的 ID，一次恢复整组到灰度前的配置。每次均传最新的 `expected_revision`。

## 完整停止和重启角色

在满足[角色重启条件](../../docs/zh/guide/inference-recovery.md#role-restart)的 GRPO 作业中，先配置[常驻 HTTP 入口](../../docs/zh/guide/hot-tuning.md#role-lifecycle)。它与原来的 SFT 和 Rollout 路径共用对应的更新状态，目标角色停服时仍能查询回执。重启 Rollout 或独立 ActorFwd 时，Ray Dashboard 的 State API 必须可用，Controller 需要确认旧 worker 已退出。只在可信网络中使用，请勿打印令牌。

以 Actor 为例。将 `RELAX_URL` 指向该作业的 Ray Serve 地址，先查角色及可用目标。维护推理引擎时把 `role` 改成 `rollout`。

```bash
CONTROL=/path/to/updates
role=actor
base="${RELAX_URL%/}/hot-tune/roles"
U="$base/$role/updates"
AUTH="Authorization: Bearer $(jq -er .token "$CONTROL/http-token.json")"
curl -fsS -H "$AUTH" "$base"
curl -fsS -H "$AUTH" "$U" | jq '{phase,active_revision,targets,stop_id,generation}'
```

确认角色处于 `running`，且 `targets` 包含 `role.lifecycle`。下表假设当前版本为 3。请替换为实际的版本号和响应 ID。每个 POST 使用独立的 `Idempotency-Key`，重发同一请求时复用原键。

| 顺序 | 请求                     | 请求体或操作                                                                                                   |
| ---- | ------------------------ | -------------------------------------------------------------------------------------------------------------- |
| 1    | `POST U/plan`            | `{"target":"role.lifecycle","candidate":{"action":"stop"},"expected_revision":3}`                              |
| 2    | `GET U/{stop-plan-id}`   | 确认 `phase=planned`，查看是否暂停训练、是否需要检查点。                                                       |
| 3    | `POST U`                 | `{"plan_id":"<stop-plan-id>","expected_revision":3}`                                                           |
| 4    | `GET U/{stop-apply-id}`  | 等待 `stopped`。此时才能修改共享源码。保留这次执行 ID，重新从 `GET U` 读取版本。                               |
| 5    | `POST U/plan`            | `{"target":"role.lifecycle","candidate":{"action":"start","stop_id":"<stop-apply-id>"},"expected_revision":4}` |
| 6    | `GET U/{start-plan-id}`  | 确认 `phase=planned`。                                                                                         |
| 7    | `POST U`                 | `{"plan_id":"<start-plan-id>","expected_revision":4}`                                                          |
| 8    | `GET U/{start-apply-id}` | 等待 `running`，再查 `GET U` 确认版本为 5、`generation` 已推进。                                               |

如果启动回执为 `failed`，先查角色快照。只有清理完成并回到 `stopped` 后，才可修正代码、沿用原 `stop_id` 和最新版本重新规划启动。重新尝试要用新键。生命周期操作不接受 `rollback`。若要撤销代码修改，需在停服期间恢复原文件，再启动角色。

### 改配置并重启角色

要在原进程内复验 SFT Actor，启动训练时通过 `--custom-config-path /path/to/hot.yaml` 传入[复验配置](./quickstart.md#从相同初态比较-actor-配置)，设置 `replay_steps`。快照默认写入 `/dev/shm`，可在启动时用 `snapshot_directory` 指定其他位置。训练开始后可直接请求 Ray Serve 切换训练配置。示例脚本 `update.py layout` 用的是相同的计划和执行流程。

以 TP2 切到 TP1 为例，令 `U=/hot-tune/roles/actor/updates`，使用控制目录 `http-token.json` 中的 `token` 作为 Bearer 令牌。以下请求假设当前版本为 0。

| 顺序 | 请求              | 请求体或返回值                                                                       |
| ---- | ----------------- | ------------------------------------------------------------------------------------ |
| 1    | `GET U`           | 读取 `active_revision`，替换下方两处版本号。                                         |
| 2    | `POST U/plan`     | `{"target":"megatron.parallel_topology","candidate":{"tp":1},"expected_revision":0}` |
| 3    | `GET U/{计划 ID}` | 用上一步返回的 `id` 轮询，确认 `phase=planned` 且 `plan.supported=true`。            |
| 4    | `POST U`          | `{"plan_id":"<计划 ID>","expected_revision":0}`                                      |
| 5    | `GET U/{执行 ID}` | 用第 4 步返回的 `id` 轮询。`verified` 表示新配置已完成首次有效参数更新。             |

在 `benchmark` 模式下，GRPO 启用角色维护，SFT 启用[训练组重建](./quickstart.md#切换并行布局)（`sft_updates.parallel_topology`）。查询 `GET U` 返回的 `targets["role.reconfigure"].fields`。用配置字段名提交差异。GRPO 只重建目标角色，SFT 只重建 Actor 内的训练组。该操作自动完成停止和启动，不必手动提交 `stop` 和 `start`。

| 角色          | 可调整的字段                                                                                                                                                                                                                                                                                                          |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Actor         | `tensor_model_parallel_size`、`pipeline_model_parallel_size`、`context_parallel_size`、`expert_model_parallel_size`、`expert_tensor_parallel_size`、`max_tokens_per_gpu`、`overlap_grad_reduce`、`overlap_param_gather`、`optimizer_cpu_offload`、`recompute_granularity`、`recompute_method`、`recompute_num_layers` |
| 独立 ActorFwd | `log_probs_max_tokens_per_gpu`                                                                                                                                                                                                                                                                                        |
| Rollout       | `sglang_disable_radix_cache`、`sglang_disable_overlap_schedule`                                                                                                                                                                                                                                                       |

要试验 Adam 状态的 CPU 卸载，可在 `candidate` 中提交 `{"optimizer_cpu_offload":true}`，关闭时传 `false`。启动时启用 `--use-distributed-optimizer --use-precision-aware-optimizer`，GRPO 使用 FP32 主权重。GRPO 的 BF16 任务从 GPU 优化器开始时还需 `--no-store-param-remainders`，仅保存低 16 位的检查点无法直接给 CPU 优化器使用。从 CPU 卸载开始时，重建到 GPU 会沿用完整的 FP32 主权重。卸载比例沿用启动配置。该开关与分块优化器状态卸载互斥，开启 FP8 参数聚合时要求 delayed scaling。

例如，向 `POST U/plan` 提交以下请求，切换 Actor 到 PP2 并开启全层重计算。用当前版本替换 `0`。GRPO 的 PP 检查点要求见下节。

```json
{"target":"role.reconfigure","candidate":{"pipeline_model_parallel_size":2,"recompute_granularity":"full","recompute_method":"uniform","recompute_num_layers":1},"expected_revision":0}
```

**SFT 每次重建都会丢弃当前训练进度**，包括只切换优化器设备、回退和启动失败后恢复原配置。每次从同一份 HF 权重初始化模型和优化器，无需为迁移检查点指定 `--no-store-param-remainders` 或 `--dist-ckpt-optim-fully-reshardable`。例如 `candidate` 可用 `{"optimizer_cpu_offload":true}`，也可以同时指定 `pipeline_model_parallel_size`。应用时不传 `trial`。等首个训练步确认优化器已更新且损失和梯度范数有限后，再按 `verified`、`rolled_back` 或 `recovered` 判断结果。

**GRPO** 确认计划中的 `rebuild`、`settings` 和可选的 `layout`，向 `POST U` 提交 `plan_id` 和原版本，轮询 `GET U/{apply-id}`。重建和重新接入完成后返回 `applied`，后续重启沿用生效的配置。评估候选前还需确认下一步实际完成了优化器更新，且损失与梯度范数均为有限值。快照中的 `settings` 只列出相对启动配置的非布局覆盖项。用 `POST U/{apply-id}/rollback` 和最新 `expected_revision` 恢复上一次配置。

开启 `actor_replay` 后，Actor 不提供 `role.lifecycle` 手动启停。原地重建会先释放旧训练状态，如果此后重建失败，作业会中止，需重新启动作业。只有走服务替换流程时，候选部署启动失败才会尝试重新部署上一次配置，恢复成功返回 `recovered`。

GRPO 角色快照的 `active_config_id` 标识当前生效的重配置，启动配置对应 `null`。例如应用配置 A 后版本为 1，执行一次停止和启动后版本为 3，仍可向 `POST U/{A的apply-id}/rollback` 提交 `{"expected_revision":3}`。若配置 B 已经生效，需要先回退 B 才能回退 A。普通启停和候选启动失败后恢复原配置都不会替换当前配置 ID。

### GRPO 的训练布局切换（实验中）

共卡 Actor 的完整启停要求启用训练和推理卸载、CPU 权重备份、原生 `torch_dist` 检查点和角色局部恢复。先回退训练端的算子候选。停服时 Controller 先排空请求、卸载推理，再唤醒训练组保存完整状态。启动时复用原放置组，重新绑定原 Rollout，在推送权重、恢复 KV 和同步训练步后放行。

Hybrid 和全异步要求 Actor 常驻。仅重建训练组，Rollout 保留，独立 ActorFwd 保留原布局并重新接收策略权重。全异步每次采样恰好一个全局训练批次时，会自动跳过独立 ActorFwd。

当 Actor 快照的 `targets` 包含 `megatron.parallel_topology` 时，可按相同的计划、应用和查询流程重建训练组。需要使用分布式优化器和全并行保存，关闭动态 CP、LoRA 和路由回放。TP、PP、EP 或 ETP 变更需启用 `--dist-ckpt-optim-fully-reshardable`。切换 CP 前需启用 `--calculate-per-token-loss`。切换 PP 时，模型层数、首尾阶段层数及已有虚拟流水线划分必须与新布局兼容。以下示例将 PP1 改为 PP2，版本号取当前 `active_revision`。

```json
{"target":"megatron.parallel_topology","candidate":{"pp":2},"expected_revision":0}
```

先检查计划中的 `previous`、`layout`、`rebuild` 和 `restore_rng`。GPU 总数固定，DP 由总卡数除以 TP × PP × CP 得到。TP 或 PP 变化时 Megatron 会跳过原随机数状态。提交计划会自动停止并启动 Actor，无需另发启停请求。成功后用 `POST U/{apply-id}/rollback` 和最新版本恢复原布局，保留中间训练进度。候选启动失败且原布局恢复成功返回 `recovered`。两次启动均失败时，按停服后的手动重试流程处理。

## 发现并替换模块方法

在 `benchmark` 模式的 `hot_tune` 下设置 `operator_roles: [actor, rollout]`，只保留需要的角色。`actor_fwd` 是 `actor` 的兼容别名。默认关闭。各角色从实际模型发现 `forward`、`forward_*` 和[后端专用调用点](#注意力适配)。一个调用点匹配同一具体类型的所有实例。候选可以在作业运行中登记，无需预先列出类名。

| 执行端           | 启动要求                                                                                                                                                                                                                                                                 | 共享工件目录                         |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------ |
| Megatron SFT     | 选择 `actor`，沿用[实例方法试验](./quickstart.md#替换实例方法)的约束和可信目录，可省略 `runtime_method_patches`。显式登记的方法优先。                                                                                                                                    | `sft_updates.trusted_artifact_inbox` |
| Colocate GRPO    | 选择 `actor`。在训练状态加载后验证，卸载前完成全组表决。可同时启用 `rollout`，使用固定引擎布局，关闭 GenRM 副本调配。                                                                                                                                                    | `$CONTROL/operators/actor/artifacts` |
| Hybrid GRPO      | 选择 `actor`。策略前向和训练共享实现，参考、教师和旧策略模型沿用原方法。                                                                                                                                                                                                 | `$CONTROL/operators/actor/artifacts` |
| Fully Async GRPO | 选择 `actor`，只提交一次。独立 ActorFwd 在权重同步边界共同验证和回退。                                                                                                                                                                                                   | `$CONTROL/operators/actor/artifacts` |
| SGLang           | 选择 `rollout`，按 [Rollout 示例](./quickstart.md#grpo)启用更新，保持当前引擎的 TP 不变。设置 `--sglang-cuda-graph-backend-prefill disabled`。decode 可启用 CUDA Graph，要求支持重捕获和回放观测的 SGLang 版本。单独使用此模式，关闭请求池预留和 GDN decode 算子热更新。 | `$CONTROL/rollout/artifacts`         |

GRPO 训练端要求 Megatron、固定并行组和即时执行。使用流水线并行时，算子目录汇总各级的调用点，只有持有目标算子的级执行替换和验收。所有级共同确认更新或回退。共卡允许训练卸载，Hybrid 和全异步要求训练常驻。配置 `hot_tune.directory` 和算子角色即可启动统一 HTTP 服务。每次启动使用新目录，各节点必须看到同一份文件。

**只在可信开发作业上启用。** 启动前为每个选中的角色创建仅受信操作者可写的工件目录。工件在工作进程内执行 Python 代码，摘要只校验文件内容。SGLang 的管理凭证单独保存在 Rollout 控制目录中，勿分发给调优客户端。

先用下面的透传文件 `candidate.py` 验证调用路径。候选必须保持原有签名、张量布局、数值与梯度语义。

```python
def invoke(original, layer, args, kwargs):
    return original(*args, **kwargs)
```

将 `R` 设为 `$RELAX_URL/hot-tune/roles/<role>`，`AUTH` 使用统一入口的鉴权头。查询 `GET R`，从 `targets` 选取 ABI 为 `module-method-v1` 的目标作为 `SITE`。将 `INBOX` 设为表中对应目录。

```bash
digest=$(sha256sum candidate.py | cut -d' ' -f1)
install -m 600 candidate.py "$INBOX/$digest.py"
artifact=$(curl -fsS -H "$AUTH" -H 'Content-Type: application/json' \
  -d "$(jq -n --arg s "$SITE" --arg d "$digest" '{call_site:$s,abi:"module-method-v1",sha256:$d}')" \
  "$R/operators/artifacts" | jq -er .id)
revision=$(curl -fsS -H "$AUTH" "$R" | jq -er .active_revision)
curl -fsS -H "$AUTH" -H 'Content-Type: application/json' \
  -d "$(jq -n --arg s "$SITE" --arg id "$artifact" --argjson r "$revision" \
    '{target:$s,candidate:{artifact_id:$id},expected_revision:$r}')" "$R/updates/plan"
```

继续按[提交与回退流程](#计划提交查询与回退)操作，使用 `U=$R/updates`。先查计划回执，再提交计划 ID 和同一版本。每次回退使用执行 ID 和最新版本。GRPO 和 Rollout 先回退活动方法，再试下一项或停掉该角色。

- **SFT** 仍需提交包含工件摘要和数值门槛的 `trial`。查看真实训练步的损失、梯度范数和性能。
- **GRPO** 只试无副作用、确定性、无集合通信的本地算子。对照输入支持张量与简单标量组成的容器。每个匹配实例用首次有效输入及参数副本分别跑原方法和候选。Actor 比较输出和一次向量雅可比积，ActorFwd 只比较输出。本步训练仍使用原实现。所有 rank 都通过才会在后续调用使用候选。可在候选中加 `max_time_ratio` 限制本地候选耗时与原方法耗时之比。单次计时受预热影响。Fully Async 需要等下一次向 ActorFwd 传输权重，查看回执的 `execution_ranks[].role` 核对两组结果。
- **Rollout** 在权重同步边界排空请求。固定提示词探测时，每个实例首次命中会同时执行原方法和候选，直接比较输出张量，因此只适用于无副作用的方法。还会检查进程、调用次数、参数存储、生成结果和 logprob。回执中的探测耗时包含校验开销。启用 decode 图时，同时检查 `tp_ranks` 下每个 rank 的 `captured_modules`、`decode_graph_batches` 和 `graph_replayed`。探测失败会尝试恢复已切换副本。

发现方法不保证底层内核可替换。会修改缓存、工作区、参数布局或跨 rank 通信协议的实现需要专门适配。若进程退出或集合通信卡住，方法回退无法恢复进程。接入新模型时，用不同输入对照原生与候选的输出，训练侧还要核对梯度。回退后继续运行多个批次，确认各 rank 已恢复原实现。

### 发现并替换内核

沿用上面的角色开关、受信任工件目录、登记和版本检查。先运行一个有代表性的批次，从调用点目录选择 `kernel.triton.*`、`kernel.extension.*` 或 `kernel.custom_op.*`。使用返回的完整名称和 `abi` 登记源码，计划的 `target` 填同一名称，`candidate` 填 `{"artifact_id":"<登记返回的 id>"}`。训练侧沿用原来的试验要求。

- `observed` 列出首次看到的张量形状、类型、签名和捕获状态。尚无观测可能是未走到该分支，也可能是发现前已录图。用更新回执的 `execution_ranks` 或 `tp_ranks` 确认每个进程都命中。
- 工件导出函数 `kernel`。Triton 候选用 `@triton.jit`，保留参数名、顺序和 constexpr 位置。CUDA 扩展导出独立的 pybind 函数，用 `load(name=__name__, ...)` 构建，源码与编译选项写入工件。自定义算子使用独立注册名。仅允许可信作者提交，服务在工作进程内执行代码。
- 只支持参数可隔离且语义不变的计算。首次非捕获调用用独立张量核对结果、输入改写和可用的梯度。`changed_tensor_indices` 记录探测中内容变化的张量下标，不代表完整的写集合。读取外部状态、使用集合通信、依赖存储别名或改变 KV 格式的实现需要适配。
- Rollout 计划的 `impact` 列出执行阶段、需重录的批次和缓存处理。切换时清空缓存。核对 `replayed_batches`、`captured_modules` 和 `executed`。确认丢失时重试同一决定，无法确认时保持停流。还原用同一更新的 rollback。
- 只能替换 Python 可达的绑定。发现 `restart_required` 时需手动重启对应角色。不会覆盖已加载的动态库、替换全局 dispatcher 注册或改写编译图中的静态调用。

### GRPO 训练设置和诊断

设置 `R=$RELAX_URL/hot-tune/roles/actor`，通过 `GET $R` 查看当前可用目标。以下训练配置沿用 `$R/updates/plan` 和相同的提交、回退接口。

| 目标                 | 示例 candidate                | 条件                                                                                                         |
| -------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `megatron.packing`   | `{"max_tokens_per_gpu":8192}` | 动态批次。训练与前向预算联动，分别回退。Hybrid 和同步共卡可传 `"packing_strategy":"binpack"` 或 `"balanced"` |
| `megatron.recompute` | `{"gdn":true}`                | 模型包含支持选择性重计算的 GDN，ActorFwd 只投兼容性票                                                        |
| `megatron.fusions`   | `{"bias_swiglu_fusion":true}` | 仅 Hybrid 训练试验。一次启用一个原生选项，另可选择 `apply_rope_fusion` 或 `bias_dropout_fusion`              |
| `megatron.optimizer` | `{"artifact_id":"<id>"}`      | 仅 Hybrid 训练试验。使用快照公布的 ABI，工件定义 `step(original, optimizer, args, kwargs)`                   |

符合条件的 Hybrid GRPO 作业选择 `actor` 后可使用融合和优化器试验。要求常驻 BF16、CP1、Megatron ChainedOptimizer、每轮一次可重放的优化器更新，关闭路由回放、参数收集重叠和 MTP。训练端会在构建 DDP 前启用跨 rank 的非有限梯度检查。只有优化器已安装这项保护时，快照才会列出这两个试验目标。切换布局后请重新查询快照。先采集至少三个可比训练步，提交时沿用 SFT 的 `trial`，按实际 GRPO 基线设置损失与梯度范围。优化器候选需附带工件摘要。回退恢复实现，已更新的参数继续保留。

如需诊断，选择 `actor` 并在 `hot_tune` 下设置 `diagnostics: true`。在 `$R/profiles` 提交例如 `{"profiler":"torch","num_steps":1,"ranks":[0]}`，在 `$R/captures` 提交例如 `{"step":8,"ranks":[0],"max_microbatches":1}`，指定尚未开始的训练步。使用 `GET $R/profiles/<id>` 或 `GET $R/captures/<id>` 查询，使用 `GET $R/captures/<id>/ranks/0` 获取输入。采集可能包含训练数据，仅限可信环境。

性能分析正在排队或执行时，不能停止 Actor 或切换其并行布局。请等采集结束或取消生效后再操作。Actor 维护期间不接受新的性能分析请求。重启后可继续查询之前的回执。

## 如何解读回执

- **SFT** 更新提交后，版本号可能已经递增，而回执仍是 `awaiting_execution`。等真实训练步或试验完成后再看是否 `verified`。`trial_running` 表示还在采样。读到 `unverified`、`refused`、`conflict`、`failed` 或 `rolled_back` 时，请先查看回执详情。整组切换返回 `recovered`，表示目标训练组启动失败，作业恢复了原布局并完成了一个有效的优化器更新步。`in_doubt` 表示各 rank 未能确认恢复成功。算子回退会恢复原实现，已经提交的优化器步仍然有效。训练布局试验则会从固定初始权重比较不同布局，详见[并行布局配置](./quickstart.md#切换并行布局)。
- **Rollout** 更新可能先进入 `switching` 再变为 `applied`。TP 切换要等相关引擎同步权重、重新接入路由后才完成。主动回退成功应读到 `rolled_back`。若收到 `refused`、`recovered` 或 `failed`，不能据此认定候选已经生效，下一次提交前请重新查询快照。

## 调优目标与候选配置

| SFT 目标                                                       | Tier | 候选配置与约束                                                                                                                                                                                                                       |
| -------------------------------------------------------------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `sft.packing`                                                  | 1    | 可设置 `max_tokens_per_gpu`、`packing_strategy`（`balanced` 或 `binpack`），也可同时设置两者。要求动态组批且模型外层以 eager 方式执行。不支持 wholepack、异步预打包、动态 CP、all-gather CP、embedding 任务、外层编译或 CUDA Graph。 |
| `role.reconfigure`                                             | 3    | 使用 [Actor 配置字段](#改配置并重启角色)，可同时切换并行布局与优化器 CPU 卸载。每次重建都从固定 HF 权重开始。                                                                                                                        |
| `megatron.parallel_topology`                                   | 3    | 例如，在允许整组切换的八进程作业中，`{"tp":4,"dp":2}` 请求四路张量并行、两路数据并行（DP）。执行器检查目标布局。                                                                                                                     |
| `sft.optimizer`                                                | 2    | 启用 `sft_updates.runtime_optimizer` 和可信工件目录后，可在现有训练进程内替换 `ChainedOptimizer.step` 的实现。优化器仍在原设备上运行。                                                                                               |
| `megatron.fusions`、`megatron.recompute`、其他注册的算子调用点 | 2    | 由作业配置决定是否可用。通过 `GET /actor/sft/call-sites` 查询作业公布的选项或候选代码的调用约定（ABI）。                                                                                                                             |

对要求试验的 SFT 目标，`trial` 必须给出 `steps`（2–50）、`loss_bounds`、`grad_norm_bounds`，目标可选仅测量（`measure_only: true`）、吞吐最低提升比例（`min_speedup`），或显存降幅与吞吐最大降幅（同时提供 `min_peak_memory_reduction_bytes` 和 `max_throughput_drop`）。可选的 `warmup_steps` 默认为 1。工件试验还需传入计划对应的 `artifact_sha256`。计时试验至少需要三个可对照的基线步，要求批次可重放、每个 rollout 只有一次优化器更新，且优化器为 Megatron 的 `ChainedOptimizer`。若按显存降幅验收，基线步还须包含峰值已分配显存。例如，吞吐提升 5% 对应 `min_speedup: 0.05`，显存目标下允许吞吐下降 10% 对应 `max_throughput_drop: 0.10`。Rollout 不接受 `trial`。

Rollout 并发更新按实际副本数量计算。切换 TP 时使用[全异步](../../docs/zh/guide/fully-async-training.md)或 [Hybrid](../../docs/zh/guide/hybrid-training.md) 模式，每个新引擎需要同一节点内连续的卡位。在 YAML 中设置 `hot_tune.rollout`。两种模式都可使用下表中满足约束的 Tier 1 参数。Tier 2 和 Tier 3 仅限 `benchmark`。用 `GET /rollout/updates` 查询当前推理池实际开放的目标。

| Rollout 目标                  | Tier   | 候选配置与生效方式                                                                                                                                                                                                                                                                                                                                                                                                |
| ----------------------------- | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sglang.parallel_topology`    | 3      | `{"tp":2}` 在权重同步边界调整推理池。从快照中选择当前资源可放置的 TP 宽度，模型和后端也须支持该分片。                                                                                                                                                                                                                                                                                                             |
| `rollout.request_concurrency` | 1      | `{"request_concurrency":8}` 按每个推理副本 8 个请求计算客户端分发的总并发上限。四个副本共用的分发上限为 32。此更新不改各引擎的 `max_running_requests`。                                                                                                                                                                                                                                                           |
| `sglang.engine`               | 1 或 3 | 可修改 `max_running_requests`、`chunked_prefill_size`、`prefill_max_requests`、`schedule_policy`（`fcfs` 或 `lpm`）、`mem_fraction_static`（大于 0 且小于 1）或 `cuda_graph_max_bs_decode`。其中四个整数字段均须为正整数。每次修改一个字段，只有 `max_running_requests` 和 `chunked_prefill_size` 允许同时修改。[预留池开放的调度参数](#按-rollout-dp-副本灰度和推全)可在容量内原地更新。更改显存比例等仍需重建。 |
| `sglang.gdn_decode`           | 2      | 在 Gated DeltaNet（GDN）解码模式下，从快照中选取已登记的 `operator_digest`。调度器切换算子并重新捕获解码用的 CUDA Graph。                                                                                                                                                                                                                                                                                         |
| `rollout.refill`              | 1      | 仅适用于 Hybrid。`{"over_sampling_batch_size":48}` 调整新采样窗口一次补入的样本批量，至少须覆盖一个 rollout batch。                                                                                                                                                                                                                                                                                               |
| `rollout.weight_sync`         | 1      | 仅适用于关闭 Rollout 卸载的 Hybrid 作业。评估步和最后一步始终推权。`{"update_weights_interval":2}` 在一次实际权重同步后启用新间隔。取值范围是 1 到 `max(1, max_staleness)`。                                                                                                                                                                                                                                      |

以下两种启动模式均保持推理池布局固定，同一作业最多选一种。`runtime` 仅支持预留请求池。

- **预留请求池容量。** 使用支持调度器容量更新的 SGLang，例如设置 `running_capacity: 64` 并用 `--sglang-max-running-requests` 给出不超过该容量的正整数初值。执行器先排空副本，再原地修改调度器。快照中的 `running_capacity` 为预留上限。`scheduler.fixed` 为真时（如固定 EAGLE 或同步共卡预留池），只支持原地调度变更，不允许越界重建或更改推测参数。同步共卡在生成前生效，Hybrid 和全异步在推权准备时生效。其他支持重建的引擎配置仅可在 `benchmark` 下重建。
- **GDN decode。** 设置 `target: sglang.gdn_decode`，要求 SGLang 提供兼容的 Qwen3.5 GDN 投影算子、eager prefill，并启用 decode CUDA Graph。TP 切换示例所用的 Qwen3-4B 不满足模型条件。

## SFT 工件、性能分析与输入采集

试用可信算子代码前，通过 `GET /actor/sft/call-sites` 获取调用点的 ABI，再将源码以 `<sha256>.py` 为文件名原子发布到 `trusted_artifact_inbox`。该目录需对所有 worker 可见。worker 会执行其中的 Python 代码，只应给可信发布者写权限。向 `POST /actor/sft/artifacts` 提交 `sha256`、`call_site` 和 `abi`，取回注册 ID。规划更新时使用 `{"artifact_id":"<id>"}` 作为候选配置。注册本身不会切换正在运行的算子。

启用性能分析需配置 `sft_updates.runtime_profiling`。可用 `straggler` 定位落后的训练进程。若启动时没有启用 PyTorch profiler，也可选 `torch` 记录算子耗时。输入采集需配置 `sft_updates.capture_model_inputs`，并使用静态上下文并行和流水线并行度 1。

| `/actor/sft` 下的可选接口                                       | 用途                                                                                                                |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `GET /artifacts/{id}`                                           | 查看工件注册信息。                                                                                                  |
| `POST /profiles`、`GET /profiles/{id}`、`DELETE /profiles/{id}` | 安排、查询或取消性能分析。必填 `num_steps`，可选 `start_step`。单项用 `profiler`，同一步分 rank 采集用 `profiles`。 |
| `POST /captures`、`GET /captures/{id}`                          | 安排和查询某个未来训练步（`step`）的输入采集，可用 `ranks`、`max_microbatches` 限定范围。                           |
| `GET /captures/{id}/ranks/{rank}`                               | 指定 rank 完成采集后下载张量文件。若文件含训练数据，请限制访问权限。                                                |

### 同布局 SFT 从初态复验

**重置会丢弃当前训练进度。** 仅用于从固定 HF 权重开始的同步 Megatron SFT benchmark，使用 BF16、Adam、固定并行布局和每个 rollout 一次优化器更新。支持分布式优化器和 CPU 卸载。关闭断点续训、保存、每步清空优化器、参数跨步重叠、异步预打包和动态 CP。不要同时切换并行布局。重放无法恢复 FP8 量化元数据，启用 FP8 参数收集、MXFP8 参数收集复用梯度缓冲区或 FP8 Adam 动量时，计划会返回不支持的原因。

```yaml
trusted_candidate_dir: candidates
hot_tune:
  mode: benchmark
sft_updates:
  directory: control
  target_factory: relax.hot_tune.sft.candidate.register
  resident_reset:
    target: sft.candidate
    steps: 20
```

`steps` 为保留的初始批次数，按复验最长窗口设定。重放时各 rank 先验证现有存储并打开原 HF 权重源，全组准备成功后调用启动时的 HF 加载器，原位恢复模型和优化器主权重，清零 Adam 动量、梯度和步数，并恢复调度器及随机数状态。模型和优化器对象继续复用。

请保持启动时的 HF 文件可读且不变。每轮复验都会重新读取权重，耗时受存储吞吐和页缓存影响。加载中途失败会将请求标为 `in_doubt` 并要求冷启动，出错的 rank 直接向训练驱动报告失败。

无需为模型或优化器预留初态快照磁盘。CPU 内存需容纳缓存批次、权重抽样、随机数状态、持久缓冲区以及 LoRA 适配器的增量状态。分类和奖励模型在启动后已释放 HF 加载所需的临时词表头，无法执行此重放。

只复验原生实现可以省略 `target_factory` 和 `resident_reset.target`。示例工厂要求用 `trusted_candidate_dir` 指定可信候选目录。使用已有工厂时，`target` 填它注册的名字。工厂接收 40 位小写十六进制 BLAKE2b-160 摘要，返回相同身份的可回退实现。

先回退已有更新。向 `POST /actor/sft/updates/plan` 发送下方请求，替换当前版本号。将 `digest` 设为 `null` 复验原生实现，或填入已就位的候选摘要。预算不能超过已缓存的批次。检查 `plan.supported` 和 `plan.reason` 后，按上文用计划 ID 提交并查询。重试同一次操作时保持请求体和 `Idempotency-Key` 不变。

```json
{"target":"sft.resident_reset","candidate":{"digest":null,"steps":6},"expected_revision":0}
```

计划通过后，训练端会在当前步边界最多等 8 秒。客户端应立即提交 apply，避免多跑一个在线训练步。超时后训练继续，迟到的 apply 在后续步边界重新校验。对比 plan 和 apply 回执的 `step` 可确认是否在同一边界完成。

| 回执阶段    | 含义                                                                                                  |
| ----------- | ----------------------------------------------------------------------------------------------------- |
| `ready`     | 所有 rank 已恢复并安装完成，尚无首步结果                                                              |
| `replaying` | 读取 `execution_ranks` 和 `steps`，按 `segment_id` 和 `segment_step` 归档，`global_step` 对应训练指标 |
| `completed` | 耗尽预算并撤销实现，精度、判稳和晋级仍由调用方判断                                                    |
| `cancelled` | 调用方用当前 revision 向该 apply ID 提交 rollback，已在步边界停止并撤销实现                           |
| `rejected`  | 执行证据或输入校验失败，丢弃整段                                                                      |
| `in_doubt`  | 恢复或回滚失败，检查 `failed_stage` 和 `failed_ranks`，禁止继续测量，需要冷启动                       |

安装和撤销各推进一次 revision。复验期间保留在线批次，预取队列满后生产者等待，复验只消费独立的缓存副本。结束后沿用复验结束时的权重和优化器继续在线热筛。要再次从初态测量，重新提交重置。控制目录中的 `initial.json` 记录初态来源、各 rank 初态快照磁盘用量（`disk_bytes` 为 0）和 CPU 侧校验样本与增量张量字节数（`cpu_bytes`），`initial-step-<步号>.json` 记录首次在线运行的输入和更新。采集冷启动对照时，先跑满需要对齐的原生步数再热切换。参数摘要仅抽样诊断，首步另核对卸载的主权重。回执 `seconds` 中的 `ready`、`first_valid_result`、`total` 都从请求受理开始计时，不能与各阶段耗时相加。

### 在 GRPO Actor 和 SFT 中按需采集 Nsight Systems

GRPO 在启动前配置以下 YAML。共卡、Hybrid 和全异步模式都只采集 Actor 训练进程。独立 ActorFwd 和 Rollout 不挂载 NSys。共卡作业只采集 Actor 时，省略 `rollout` 字段，填入 `rollout: {}` 也会开启推理侧的更新校验。报告目录为 `hot_tune.directory` 下的 `operators/actor/profiles/nsys/`。

```yaml
hot_tune:
  mode: benchmark
  directory: ./control
  operator_roles: [actor]
  diagnostics: true
  nsys_ranks: [0]
```

SFT 使用 `hot_tune.mode: benchmark`，在原有的 `sft_updates` 下设置 `runtime_profiling: true` 和 `nsys_ranks: [0]`。报告目录为 `sft_updates.directory` 下的 `profiles/nsys/`。

两种作业都使用 Actor 组内的 rank 编号。Ray 只在列出的 rank 上预挂 NSys。节点需安装支持 `repeat:async` 的 NSys，并能访问共享控制目录。这里按 NSys 2026.4 验证。已经启动且未预挂的进程无法用此接口补挂。预挂 rank 不可同时使用 PyTorch CUDA profiler。

用作业的 Bearer 令牌向 `POST /hot-tune/roles/actor/profiles` 提交以下请求，在下一个可用训练步从第一次反向矩阵乘开始采集。第三次调用后等待当前 CUDA 流完成，再结束采集。若先达到约 5 秒的时限或训练步提前结束，采集窗口会提前关闭。

```json
{
  "profiler": "nsys",
  "num_steps": 1,
  "ranks": [0],
  "options": {"operator": "aten.mm.default", "phase": "backward", "calls": 3, "max_seconds": 5}
}
```

- `ranks` 默认使用全部预挂 rank。`start_step` 是可选的起始步号。`num_steps` 是连续训练步数，每步独立采集。`max_seconds` 每步默认 5 秒，范围为 (0, 60\]。计时器在进程内运行，线程调度可能使结束略晚。
- `operator` 使用 PyTorch dispatcher 的完整算子名，包含重载名。只匹配实际经过 dispatcher 的调用，无法匹配任意 CUDA kernel 或图内融合算子。`phase` 可用 `forward`、`backward` 或默认的 `both`，按是否在 autograd 节点内执行区分，反向重算也属于反向。`calls` 默认 1，最多 10000。不指定算子时省略 `phase` 和 `calls`，从步开始按时长采集。共卡时步首可能在搬运数据，过短的窗口可能只记录到内存拷贝。要观察特定计算，优先指定算子。
- `GET /hot-tune/roles/actor/profiles/{id}` 查询。检查 `steps[].ranks[].value` 中的实际调用次数、时长、停止原因和报告路径。无命中时检查该 rank 的 `error`。`completed` 表示采集已结束，等 `report_available` 为真再读取异步导出的 `.nsys-rep`。检查报告中的 GPU 时间线，超时截断可能遗漏尚未执行的 kernel。可以再次 POST，无需重启模型。`DELETE` 同一路径会在下一步边界取消后续采集。
- NVTX 标注每次命中，报告也包含连续窗口内并发的其他工作。采集步会引入测量开销，不能用于性能晋级。Relax 内置算子试验期间拒绝采集，外部计分脚本应另选无采集的窗口。

### 同一步分 rank 采集 NSys 和 Torch Profiler

向 `POST /hot-tune/roles/actor/profiles` 提交一份组合请求。以下示例在 rank 0 采集 NSys，在 rank 1、2 采集 Torch。按实际 Actor 组调整 `ranks`，各项不能重叠，Torch 需显式列出未预挂 NSys 的目标 rank。各项可分别指定 `options` 和 `output_subdir`，NSys 的输出子目录固定为 `nsys`。

```json
{
  "num_steps": 1,
  "profiles": [
    {"profiler": "nsys", "ranks": [0]},
    {"profiler": "torch", "ranks": [1, 2], "options": {"record_shapes": true}}
  ]
}
```

所有采样器共用请求 ID 和训练步。按 `steps[].ranks[].rank` 区分结果，Torch 的 `value` 是 trace 路径，NSys 的 `value` 包含报告路径和 `report_available`。未参与的 rank 返回空值。任一采样器失败，整个请求标为 `failed`。

如需在 SFT 重置后采集，向 `POST /actor/sft/updates/plan` 提交以下请求，再按常规流程 apply。将 `expected_revision` 换成当前版本。`segment_step` 从 0 开始，必须小于 `steps`。下例只在回放的第 2 步采一次，无需另发 `/profiles` 请求。

```json
{
  "target": "sft.resident_reset",
  "candidate": {
    "digest": null,
    "steps": 3,
    "segment_step": 1,
    "profiles": [
      {"profiler": "nsys", "ranks": [0]},
      {"profiler": "torch", "ranks": [1, 2]}
    ]
  },
  "expected_revision": 0
}
```

用 `GET /actor/sft/updates/{apply_id}` 查看回执中的 `profile`，等 NSys 的 `report_available` 为真再读取报告。回放的 `steps[]` 中，采样步标记为 `profiled: true` 和 `scoreable: false`，外部计分须排除该步。采集失败会中止回放并回滚，整段标为 `rejected`。

### 在同一步边界连续处理更新

固定采样长度的 Megatron SFT 自定义 target 可设置正整数类属性 `window_steps`，例如设为 3 表示切换步加两步测量。使用每步轮询。计划成功后训练线程最多等 8 秒接收应用请求。从切入步起满指定步数时，训练线程最多等 8 秒接收回滚请求。回滚成功后可在同一边界继续处理下一次计划和应用，每次等待独立限时。客户端仍需主动提交回滚，超时不会自动恢复。普通 target 维持原有行为。每项操作保留原有版本、全 rank 一致性和执行检查。

## 共卡模式下调整 Rollout 和 GenRM

适用于同步 Megatron colocate、训练和推理都启用 offload、全量权重同步、单个独立配置的 GenRM。每个副本需要同一节点上的一段连续 GPU。两种角色的单副本卡数可以不同，调整副本数时按各自宽度计算总卡数，分时模式要求两种角色都能单独用满整个池。以下示例每个副本占 8 卡，用四个节点，其中一个节点用于 Rollout，其余三个用于 GenRM。

| 变更                           | 发给 `sglang.colocate_pool` 的 candidate                       | 影响                                                                                                       |
| ------------------------------ | -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| 同一 prompt 的采样请求共享路由 | `{"router_policy":"manual"}`                                   | 原端口重启路由器，保留引擎。可切回 `round_robin`                                                           |
| 将 1/3 副本调整为 2/2 副本     | `{"rollout_replicas":2,"genrm_replicas":2}`                    | 第二台机器上的 GenRM 退出后启动 Rollout，其余副本保留                                                      |
| Rollout 开启 DP Attention      | `{"rollout_dp":2}`                                             | 重建 Rollout 引擎，启用 DP 感知路由                                                                        |
| GenRM 开启 DP Attention        | `{"genrm_dp":2}`                                               | 重建 GenRM 引擎，刷新打分地址                                                                              |
| 分时使用 32 卡                 | `{"genrm_defer":true,"rollout_replicas":4,"genrm_replicas":4}` | 所有组生成完成后卸载 Rollout，再唤醒 GenRM 并按原组打分。回切时同时指定 `genrm_defer=false` 和两边的副本数 |

分时模式要求按组打分，关闭评估和动态过滤，且每批提交的 prompt 数等于目标批量。两种角色的引擎保留在同一批机器上，轮流使用 GPU 显存。

DP 设为 1 即关闭。DP2 下每个引擎仍占 8 卡，Attention 使用 TP4。未指定的字段保持原值。切换 DP 时 Actor 等待引擎加载和权重同步，数据游标、优化器和训练进程保留。

### 调用顺序

以下路径相对于 `/hot-tune/roles/rollout/updates`，使用统一入口的令牌鉴权。

1. GET 根路径，读取 `active_revision` 和 `layout`。
2. POST `/plan`，请求体示例为 `{"target":"sglang.colocate_pool","candidate":{"router_policy":"manual"},"expected_revision":0}`。
3. GET `/{id}` 查看计划。仅在 `phase=planned` 时 POST 根路径，提交 `{"plan_id":"上一步返回的 id","expected_revision":0}`。两个请求填同一个实际 revision。
4. GET `/{apply_id}` 查看结果。下一次训练卸载后执行切换，新布局首次参与采样时写入 `applied` 和从零开始的 `first_rollout_id`。性能对比单独记录切换耗时，排除切换步和首次预热。
5. 如需回退最新变更，POST `/{apply_id}/rollback`，请求体为 `{"expected_revision":1}`，填当前实际 revision。查询回退请求返回的 id，确认 `rolled_back`。

候选引擎启动失败时尝试恢复旧配置。若无法确认原引擎退出或旧配置恢复失败，停止交接并报告错误，避免两个角色同时使用一组 GPU。

### 提前一轮加载副本

只改变副本数且两边独立占卡时，至少要留出过渡轮和新布局的首轮。提交后先释放要转交的节点。状态变为 `prewarming`。在下一轮采样期间，空出的节点启动新副本，新副本不进入路由或打分缓存。采样完成后等待它释放显存，再允许 Actor 开始训练。若加载失败，恢复原布局。若进程退出无法确认，禁止再次分配卡位。

下一次权重同步时加入已准备好的副本，随后状态变为 `applied`。收据的 `timings` 记录 `transition_rollout_id`、`release_seconds`、`prewarm_seconds`、`sampling_seconds`、`wait_after_sampling_seconds`、`switch_seconds`。预热和采样同时发生，不能把两者相加。对比性能时单列过渡轮。DP、路由策略或分时模式的变更仍按原流程执行。

## 执行边界

| 角色                      | 切换点                                                                | 验证                                                                                   |
| ------------------------- | --------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| Megatron SFT              | 固定并行布局的训练步                                                  | 复用原有训练试验及损失、梯度范数和性能门槛                                             |
| GRPO Actor（含 ActorFwd） | 共卡在卸载前，Hybrid 在训练调用边界，Fully Async 双组在权重传输完成后 | 训练侧核对输出、输入和参数的向量雅可比积，前向侧核对输出。共同决定是否启用             |
| SGLang Rollout            | 排空请求，逐个切换空闲引擎，TP 组内表决                               | 比较方法输出、生成结果和 logprob，检查各 rank 的进程及图执行证据，失败时恢复已切换副本 |

共卡时，Actor 在唤醒后验证策略前向和训练，所有 rank 在卸载前完成表决。候选绑定到模块实例，下一次唤醒使用重新加载的参数。Rollout 等权重和 KV 都已恢复，在下一批生成前切换并验证 CUDA Graph。取消请求由引擎使用自身管理凭据执行。固定布局的算子更新与 GenRM 副本调配分开启用。

完整重启或[切换训练布局](#grpo-的训练布局切换实验中)先回退 Actor 的活动算子，再按检查点重建训练组。训练组和 Rollout 独立注册，新训练组必须向原推理实例同步权重。TransferQueue 保留原实例，计数窗口按新训练组的逻辑 DP 宽度取样，TP 和 CP 组内共享相同的样本分配。

## Actor 和 ActorFwd 共享一个版本

- 两组使用同一个工件目录、计划、回执和版本，只有 Actor 的 rank 0 发布结果。调用点从 Actor 实例发现，ActorFwd 在计划阶段独立检查是否具有该方法。两组可以有不同的 rank 数。
- 共卡和 Hybrid 的策略前向和训练共用模型，参考、教师和旧策略调用绕过候选。Fully Async 若使用 true on-policy，也只有一组执行者。
- 首次执行只对照，真实训练仍消费原结果。下一次权重同步时合并两组证据。某一侧未命中、耗时超出上限或数值不符都会回退绑定。进程异常退出或通信超时需走作业恢复流程。启动或停服期间冻结更新，恢复后旧版本的计划失效。
- 打包沿用实际数据迭代器。重计算仅训练侧执行。Hybrid 可选融合与优化器试验沿用 SFT 的步级度量，在合并后的训练批次上运行，拒绝时恢复原实现。已提交的训练步不会撤销。流式消费的 Fully Async 数据不能直接重放。

## 注意力适配

| 路径 | 选择的内部调用点                                                                                         | 保留的原逻辑                                                                                                                                                                  |
| ---- | -------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| QSA  | `QSACoreAttention._id_sparse_forward`、`_flex_forward`、`_dense_masked_forward`、`QSAIndexer._pool_keys` | 上下文并行通信、选块布局和辅助损失。对照时复制选择元数据及其张量                                                                                                              |
| GDN  | `GatedDeltaNet.gated_delta_rule`、`_compute_gates`、`_apply_gated_norm`                                  | 外围投影、布局交换与权重存储。带通信上下文的递归不参与 GRPO 影子调用                                                                                                          |
| DSA  | `megatron.dsa.sparse_attention`、`DSAIndexer._project_indexer_weights`、`_apply_rope`                    | 路由和索引共享由外层维护。稀疏注意力入口是进程内的 Megatron 模块函数，候选的 `layer` 参数是该 Python 模块。对照时临时使用确定性归约，避免 BF16 重复索引梯度的累加顺序影响判定 |

根据运行版本和模型实际类型公布调用点。某些模型会绕过通用路径，只有命中当前路径的候选才能通过验证。

## SGLang 图切换

切换共享路径前，Rollout 排空请求并清空缓存。各 TP rank 确认绑定后，引擎重新捕获 decode 图，并通过生成探测确认新图已回放。仅替换预填充阶段的 QSA 选块方法时可以保留原图。若重录失败，引擎恢复原绑定并重建原图。无法确认恢复时，相关引擎保持停流。

GRPO 的对照限于无副作用、无集合通信的确定性本地算子。通信协议、状态布局或图捕获改变需要单独适配。新算子首次接入要单独验证参数梯度和多步行为。性能数据用于比较观察窗口，不保证端到端提速。

## 内核发现和验证

按模型实例枚举模块类，沿 Python 函数的全局引用和模块属性定位 Triton JIT、PyTorch 自定义算子和扩展函数。SGLang 还检查注意力后端及混合后端中的全注意力实现。发现阶段不执行属性描述符。首次实际调用后记录输入元数据并移除观测函数，预热之前已捕获的路径可能需要重录才能看到命中。

只修改 Python 启动绑定，Triton 保留原 JIT 对象及网格语义。受信任候选通过源码摘要校验后加载。Triton 使用已有的参数类型预编译，CUDA 扩展按工件摘要和设备架构命名。dispatcher 所有的入口不允许原地改写。验证失败时回退绑定，不尝试卸载动态库。

直接启动内核可能把结果写入参数。首次校验复制可隔离的输入，分别运行原始和候选实现，比较返回值、参数和可求导输出对输入的梯度。拒绝无法隔离的对象和不同张量之间的存储别名。首次 GRPO 对照仍以原计算参与训练，表决后才启用候选。训练自定义反向需要另外做整步梯度对照。捕获期间不在请求上运行双份 KV 写入。
