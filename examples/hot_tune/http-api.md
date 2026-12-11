# 热调优（Hot-Tuning）HTTP API

向运行中的作业提交变更或查看回执时，可以在这里查请求字段和状态。第一次运行请先看 [监督微调（SFT）算子试验](./sft-operator-updates/README.md)或 [Rollout 张量并行（TP）切换](./rollout-updates/README.md)。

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

[三个驻留层级](../../docs/zh/guide/hot-tuning.md#三个驻留层级)按变更时保留的状态划分。Tier 1 调整在线参数，Tier 2 在固定拓扑内热替换算子，Tier 3 调整并行布局或重建副本。SFT 回执中的 `plan.level` 是目标实现使用的编号，两套数字不能直接换算。例如，常驻上下文并行（CP）从 CP2 切到 CP1 属于 Tier 3，该目标返回的 `plan.level` 为 1。客户端应按以下字段判断是否可以提交。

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

计划、提交和回退都可携带 `Idempotency-Key`。若响应丢失，可以用相同的键重发完全相同的操作和请求体。下一次操作应换新键。遇到 HTTP 409，先核对进行中的请求、当前版本和计划。401 表示令牌无效，404 可能表示功能未开启或 ID 不存在，422 表示输入不合法，503 可能表示执行器还在初始化。

## 如何解读回执

- **SFT** 更新提交后，版本号可能已经递增，而回执仍是 `awaiting_execution`。等真实训练步或试验完成后再看是否 `verified`。`trial_running` 表示还在采样。读到 `unverified`、`refused`、`conflict`、`failed` 或 `rolled_back` 时，请先查看回执详情。整组切换返回 `recovered`，表示目标训练组启动失败，作业恢复了原布局并完成了一个有效的优化器更新步。`in_doubt` 表示各 rank 未能确认恢复成功。算子回退会恢复原实现，已经提交的优化器步仍然有效。训练布局试验则会从固定初始权重比较不同布局，详见[并行布局配置](./sft-operator-updates/configuration.md#切换并行布局)。
- **Rollout** 更新可能先进入 `switching` 再变为 `applied`。TP 切换要等相关引擎同步权重、重新接入路由后才完成。主动回退成功应读到 `rolled_back`。若收到 `refused`、`recovered` 或 `failed`，不能据此认定候选已经生效，下一次提交前请重新查询快照。

## 调优目标与候选配置

| SFT 目标                                                                  | Tier | 候选配置与约束                                                                                                                                                                                                                       |
| ------------------------------------------------------------------------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `sft.packing`                                                             | 1    | 可设置 `max_tokens_per_gpu`、`packing_strategy`（`balanced` 或 `binpack`），也可同时设置两者。要求动态组批且模型外层以 eager 方式执行。不支持 wholepack、异步预打包、动态 CP、all-gather CP、embedding 任务、外层编译或 CUDA Graph。 |
| `megatron.parallel_topology`                                              | 3    | 例如，在允许整组切换的八进程作业中，`{"tp":4,"dp":2}` 请求四路张量并行、两路数据并行（DP）。执行器检查目标布局。                                                                                                                     |
| `megatron.resident_context_parallel`、`megatron.resident_expert_parallel` | 3    | 切换上下文并行或专家并行（EP）布局，候选值取决于作业启动时启用的模式。                                                                                                                                                               |
| `sft.optimizer`                                                           | 2    | 启用 `sft_updates.runtime_optimizer` 和可信工件目录后，可在现有训练进程内替换 `ChainedOptimizer.step` 的实现。优化器仍在原设备上运行。                                                                                               |
| `megatron.fusions`、`megatron.recompute`、其他注册的算子调用点            | 2    | 由作业配置决定是否可用。通过 `GET /actor/sft/call-sites` 查询作业公布的选项或候选代码的调用约定（ABI）。                                                                                                                             |

对要求试验的 SFT 目标，`trial` 必须给出 `steps`（2–50）、`loss_bounds`、`grad_norm_bounds`，目标可选仅测量（`measure_only: true`）、吞吐最低提升比例（`min_speedup`），或显存降幅与吞吐最大降幅（同时提供 `min_peak_memory_reduction_bytes` 和 `max_throughput_drop`）。可选的 `warmup_steps` 默认为 1。工件试验还需传入计划对应的 `artifact_sha256`。计时试验至少需要三个可对照的基线步，要求批次可重放、每个 rollout 只有一次优化器更新，且优化器为 Megatron 的 `ChainedOptimizer`。若按显存降幅验收，基线步还须包含峰值已分配显存。例如，吞吐提升 5% 对应 `min_speedup: 0.05`，显存目标下允许吞吐下降 10% 对应 `max_throughput_drop: 0.10`。Rollout 不接受 `trial`。

Rollout 更新要求 Megatron 以[全异步](../../docs/zh/guide/fully-async-training.md)或 [Hybrid](../../docs/zh/guide/hybrid-training.md) 模式训练，并在同一节点为 SGLang 固定分配四张编号连续的 GPU。启动时通过 Ray 作业的运行时环境传入 `RELAX_ROLLOUT_UPDATE_DIR` 以及所需的可选模式配置。用 `GET /rollout/updates` 查询当前推理池实际开放的目标。

| Rollout 目标                  | Tier   | 候选配置与生效方式                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ----------------------------- | ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sglang.parallel_topology`    | 3      | `{"tp":2}` 在权重同步边界调整推理池。若快照包含此目标，可选 TP 宽度为 1、2、4。                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `rollout.request_concurrency` | 1      | `{"request_concurrency":8}` 按每个推理副本 8 个请求计算客户端分发的总并发上限。四个副本共用的分发上限为 32。此更新不改各引擎的 `max_running_requests`。                                                                                                                                                                                                                                                                                                                                                  |
| `sglang.engine`               | 1 或 3 | 可修改 `max_running_requests`、`chunked_prefill_size`、`prefill_max_requests`、`schedule_policy`（`fcfs` 或 `lpm`）、`mem_fraction_static`（大于 0 且小于 1）或 `cuda_graph_max_bs_decode`。其中四个整数字段均须为正整数。每次修改一个字段，只有 `max_running_requests` 和 `chunked_prefill_size` 允许同时修改。仅单独调整 `max_running_requests` 且新值落在预留容量内时可原地更新（Tier 1）。调整 `chunked_prefill_size` 时，即使 TP 不变，也要重建受影响的副本（Tier 3）。其他引擎字段同样走重建流程。 |
| `sglang.gdn_decode`           | 2      | 在 Gated DeltaNet（GDN）解码模式下，从快照中选取已登记的 `operator_digest`。调度器切换算子并重新捕获解码用的 CUDA Graph。                                                                                                                                                                                                                                                                                                                                                                                |
| `sglang.router_canary`        | 1      | 启用路由灰度后，`{"percent":25}` 将约 25% 的提示词组分配给 `power_of_two` 路由器。取值为 0–100 的整数。                                                                                                                                                                                                                                                                                                                                                                                                  |
| `rollout.refill`              | 1      | 仅适用于 Hybrid。`{"over_sampling_batch_size":48}` 调整新采样窗口一次补入的样本批量，至少须覆盖一个 rollout batch。                                                                                                                                                                                                                                                                                                                                                                                      |
| `rollout.weight_sync`         | 1      | 仅适用于 Hybrid。`{"update_weights_interval":2}` 在一次实际权重同步后启用新间隔。取值范围是 1 到 `max(1, max_staleness)`。                                                                                                                                                                                                                                                                                                                                                                               |

以下三种启动模式均保持推理池布局固定，同一作业最多选一种。

- **预留请求池容量。** 使用 SGLang 0.5.21 和 TP1 时，设置 `RELAX_ROLLOUT_RUNNING_CAPACITY` 并用 `--sglang-max-running-requests` 给出不超过该容量的正整数初值。如果只改 `max_running_requests`，且候选值落在预留容量内，执行器会先排空副本，再原地修改调度器。其他引擎配置变更走副本重建流程。
- **GDN decode。** 设置 `RELAX_ROLLOUT_GDN_UPDATE=1`，要求 Qwen3.5、SGLang 0.5.21、TP1、eager prefill，并启用 decode CUDA Graph。TP 切换示例所用的 Qwen3-4B 不满足模型条件。
- **Router 灰度。** 设置 `RELAX_ROLLOUT_ROUTER_CANARY=1`，要求 Fully Async rollout、`cache_aware` 主路由策略和至少两个固定副本，并关闭 partial rollout。

## SFT 工件、性能分析与输入采集

试用可信算子代码前，通过 `GET /actor/sft/call-sites` 获取调用点的 ABI，再将源码以 `<sha256>.py` 为文件名原子发布到 `trusted_artifact_inbox`。该目录需对所有 worker 可见。worker 会执行其中的 Python 代码，只应给可信发布者写权限。向 `POST /actor/sft/artifacts` 提交 `sha256`、`call_site` 和 `abi`，取回注册 ID。规划更新时使用 `{"artifact_id":"<id>"}` 作为候选配置。注册本身不会切换正在运行的算子。

启用性能分析需配置 `sft_updates.runtime_profiling`。可用 `straggler` 定位落后的训练进程。若启动时没有启用 PyTorch profiler，也可选 `torch` 记录算子耗时。输入采集需配置 `sft_updates.capture_model_inputs`，并使用静态上下文并行和流水线并行度 1。

| `/actor/sft` 下的可选接口                                       | 用途                                                                                                               |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `GET /artifacts/{id}`                                           | 查看工件注册信息。                                                                                                 |
| `POST /profiles`、`GET /profiles/{id}`、`DELETE /profiles/{id}` | 安排、查询或取消性能分析。必填 `profiler` 和 `num_steps`，可选 `ranks`、`start_step`、`options`、`output_subdir`。 |
| `POST /captures`、`GET /captures/{id}`                          | 安排和查询某个未来训练步（`step`）的输入采集，可用 `ranks`、`max_microbatches` 限定范围。                          |
| `GET /captures/{id}/ranks/{rank}`                               | 指定 rank 完成采集后下载张量文件。若文件含训练数据，请限制访问权限。                                               |
