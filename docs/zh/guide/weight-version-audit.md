# 权重版本滞后审计

异步训练中，多轮 agentic 生成可能跨越多次权重更新，生成完成后还可能等待较长时间才被训练消费。权重版本滞后审计把这两类滞后分开度量：**生成期跨度**（生成过程中跨越的版本变化，来源是工具等待期间的多次权重发布）与**等待滞后**（生成完成后、训练消费前老化的版本数），并支持按有效 token 加权的滞后与版本信息缺失率。首版为旁路审计能力，不改变现有采样与 GRPO 组处理语义。

## 数据来源

审计消费 Agentic 可观测性 JSONL 的两个流（目录结构见 [Agentic Rollout](./agentic-rollout.md)，schema `3.2.0`）：

| 流 | 字段 | 含义 |
|---|---|---|
| `trajectories/*.jsonl` | `lineage[].weight_version_spans` | 每 resp 节点、每次后端 generate attempt 成功提交的 token 区间与生成时引擎权重版本；引擎未上报为 `null`。坐标是**节点内相对坐标**（每轮从 0 起算）。 |
| `train/*.jsonl` | `samples[].consumed_weight_version` | 训练实际消费该样本时 actor 的权重版本（发布序号，每 policy 单调递增；未采集为 `null`）。 |
| `train/*.jsonl` | `samples[].loss_mask.ranges` | 采集训练输入时快照的 loss mask（response 空间左闭右开区间；输入口径，OPSM/TIS 会在快照之后继续屏蔽 token，见下方口径要点）。token 加权指标只统计这些 token。 |

两流按 `sample_export_id` join。审计先把 lineage 中每个 resp 节点的 span 平移到 response 坐标（加上该节点之前已提交的 response token，包括中间的工具观测），使 span 与 loss mask 指同一批 token。版本号取"生成侧看到的那一个"：colocate/hybrid 模式取 `weight_updater.weight_version`；DCS 传统路径取 `DeviceDirectBackend.weight_version`（仅刷新 actor_fwd、不向 rollout 发布的同步不计入，避免把一次实际发布差算成两个；LoRA adapter 模式下 adapter payload 本身不带版本，后端在每次 adapter 发布成功后立即通过 `/update_weight_version` 把序号打到引擎上——否则生成标签会永远停在首次底座同步，而计数器仍在前进）；managed LoRA publication 模式取该发布器已确认发布的序号（与 Session 的 `lora_binding.version_id` 同源，`capacity_skipped` 的发布不推进序号）。发布器的版本号来自同步尝试计数，被跳过的尝试会在相邻 id 之间留下空档；用 `--lora-artifact-dir` 指向产物目录后，审计对「连续成功发布序号」做差而不是对原始 id 做差（成功发布 0、跳过 1、再成功发布 2 只算**一次**新发布，不是两次）。映射中缺失的版本按年龄未知处理，不回退到带空档的 id。指定了 `--lora-artifact-dir` 但映射缺失、为空、损坏或不可读时同样如此：所有年龄按未知处理（CLI 会打一条 warning），而不是回退到原始 id——那会把空档当成一次发布，使年龄虚高。

## 统计总体

样本要进入训练统计总体，必须同时满足两个条件。

**训练流里有记录。** Session 在 reward/filter 之前就写 trajectory，评估导出也写同一份流，因此被过滤、仅评估、或 update 尚未落盘的导出不会出现在 `train/*.jsonl` 里。这些导出在报告里单独列为 `unconfirmed`（`unconfirmed_sample_count` 与带 `reason=no-train-record` 的明细行），不计入 `sample_count`、滞后均值或缺失率。

**对应的 optimizer step 已提交。** `train_hooks` 在 optimizer 被跳过或失败时同样会写出 train 记录，因此有记录只说明样本被送进过某个 step。审计读取 `stages/actor_*.jsonl`，复用 `merge_train_updates` 按各 DP rank 的结果判定 `committed` / `failed` / `unknown`；未提交 update 下的样本单列为 `reason=optimizer-not-committed`。判定按记录契约的完整身份 `(run_id, train_generation_id, update_id)` 关联——`update_id` 只由 `(rollout_id, step_id)` 派生，跨 actor 代际会重复——并要求 train 记录同时携带有效的 `stage_id` 与 `dp_rank`，且 `stage_id` 等于该 update 中**其自身 `dp_rank`** 的已提交边界（stage_id 按 rank 区分，填了别的 rank 的 stage、或缺失 stage 身份的记录都不能借用任何结论），避免被取代的旧尝试借用重试的结论。整个 run 没有 stage 流时，汇总里的 `optimizer_filter_applied` 为 `false`——此时过滤无从执行，所有有记录的样本都会被保留，`--jsonl` 行上的 `optimizer_filter_applied` 同样为 `false`、`optimizer_status` 全部为 `unknown`（无法判定，而非判定失败），读数时需注意这一点。

反过来，训练流里有记录、optimizer 已提交、但 `consumed_weight_version` 为 `null` 的样本仍算已确认消费，只是消费点版本未知，其 lag 报 `null`。

## 快速开始

对已产出的观测目录离线运行（`<run_dir>` 是 `<dump_dir>/<run_id>`，即包含 `trajectories/` 与 `train/` 的目录）：

```bash
python -m relax.utils.agentic_obs.version_audit <run_dir> [--session S] [--group G] [--missing-only] [--jsonl]
```

| 参数 | 含义 |
|---|---|
| `--session S` | 只审计指定 `session_id` 的样本 |
| `--group G` | 只审计指定 `group_id` 的样本 |
| `--missing-only` | 只报告存在未知 span 或未知 token 的样本（含未确认导出中的未知 span） |
| `--jsonl` | 每样本输出一行 JSON 明细，而非汇总报告 |
| `--lora-artifact-dir D` | 受管 LoRA 发布的产物目录；读取 `published-ordinals.json`，使容量跳过的尝试不被当成一次发布 |

默认输出 run 级汇总 JSON 与样本级明细行。`--jsonl` 的行带 `confirmed`（是否进入训练总体）、`optimizer_status`（`committed` / `failed` / `unknown`；匹配到失败边界的样本为 `failed`，无 train 记录或身份无法匹配的导出为 `unknown`）与 `optimizer_filter_applied`（stage 流存在且过滤已应用为 `true`；无 stage 流的兼容模式为 `false`，此时 `optimizer_status` 的 `unknown` 表示无法判定）三个字段。

## 指标口径

设某样本所有 span 中已知版本的集合为 V，span 的 token 数按**落在训练输入所用 loss mask 内**的长度计，`current` 为 `consumed_weight_version`：

| 指标 | 定义 |
|---|---|
| 生成期跨度 `generation_span` | `max(V) − min(V)`，仅已知版本；无已知版本记 `null` |
| 消费滞后（oldest）`oldest_lag` | `current − min(V)` |
| 消费滞后（newest）`newest_lag` | `current − max(V)` |
| token 加权滞后 `token_weighted_lag` | `Σ((current − v_i) × len_i) / Σ len_i`，仅已知版本的 span，`len_i` 为有效 token 数 |
| run 级 token 加权均值 `token_weighted_lag_mean` | 把所有样本的分子与分母分别求和后再相除：`Σ lag_token_sum / Σ lag_token_count`，即整次运行按 token 加权，而不是对每个样本的加权值再取算术平均 |
| 最新片段滞后 `newest_segment_lag` | 等于 `newest_lag`：**最新一个生成片段**到消费时的年龄 |
| 等待滞后 `post_generation_lag` | `current − completion`，`completion` 是 **完成标记送达发布账本时读取的同一策略已确认发布序号**（`agentic_trace.events.generation_complete_weight_version`；managed LoRA 为 finalize 最开始向发布账本发起的那次读取返回的 `default_version`，与片段标签同一 version_id 空间，只随发布 commit 前进；该读取与发布 commit 在同一 actor 事件循环上排序，不涉及跨进程时钟比较）。无法取得（普通路径没有发布账本、查询失败或超时、观测关闭）时为 `null`。最后一次工具调用返回期间落地的发布已计入完成戳；边界取在标记到达账本的一刻，比 Session 的完成事件晚一次 RPC 往返，**Session 完成到状态读取之间落地的所有发布都会计入完成戳，等待因此少计所有这些发布**——没有「一次发布」的上限。这是明确的近似口径，不会用其它观测顶替；要输出精确等待，仍需能与 Session 完成事件直接排序的证据 |
| 引擎默认滞后 `engine_default_lag` | `current − engine_default`，`engine_default` 是 finalize 时另行探测的引擎默认版本（`agentic_trace.events.engine_default_weight_version`；普通路径向一个 rollout worker 查询一次，2s 上限，失败/超时为 `null`；managed LoRA 路径不写该字段——其完成戳本身即来自发布账本，无需二次近似）。**独立近似指标，不是等待**：探测发生在完成边界之后，会把终止后才落地的发布一并吞掉。口径边界：colocate/hybrid 每次发布都把 updater 版本打到引擎；DCS 传统 adapter 模式只在每次 adapter 发布成功后打戳，早于该打戳机制的 run 其引擎标签停留在首次底座同步序号，该字段随之失真 |
| 有效 token 数 `effective_token_count` | 所有 span 落在 loss mask 内的 token 数；无 mask 证据时为 `null`。汇总以 `mask_space: "training_input"` 标明口径 |
| 最终目标 token 数 `final_effective_token_count` | 按 train 记录的 `final_loss_mask`（**pg_loss 分量**在训练输入快照之后经历全部 loss 侧置零——OPSM 整段置零、拒绝采样 `tis_func` 的 mask 重写——后实际训练的 mask）统计的同一批 span token。**口径只覆盖 pg_loss 分量**：entropy、KL 及 OPD loss 仍使用输入 mask 的 reducer，因此 `final_mask_space: "final_pg_loss"` 不等于"全部 loss 分量"。run 无法证明最终 mask 时（旧 schema、score-centering、上下文并行下降级为未知）样本级为 `null`，计入 `final_mask_missing_sample_count`，绝不回退到输入 mask。配套列 `final_token_weighted_lag` / `final_token_weighted_lag_mean` / `final_token_missing_rate` / `final_zero_effective_sample_count` 按 final token 重述 token 加权口径，与输入 mask 块并列呈现而非相互顶替 |
| 缺失率（span 级） | 未知版本 span 数 / 总 span 数 |
| 缺失率（token 加权） | 未知版本有效 token 数 / 有效 token 数 |
| 缺失率（sample 级） | 全部 span 均未知的样本数 / 总样本数 |

口径要点：

- **未知版本显式呈现**：引擎未上报（`null`）或非数字版本字符串均按未知处理，绝不按版本 0 或最新版本猜测；lag 均值/中位数/最大值**只计入有已知版本的样本**，缺失不进分子分母，由三种缺失率单独量化。
- **只统计实际参与训练的 token**：`--rollout-sample-filter-path` 可以把样本的 loss mask 清零但样本仍照常进入 GRPO 组处理，训练记录也保留这类行。token 加权滞后与 token 缺失率只按 mask 内的 token 计，否则被清零的样本会用从未训练的 token 稀释滞后；版本级指标（`oldest_lag` / `newest_lag` / `generation_span`）仍覆盖该样本全部已知 span。
- **mask 是输入 mask，不等于最终训练目标**：train 流快照的是"采集训练输入时"生效的 mask。OPSM 与 TIS 会在该快照之后继续屏蔽 token，因此输入 mask 口径的 token 指标可能高估 loss 实际训练到的 token 数；版本级指标不受影响。loss 侧能证明最终 mask 时，train 记录会带 `final_loss_mask`，审计在自己的 `final_*` 块（口径 `final_pg_loss`——仅 pg_loss 分量，entropy/KL 仍用输入 mask reducer）按该 mask 重述 token 加权指标；不支持的 loss/reducer 组合保持未知，绝不回退到输入 mask 顶替。轨迹重放 bundle 的 `final_loss_masks` payload——见[轨迹重放指南](trajectory-replay.md)——仍是陈述"loss 实际训练到的 token"时的交叉核对证据。
- **缺失 mask 记为未知，而非按全长统计**：旧记录没有 `loss_mask` 时不参与任何 token 指标——`effective_token_count`、`token_weighted_lag`、`token_missing_rate` 均为 `null`，并在汇总的 `mask_missing_sample_count` 中计数。按 span 全长统计会把训练从未使用的 token 算进去，且缺失 mask 绝不能与全零 mask 混为一谈。
- **无有效 token 的样本单列**：若某样本有 mask 但其中没有有效 token（全零 mask），其 `token_weighted_lag` 与 `token_missing_rate` 为 `null`，并计入汇总的 `zero_effective_sample_count`，不贡献 `lag_token_count`，因此也不影响 token 加权均值。
- **读法**：生成期跨度大说明生成过程跨越了多次发布（如工具等待期间被多次 update_weights 超过）；`newest_segment_lag` 大说明样本在最后一段生成之后、被消费之前等待过久。
- **两个等待口径刻意分列**：`newest_segment_lag` 从**最新片段**算起，会把最后一次工具调用返回期间落地的发布也算进去；`post_generation_lag` 从完成标记送达账本时读取的已确认发布算起，只计等待阶段的发布。最后一段是 v3、返回期间发布 v4（完成戳为 4）、训练在 v5 消费时，两者分别为 2 和 1。普通路径（无发布账本）、查询失败或观测关闭时 `post_generation_lag` 为 `null`——绝不用片段口径或 `engine_default_lag` 顶替。
- 明细行的 token 区间是 response 坐标，可直接与训练 loss mask 对照；`Sample.weight_version_spans` 使用同一坐标系。

### 示例

Agent 多轮生成，工具等待期间经历两次权重更新（v1 → v3），消费时 `current = v5`：第 1 轮的 2 个 token 来自 v1，第 2 轮的 3 个 token 来自 v3。

```json
{
  "sample_count": 1,
  "lag_sample_count": 1,
  "oldest_lag_mean": 4.0,
  "oldest_lag_median": 4,
  "oldest_lag_max": 4,
  "newest_lag_mean": 2.0,
  "newest_lag_median": 2,
  "newest_lag_max": 2,
  "token_weighted_lag_mean": 2.8,
  "generation_span_mean": 2.0,
  "effective_token_count": 5,
  "mask_missing_sample_count": 0,
  "zero_effective_sample_count": 0,
  "span_missing_rate": 0.0,
  "token_missing_rate": 0.0,
  "sample_missing_rate": 0.0,
  "mask_space": "training_input",
  "final_token_weighted_lag_mean": null,
  "final_effective_token_count": null,
  "final_mask_missing_sample_count": 1,
  "final_zero_effective_sample_count": 0,
  "final_token_missing_rate": null,
  "final_mask_space": "final_pg_loss",
  "unconfirmed_sample_count": 0,
  "optimizer_filter_applied": true
}
```

```text
sample=1001 session=sess-1 turn=1 attempt=0 tokens=[0,2) version=1 age=4
sample=1001 session=sess-1 turn=2 attempt=0 tokens=[2,5) version=3 age=2
```

生成期跨度 2（v1 → v3），最新片段滞后 2（v3 → v5），token 加权滞后 `(4×2 + 2×3) / 5 = 2.8`。示例的两轮之间没有工具观测 token，因此第 2 轮从 2 起算；若中途有观测，坐标会再后移观测长度。此处示例 run 没有 loss 侧最终 mask（示例 loss 未做会触发采集的下游置零），因此所有 `final_*` token 指标保持未知，样本计入 `final_mask_missing_sample_count`——绝不用输入 mask 的数字顶替。对应测试 `tests/cpu/test_weight_version_scenarios.py`。

## 明细行格式

```text
sample=<export_id> session=<session_id> turn=<resp节点序号> attempt=<attempt_seq> tokens=[<start>,<end>) version=<来源版本|None> age=<消费时年龄|None>
sample=<export_id> session=<session_id> unconfirmed=true reason=<no-train-record|optimizer-not-committed> spans=<span数>
```

`age = current − version`，任一侧未知则为 `None`。abort 恢复后同一轮的多次 attempt 通过 `attempt` 区分，可追溯到具体生成片段。

## 容错行为

- **撕裂尾行**：writer 允许进程崩溃留下半行 JSON；读取器跳过并告警，不中断报告——崩溃后的 staleness 事后分析正是本工具的典型场景。
- **中间坏行**：只容忍文件最后一条非空行残缺。其余位置出现无法解析的行，或能解析但结果不是 JSON 对象（例如 `null`），都说明审计输入已损坏；工具会报出文件与行号并以退出码 1 结束，不输出基于残缺数据的报告——否则丢失的消费证据会被误判成 `reason=no-train-record`，让训练样本数悄悄变少。
- **overflow 分片**：训练侧背压写入的 `overflow_step_*_dp_*.jsonl` 是同 `(rollout_id, dp_rank)` 的独立 update，按数值序读取，保证较新的消费戳生效。
- **缺失 mask**：旧记录没有 `loss_mask` 时不当作全零 mask，也不按 span 全长统计——token 指标记为 `null`，并在 `mask_missing_sample_count` 中单独计数。
- **缺失流**：`run_dir` 不是目录时 CLI 直接报错退出；目录下无流文件时汇总中各缺失率为 `null`（无分母），不按 0 处理。
