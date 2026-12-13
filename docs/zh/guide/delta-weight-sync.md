# Delta 权重同步

BF16 Megatron Bridge → SGLang 可在首发 FULL 后发送变化的权重。本文汇总实测效果、开启方式和支持的运行配置。

## 实测效果

以下为 [PR #780](https://github.com/redai-studio/Relax/pull/780) 记录的历史实测，使用 8 张训练卡和 8 张推理卡。稳态耗时是五次真实优化器更新在训练 rank 0 Actor 发布入口的算术均值，耗时下降按 `1 - Delta / FULL` 计算，衡量权重同步的阻塞时间。8 层与 5 层行对应所测裁层资产。结果保留各自原运行版本，本次文档调整没有重新进行硬件实测。

| 模型 / 实测层数 | FULL 稳态均值（秒） | Delta 稳态均值（秒） | 稳态耗时下降 | 首发 F0 耗时下降 |
|---|---:|---:|---:|---:|
| Qwen3.5-35B-A3B / 40L | 36.965191 | 8.594407 | 76.75% | 43.38% |
| Qwen3.5-27B / 64L | 10.865063 | 4.610695 | 57.56% | 87.38% |
| Gemma4-31B / 42L asset | 6.857007 | 3.178385 | 53.65% | 57.35% |
| Qwen3.5-122B-A10B / 8L | 8.593005 | 3.407749 | 60.34% | 78.53% |
| Qwen3.8-Flash-Next / 8L | 17.788475 | 5.516825 | 68.99% | 52.64% |
| DeepSeek V4 Flash / 5L, 256E | 8.549551 | 1.780018 | 79.18% | 60.21% |

- 35B 行为历史比较，两臂生成及训练 token 总量存在差异，未测源元素变化率。35B 和 Q122 的 F0 使用 rank 0 Actor API，其余行使用 group-call 边界。
- Q27、Gemma、Q122、Qwen3.8 均完成五次普通更新，实测源元素变化率介于 0% 和 5%。Qwen3.8 使用配对的 256-token 响应，两臂采用相同的 128 个 frozen PLE 分片。
- DeepSeek 耗时来自 Socket FULL `300f0000` 与普通 Delta `3b100000`，F0 分别为 83.696345 / 33.306790 秒。Delta Job 随后因 Advantages TransferQueue ACK 超时失败，最后一步变化率记录缺失。独立的修复版审计（源码 `8abfdc7d`、Job `18100000`）完成 F0 加五步、每步八个 TP rank 的 **48/48 逐字节一致**，两个 CUDA row-gap 用例也通过。性能 Job 保留未完整完成的状态，正确性结论绑定独立审计的实际运行版本。

## 支持范围

| 项目 | Delta 支持情况 |
|---|---|
| 训练模式 | fully-async、BF16、Megatron Bridge；hybrid 和 Megatron FSDP 走原生 FULL |
| 训练并行 | 支持导出器覆盖的 TP/PP/EP 映射；下列 DP 限制针对推理引擎内部 |
| 单节点推理引擎 | TP ≥ 1、PP ≥ 1、内部 DP = 1，TP × PP 等于引擎 GPU 数 |
| 跨节点推理引擎 | 使用 `nccl_socket` 广播 TP，PP = 1、内部 DP = 1；按完整节点分配引擎、TP 均匀分布，关闭 rollout offload |
| 多个 rollout 引擎 | 支持，每个引擎分别满足布局条件 |
| 其他推理模式 | 量化、LoRA、speculative/draft、外部引擎或多模型 DCS 发布走原生 FULL |

需使用与 Relax 源码配套的 SGLang 依赖 patch，使 receiver loader 和原生安装钩子保持一致。上表描述实现准入范围，实际硬件正确性证据绑定所测模型与拓扑。

## 开启方式

在 fully async 模式下，对 BF16 策略模型，Bridge 可以在各个贡献训练分片上与上次已确认的版本求差。首次发布发送完整权重，后续发布汇集发生变化的 HF 坐标和数值，交给 Rollout worker 安装。每个 Rollout rank 在自己的 GPU 上展开稀疏条目，调用模型原生权重加载器。原生加载器拷贝张量或通过下标赋值时，掩码都会保留 NaN 位置的原有权重。因此，权重变成真实 NaN 或 NaN 的原始位发生变化时，要到下次全量发布才会写入。这种 NaN 延后写入只适用于普通掩码稀疏条目。发生变化的原生依赖组若包含 NaN 或无穷值，会拒绝此次发布，包括未变化的同组成员中已有的非有限值。对拷贝后还会变换目标值的加载器，需与原生全量安装结果对照。

传入 `--fully-async --bf16 --megatron-to-hf-mode bridge --custom-config-path training.yaml`，并在 YAML 中加入以下配置。训练与 Rollout 进程都要能读取这两个文件。

将下方示例路径替换为实际 JSON 文件的绝对路径。该配置使用 NCCL Socket，预算来自完整 64 层 Qwen3.5-27B 的已验证布局：8 张训练卡（TP4/PP2）与 8 张 Rollout 卡（4 个 TP2 引擎）。首发全量，后续默认发送差分。

```yaml
memory_weight_sync_config: /shared/config/delta.json
```

```json
{
  "stream": "policy",
  "transport": "nccl_socket",
  "bucket_bytes": 536870912,
  "gpu_budget_bytes": 38654705664,
  "host_budget_bytes": 51539607552,
  "receiver_gpu_budget_bytes": 25769803776,
  "staging_budget_bytes": 3221225472,
  "sync_timeout_s": 600,
  "sender_pipeline": true,
  "compact_positions": true,
  "anchor_interval": 0,
  "verify_every": 0,
  "receive_overlap": false
}
```

## 内存预算

示例配置了 3 GiB 暂存区、每个接收 rank 24 GiB GPU 预算、每个训练 rank 36 GiB GPU 工作区预算及 48 GiB 主存预算；这些同步预算不包含模型与其他训推分配。Qwen3.5-27B 的一个 BF16 词嵌入张量就有 2,542,796,800 字节，默认 512 MiB 暂存区无法容纳其首发 FULL 帧。其他模型与布局应按最大的完整原生加载组设置暂存区。发生变化的原生依赖组还须同时满足 `bucket_bytes`，以及 `nccl_socket` 下的 `gpu_budget_bytes // 8`；有效上限取这三个预算的最小值。接收端工作区为 `receiver_gpu_budget_bytes - staging_budget_bytes`；主存快照可用空间为 `host_budget_bytes - 2 * staging_budget_bytes - 16777216`，必须容纳已确认和待确认的两份本地分片（开启 `receive_overlap` 时再扣除 16 MiB）。因此，增大暂存区也会占用接收端工作区和主存快照额度。将 `receive_overlap` 设为 `true` 可以在生成期间预收满足条件的不可变差分，安装仍在暂停生成后进行。

## 自动选择 FULL / Delta

在 JSON 中设置 `auto_select: true`，可在每个任务内选择一次原生 DCS FULL 或 Delta。首发使用原生 FULL 并建立 Delta 基线；随后两次更新分别测量原生 FULL 和 Delta 的完整 Actor 同步调用耗时，包含快照维护和发布确认。从第三次更新开始，所有训练 rank 统一使用较快的路径，耗时相同则选 FULL。失败发布和恢复用的 FULL 播种不计作 Delta 样本；校准期间发生恢复播种时，重新进行两次探测。auto 在分配快照和连接接收端前，统一检查每个训练 rank 能否容纳两份可变分片快照；发送流水线可用时计入 pinned bank 的对齐开销。主存快照预算不足时直接保留原生 FULL，跳过 Delta 探测。已知不支持的流式映射也会在原生发布完成后永久选择 FULL。FULL 胜出或映射不支持时，auto 在发布确认后释放 Delta 快照与传输资源，后续更新直接走原生 DCS。auto 接收进程在准入后按需启动。`auto_select` 默认关闭，不能与 `full_only: true` 同时启用。开启 auto 时，`anchor_interval` 须为零或至少为 3，以留出完成两次探测的更新。

## PLE 与冻结权重

冻结 PLE 使用既有[权重同步参数过滤](./weight-sync-filter.md)：首发 FULL 和 receiver 重建时完成安装，正常后续更新跳过。Delta 复用此过滤规则，对识别出的 frozen host PLE 跳过快照复制和变化扫描。优化器冻结参数与过滤权重发布是两个配置环节。

对于 Qwen3.8 PLE 等由 Bridge 按行分片导出的嵌入表，训练 rank 按窗口比较原生 HF 分片，并对变化元素执行映射原有的 TP 求和。首发全量无法确认行范围或完整 TP 所有者组时，后续同步继续发送原生全量权重。发布记录给出 `unsupported_streamed_layout` 和训练 rank 判定回退的具体原因。

## 全量锚点与可选逐位校验

`anchor_interval` 和 `verify_every` 默认为零。显式设 `anchor_interval: 3` 会在第 3、6 等次更新后直接发送全量。正整数 `verify_every: K` 会在每第 K 次稳态差分安装后追加同一版的原生全量，比较所有已注册参数及 buffer 的原始字节，再返回最终回执。空差分也计一次。首发、周期全量和因重建或恢复触发的全量不占用差分计数。在开启校验时，每个接收进程需要临时磁盘空间存放一份本地已安装状态；可用 `RELAX_DELTA_VERIFY_TMPDIR` 指定目录，校验结束即释放。如果差分跳过了新增或改变的真实 NaN，而校验先于下一次全量锚点发生，追加的原生 FULL 会写入该 NaN，随后字节比较失败。该发布不会获得确认，接收端版本仍保留上一次已确认值，但模型已被 FULL 加载修改，需要通过全量发布恢复；校验不会静默接受此次 NaN 变化。


## 传输选择

JSON 的 `transport` 可设为 `tcp`（默认）、`nccl`（NCCL 正常选择网络）或 `nccl_socket`（NCCL Socket）。上面的已测示例使用 `nccl_socket`。`compact_positions` 可选用 bitmap 压缩变化位置，默认 `false`。这些配置保持既有冻结权重过滤规则。
