# BF16 分片增量（Delta）权重同步

BF16 分片增量权重同步在相邻 RL 优化器步之间，只向 SGLang 推理引擎传输位模式发生变化的 BF16 参数元素，并与 Relax 原生全量同步保持逐字节一致。

## 架构概览

- **SGLang 进程内直收**：SGLang 各 TP worker 通过 `delta_loader`（`relax/backends/sglang/delta_weight_sync/delta_loader.py`）直接接收增量帧，无需常驻代理子进程。
- **按分片位精确快照与差分**：每个 Megatron rank 在分块锁页双快照池（`snapshot.py`）中维护归属分片。首步（`seed`）下发全量基线；后续步骤（`delta`）经 Megatron Bridge 本地探针（`projection.py`）投影至 HF 坐标，自适应打包为 `int32` 索引或紧凑 `bitmap` 合并帧（`codec.py`），并将下一帧差分打包与上一帧接收端安装及 HTTP ACK 流水重叠。
- **接收端 NaN 掩码写入与安全兜底**：各 TP worker 先完成校验与 `tp_cpu_group` 就绪投票再进入 `dist.broadcast`，随后展开 NaN 掩码张量（`nan_mask.py`）并经原生 `load_weights` + Triton 掩码算子（`masked_copy_kernel.py`）原地回填。拓扑或通信环境不满足条件时，全体训练进程一致回退原生全量同步。

## 通过 `--custom-config-path` 启用

### 准入条件

除 `fully_async` 推理 `pp_size > 1`、`dp_size == 1` 时 `tp_size != num_gpus_per_engine`（原生分布式权重组不支持）以及 SGLang 引擎启动本身不支持的 `dp_size > 1` 会直接报错外，其余条件不满足时自动保持原生全量同步：

- 纯 `--fully-async` 训推分离模式（非 `--hybrid`、非 Colocate）；
- Megatron + `--bf16` + `--megatron-to-hf-mode bridge`（非 FSDP）；
- 未启用量化、LoRA、MTP、投机解码（如 EAGLE）或不兼容的原地权重重排（如 FlashInfer TRT-LLM MoE）；
- SGLang 纯 TP 拓扑（`pp_size == 1`、`dp_size == 1`、`attn_dp_size == 1`）。

### 配置示例

在 `--custom-config-path` YAML 中配置 `memory_weight_sync_config`（内联映射或 JSON 路径）：

```yaml
memory_weight_sync_config:
  transport: nccl_socket
  bucket_bytes: 536870912
  gpu_budget_bytes: 17179869184
  host_budget_bytes: 8589934592
  receiver_gpu_budget_bytes: 12884901888
  staging_budget_bytes: 536870912
  sync_timeout_s: 120
  anchor_interval: 0
  full_only: false
  sender_pipeline: true
  coalesce_delta_frames: true
  verify_every: 0
  auto_select: true
```

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `transport` | `"nccl_socket"` | 广播后端（`"nccl_socket"`、`"nccl"`，或 CPU 单测 `"gloo"`）。 |
| `bucket_bytes` | `512 MiB` | 单帧 BF16 暂存桶上限。 |
| `gpu_budget_bytes` | `16 GiB` | 发送端 H2D 预取窗口 GPU 预算。 |
| `host_budget_bytes` | `8 GiB` | 单 rank 发送端双快照锁页内存上限（须满足 `host_budget_bytes >= 2 * max_rank(charged) + 16 MiB`，其中 `charged` 为 `shard_bank_layout(...)` 返回的第 2 项按 2 次幂分块取整后的单卡容量；不足时一致回退原生全量）。 |
| `receiver_gpu_budget_bytes` | `12 GiB` | 接收端暂存与全量/原子组帧显存预算。 |
| `staging_budget_bytes` | `512 MiB` | 接收端稀疏帧暂存缓冲上限（须 `<= receiver_gpu_budget_bytes`）。 |
| `sync_timeout_s` | `120` | 单轮同步共享截止超时（秒），覆盖探测、帧广播/RPC 与 `finalize`。 |
| `anchor_interval` | `0` | 周期性全量刷新间隔（`0` 表示关闭）。 |
| `full_only` | `false` | 强制全量帧传输用于诊断排查。 |
| `sender_pipeline` | `true` | 重叠下一帧差分打包与上一帧接收端安装及 HTTP ACK。 |
| `coalesce_delta_frames` | `true` | 将小分片增量合并打包为 `WireBucket` 帧。 |
| `verify_every` | `0` | 大于 `0` 时每 N 步做逐字节校验：普通稀疏参数对照独立原生全量重载，可训练 PLE 对照同一 `iter_ple_shards()` 导出计划验证分片重组与安装一致性。 |
| `auto_select` | `true` | 开启四步外层发布耗时自动校准选路（原生 SEED → PROBE_FULL → Delta PROBE_DELTA → 择快锁定；耗时相等选原生全量并在下一暂停窗口安全释放接收端通信组）。开启 `full_only`、`verify_every > 0` 或 `anchor_interval == 1` 时自动跳过。 |

## 适用范围与验收建议

- **每 rank 锁页快照预算核算（`host_budget_bytes`）**：`8 GiB` 默认值面向较高并行切分场景。实际配置须满足全训练组最大值 `host_budget_bytes >= 2 * max_rank(charged) + 16 MiB`（双份 `acknowledged` + `pending` BF16 锁页池，叠加 `16 MiB` 预留；`charged` 为 `shard_bank_layout(trackable, bucket_bytes)` 返回的第二个值，即各分块按 2 的幂次向上取整后的总容量，高于原始参数字节数），并核对单机所有训练 rank 之和不超过主机可用锁页内存；例如 `TP=1` 的 4B 稠密模型或 `EP=8` 的 35B MoE 在单卡 `charged` 达到 `8 GiB` 时，需将 `host_budget_bytes` 设至严格大于 `16 GiB + 16 MiB`（如 `17–20 GiB`，否则首轮快照预算检查会自动触发 `NativeFullFallback` 安全回退至原生全量，日志输出 `Double snapshot requirement ... exceeds host budget`）。
- **冻结与可训练 PLE 词表**：主机端卸载冻结 PLE（`QWEN38_PLE_CPU_OFFLOAD=1` 且启用 `--qwen-ple-skip-frozen-sync`）在首轮 `seed` 后跳过增量跟踪；可训练 PLE（`QWEN38_PLE_CPU_OFFLOAD=0` 未冻结）在 `seed`、稳态增量与 `verify_every` 校验阶段均按确定性 TP 顺序经 `BridgeConverter.iter_ple_shards()` 分片有界流式传输并在接收端 CPU 重组后单次 `load_weights`（其中 `verify_every` 验证同一导出计划下的分片/重组/安装一致性，分片映射正确性由单元测试独立断言覆盖），其余参数继续走稀疏增量（`summary["ple_full_elems"]` 单独统计且不计入 `change_pct` 分母）。
- **联调与生产**：新模型联调建议设 `verify_every: 1` 核验全推理卡逐字节一致，生产切换回 `verify_every: 0`。
