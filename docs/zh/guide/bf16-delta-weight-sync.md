# BF16 分片增量（Delta）权重同步

BF16 分片增量权重同步在相邻 RL 优化器步之间，只向 SGLang 推理引擎传输位模式发生变化的 BF16 参数元素。在典型低变化率 RL 训练步（通常 `< 5%` 元素发生变化）中，可将训推分离架构下的权重更新耗时降低 2×–5×，同时与 Relax 原生全量同步保持逐字节完全一致。

## 架构概览

- **SGLang 进程内直收**：SGLang 各 TP worker 进程通过 `delta_loader` 控制入口（`relax/backends/sglang/delta_weight_sync/delta_loader.py`）直接接收增量帧，无需常驻代理子进程或额外自定义 TCP 服务进程。
- **按分片位精确快照与差分**：每个 Megatron 训练 rank 在分块锁页双快照池（`relax/distributed/delta_weight_sync/snapshot.py`）中维护自身归属分片。首步（`seed`）下发全量权重建立基线；后续步骤（`delta`）按位求差后通过 Megatron Bridge 本地探针（`relax/backends/megatron/weight_update/delta_weight_sync/projection.py`）投影至 HF 坐标，以 `int32` 索引与原类型新值打包进合并帧 `WireBucket`（`codec.py`），并与 NCCL 广播流水重叠。
- **接收端 NaN 掩码写入**：各 SGLang TP worker 收到合并帧后，展开为 NaN 掩码张量（`nan_mask.py`），交由模型原生 `load_weights` 配合 Triton 掩码拷贝算子（`masked_copy_kernel.py`）原地回填目标参数。
- **确定性安全兜底**：
  - 每个 SGLang TP worker 先完成帧元数据校验与暂存缓冲分配，再经由 `tp_cpu_group` 完成全员就绪投票后才进入 `dist.broadcast`，避免单卡准备失败引发集体通信挂死。
  - 自动对齐并校验发送端与接收端的通信环境配置（`NCCL_CUMEM_ENABLE`、`NCCL_NET` 及确定性推理模式下的 `NCCL_MIN_NCHANNELS` / `NCCL_MAX_NCHANNELS`）。
  - 遇到暂不支持的拓扑、通信环境冲突或触发 `NativeFullFallback` 时，全体训练进程一致回退至 Relax 原生全量同步路径；而硬运行时异常与 `verify_every` 逐字节校验失败会直接显式报错，不会被静默吞掉。

## 通过 `--custom-config-path` 启用

增量同步采用按需启用模式，不新增主命令行参数。在传给 `--custom-config-path` 的 YAML 文件中添加 `memory_weight_sync_config` 即可启用：

```yaml
memory_weight_sync_config:
  stream: actor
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

`memory_weight_sync_config` 也可以配置为指向包含相同字段的 JSON 文件路径。

### 关键配置字段

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `stream` | `"actor"` | 权重同步流逻辑名称。 |
| `transport` | `"nccl_socket"` | 广播传输后端（`"nccl_socket"`、`"nccl"`，或 CPU 单测使用的 `"gloo"`）。 |
| `bucket_bytes` | `512 MiB` | 单帧 BF16 暂存桶上限。 |
| `gpu_budget_bytes` | `16 GiB` | 发送端差分阶段用于控制 H2D 预取窗口大小的 GPU 工作集预算。 |
| `host_budget_bytes` | `8 GiB` | 发送端分块锁页双快照池（`acknowledged` 与 `pending`，扣除控制预留后）的总主机内存预算。 |
| `receiver_gpu_budget_bytes` | `12 GiB` | 接收端暂存显存总预算。 |
| `staging_budget_bytes` | `512 MiB` | 接收端单帧暂存缓冲上限（须 `<= receiver_gpu_budget_bytes`）。 |
| `sync_timeout_s` | `120` | 控制 RPC 与集合通信超时（秒）。 |
| `anchor_interval` | `0` | 周期性全量刷新间隔步数（`0` 表示关闭周期性全量刷新）。 |
| `full_only` | `false` | 强制增量管线以全量帧传输，用于诊断排查。 |
| `sender_pipeline` | `true` | 开启发送端打包与 NCCL 广播流水重叠。 |
| `coalesce_delta_frames` | `true` | 将小分片增量合并为打包帧 `WireBucket` 发送。 |
| `verify_every` | `0` | 逐字节校验间隔：大于 `0` 时每 N 步与原生全量重载结果做全推理卡逐字节比对，发现任何差异立即报错。 |
| `auto_select` | `true` | 开启四步外层发布耗时自动校准选路（首轮原生全量播种 → 第 1 步测原生全量并提交快照 → 第 2 步基于该快照测增量 → 择快锁定；耗时相等选原生全量，立即释放训练端快照并在下一暂停窗口安全退休释放接收端通信组）。配置 `full_only: true` 或 `verify_every > 0` 时自动跳过选路。 |

## 适用范围与验收建议

- **适用模型**：支持所有通过 `BridgeConverter` 导出权重的稠密与 MoE Megatron-SGLang 模型（已在 Qwen3.5 稠密/MoE、DeepSeek V4 Flash、Gemma4、Qwen3.8-Flash-Next 及 Qwen4-35B-A3B 完成实机验证）。
- **冻结与可训练 PLE 词表**：启用主机端卸载冻结 PLE（`QWEN38_PLE_CPU_OFFLOAD=1` 或 `--qwen-ple-skip-frozen-sync`）时，各 PP 阶段自动跳过冻结 PLE 同步；当开启可训练 PLE（`QWEN38_PLE_CPU_OFFLOAD=0` 且未冻结）时，发送端按全 TP 确定性顺序调用 `BridgeConverter.iter_ple_shards()` 按受限分块流式导出 PLE 分片，接收端先重组为完整 HuggingFace PLE 分片再单次交给 `model.load_weights`，其余常规参数继续走稀疏增量。
- **联调与生产配置**：新模型上线联调建议先设 `verify_every: 1` 核验全推理卡 100% 逐字节一致，生产训练切换回 `verify_every: 0` 以获得最佳同步性能。
