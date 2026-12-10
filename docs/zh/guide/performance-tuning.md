# 性能调优

Relax 训练吞吐量最大化实践指南。本文提到的所有参数均可在[配置参考手册](./configuration.md)中查阅。

---

## Kimi K3 TFLOPS 与 MFU

`perf/actor_train_tflops` 估算每卡每秒的有效模型 FLOPs。`perf/mfu/actor_train` 再除以设备 BF16 dense 峰值（280G Blackwell 配置为 2250 TFLOPS），记录的是比例，0.4 表示 40%。时间分母是 actor 训练耗时，不是包含 rollout/save 的整轮耗时；训练内部的 optimizer 和 offload 耗时会降低该指标。

K3 分别计算 KDA 投影、卷积和状态递推；MLA 低秩/输出门投影及因果注意力；latent MoE 激活专家、router 和共享专家；词表输出；以及 MoonViT-V2 和 PatchMergerMLPV2。使用每条样本的实际长度和原始图片 `(T,H,W)` 网格：视觉编码器先对所有帧做注意力，再进行时间池化。沿不包含 CP 副本的 DP 组汇总样本元数据后，只除一次训练 GPU 数量。

一次乘加计为两个 FLOPs。可训练文本部分使用常规的三倍前向近似；视觉编码器和 projector 根据 `--freeze-vision-model`、`--freeze-vision-projection` 及输入梯度需求分别计算反向开销。`--freeze-language-model` 下仍可向可训练的视觉输入传播梯度。Actor/reference log-prob 前向 FLOPs 单独估算，不再把含冻结模块的训练 FLOPs 简单除以三。

这是主要矩阵计算的模型估算，不是实际 CUDA 指令计数。不计入 padding、重计算、通信、embedding 查表、AttnRes 归约、归一化及逐元素运算。KDA 每 token 计算三次状态 contraction（前向 FLOPs 为 6 × heads × head_dim²），不计入具体实现的 chunk/WY 开销。硬件 profiler 的统计口径与此不同。

K3 使用 LoRA 或自定义 `--freeze-params-name-list` / `--only-train-params-name-list` 时，HF 配置无法独立确定 adapter 与参数的实际可训练状态，因此暂不报告 FLOPs/MFU，并打印一次说明；耗时和 token 吞吐继续保留。其他模型的估算口径不变。

## 性能分析

调优前先定位瓶颈。Relax 内置三套互补的 profiling 工具，覆盖 **推理引擎**、**训练后端** 和 **GPU 内存** 三个维度。所有 trace 文件默认保存在 `traces/<tb_experiment_name>/` 目录下，按子目录区分：

| 工具 | 目标 | 默认输出目录 | 查看方式 |
|---|---|---|---|
| SGLang Profiling | Rollout 推理的 CUDA kernel / 算子分析 | `traces/<tb_experiment_name>/sglang_trace/` | TensorBoard or `https://ui.perfetto.dev/` |
| Training Profiling | Actor 训练 / log-probs 计算的算子分析 | `traces/<tb_experiment_name>/train_trace/` | TensorBoard or `https://ui.perfetto.dev/` |
| Memory Profiling | GPU 显存分配历史，OOM 诊断 | `traces/<tb_experiment_name>/memory_snapshot/` | [PyTorch Memory Viz](https://pytorch.org/memory_viz) |

### Trace 文件命名规则

- **训练 trace** 文件名包含 `rank{global}_dp{dp}_tp{tp}_pp{pp}` 标识，例如 `train_overall_rank0_dp0_tp0_pp0.1713780123.pt.trace.json.gz`
- **内存快照** 文件名同样包含 rank 标识，例如 `memory_snapshot_time1713780123_rank0_dp0_tp0_pp0_snapshot.pickle`
- **SGLang trace** 文件以 `engine{i}` 为前缀区分不同引擎实例，例如 `engine0-1713780123-TP-0.trace.json.gz`

### 1. SGLang 推理 Profiling

对 Rollout 阶段所有 SGLang 引擎进行 `torch.profiler` 采集。通过 HTTP API `/start_profile` 和 `/stop_profile` 触发，不影响训练侧的 profiler。

**示例用法** — 每个 rollout step 都采集：

```bash
python3 relax/entrypoints/train.py \
    --sglang-profile \
    --tb-experiment-name my-experiment \
    # ... 其他参数
```

**指定 rollout step 范围** — 仅在 step 2、3、4 采集（start/end 均 inclusive，推荐用法，避免大量 trace 文件）：

```bash
python3 relax/entrypoints/train.py \
    --sglang-profile \
    --sglang-profile-step-start 2 \
    --sglang-profile-step-end 4 \
    --tb-experiment-name my-experiment \
    # ... 其他参数
```

也可以用 `--sglang-profile-steps` 指定不连续的 step 列表（优先级高于 start/end）：

```bash
--sglang-profile-steps 2 5 10
```

所有 step 参数均使用 **绝对 rollout ID**（0-indexed），即第 0 轮、第 1 轮 ... 与 `--start-rollout-id` 无关。

**进阶参数**：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--sglang-profile-step-start` | None | profiling 起始 rollout step（**inclusive**，0-indexed） |
| `--sglang-profile-step-end` | None | profiling 结束 rollout step（**inclusive**，0-indexed）。例如 start=2, end=4 采集 step 2, 3, 4 |
| `--sglang-profile-steps` | None | 不连续 step 列表，优先级高于 start/end |
| `--sglang-profile-num-steps` | 3 | 每轮 Rollout 中采集的 SGLang 前向步数。-1 表示整轮采集 |
| `--sglang-profile-activities` | CPU GPU | 要采集的活动类型 |
| `--sglang-profile-by-stage` | False | 按 prefill / decode 阶段分别采集 |
| `--sglang-profile-with-stack` | False | 记录 Python 调用栈 |
| `--sglang-profile-record-shapes` | False | 记录张量形状信息 |
| `--sglang-profile-output-dir` | None | 自定义输出目录。默认 `traces/<tb_experiment_name>/sglang_trace` |

### 2. 训练 Profiling（PyTorch Profiler）

对 Actor 训练步骤进行 `torch.profiler` 采集，生成兼容 TensorBoard 的 trace 文件。

**示例用法** — 采集第 2、3、4 步（start/end 均 inclusive）：

```bash
python3 relax/entrypoints/train.py \
    --use-pytorch-profiler \
    --profile-step-start 2 \
    --profile-step-end 4 \
    --tb-experiment-name my-experiment \
    # ... 其他参数
```

::: tip
`--profile-step-start` 和 `--profile-step-end` 均为 **inclusive**，是从本次训练启动后的 **步数偏移**，不是绝对 rollout ID。断点续训时计数从 0 重新开始。例如 start=2, end=4 采集 step 2, 3, 4（共 3 步）。

语义与 `--sglang-profile-step-start/end` 相同（两端均 inclusive）。
:::

**详细信息标志**：

| 标志 | 作用 |
|---|---|
| `--profile-with-stack` | 在每个 trace 事件中记录 Python 调用栈。用于定位触发高开销操作的代码路径 |
| `--profile-with-memory` | 在 trace 中跟踪 CUDA 显存分配/释放。用于发现显存尖峰 |
| `--profile-with-flops` | 估算每个算子的 FLOPs。用于计算硬件利用率 (MFU) |

**完整示例**：

```bash
python3 relax/entrypoints/train.py \
    --use-pytorch-profiler \
    --profile-target train_overall \
    --profile-step-start 2 \
    --profile-step-end 4 \
    --profile-with-stack \
    --profile-with-memory \
    --profile-with-flops \
    --tb-experiment-name my-experiment \
    # ... 其他参数
```

::: warning
启用 `--profile-with-stack` 和 `--profile-with-memory` 会增加额外开销。建议仅在诊断时使用，不用于生产训练。
:::

### 3. GPU 内存 Profiling

记录 CUDA 显存分配/释放历史，用于诊断显存泄漏和 OOM 问题。在发生 OOM 时会自动 dump 内存快照。

**最小用法** — 开启记录 + 在第 2 步后主动 dump：

```bash
python3 relax/entrypoints/train.py \
    --record-memory-history \
    --memory-snapshot-num-steps 2 \
    --tb-experiment-name my-experiment \
    # ... 其他参数
```

**进阶参数**：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--memory-snapshot-path` | snapshot.pickle | 快照文件名后缀 |
| `--memory-snapshot-dir` | None | 自定义输出目录。默认 `traces/<tb_experiment_name>/memory_snapshot` |
| `--memory-snapshot-num-steps` | None | 在指定步数后主动 dump 快照（0-indexed，设 3 表示第 2 步后 dump） |
| `--memory-recorder` | torch | 后端选择：`torch`（PyTorch 内置）、`memray`（需 `pip install memray`） |

查看快照：访问 [PyTorch Memory Viz](https://pytorch.org/memory_viz)，拖入生成的 `.pickle` 文件。

### 三种 Profiling 联合使用

实际诊断中，可同时开启三种 profiling 以获得全面视图。以下是一个完整的联合使用示例：

```bash
python3 relax/entrypoints/train.py \
    # --- SGLang 推理 Profiling ---
    --sglang-profile \
    --sglang-profile-step-start 2 \
    --sglang-profile-step-end 4 \
    # --- 训练 Profiling ---
    --use-pytorch-profiler \
    --profile-step-start 2 \
    --profile-step-end 4 \
    # --- 内存 Profiling ---
    --record-memory-history \
    --memory-snapshot-num-steps 2 \
    # --- 实验名（决定 trace 输出目录）---
    --tb-experiment-name my-profiling-run \
    # ... 其他训练参数
```

上述配置会产出如下目录结构：

```
traces/my-profiling-run/
├── sglang_trace/                          # SGLang 引擎 trace（按 rollout step 分目录）
│   ├── rollout_2/
│   │   ├── engine0-...-TP-0.trace.json.gz
│   │   ├── engine0-...-TP-1.trace.json.gz
│   │   ├── engine1-...-TP-0.trace.json.gz
│   │   └── ...
│   ├── rollout_3/
│   │   └── ...
│   └── rollout_4/
│       ├── engine0-...-TP-0.trace.json.gz
│       └── ...
├── train_trace/                           # 训练 trace
│   ├── train_overall_rank0_dp0_tp0_pp0.....pt.trace.json.gz
│   ├── train_overall_rank1_dp0_tp1_pp0.....pt.trace.json.gz
│   └── ...
└── memory_snapshot/                       # 内存快照
    ├── memory_snapshot_time..._rank0_dp0_tp0_pp0_snapshot.pickle
    ├── memory_snapshot_time..._rank1_dp0_tp1_pp0_snapshot.pickle
    └── ...
```

---

## 动态批处理

动态批处理根据样本长度动态打包，使每个 micro-batch 的总 Token 数接近目标值，相比固定大小的 micro-batch 能更好地利用 GPU。它同时也是一种有效的 OOM 防护机制——使用固定的 `--micro-batch-size` 时，一批异常长的序列可能超出 GPU 显存，而动态批处理通过 `--max-tokens-per-gpu` 限制每个 micro-batch 的总 Token 数，使显存使用可预测。

```bash
--use-dynamic-batch-size \
--max-tokens-per-gpu 9216
```

使用 Context Parallelism (CP) 时，`--max-tokens-per-gpu` 应设为约 `max_response_len / cp_size`。

如果计算 log probs 是单独的瓶颈，可以为该阶段设置不同的 Token 预算：

```bash
--log-probs-max-tokens-per-gpu 12288
```

::: tip
如果训练中遇到 OOM，将固定的 `--micro-batch-size` 切换为 `--use-dynamic-batch-size` 并设置保守的 `--max-tokens-per-gpu` 通常是第一步。更多详情请参阅 [OOM 排查指南](./oom-troubleshooting.md)。
:::

---

## 并行配置

### 张量并行与序列并行

对于可放入单节点的模型，张量并行 (TP) + 序列并行 (SP) 是最常见的配置：

```bash
--tensor-model-parallel-size 2 \
--sequence-parallel
```

较大模型（30B+）通常使用 TP=2 或 TP=4 并启用 SP。

### MoE 专家并行

对于 MoE 模型（如 Qwen3-30B-A3B），将专家分布到多个 GPU：

```bash
--expert-model-parallel-size 2 \
--expert-tensor-parallel-size 1
```

### 上下文并行

长上下文训练时，将序列拆分到多个 GPU：

```bash
--context-parallel-size 2
```

---

## Optimizer offload 调优

优化器内存卸载到 CPU 有两条不同路径。`--optimizer-cpu-offload` 使用 Hybrid Device Optimizer，把部分更新放到 CPU 执行，比例由 `--optimizer-offload-fraction` 控制。`--chunked-optimizer-state-offload` 则在更新间隙将选中的优化器状态和 master weights 常驻 CPU，Adam 更新仍在 GPU 上执行。两种模式互斥。

需要使用 CPU 常驻状态、GPU Adam 时，可在完整启动配置中追加以下参数。这里的比例和 chunk 大小仅作为测量起点，不是默认值或通用最优值：

```bash
--chunked-optimizer-state-offload \
--optimizer-state-offload-fraction 0.5 \
--optimizer-state-offload-chunk-size-mb 256
```

offload fraction 按 parameter bundle 选择卸载对象，包括 tensor states 和独立 master weights；解析器默认值为 `1.0`，设为 `0` 则关闭卸载。chunk size 是每个 tensor-state staging buffer 的 MiB 软目标；每个活跃 manager 可同时使用两个 buffer，单个原子 parameter state 也可能超出目标。选中的 master weights 始终完整恢复，因此 chunk size 不代表总显存上限。默认 chunk size `0` 会整体恢复选中的 tensor states。

先用 profile 确定瓶颈。若 CPU Adam 占主导，检查 CPU 线程竞争和 NUMA 绑定，显存允许时再对比 GPU Adam；若传输占主导，分别调整 offload 比例与 chunk 大小，更大的 chunk 可能增加显存或减少重叠。复用 CPU canonical state buffers，避免每步重建。冷启动与稳态分开计时，在相同输入和精度下记录 optimizer 时间、传输时间、峰值内存、actor MFU 和整步耗时。数据预取可能减少 actor 计时范围外的输入等待，因此整步更快时 actor MFU 仍可能不变。

offload 比例大于零时，优化器 checkpoint 读写需要 `--ckpt-format torch_dist`，保存优化器状态必须同步执行；不支持 Megatron-FSDP 和 full-iteration CUDA graphs。checkpoint 限制详见[异步 Checkpoint 保存](./async-checkpoint.md)。

需要在梯度非有限时跳过整次更新，可在训练 worker 环境中设置 `RELAX_SKIP_NONFINITE_GRAD=1`。对于 chunked Adam，要求 BF16 precision-aware GPU Adam，并使用完整 FP32 master weights、gradients 和 moments。该 guard 不支持 remainder storage、CPU optimizer 计算或 overlap parameter gather；FP8/FP4、Megatron-FSDP 等其他限制仍然适用。跳过时参数、优化器状态和 scheduler 进度应保持不变，清空梯度后，下一次有限更新应能正常执行。

---

## 激活重计算

重计算以计算换内存。对大多数 RL 训练场景，建议启用重计算：

```bash
--recompute-granularity full \
--recompute-method uniform \
--recompute-num-layers 1
```

该配置在所有层上均匀重计算激活。根据显存/计算的权衡调整 `--recompute-num-layers`。关于 `selective` 粒度和 `block` 方法的更多细节，请参考 [Megatron-LM 文档](https://github.com/NVIDIA/Megatron-LM)。

---

## 多模态处理并行化

训练多模态模型（如 Qwen3-VL）时，HuggingFace 的图像/视频数据处理器可能因 Python GIL 成为 CPU 瓶颈。`--mm-processor-pool-size` 参数创建 `ProcessPoolExecutor` 来绕过 GIL 竞争：

```bash
--mm-processor-pool-size 4
```

| 值 | 行为 |
|---|---|
| `0`（默认） | 使用 `ThreadPoolExecutor` — 受 GIL 竞争影响 |
| `> 0` | 创建指定数量 worker 的 `ProcessPoolExecutor`，实现真正的 CPU 并行 |

::: tip
建议从每 GPU 可用的 CPU 核数开始设置。例如，在 64 CPU、8 GPU 的节点上，可尝试 `--mm-processor-pool-size 8`。
:::

---

## SGLang 推理引擎调优

### 内存分配

控制 SGLang 为 KV Cache 预留的 GPU 显存比例：

```bash
--sglang-mem-fraction-static 0.8
```

通常取值在 0.6 到 0.85 之间。Colocate 模式下，较高的值（0.8）会减少训练可用的显存但提高推理吞吐。全异步模式下使用独立 GPU 时，可以设得更高。

### 推理 TP 大小

设置每个推理引擎实例使用的 GPU 数：

```bash
--rollout-num-gpus-per-engine 1
```

对于大模型，需要增大此值以满足模型最低 TP 需求。在可能的情况下使用 TP=1 可获得最佳的单请求吞吐。

---

## Partial Rollout（部分生成）

在长响应场景（如代码生成、思维链推理）中，等待所有样本完全生成完毕会导致训练 GPU 长时间空闲。Partial Rollout 通过允许未完成的样本被中断并回收到数据缓冲区来避免这个问题，使训练可以先使用已完成的样本继续进行：

```bash
--partial-rollout
```

### 控制中断频率

默认情况下，一个样本可以被无限次中断。设置 `--partial-rollout-max-aborted-count` 来保证样本在被中断一定次数后最终完成生成：

```bash
--partial-rollout \
--partial-rollout-max-aborted-count 3
```

### On-Policy 掩码

当一个样本被回收并在后续 rollout 中继续生成时，其早期 Token 是在之前的策略版本下生成的。使用 `--mask-offpolicy-in-partial-rollout` 来掩码这些 off-policy Token，使只有 on-policy 生成的 Token 参与训练：

```bash
--partial-rollout \
--mask-offpolicy-in-partial-rollout
```

::: tip
Partial Rollout 最适合 `max_response_len` 较大（如 8K+）且响应长度差异较大的工作负载。对于短且长度均匀的响应，回收的开销可能不值得。
:::

---

## 数据加载优化

### 流式数据集

对于内存放不下的超大数据集，使用流式模式：

```bash
--use-streaming-dataset \
--streaming-buffer-size 10000
```

### 数据均衡

在数据并行 rank 间均匀分配 Token 数量以减少空闲等待：

```bash
--balance-data
```

在静态/序列长度均衡路径上，`--balance-data` 会启用 `SeqlenBalancedSampler`，并使用 `karmarkar_karp` 在数据并行 rank 间均衡 Token。

全异步结合 `--use-dynamic-batch-size` 时，动态 batch 路径会通过 `StreamingTokenBudgetSampler` 自动做 DP token 均衡。此时传入 `--balance-data` 是允许的，但不会额外增加一次均衡。

::: warning
使用 `--balance-data` 时，同一 Prompt 的不同响应可能被分到不同训练步。
:::

---

## 权重更新流水线

对于参数量大的 MoE 模型，分块进行权重更新以避免显存尖峰：

```bash
--update-weight-buffer-size 536870912  # 512 MB
```

如果在权重同步期间观察到显存压力，可减小该值。

### Megatron Bridge 分片权重更新

在 fully async 模式下，对 BF16 策略模型，Bridge 可以在各个贡献训练分片上与上次已确认的版本求差。首次发布发送完整权重，后续发布汇集发生变化的 HF 坐标和数值，交给 Rollout worker 安装。每个 Rollout rank 在自己的 GPU 上展开稀疏条目，调用模型原生权重加载器。原生加载器拷贝张量或通过下标赋值时，掩码都会保留 NaN 位置的原有权重。因此，权重变成真实 NaN 或 NaN 的原始位发生变化时，要到下次全量发布才会写入。这种 NaN 延后写入只适用于普通掩码稀疏条目。发生变化的原生依赖组若包含 NaN 或无穷值，会拒绝此次发布，包括未变化的同组成员中已有的非有限值。对拷贝后还会变换目标值的加载器，需与原生全量安装结果对照。

传入 `--megatron-to-hf-mode bridge --custom-config-path training.yaml`，并在 YAML 中加入以下配置。训练与 Rollout 进程都要能读取这两个文件。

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

示例配置了 3 GiB 暂存区、每个接收 rank 24 GiB GPU 预算、每个训练 rank 36 GiB GPU 工作区预算及 48 GiB 主存预算；这些同步预算不包含模型与其他训推分配。Qwen3.5-27B 的一个 BF16 词嵌入张量就有 2,542,796,800 字节，默认 512 MiB 暂存区无法容纳其首发 FULL 帧。其他模型与布局应按最大的完整原生加载组设置暂存区。发生变化的原生依赖组还须同时满足 `bucket_bytes`，以及 `nccl_socket` 下的 `gpu_budget_bytes // 8`；有效上限取这三个预算的最小值。接收端工作区为 `receiver_gpu_budget_bytes - staging_budget_bytes`；主存快照可用空间为 `host_budget_bytes - 2 * staging_budget_bytes - 16777216`，必须容纳已确认和待确认的两份本地分片（开启 `receive_overlap` 时再扣除 16 MiB）。因此，增大暂存区也会占用接收端工作区和主存快照额度。将 `receive_overlap` 设为 `true` 可以在生成期间预收满足条件的不可变差分，安装仍在暂停生成后进行。

在 JSON 中设置 `auto_select: true`，可在每个任务内选择一次原生 DCS FULL 或 Delta。首发使用原生 FULL 并建立 Delta 基线；随后两次更新分别测量原生 FULL 和 Delta 的完整 Actor 同步调用耗时，包含快照维护和发布确认。从第三次更新开始，所有训练 rank 统一使用较快的路径，耗时相同则选 FULL。失败发布和恢复用的 FULL 播种不计作 Delta 样本；校准期间发生恢复播种时，重新进行两次探测。auto 在分配快照和连接接收端前，统一检查每个训练 rank 能否容纳两份可变分片快照；发送流水线可用时计入 pinned bank 的对齐开销。主存快照预算不足时直接保留原生 FULL，跳过 Delta 探测。已知不支持的流式映射也会在原生发布完成后永久选择 FULL。FULL 胜出或映射不支持时，auto 在发布确认后释放 Delta 快照与传输资源，后续更新直接走原生 DCS。auto 接收进程在准入后按需启动。`auto_select` 默认关闭，不能与 `full_only: true` 同时启用。开启 auto 时，`anchor_interval` 须为零或至少为 3，以留出完成两次探测的更新。

对于 Qwen3.8 PLE 等由 Bridge 按行分片导出的嵌入表，训练 rank 按窗口比较原生 HF 分片，并对变化元素执行映射原有的 TP 求和。首发全量无法确认行范围或完整 TP 所有者组时，后续同步继续发送原生全量权重。发布记录给出 `unsupported_streamed_layout` 和训练 rank 判定回退的具体原因。

`anchor_interval` 和 `verify_every` 默认为零。显式设 `anchor_interval: 3` 会在第 3、6 等次更新后直接发送全量。正整数 `verify_every: K` 会在每第 K 次稳态差分安装后追加同一版的原生全量，比较所有已注册参数及 buffer 的原始字节，再返回最终回执。空差分也计一次。首发、周期全量和因重建或恢复触发的全量不占用差分计数。在开启校验时，每个接收进程需要临时磁盘空间存放一份本地已安装状态；可用 `RELAX_DELTA_VERIFY_TMPDIR` 指定目录，校验结束即释放。如果差分跳过了新增或改变的真实 NaN，而校验先于下一次全量锚点发生，追加的原生 FULL 会写入该 NaN，随后字节比较失败。该发布不会获得确认，接收端版本仍保留上一次已确认值，但模型已被 FULL 加载修改，需要通过全量发布恢复；校验不会静默接受此次 NaN 变化。

---

## 全异步训练

如需最大化吞吐，使用全异步训练流水线，为训练和推理分配独立的 GPU 集群：

```bash
--fully-async \
--max-staleness 1 \
--num-data-storage-units 1
```

### 陈旧度调优

`--max-staleness` 参数控制 rollout 数据相对于当前训练模型可以落后多少个版本。它直接影响吞吐量与数据新鲜度之间的权衡：

| 值 | 行为 |
|---|---|
| `1`（默认） | 训练仅消费当前或前一个版本的数据。吞吐较低但数据更新鲜 |
| `2-3` | 允许适度陈旧的数据。对大多数工作负载是较好的平衡 |
| 更高 | 减少训练等待时间从而提高吞吐，但数据可能由较旧的策略生成 |

::: tip
建议从 `--max-staleness 1` 开始，如果观察到训练进程频繁等待新鲜的 rollout 数据，再逐步增大。关注训练 loss 的稳定性——如果更高的陈旧度导致 loss 不稳定，则降低该值。
:::

完整配置请参阅[全异步训练流水线](./fully-async-training.md)。

---

## 推荐配置

### Qwen3-4B 8 GPU（Colocate）

```bash
--tensor-model-parallel-size 2 \
--sequence-parallel \
--recompute-granularity full \
--recompute-method uniform \
--recompute-num-layers 1 \
--use-dynamic-batch-size \
--max-tokens-per-gpu 9216 \
--sglang-mem-fraction-static 0.8 \
--colocate
```

### Qwen3-30B-A3B 16 GPU（全异步）

```bash
--tensor-model-parallel-size 2 \
--sequence-parallel \
--expert-model-parallel-size 2 \
--recompute-granularity full \
--recompute-method uniform \
--recompute-num-layers 1 \
--optimizer-cpu-offload \
--sglang-mem-fraction-static 0.6 \
--fully-async
```

---

## 调优后 GPU 利用率

下表汇总了各 launch 脚本经性能调优后的 GPU 利用率实测结果，可作为对应配置的健康度参考基线。

| 任务 | GPU UTIL (%)（治理后） | GPU SM (%)（治理后） |
|---|---|---|
| `run-qwen3-4B-8xgpu` | 87 | 61 |
| `run-qwen3-30B-A3B-int4-8xgpu` | 71 | 47 |
| `run-qwen3-vl-4B-8xgpu` | 70 | 32 |
| `run_deepeyes` | 66 | 32 |
| `run-qwen35-9B-8xgpu-openr1mm-hybrid-async` | 69 | 42 |
| `run-qwen35-35B-A3B-16xgpu` | 64 | 35 |
| `run-qwen35-9B-8xgpu` | 78 | 64 |
| `run-qwen36-35B-A3B-8xgpu-image` | 63 | 35 |

---

## 下一步

- [OOM 排查指南](./oom-troubleshooting.md) — 调优导致内存问题时的处理方法
- [配置参考手册](./configuration.md) — 完整参数列表
- [调试指南](./debugging.md) — 隔离排查训练和推理问题
