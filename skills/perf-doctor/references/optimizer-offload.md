# Optimizer offload 调优

适用于 optimizer step 耗时偏高、CPU offload 后 GPU 等待、状态迁移峰值显存过高的问题。用户配置说明见 [性能调优指南](../../../docs/zh/guide/performance-tuning.md#optimizer-offload-调优)。

## 先确定实际执行路径

| 路径 | 计算位置与状态位置 | 优先检查 |
| --- | --- | --- |
| `--optimizer-cpu-offload` | Hybrid Device Optimizer 将部分 Adam 更新放到 CPU；比例由 `--optimizer-offload-fraction` 控制 | CPU Adam 时间、线程竞争、NUMA、梯度 D2H 和参数 H2D |
| `--chunked-optimizer-state-offload` | 选中的状态和 master weights 在更新间隙常驻 CPU，Adam 在 GPU 执行；比例由 `--optimizer-state-offload-fraction` 控制 | tensor-state 分块、master 完整恢复窗口、传输与计算重叠、CPU canonical storage 复用 |

两个模式互斥。不要把 CPU canonical storage 当成 CPU Adam 计算，也不要把常驻理解为全部状态常驻 GPU。确认镜像中的 Megatron 参数解析、optimizer config 和实际实例类型，不能仅从脚本注释判断。

Relax 入口在 `relax/backends/megatron/`，nonfinite 支持范围在 `relax/utils/training/nonfinite_grad.py`；分块实现位于配套 Megatron 的 `megatron/core/optimizer/cpu_offloading/chunked_optimizer_state_offload.py`。用户自建镜像需重新核对这些接口。

## 从证据选择改动

- **CPU Adam 占主导**：检查每 rank 实际可用 CPU、线程数、NUMA 与 GPU/内存亲和性。逐档调整线程，不能用宿主机总核数作为每 rank 线程数。若 GPU 有余量，可对比分块 GPU Adam；保持 precision、数据、batch 和 checkpoint 条件一致。
- **传输或暂存窗口占主导**：比较 offload fraction 和 chunk size。可以从 fraction `0.5`、chunk `256` MiB 开始探索，但它们不是通用最优值。更大的 chunk 会增加峰值显存，可能减少流水重叠，不能假设 `512` MiB 更快。每次只改变一个变量，并记录回退项。
- **首次状态初始化或重复分配占主导**：将冷启动与稳态窗口分别计时，检查 CPU canonical master/m/v 的 storage 是否复用、是否每轮重建 pinned buffers。验证常驻 runtime 时，记录进程、模型、optimizer 和工作区哪些被保留，哪些改动需要重启；普通文件修改不等于已在运行进程生效。
- **输入等待占主导**：另行检查数据预取与队列等待。预取可能减少整步耗时，却不改变 actor 计时范围内的 MFU；不能因此判定无效，也不能把它的端到端收益记成 optimizer 收益。预取参数须从当前数据入口核对。

chunk size 是每个 tensor-state staging buffer 的软目标；重叠时每个活跃 manager 可同时持有两个 buffer，单个原子 parameter state 也可能超出目标。选中 master weights 始终完整恢复，不能用 `2 × chunk size` 作为总显存上限。chunk `0` 会整体恢复选中的 tensor states。

## 测量与正确性

报告 baseline/candidate 的版本、dtype、并行布局、输入 token 分布、offload fraction、chunk size、预热与测量窗口。分别记录 optimizer/传输时间、actor MFU、整步耗时、峰值 GPU/CPU 内存。变长 batch 的 MFU 用窗口总 FLOPs / 总 actor 时间聚合，不能机械平均每步 MFU。不要把不同数据或不同 offload 比例的组合变化当作某个 kernel 的独立收益。

启用 `RELAX_SKIP_NONFINITE_GRAD=1` 时，当前 chunked Adam 支持 BF16、precision-aware GPU Adam，以及完整 FP32 master、gradient、m/v；不支持 remainder storage、CPU optimizer compute 或 overlap parameter gather。还需遵守 guard 对 FP8/FP4、Megatron-FSDP 等配置的拒绝检查。不要通过关闭这些检查宣称兼容。

更改 optimizer/offload 生命周期时，验证有限梯度轨迹，以及在单 rank 注入 NaN/Inf 后所有 rank 一致跳过：参数、master/m/v、step、LR 不前进，梯度清空，下一次有限更新与参考一致。覆盖状态初始化前后；单卡或 CPU 结果不能替代多 rank 一致性验证。已有回归入口：

- `tests/cpu/backends/megatron/test_nonfinite_step_skip_cpu.py`
- `tests/backends/megatron/test_distributed_optimizer_forward_offload_gpu.py`

训练或 benchmark 仍按用户授权范围执行；配置诊断本身不授权启动任务。
