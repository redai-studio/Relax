# 异步 Checkpoint 保存

异步保存将 checkpoint 写盘放到后台，减少训练等待。本文介绍 Megatron 原生异步保存，以及通过 Relax 初始化 hook 启用的优化路径。保存目录和频率仍由 `--save`、`--save-interval` 控制。

## 工作方式

同步保存需要等 CPU 快照、写盘和提交全部完成。原生异步保存先准备快照，再让后台 worker 写盘。优化路径进一步复用保存计划和页锁定 CPU 缓冲，并将可安全延后的 Adam 状态复制放到后台：

1. 保存时先把模型权重和不能延后的状态复制到 CPU。
2. 训练继续运行，后台完成剩余 Adam 状态的 GPU → CPU 复制，再写盘。
3. 下一次更新参数前，训练确认后台复制已完成，避免修改正在保存的数据。

上述 Adam 复制与计算的重叠仅用于训练 Actor 常驻 GPU 的情况。开启训练 Offload 时，全部必要状态先完成 GPU → CPU 复制，再允许卸载；后台写盘仍可与后续流程重叠。

这一优化不建立额外的 GPU 权重快照，主要容量成本在主机内存。保存调用返回时，checkpoint 可能还不能恢复；只有写入和框架提交完成后，它才成为新的恢复点。下一次保存及正常退出仍可能等待未完成的任务。

## 开启方式

使用[安装指南](./installation.md)中的 Relax 镜像和配套 Megatron 补丁。在已有 Megatron 训练配方中加入以下参数，即可开启原生异步保存：

```bash
--ckpt-format torch_dist \
--async-save \
--use-persistent-ckpt-worker \
--async-strategy nvrx
```

启用本文的优化路径时，再加入：

```bash
--ckpt-assume-constant-structure \
--dist-ckpt-workers 1 \
--custom-megatron-init-path relax.backends.megatron.async_checkpoint.install
```

保持 `--async-ckpt-use-cpu-shm` 关闭，默认即为关闭。保存计划复用要求同一任务内的模型和优化器结构保持不变。若已有自定义初始化 hook，需要在原 hook 中调用 `install(args)`，不能用第二个参数覆盖它。

### CPU 缓冲池

默认不预留缓冲池，按需分配页锁定 CPU 内存。希望跨轮复用缓冲时，可通过 `--train-env-vars` 传给所有训练 rank：

```bash
--train-env-vars '{"RELAX_CHECKPOINT_PINNED_POOL_GIB":"8","RELAX_CHECKPOINT_PINNED_WARM_GIB":"0","RELAX_CHECKPOINT_PINNED_PACK":"1"}'
```

上例每 rank 最多使用 8 GiB 可复用池，不在启动时预热，而是按需增长。已有 `--train-env-vars` 时合并这些字段，保留其他设置。

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `RELAX_CHECKPOINT_PINNED_POOL_GIB` | `0` | 每 rank 的可复用池预算，单位 GiB；`0` 表示不使用池。 |
| `RELAX_CHECKPOINT_PINNED_WARM_GIB` | 等于池预算 | 启动时预热量，不能超过池预算。 |
| `RELAX_CHECKPOINT_PINNED_PACK` | 关闭 | 按张量大小降序装入缓冲块，并允许池按需增长；预热量小于池预算时必须设为 `1`。 |

池不足时，剩余数据回退到前台复制到普通 CPU 内存。池预算不限制整个任务的主机内存；还需预留其他快照、训练状态和文件页缓存空间。池内存会保留供后续保存复用，不会在每次写盘后立即归还系统。启动预热失败时，各 rank 一起回退到普通 CPU 内存。

## 35B 参考性能

下表来自同方案早期实现的实验，使用 BF16 Qwen3.5-35B-A3B、单机 8 张 H20-3e，保存权重和完整 Adam 状态，全部写入共享挂载盘。Colocate 的 Actor 常驻 GPU，只卸载 Rollout；Fully Async 使用 6 卡 Actor、2 卡 Rollout，Actor 不卸载。

每格为 **首次 / 后续平均**，单位秒；后续平均取第二、第三次。阻塞从训练组进入保存调用计到所有训练 rank 返回，包含上一份提交等待，**不包含之后更新参数前可能发生的复制等待，也不代表落盘耗时**。

| 场景与训练并行配置 | 同步保存 | 原生异步 | 优化异步 | 优化组每 rank 池预算 / 预热（GiB） |
| --- | ---: | ---: | ---: | ---: |
| CPT，8 卡，TP4 / EP8 / PP1 / CP1 | 318.71 / 288.98 | 102.40 / 24.21 | 11.77 / 8.08 | 60 / 60 |
| RL Colocate，8 卡，TP4 / EP8 / PP1 / CP1 | 543.91 / 272.69 | 184.43 / 47.05 | 11.97 / 6.75 | 60 / 60 |
| RL Fully Async，6 卡 Actor，TP1 / EP1 / PP6 / CP1 | 323.82 / 264.40 | 121.66 / 20.04 | 12.79 / 8.01 | 84 / 76 |

实验中的后续保存调用阻塞约为 7–8 秒，比同步减少约 97%。这不等于训练吞吐提升 97%：后台仍需写出完整 checkpoint，收益取决于保存频率、训练与 Rollout 耗时、存储带宽及更新前等待。

上述缓冲配置不是默认值：CPT、Colocate 启动时共预热 480 GiB，Fully Async 共预热 456 GiB。预热在启动时完成，不计入表中保存阻塞。应按主机容量选择预算，不能把表中的等待时间直接视为默认配置或其他模型、存储环境的保证。

### TMS 训练 Offload

同一 35B 模型在 TMS 0.0.10、NVRx 0.6.0 的配套镜像中，也使用 8 张 H20-3e、TP4 / EP8 / PP1 / CP1 和共享挂载盘测试。开启 `--offload-train`，关闭 `--selective-offload`，并启用优化 hook，保存与原生恢复后续训均可完成。以下使用相同的首次／后续平均口径，仅优化组每 rank 池预算和预热均为 60 GiB：

| 保存方式 | 首次 / 后续平均（秒） |
| --- | ---: |
| 同步保存 | 458.04 / 478.56 |
| 优化异步 | 19.10 / 12.92 |

原生 NVRx 持久 worker 在上述 TMS、CPU SHM 关闭的组合中遇到 CUDA IPC 错误，未得到成功保存耗时。在上述版本中使用 TMS Offload 异步保存时，应启用本文的优化 hook，不能将优化路径的兼容结果套用于原生异步配置。

## 适用范围与限制

- **后端与格式**：优化路径要求 CUDA Megatron、`torch_dist`、NVRx、持久 worker、每 rank 一个文件系统写线程，且 CPU SHM 关闭；不适用于 FSDP 后端或 HF 导出。
- **训练 Offload**：优化路径可使用 TMS `--offload-train`，不要求开启 `--selective-offload`；也可选择 `--offload-train --selective-offload`。两种方式都在前台完成必要快照，再后台写盘，不将 Adam 复制与下一步计算重叠。TMS 的参考版本和结果见上节。
- **优化器与 hook**：只有可识别且满足条件的 Adam 状态会延后复制；其他状态在前台复制。优化器 CPU offload、自定义 before-step hook、重置优化器状态等配置也会关闭这部分重叠。
- **ModelOpt 转换模型**：优化 hook 暂不支持 ModelOpt 转换后的模型，会在准备快照前由所有 rank 一致拒绝保存。此类任务应移除优化 hook，选择镜像支持的原生保存方式。
- **不能组合的选项**：`--save-lora-only` 不支持异步保存；chunked optimizer state offload 的实际卸载比例大于 0，且保存优化器状态时，Megatron 也不允许开启 `--async-save`。

CPT 数据不代表指令 SFT 的独立性能结果。更换模型、精度或并行布局后，先检查主机内存与显存峰值，并完成一次保存、原生恢复和续训。恢复方式仍为 `--load` 指向已提交的 Megatron checkpoint；`--save-hf` 的导出不由本文配置自动异步化。
