# 异步 Checkpoint 保存

异步保存将 checkpoint 写盘放到后台，减少训练等待。本优化复用保存计划和 CPU 缓冲，不额外建立 GPU 权重快照。

## 开启配置

使用[安装指南](./installation.md)中的 Relax 镜像及配套 Megatron 补丁。在现有 Megatron 训练脚本的 `CKPT_ARGS` 定义后追加以下配置；已有的同名参数保留一份即可：

```bash
CKPT_ARGS+=(
    --ckpt-format torch_dist
    --async-save                           # 开启异步保存
    --use-persistent-ckpt-worker
    --async-strategy nvrx
    --ckpt-assume-constant-structure         # 同一任务内模型、优化器结构保持不变
    --dist-ckpt-workers 1
    --custom-megatron-init-path relax.backends.megatron.async_checkpoint.install

    # 可选：每 rank 使用最多 8 GiB 可复用 CPU 缓冲，启动不预热，之后按需增长。
    # 删除此参数也能启用优化，此时按需分配 pinned CPU 内存，不预留池。
    --train-env-vars '{"RELAX_CHECKPOINT_PINNED_POOL_GIB":"8","RELAX_CHECKPOINT_PINNED_WARM_GIB":"0","RELAX_CHECKPOINT_PINNED_PACK":"1"}'
    # 已有 --train-env-vars 时，将三个字段合并到原 JSON，不要覆盖原有设置。
    # 缓冲跨次保存保留；预算按 rank 累加，不是任务总内存上限。池不足时前台复制到普通 CPU 内存。
)

# 原启动命令已使用 "${CKPT_ARGS[@]}" 时，无需修改调用方式。
# --save、--save-interval、--load 继续沿用原配置。
# 不要开启 --async-ckpt-use-cpu-shm，默认即为关闭。
# 已有自定义初始化 hook 时，在原 hook 中导入并调用 install(args)，不要覆盖原 hook。
# TMS Offload 沿用 --offload-train，不必加 --selective-offload。
```

启动命令未使用 `CKPT_ARGS` 的脚本，将 `"${CKPT_ARGS[@]}"` 追加到现有 `python relax/entrypoints/train.py` 命令即可。

## 使用限制

上面的优化配置仅适用于 CUDA Megatron 的 `torch_dist` 保存。以下分别说明框架已有约束和本优化的实现范围；“当前未支持”不表示这些功能在原理上不能组合。

| 配置 | 限制来源 | 当前要求及原因 |
| --- | --- | --- |
| `--save-lora-only` ＋ `--async-save` | Relax 已有约束 | LoRA-only 保存路径不支持异步保存，不能同时开启。 |
| `--chunked-optimizer-state-offload`（旧名 `--offload-optimizer-states`）＋ `--async-save` | 配套 Megatron 已有约束 | 卸载比例大于 `0` 且保存优化器状态时，复用的 CPU 缓冲不能直接交给后台 writer。设置 `--optimizer-state-offload-fraction 0` 或 `--no-save-optim` 时不受此限制；后者不保存优化器状态。 |
| `--async-ckpt-use-cpu-shm` | 本优化的实现范围 | 当前自行管理 CPU 快照，未接入原生 SHM 分配和复用流程，需关闭此参数。 |
| `--enable-msc` | 本优化的实现范围 | 当前数据写入使用普通文件系统接口，未接入 MSC，需关闭此参数。 |
| `--dist-ckpt-workers` | 本优化的实现范围 | 当前固定使用单 writer，要求设为 `1`；未实现按此参数拆分写入。这不表示设为更大值必然造成保存错误。 |
| `--async-strategy`、`--use-persistent-ckpt-worker` | 本优化的实现范围 | 仅接入 NVRx writer 和队列，线程资源清理依赖 persistent 队列生命周期。使用 `--async-strategy nvrx` 并开启 `--use-persistent-ckpt-worker`、`--async-save`。 |
| `--ckpt-format` | 本优化的实现范围 | 仅实现 `torch_dist` 格式的快照和写入路径，需设为 `torch_dist`。 |
| `--train-backend` | 本优化的实现范围 | 仅接入 CUDA Megatron 后端，不能将此初始化 hook 用于 `fsdp` 或 `fsdp_turbo`。 |
| ModelOpt 转换模型 | 本优化的兼容性保护 | 尚未适配其额外同步保存流程与本优化的通信、提交顺序，保存前会拒绝此类模型。 |

表中的 Megatron 指 Relax 镜像配套版本（含补丁）。直接使用示例中的 hook 时，可由参数判断的限制在启动时校验；通过自定义 hook 调用 `install(args)` 时，安装阶段仍会校验。ModelOpt 则在保存前检查实际模型状态。

需要保留 MSC 的任务，请移除此优化 hook，使用镜像支持的原生保存路径。

- `--offload-train`、`--optimizer-cpu-offload`、`--custom-megatron-before-train-step-hook-path`、`--reset-optimizer-states` **允许使用**：先完成必要 CPU 快照，再后台写盘。Actor 常驻 GPU 且未使用这些配置时，符合条件的 Adam 状态复制可与下一步前反向重叠。
- 保存调用返回不代表 checkpoint 已可恢复，需等框架提交完成。恢复时仍用 `--load` 指向已提交的 checkpoint；`--save-hf` 不会因此自动异步化。

## 35B 参考效果

以下为同方案早期实现的 BF16 Qwen3.5-35B-A3B 实测：单机 8 张 H20-3e，完整权重和 Adam 状态写共享挂载盘。表中为**稳态保存均值，单位秒**，取第二、三次保存的平均 Actor 阻塞时间，计时从触发保存到全部训练 rank 返回，包含上一份提交等待，不含首次保存预热及返回后可能发生的更新前复制等待，不代表落盘耗时或整段训练提速。

| 场景 | 同步保存 | Megatron 原生异步 | 本方案优化 |
| --- | ---: | ---: | ---: |
| Colocate，Actor 常驻 GPU，TP4 / EP8 / PP1 / CP1 | 272.69 | 47.05 | 6.75 |
| Fully Async，6 卡 Actor（TP1 / EP1 / PP6 / CP1）＋2 卡 Rollout | 264.40 | 20.04 | 8.01 |
| CPT，8 卡，TP4 / EP8 / PP1 / CP1 | 288.98 | 24.21 | 8.08 |

::: info 注意
独立的 TMS Offload 补测使用 TMS 0.0.10 / NVRx 0.6.0，与上表实验分开进行。本优化可在该环境保存并提交 checkpoint；原生 Megatron 异步保存出现 CUDA IPC 错误（NVRx 持久 worker、CPU SHM 关闭）。原生 worker 通过 CUDA IPC 向子进程共享 GPU 张量，失败发生在内存句柄导出阶段。本方案由同进程线程写 CPU 快照，避开了这条 IPC 路径。
:::

参考实验的每 rank 池预算／预热为 60／60 GiB（Fully Async 为 84／76 GiB），整机预热 480 GiB（Fully Async 为 456 GiB）；这些不是上例 8／0 GiB 配置的性能承诺。按主机容量调整缓冲预算，更换模型、精度或并行布局后先验证保存、恢复和续训。
