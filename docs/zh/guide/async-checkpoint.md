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
# TMS Offload 沿用 --offload-train，不必加 --selective-offload；已验证 TMS 0.0.10 / NVRx 0.6.0。
```

启动命令未使用 `CKPT_ARGS` 的脚本，将 `"${CKPT_ARGS[@]}"` 追加到现有 `python relax/entrypoints/train.py` 命令即可。

## 使用限制

上面的优化配置仅适用于 CUDA Megatron 的 `torch_dist` 保存。请移除以下冲突配置：

| 不兼容的 flag 或取值 | 限制 |
| --- | --- |
| `--async-ckpt-use-cpu-shm` | 本优化使用同进程 CPU 快照，不使用 SHM writer。 |
| `--enable-msc` | 本优化仅支持标准文件系统 writer。 |
| `--dist-ckpt-workers` 不为 `1` | 每 rank 仅支持一个 writer。 |
| `--async-strategy` 不为 `nvrx`；`--ckpt-format` 不为 `torch_dist` | 必须使用示例中的策略和格式，并保留 `--async-save`、`--use-persistent-ckpt-worker`。 |
| `--train-backend fsdp` / `--train-backend fsdp_turbo` | 不能使用此 Megatron 初始化 hook。 |
| `--save-lora-only` | 不支持与 `--async-save` 同时开启。 |
| `--chunked-optimizer-state-offload`（旧名 `--offload-optimizer-states`） | 当 `--optimizer-state-offload-fraction > 0` 且保存优化器状态时，不能开启 `--async-save`。比例为 `0` 或开启 `--no-save-optim` 时不受此限制；后者不保存优化器状态。 |

直接使用示例中的 hook 时，启动参数校验会拒绝冲突配置；通过自定义 hook 调用 `install(args)` 时，安装阶段仍会校验。ModelOpt 转换模型也不支持本优化，在保存前检查实际模型状态。

- `--offload-train`、`--optimizer-cpu-offload`、`--custom-megatron-before-train-step-hook-path`、`--reset-optimizer-states` **允许使用**：先完成必要 CPU 快照，再后台写盘。Actor 常驻 GPU 且未使用这些配置时，符合条件的 Adam 状态复制可与下一步前反向重叠。
- 保存调用返回不代表 checkpoint 已可恢复，需等框架提交完成。恢复时仍用 `--load` 指向已提交的 checkpoint；`--save-hf` 不会因此自动异步化。

## 35B 参考效果

以下为同方案早期实现的 BF16 Qwen3.5-35B-A3B 实测：单机 8 张 H20-3e，完整权重和 Adam 状态写共享挂载盘。表中为**稳态保存均值，单位秒**，取第二、三次保存的平均 Actor 阻塞时间，包含上一份提交，不含返回后可能发生的更新前复制等待，不代表落盘耗时或整段训练提速。

| 场景 | 同步保存 | Megatron 原生异步 | 本方案优化 |
| --- | ---: | ---: | ---: |
| Colocate，Actor 常驻 GPU，TP4 / EP8 / PP1 / CP1 | 272.69 | 47.05 | 6.75 |
| Fully Async，6 卡 Actor（TP1 / EP1 / PP6 / CP1）＋2 卡 Rollout | 264.40 | 20.04 | 8.01 |
| CPT，8 卡，TP4 / EP8 / PP1 / CP1 | 288.98 | 24.21 | 8.08 |

::: info 注意
原生 Megatron 异步保存与 TMS Offload 组合时可能出现 CUDA IPC 错误（本次为 NVRx 持久 worker、CPU SHM 关闭）。原生 worker 通过 CUDA IPC 向子进程共享 GPU 张量，本次失败发生在内存句柄导出阶段。本方案由同进程线程写 CPU 快照，避开了这条 IPC 路径。
:::

参考实验的每 rank 池预算／预热为 60／60 GiB（Fully Async 为 84／76 GiB），整机预热 480 GiB（Fully Async 为 456 GiB）；这些不是上例 8／0 GiB 配置的性能承诺。按主机容量调整缓冲预算，更换模型、精度或并行布局后先验证保存、恢复和续训。
