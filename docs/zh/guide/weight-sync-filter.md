# 权重同步时跳过固定参数

冻结参数仍可能在每次权重同步中被搬运、转换和发送。对于训练期间保持不变的权重，Relax 可以在接收方首次成功完成全量同步后跳过这些操作，后续只更新其余权重。

这项功能默认关闭。首次同步始终发送完整权重，包括使用已有 checkpoint 加载的接收方；新建或重建接收方后重新全量同步。Rollout 和 raw ActorFwd / Reference 接收方分别记录初始化状态，同步失败不会将该接收方标记为初始化完成。

## 通用配置

在现有训练启动参数中加入 `--weight-sync-skip-params`，后面跟一个或多个正则表达式。它对训练端的参数或持久化 buffer 名称执行 `re.search`；Megatron Bridge 使用全局 Megatron 名称，而不是转换后的 HF 名称。

例如，在具有 `vision_model` 和 `vision_projection` 模块的 Megatron 多模态模型中，可以冻结并省传这两个模块：

```bash
--freeze-vision-model \
--freeze-vision-projection \
--weight-sync-skip-params '(^|\.)vision_model\.' '(^|\.)vision_projection\.'
```

先按实际训练模型的参数名称选择规则。这个参数不会冻结权重，也不会替使用者检查所有匹配张量是否保持不变；误选仍在训练的权重会使推理端落后于训练端。涉及融合的成对投影时，应同时选择两个投影，避免只过滤融合张量的一部分。

## Qwen3.8 冻结 PLE 模板

Megatron 的 Qwen3.8 PLE 推荐使用专用选项：

```bash
# 同时配置训练 worker 的环境；不能只设置提交端 shell。
export QWEN38_PLE_CPU_OFFLOAD=1

# 合并到已有冻结列表，保留原有规则；这里以 Qwen3.8 的 indexer 为例。
--freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.' \
--qwen38-skip-frozen-ple-sync
```

不要重复追加 `--freeze-params-name-list`：重复声明会用最后一组值覆盖已有规则。

`--qwen38-skip-frozen-ple-sync` 不负责冻结或 offload。它根据实际模型检查 PLE 表：找到目标表，且各训练 rank 上的目标表均位于 CPU、`requires_grad=False` 时，才生成 PLE 省传规则。检查也包括以持久化 buffer 保存的表。不满足条件时不启用该自动规则；不要以“传入了选项”代替检查实际冻结和设备状态。

自行编写 Ray 启动入口时，需要将 `QWEN38_PLE_CPU_OFFLOAD=1` 放入训练 worker 的 runtime environment，并传播到嵌套 Actor。已有脚本若随后将它设回 `0`，也需要相应调整。

这个专用选项选择的是 `ple_embedding.ngram_embedding.weight` 表，不会省略整个 PLE 模块。其余权重继续按原同步流程更新。使用通用正则表达式时，同一张 Megatron 表的规则可写成：

```bash
--weight-sync-skip-params '(^|\.)per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$'
```

通常选择专用选项即可，无需再添加这条通用规则。

### 使用 8 层、16 张 H20 的 GRPO 示例

准备支持 Qwen3.8 的 Relax 训练镜像和一个独占的两节点 Ray 集群，每节点 8 张 H20。以下路径都是示例，模型、数据和 checkpoint 根目录需要在所有节点可见。

```bash
export MODEL_DIR=/shared/models/Qwen3.8-Flash-Next-8L
export DATA_DIR=/shared/data
export SAVE_DIR=/shared/checkpoints/qwen38
export RAY_ADDRESS='<ray-head-ip>:6379'
export RAY_DASHBOARD_ADDRESS='http://<ray-head-ip>:8265'

export EXP_NAME=qwen38-8l-grpo-ple-skip
export QWEN38_SKIP_FROZEN_PLE_SYNC=1
unset RAY_NO_WAIT
bash scripts/entrypoint/ray-job.sh scripts/training/text/run-qwen38-flash-next-8l-16xgpu-async.sh
```

`MODEL_DIR` 直接指向实际 8 层 HF checkpoint，包含完整 PLE 表；`DATA_DIR` 下需要有 `dapo-math-17k/dapo-math-17k.jsonl`。脚本会配置 PLE 冻结、CPU offload 和 worker 环境传播，并在开关为 `1` 时添加 `--qwen38-skip-frozen-ple-sync`。

此脚本采用 GRPO 和 full-async：Actor 8 卡、Rollout 4 卡、Reference 2 卡、ActorFwd 2 卡，合计 16 卡；Actor TP8、Rollout TP4、Reference / ActorFwd TP2。默认三个 rollout 分区、每分区两次 optimizer update，不执行评测或动态奖励筛选。它不是完整 48 层模型的资源配置模板。

脚本中的 `QWEN38_SKIP_FROZEN_PLE_SYNC` 默认值为 `1`，与命令行专用选项默认关闭的行为不同。关闭省传、保留冻结和 CPU offload 的对照配置为：

```bash
export EXP_NAME=qwen38-8l-grpo-full-sync
export QWEN38_SKIP_FROZEN_PLE_SYNC=0
unset RAY_NO_WAIT
bash scripts/entrypoint/ray-job.sh scripts/training/text/run-qwen38-flash-next-8l-16xgpu-async.sh
```

独立对照使用不同的 `EXP_NAME`，避免加载另一组的 checkpoint。脚本将保存和恢复路径设为 `$SAVE_DIR/$EXP_NAME`。取消设置 `RAY_NO_WAIT` 或将其设为空时，提交会阻塞等待 Ray Job 完成；任何非空值（包括 `0`）都会异步提交。

## Qwen4 冻结 PLE 模板

Qwen4-35B-A3B 使用现有 Qwen4 Bridge 和 `scripts/models/qwen4-35B-A3B.sh` 的模型配置。在包含 Rollout 接收方的 Qwen4 训练命令中，可加入以下配置：

```bash
# 当前 Megatron 依赖与 Qwen3.8 共用此 CPU offload 环境变量。
export QWEN38_PLE_CPU_OFFLOAD=1

# 合并到已有训练参数；保留其它 train-env-vars 字段和冻结规则。
--megatron-to-hf-mode bridge \
--train-env-vars '{"QWEN38_PLE_CPU_OFFLOAD":"1"}' \
--freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$' \
--qwen4-skip-frozen-ple-sync
```

`--qwen4-skip-frozen-ple-sync` 默认关闭，与 Qwen3.8 专用选项复用同一套表名匹配、跨 rank 冻结和 CPU 检查。只省略 `ngram_embedding.weight` 大表，不省略整个 PLE 模块；PLE 投影、卷积等其它权重可以继续训练和同步。无需同时传入 Qwen3.8 专用选项或重复填写通用省传正则。

CPU offload 仍使用 `QWEN38_PLE_CPU_OFFLOAD`，不是 `QWEN4_PLE_CPU_OFFLOAD`。`--train-env-vars` 将其配置到训练 worker；已有 JSON 字段应合并，避免重复声明覆盖其它配置。模型和数据路径、并行方式及资源分配沿用原 Qwen4 训练配置。现有 Qwen4 SFT 脚本没有 Rollout 接收方，不能用它验证权重同步省传。

Qwen4 同样保留首次全量、接收方重建后重新全量以及推理权重卸载的备份要求。此选项不改变模型加载和权重映射，也不提供任意冻结参数的自动省传。

## 推理端权重卸载

同时使用省传和 `--offload-rollout` 时，推理端必须保留已收到的权重。Relax 会自动启用 SGLang 的**整模 CPU 权重备份**，而非只备份被跳过的 PLE；这会增加主机内存占用。若通过 SGLang 配置将该备份关闭，启动会拒绝此组合。

不卸载 Rollout 权重的 full-async 配置不会因为省传选项而强制增加整模 CPU 备份。首次完整同步仍可能需要较大的 GPU 暂存空间；省略后续 PLE 传输不消除首次同步的内存需求。

省传不改变 NCCL 的 RDMA / Socket 网络选择。Colocate LoRA 的 adapter 发布仍发送完整 adapter，不按其中的单个张量应用通用省传规则。`--use-direct-gpu-weight-sync` 是另一项 colocate 同步优化，不是开启本功能的必要参数。

相关说明：[全异步训练](./fully-async-training.md)、[DCS](./distributed-checkpoint.md)、[共卡权重更新流水线](./update-weights-pipeline.md)。
