# Qwen3.8 与 Qwen4 长上下文 SFT

在 32 张 Blackwell GPU 上，Qwen3.8 按长度选择后端，支持 32K–1M SFT。Qwen4 默认使用 MoK BF16/DDP，支持 32K–1M SFT。运行环境需包含所选 MoK 后端、HC/head 重计算、PLE 分块和 checkpoint 输入卸载实现。

MoK BF16 recipe都要求 **SM103**，与镜像提供的 MoK wheel 一致。MoK BF16 入口在提交前检查所有存活 GPU 节点的计算能力。`DRY_RUN=1` 会跳过硬件检查。Qwen3.8 另有 native recipe。`RELAX_SKIP_NONFINITE_GRAD=1` 与 MoK/FSDP 不兼容。

预检查保留 `RAY_ADDRESS` 中显式指定的 GCS 或 `ray://` 地址，并确认它属于 Ray 解析出的 Jobs 目标集群。若 `RAY_ADDRESS` 是 HTTP(S) 地址，则仅发现本地已有 Core 连接，再验证其集群归属；仅有远程 Jobs 地址不会自动发现远程 Core 地址，远程集群请显式设置 Core/Client 地址。整个预检查有 90 秒超时。

## 配置与数据

Qwen3.8 五档均使用四节点各八卡、48 层、EP8、ETP1、MBS1。统一入口默认 MTP1、Adam、BF16，不随长度变化。32K 使用 radix selector，其余使用 DoSA boundary selector。TP2 时开启 sequence parallel。

| 长度 | TP/PP/CP/DP | GBS | 后端 | packing 预算 | MoK 每卡容量 |
| --- | --- | --- | --- | --- | --- |
| 32K | 1/1/1/32 | 128 | DDP, MoK | 32K | 32K |
| 128K | 2/2/1/8 | 1024 | FSDP, DeepEPv2 | 128K | — |
| 256K | 2/1/1/16 | 32 | FSDP, MoK | 256K | 128K |
| 512K | 1/1/8/4 | 32 | FSDP, MoK | 64K | 64K |
| 1M | 1/1/8/4 | 32 | FSDP, MoK | 64K | 128K |

训练算法和精度可独立覆盖：

| 参数 | 统一入口默认值 | 作用 |
| --- | --- | --- |
| `MTP_NUM_LAYERS` | `1` | `0` 关闭 MTP，默认 pipeline layout 同步移除 MTP 层 |
| `OPTIMIZER` | `adam` | 可选 `adam`、`muon` |
| `USE_MXFP8` | `0` | `1` 启用 MXFP8 计算 |
| `FP8_PARAM_GATHER` | `0` | `1` 启用 MXFP8 参数存储及通信，要求 `USE_MXFP8=1` |
| `TRAIN_BACKEND` | 32K 为 `ddp`，128K–1M 为 `fsdp` | `qwen38-length` 的长序列也可选择 `ddp` |

当前 Muon 不支持 FSDP，MoK/FSDP 只支持 BF16；这两类组合需显式选择 DDP。FSDP 不支持本模型的 FP8 参数通信。Adam 使用 FP8 参数通信时，入口关闭参数 gather overlap；Muon 的 FP8 参数通信要求 MoK。改变后端会改变显存需求，尚未实测的组合不作为性能结论。自定义 `PIPELINE_LAYOUT` 需与 MTP 层数一致。

```bash
# 任意长度可单独关闭 MTP。
CONTEXT_LENGTH=512k MTP_NUM_LAYERS=0 \
  bash scripts/training/sft/run-qwen38-long-context.sh

# 复现历史 32K 的算法和精度设置。
CONTEXT_LENGTH=32k MTP_NUM_LAYERS=0 OPTIMIZER=muon USE_MXFP8=1 FP8_PARAM_GATHER=1 \
  bash scripts/training/sft/run-qwen38-long-context.sh
```

K=1024，M=1024²。512K 使用 32768 行 PLE checkpoint 和 checkpoint 输入异步卸载、预取。256K 和 1M 按历史设置关闭 checkpoint 输入卸载，1M 使用 adaptive halo。128K–1M 使用编译版 HC residual mix。历史 128K 的 ragged wgrad 和 1M 构造 superset 时限制临时工作区的优化仍需单独移植。可通过 `RELAX_QWEN38_PLE_POINTWISE_CHUNK_ROWS`、`RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD`、`RELAX_QWEN38_CHECKPOINT_ASYNC_D2H` 和 `RELAX_QWEN38_CHECKPOINT_H2D_PREFETCH` 覆盖对应开关。

256K、512K 和 1M 在编译 decoder HC 时使用最小激活预算，CuTe 稀疏注意力在 checkpoint 回放时从已保存的选择重建 superset。单独对照时，可设置 `RELAX_QWEN38_HC_RECOMPUTE_ACTIVATIONS=0` 恢复编译器默认预算，或设置 `RELAX_QWEN38_QSA_CACHE_CUTE_METADATA=1` 跨回放保留 superset。

使用 `messages` 格式的纯文本数据。原生 SFT 负责渲染、监督 mask 和数据恢复，不重复或填满样本。渲染后超过序列上限的样本被过滤，其余完整保留；扣除验证集后至少需要 GBS 条有效样本。实际吞吐取决于样本长度及 packing。

## 运行

准备独占的 32 卡 Ray 集群，以及所有节点可访问的模型、数据和输出路径。

```bash
export MODEL_DIR=/shared/models/Qwen3.8-Flash-Next
export DATA_DIR=/shared/data/train.jsonl
export SAVE_DIR=/shared/output/qwen38
export MEGATRON=/root/Megatron-LM
# 可选；不设置时由 Ray 解析现有集群。
export RAY_API_SERVER_ADDRESS=http://127.0.0.1:8265

# 检查实际 argv 和 worker 环境，不提交任务或创建输出目录。
DRY_RUN=1 bash scripts/training/sft/run-qwen38-512k-cp.sh

# 选择一个入口，默认训练 200 步。
bash scripts/training/sft/run-qwen38-512k-cp.sh
bash scripts/training/sft/run-qwen38-1m-cp.sh
CONTEXT_LENGTH=128k bash scripts/training/sft/run-qwen38-long-context.sh
CONTEXT_LENGTH=256k bash scripts/training/sft/run-qwen38-long-context.sh
```

Qwen3.8 默认使用 `qwen38-length`，支持 `CONTEXT_LENGTH=32k|128k|256k|512k|1m`，默认 512K。32K 需设置 `RAY_JOBS_ADDRESS`，保存和日志沿用 [Muon 入口](../../../examples/models/qwen3.8-flash-next/scripts/run-qwen38-32k-mok-muon.sh) 的约定。以下说明适用于 128K–1M。默认跟随任务日志并等待结束，设置 `RAY_NO_WAIT=1` 可异步提交。日志和实际参数保存在 `$SAVE_DIR/$EXP_NAME/logs/`。常用变量包括 `NUM_STEPS`、`EXP_NAME`、`SAVE_INTERVAL`、`MAX_TOKENS_PER_GPU`。其他训练参数可追加到命令末尾。

默认不主动清理 CUDA 缓存、不保存 checkpoint。`NUM_STEPS` 控制更新步数，原生数据迭代器按需跨轮读取。

## Qwen4

设置 `QWEN_LONG_CONTEXT_MODEL=qwen4`，并使用 Qwen4-35B-A3B 模型目录。新任务默认采用 `QWEN38_BACKEND_PROFILE=mok-bf16-ddp`，使用 40 层、TP1/PP1/EP8/ETP1、DoSA boundary 和 `torch_dist` checkpoint。通过 `CONTEXT_LENGTH` 选择预设，默认 `128k`。

| 上下文长度 | CP | DP | GBS | 每卡 packing 预算 | checkpoint 输入卸载/异步预取 |
| --- | ---: | ---: | ---: | ---: | --- |
| `32k` | 1 | 32 | 128 | 32K | 关闭 |
| `128k` | 1 | 32 | 512 | 128K | 关闭 |
| `256k` | 4 | 8 | 32 | 64K | 关闭 |
| `512k` | 4 | 8 | 32 | 128K | 开启 |
| `1m` | 8 | 4 | 32 | 128K | 关闭 |

扣除验证集后，至少保留所选 GBS 条有效样本。可以通过 `GBS` 覆盖预设。

```bash
export QWEN_LONG_CONTEXT_MODEL=qwen4
export MODEL_DIR=/shared/models/Qwen4-35B-A3B
export SAVE_DIR=/shared/output/qwen4

# 选择一种负载；DATA_DIR 中的有效样本数需满足对应 GBS。
CONTEXT_LENGTH=128k EXP_NAME=qwen4-128k \
  bash scripts/training/sft/run-qwen38-long-context.sh
CONTEXT_LENGTH=1m EXP_NAME=qwen4-1m \
  bash scripts/training/sft/run-qwen38-long-context.sh
```

若要使用旧版 Qwen4 FSDP recipe，设置 `QWEN38_BACKEND_PROFILE=mok-fsdp-bf16`。128K/256K/512K/1M 分别使用 CP1/2/4/8，默认 GBS32，每卡 packing 预算均为 128K，512K 和 1M 启用 checkpoint 输入卸载，checkpoint 格式为 `fsdp_dtensor`。设置 `RESUME=1` 且未显式指定recipe时，入口从源 `recipe-config.json` 读取后端，续训需沿用原任务的训练配置。

两个模型入口默认均不启用 ClearML。如需使用，请配置运行环境的 ClearML，并显式设置 `USE_CLEARML=1`。默认项目为 `Relax/sft/${QWEN_LONG_CONTEXT_MODEL}-long-context`，可用 `PROJECT_NAME` 覆盖，`EXP_NAME` 作为运行名称。保存与续训遵循下文同一契约，包括模型选择和训练总步数保持一致。

## 保存与续训

```bash
# 完成第 180/200 次更新时保存 iter_0000179 / iter_0000199。
EXP_NAME=reference SAVE_INTERVAL=180 NUM_STEPS=200 \
  bash scripts/training/sft/run-qwen38-512k-cp.sh

# 从 checkpoint 179 恢复，保留原连续运行结果，写入独立输出目录。
RESUME=1 LOAD_DIR="$SAVE_DIR/reference" EXP_NAME=resumed SAVE_INTERVAL=180 NUM_STEPS=200 \
  bash scripts/training/sft/run-qwen38-512k-cp.sh --ckpt-step 179
```

省略 `LOAD_DIR` 时从 `$SAVE_DIR/$EXP_NAME` 恢复。入口校验 checkpoint tracker 和 `recipe-config.json`，保持模型、数据、优化器、并行、训练总步数及功能开关一致；允许修改保存间隔、输出位置和恢复步数。新训练遇到已有 checkpoint 会拒绝隐式恢复；独立恢复输出目录也不能已有 checkpoint。路径通过 `SAVE_DIR`、`LOAD_DIR` 和 `EXP_NAME` 设置，不接受附加 `--load` / `--save`。

恢复自动启用 `--use-checkpoint-opt_param-scheduler`，模型、优化器、LR/WD 计划和数据位置使用原生 checkpoint 恢复。

## 旧 checkpoint

旧 PP2/native recipe的 checkpoint 续训需显式设置 `QWEN38_BACKEND_PROFILE=native`，并沿用原 `EXP_NAME` 和训练配置。该选项保留 512K 的 CP8/DP2、1M 的 CP16/DP1，以及原 HybridEP 和 optimizer offload 设置，要求镜像提供 `RELAX_HYBRID_EP_COMMIT`。旧 native checkpoint 不转换为默认的 FSDP checkpoint。

直接使用 `examples/models/qwen3.8-flash-next/scripts/run-qwen38-32k-mok-muon.sh` 时，示例默认 Muon、MXFP8 和 FP8 参数通信；MTP 同样默认开启，以上算法与精度变量均可覆盖。恢复历史 MTP0 任务时需显式设置 `MTP_NUM_LAYERS=0`。

## 2026 年 12 月 32k–1m recipe 回归

包含两项工作：修复 32k–1m recipe 的并行度、后端和容量设置；补齐此前漏传的 HC/CuTe 显存修复。后者减少激活及 metadata/superset 的常驻时间，使恢复后的长序列 recipe 能按历史卸载设置运行。

在 32 张 Blackwell 上使用 12 月 11 日 nightly（基线提交 `e392a458`），通过版本化 Megatron patch 应用 main 已合入的 [Qwen 兼容修复](https://github.com/redai-studio/Relax/pull/1005)。recipe已 rebase 到 main `42e4a2f`，实测训练源码为 `0ad2672`。256K 复用活跃训练文件相同的已完成 20 步窗口。各档保留各自历史权重、数据、GBS、层数和 MTP。32K 使用显式 MTP0/Muon/MXFP8/FP8 参数通信，其余为 MTP1/Adam/BF16；这些结果不代表新默认 32K MTP1 或其他参数组合已经实测。

| 长度 | 完整更新 | TPS/card，step2–19 | MFU | NVML 峰值（GiB） | 相对旧镜像同窗吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 统计前 20 步 | 5837.82 | 10.9598% | 207.74 | −2.23% |
| 128K | 20 | 5129.25 | 9.7362% | 213.47 | −6.10% |
| 256K | 统计前 20 步 | 5381.06 | 10.3665% | 241.36 | +0.10% |
| 512K | 20 | 4817.02 | 9.3891% | 151.34 | −0.97% |
| 1M | 20 | 5033.20 | 10.0131% | 239.41 | +0.90% |

TPS/card 按实际总 token 除以完整步总耗时和 32 卡计算；MFU 使用同一完整步耗时加权。步号从 0 开始。256K–1M 沿用历史重复填长的容量测试负载，不代表自然数据质量或吞吐。历史峰值采用其他统计窗口，部分长度的估算 FLOPs 口径也不同。

已完成窗口的记录值均有限，但尚未证明跨镜像数值完全一致。32K loss/grad norm 最大相对差为 1.72%/5.96%。128K 完整数据状态与 LR 相同，但每步 processed tokens 相差 60–3553，不能当作同 token 数值对照。512K 的数据状态、token、监督 token 计数和 LR 一致，LM/MTP raw CE/grad norm 最大绝对差为 0.00007587/0.00031503/0.14429；grad norm 最大相对差 38.20%，来源未隔离。256K 与本镜像此前运行的已记录指标及数据状态逐项相同。1M 的20步数据状态、token、监督计数和LR一致；LM/MTP raw CE/grad norm最大绝对差为0.00005147/0.00007260/0.004826，最大相对差为0.054%/0.056%/1.42%。1M运行期间提交节点同时进行了CPU检查及文档工作，统计窗完整保留。

历史 32K radix-full、HC 相邻归约、Muon CUDA Graph，128K ragged wgrad/route 提前释放，以及 superset 构造的临时工作区限制仍属独立算子工作。这些recipe恢复现有可用路径，不代表全部历史峰值优化已经合入。

## 旧 `mok-fsdp-bf16` recipe的 GPU 验证

下表来自旧 CP8 recipe `mok-fsdp-bf16` 在 32 张 Blackwell 上的实跑。MFU 和 TPS/card 使用完整训练步耗时。

| 长度 | 完成步数 | 统计窗口 | TPS/card | MFU |
| --- | ---: | --- | ---: | ---: |
| 256K | 27 | step3–26 | 5221 | 11.04% |
| 512K | 200 | step3–178（保存前） | 4846 | 10.35% |
| 1M | 5 | step2–4 | 4806 | 10.45% |

256K/1M 物理峰值显存分别为 143.2/231.1 GiB。512K 从 checkpoint 179 恢复至 step199：240 项训练指标、20 个数据边界逐值一致；32 rank 恢复前状态采样及 390 项最终磁盘状态检查一致，覆盖 model/main/Adam 采样、RNG、scheduler 和 optimizer 元数据。
