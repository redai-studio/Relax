# Qwen3.8 与 Qwen4 长上下文 SFT

在 32 张 Blackwell GPU 上，Qwen3.8 默认使用 MoK BF16/FSDP，支持 128K–1M SFT。Qwen4 默认使用 MoK BF16/DDP，支持 32K–1M SFT。运行环境需包含所选 MoK 后端、HC/head 重计算、PLE 分块和 checkpoint 输入卸载实现。

两种 MoK 配方都要求 **SM103**，与镜像提供的 MoK wheel 一致。入口在提交前检查所有存活 GPU 节点的计算能力。`DRY_RUN=1` 会跳过硬件检查。Qwen3.8 另有 native 配方。`RELAX_SKIP_NONFINITE_GRAD=1` 与 MoK/FSDP 不兼容。

预检查保留 `RAY_ADDRESS` 中显式指定的 GCS 或 `ray://` 地址，并确认它属于 Ray 解析出的 Jobs 目标集群。若 `RAY_ADDRESS` 是 HTTP(S) 地址，则仅发现本地已有 Core 连接，再验证其集群归属；仅有远程 Jobs 地址不会自动发现远程 Core 地址，远程集群请显式设置 Core/Client 地址。整个预检查有 90 秒超时。

## 配置与数据

Qwen3.8 配置：4 节点 × 8 GPU，TP1/PP1/CP8/DP4/EP8/ETP1，48 层、MTP1、GBS32/MBS1，BF16 Adam，FSDP `optim_grads_params`，seed9714。冻结 vision、projection、PLE 和 indexer；使用 full uniform recompute2、DoSA ordinal-full、CuTe、HC Triton mix 和 head 重计算。

| 序列上限 | 每卡 packing 预算 | PLE 分块行数 | checkpoint 输入卸载/异步预取 |
| --- | --- | --- | --- |
| 128K | 16K | 关闭 | 关闭 |
| 256K | 32K | 关闭 | 关闭 |
| 512K | 64K | 32768 | 开启 |
| 1M | 128K | 32768 | 开启 |

K=1024，M=1024²。PLE 使用 halo 通信；可通过 `RELAX_QWEN38_PLE_POINTWISE_CHUNK_ROWS`、`RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD`、`RELAX_QWEN38_CHECKPOINT_ASYNC_D2H` 和 `RELAX_QWEN38_CHECKPOINT_H2D_PREFETCH` 覆盖对应开关。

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

Qwen3.8 的 MoK/FSDP 入口支持 `CONTEXT_LENGTH=128k|256k|512k|1m`，默认 512K。默认跟随任务日志并等待结束，设置 `RAY_NO_WAIT=1` 可异步提交。日志和实际参数保存在 `$SAVE_DIR/$EXP_NAME/logs/`。常用变量包括 `NUM_STEPS`、`EXP_NAME`、`SAVE_INTERVAL`、`MAX_TOKENS_PER_GPU`。其他训练参数可追加到命令末尾。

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

若要使用旧版 Qwen4 FSDP 配方，设置 `QWEN38_BACKEND_PROFILE=mok-fsdp-bf16`。128K/256K/512K/1M 分别使用 CP1/2/4/8，默认 GBS32，每卡 packing 预算均为 128K，512K 和 1M 启用 checkpoint 输入卸载，checkpoint 格式为 `fsdp_dtensor`。设置 `RESUME=1` 且未显式指定配方时，入口从源 `recipe-config.json` 读取后端，续训需沿用原任务的训练配置。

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

长上下文配方在新训练中开启选择性 logits，可追加 `--no-sft-selective-logits` 关闭。续训会继承 checkpoint 目录中保存的设置。如果旧 checkpoint 的记录无法确定该设置，追加 `--sft-selective-logits` 或 `--no-sft-selective-logits`，以匹配原训练。

如果原命令通过 `--train-env-vars` 设置了 `RELAX_SFT_SELECTIVE_LOGITS`、`RELAX_SFT_FUSED_LINEAR_CE`、`RELAX_LOGPROB_CE_IMPL` 或 `RELAX_MTP_CE_IMPL`，从 JSON 中移除这些键并保留其他条目。如果 JSON 已空，保留 `--train-env-vars '{}'`，以延续对 worker 环境变量的显式覆盖。只要旧设置能映射到一个 CE 后端，配方就会继承记录中的设置。如果主头和 MTP 的 CE 设置无法统一，请使用原 Relax 版本续训。

恢复自动启用 `--use-checkpoint-opt_param-scheduler`，模型、优化器、LR/WD 计划和数据位置使用原生 checkpoint 恢复。

## 旧 checkpoint

旧 PP2/native 配方的 checkpoint 续训需显式设置 `QWEN38_BACKEND_PROFILE=native`，并沿用原 `EXP_NAME` 和训练配置。该选项保留 512K 的 CP8/DP2、1M 的 CP16/DP1，以及原 HybridEP 和 optimizer offload 设置，要求镜像提供 `RELAX_HYBRID_EP_COMMIT`。旧 native checkpoint 不转换为默认的 FSDP checkpoint。

32K MXFP8/Muon 继续使用 `examples/models/qwen3.8-flash-next/scripts/run-qwen38-32k-mok-muon.sh`。

## 已有 GPU 验证

以下为本配方此前在 32 张 Blackwell 上的运行结果，MFU 和 TPS/card 使用完整训练步耗时。

| 长度 | 完成步数 | 统计窗口 | TPS/card | MFU |
| --- | ---: | --- | ---: | ---: |
| 256K | 27 | step3–26 | 5221 | 11.04% |
| 512K | 200 | step3–178（保存前） | 4846 | 10.35% |
| 1M | 5 | step2–4 | 4806 | 10.45% |

256K/1M 物理峰值显存分别为 143.2/231.1 GiB。512K 从 checkpoint 179 恢复至 step199：240 项训练指标、20 个数据边界逐值一致；32 rank 恢复前状态采样及 390 项最终磁盘状态检查一致，覆盖 model/main/Adam 采样、RNG、scheduler 和 optimizer 元数据。
