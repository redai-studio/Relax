# Kimi K3 训练与导出

[English](./README.md)

## Kimi K3.1 训练入口

K3.1 提供 `scripts/run-kimi-k3.1-pro-sft.sh`（全参 BF16）、`scripts/run-kimi-k3.1-pro-sft-mxfp8.sh`（128 卡 Blackwell 实验性参考配方：MXFP8 + MoK + cuDNN DSA）和 `scripts/run-kimi-k3.1-pro-lora.sh`（LoRA）三个 SFT 入口，均支持文本和多模态数据。通过 `scripts/entrypoint/ray-job.sh` 提交，默认阻塞等待；`DRY_RUN=1` 仅输出参数。

必填 `MODEL_DIR`（原始 HF 基座）、`DATA_DIR`、`SAVE_DIR`（持久化 checkpoint 根）。`EXP_NAME` 是稳定实验名，保存/恢复共用 `${SAVE_DIR}/${EXP_NAME}`；`LOAD_DIR` 可显式指定其他恢复目录。新实验更换保存目录或实验名。

| Variable                                                   | Full SFT (BF16)      | Full SFT (MXFP8)     | LoRA                |
| ---------------------------------------------------------- | -------------------- | -------------------- | ------------------- |
| `NUM_GPUS` / `TP_SIZE` / `PP_SIZE` / `CP_SIZE` / `EP_SIZE` | 128 / 2 / 4 / 4 / 32 | 128 / 1 / 16 / 4 / 8 | 64 / 4 / 4 / 4 / 16 |
| `PP_FIRST_LAYERS` / `PP_LAST_LAYERS`                       | 23 / 22              | 5 / 4                | 23 / 22             |
| `MAX_TOKENS_PER_GPU`                                       | 8192                 | 8192                 | 1024                |
| `NUM_ROLLOUT`                                              | 1000                 | 1000                 | 200                 |
| `GLOBAL_BATCH_SIZE`                                        | 512                  | 256                  | 128                 |
| `TRAIN_FILE` / `RAW_TEXT`                                  | train.parquet / 0    | train.parquet / 0    | train.parquet / 0   |
| `SAVE_INTERVAL` / `SAVE_OPTIMIZER`                         | 100 / 1              | 100 / 0              | 10 / 1              |
| `EVAL_INTERVAL`                                            | 0                    | 0                    | 0                   |

`PROMPT_DATA` 可覆盖训练文件路径；启用评测时指定 `EVAL_INTERVAL` 和 `EVAL_FILE`（相对 `DATA_DIR`）。`NUM_ROLLOUT` 对应训练参数 `--num-rollout`；学习率、调度长度、序列长度、LoRA rank/alpha 及 PP 首末层数分别由 `LR`、`LR_DECAY_STEPS`、`MAX_TOKENS_PER_GPU`、`LORA_RANK`/`LORA_ALPHA`、`PP_FIRST_LAYERS`/`PP_LAST_LAYERS` 覆盖。后续 CLI 参数也会原样传入训练入口。

```bash
# Set MODEL_DIR, DATA_DIR, SAVE_DIR and Ray addresses before submitting.
TRAIN_FILE=train.jsonl RAW_TEXT=1 GLOBAL_BATCH_SIZE=256 NUM_ROLLOUT=100 EXP_NAME=k31-text bash scripts/entrypoint/ray-job.sh examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-sft.sh
TRAIN_FILE=train.parquet NUM_ROLLOUT=336 EXP_NAME=k31-multimodal bash scripts/entrypoint/ray-job.sh examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-sft.sh
TRAIN_FILE=train.jsonl GLOBAL_BATCH_SIZE=256 NUM_ROLLOUT=100 EXP_NAME=k31-mxfp8 bash scripts/entrypoint/ray-job.sh examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-sft-mxfp8.sh
TRAIN_FILE=train.parquet NUM_ROLLOUT=1000 LR_DECAY_STEPS=1000 EXP_NAME=k31-lora bash scripts/entrypoint/ray-job.sh examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-lora.sh
TRAIN_FILE=train.absolute-images.jsonl GLOBAL_BATCH_SIZE=128 MAX_TOKENS_PER_GPU=16384 NUM_ROLLOUT=241 LR_DECAY_STEPS=241 EXP_NAME=k31-aim bash scripts/entrypoint/ray-job.sh examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-sft.sh
```

全参 BF16 SFT 默认采用 `TP2/PP4[23,24,24,22]/CP4/EP32`（`TP*CP=8` 保持机内 NVLink）、`MAX_TOKENS_PER_GPU=8192`、`--balance-data` 与 `binpack`（`SFT_PACKING_STRATEGY=binpack`）、分块 GPU-AdamW 优化器卸载（`OPTIMIZER_OFFLOAD_MODE=chunked`、比例 `0.65`、`--store-param-remainders`、`--empty-unused-memory-level 0`）、梯度归约/参数聚合/专家 wgrad 通信重叠、`--sft-chunked-logits` 配合 `RELAX_SFT_SELECTIVE_LOGITS=1`、`FLA_CACHE_RESULTS=1`、`NVIDIA_TF32_OVERRIDE=1`，并支持通过 `DSA_KERNEL_BACKEND` 切换 DSA 后端（默认 `tilelang` 并置 `RELAX_KIMI_K31_DSA_SELECTION_REUSE=1`、`RELAX_KIMI_K31_DSA_FUSED_INDEXER=0`；通过 `exec` 复用本脚本的 `run-kimi-k3.1-pro-lora.sh` 同样继承这两个 DSA 开关）。在 Blackwell（SM10）上可在 TileLang 下显式开启 `RELAX_KIMI_K31_DSA_FUSED_INDEXER=1` 或切换 `DSA_KERNEL_BACKEND=cudnn` 启用原生 FlashMLA/cuDNN DSA；透传量化或非默认重计算参数时需设 `RELAX_KIMI_K31_DSA_SELECTION_REUSE=0`，如需完全回到原 TileLang DSA 基线需**同时**将两个开关置为 `0`。仅限 BF16 全参 SFT / LoRA：当设置 `RELAX_SKIP_NONFINITE_GRAD=1` 且未显式指定 `OPTIMIZER_OFFLOAD_MODE` 时脚本自动回退到 `OPTIMIZER_OFFLOAD_MODE=cpu`（开启 `--async-save` 或使用旧版 CPU 卸载时也请显式设置 `OPTIMIZER_OFFLOAD_MODE=cpu`，LoRA 默认即为 `cpu`）。全参 MXFP8 SFT（`run-kimi-k3.1-pro-sft-mxfp8.sh`）默认采用 `PP16[5,6×14,4]/TP1/CP4/DP2/EP8` + MoK（`fixed_num_local_tokens=8192`）+ `--dsa-kernel-backend cudnn` + 原生 MXFP8（`--fp8-format e4m3 --fp8-recipe mxfp8 --fp8-param-gather --reuse-grad-buf-for-mxfp8-param-ag`）+ `chunked` 卸载 `1.0`（`chunk=1024 MB`；`--fp8-param-gather` 不支持 `OPTIMIZER_OFFLOAD_MODE=cpu`，传入非 `chunked` 会显式报错）+ `KIMI_CUDA_DEVICE_MAX_CONNECTIONS=8`（两份 SFT 脚本均支持通过该变量覆盖，避免被 `ray-job.sh` 强制重置为 `1`）。MXFP8 SFT 默认 `SAVE_OPTIMIZER=0`（`--no-save-optim`），未显式指定 `LOAD_DIR` 且同 `EXP_NAME` 重跑时会自动追加 `--no-load-optim` 仅恢复模型权重；如需保存并精确恢复 Adam 状态，请设置 `SAVE_OPTIMIZER=1`。

## 概述

Relax 支持 Kimi K3 的全参和 LoRA SFT，包括图片输入、packing、固定 CP、PP 和 EP。模型配置位于 `scripts/models/kimi-k3.sh`，公开示例位于 `examples/models/kimi-k3/scripts/`。

请使用按照 `docker/Dockerfile` 或 `docker/Dockerfile.cu13` 中固定的 Megatron/Bridge、FLA 和 NVRx 依赖构建的训练镜像。所有训练节点都必须能读取模型和数据目录。这些脚本是参考配置；长跑前需要在目标集群验证内存占用和数值行为。

## 开源数据集复现结果

以下 Kimi K3 实验使用 HellaSwag、multimodal-open-r1-8k-verified（OpenR1-MM）、Pokémon captions 和 LLaVA-OneVision v1.5 Instruct。全参 SFT/GRPO 使用 128×280G Blackwell，LoRA 使用 64×280G Blackwell。结果对应当时的实验配置，当前脚本默认值可能已有变化。曲线横轴为 raw step，平滑系数为 0.25，背景保留未平滑曲线。

| 数据集                        | 实验                       | 观察结果                                                                          |
| ----------------------------- | -------------------------- | --------------------------------------------------------------------------------- |
| HellaSwag                     | 原始 context/target SFT    | 100 步内训练 loss 收敛至约 1.4，验证 loss 降至约 1.93。                           |
| OpenR1-MM                     | 全参多模态 SFT             | 转换后的 MXFP4 checkpoint 在 256 条留出评估样本上的 pass@k 提升，评分口径见下表。 |
| Pokémon captions（中文）      | 语言主干 LoRA              | 训练记录至 step 198，loss 持续下降。                                              |
| LLaVA-OneVision v1.5 Instruct | 冻结视觉模型的长上下文 SFT | 记录至 step 680；packing 后序列约 110k token，单步约 60 秒，偶有尖峰。            |
| OpenR1-MM                     | 多模态 GRPO                | rollout reward 上升，训推 logprob 差异维持较小量级并逐步下降。                    |

### HellaSwag SFT

原始文本脚本以 context 为输入、target ending 为监督目标。这里展示语言模型 loss，不代表 HellaSwag 多选题准确率。128×280G Blackwell 上记录的训练单步耗时约 40 秒。

|                      训练 loss                      |                        验证 loss                         |
| :-------------------------------------------------: | :------------------------------------------------------: |
| ![HellaSwag 训练 loss](./assets/hellaswag-loss.png) | ![HellaSwag 验证 loss](./assets/hellaswag-eval-loss.png) |

脚本：[`run-kimi-k3-hellaswag-128xblackwell-rawtext.sh`](./scripts/run-kimi-k3-hellaswag-128xblackwell-rawtext.sh)。

### OpenR1-MM SFT 与评估

从 multimodal-open-r1-8k-verified 中划分 7424 条训练样本和 256 条留出评估样本，对比原始 Kimi K3 与 **SFT iter86 转换为原生 MXFP4 HF 权重后的模型**。

| 评分口径                           | 模型         |     pass@1 |     pass@4 |     pass@8 |    pass@16 |
| ---------------------------------- | ------------ | ---------: | ---------: | ---------: | ---------: |
| 原始 OpenR1-MM reward：格式 + 答案 | 原始 Kimi K3 |      7.50% |     11.92% |     14.98% |     20.00% |
| 原始 OpenR1-MM reward：格式 + 答案 | SFT iter86   | **66.25%** | **77.64%** | **84.00%** | **90.00%** |
| 最终答案评分器 v2                  | 原始 Kimi K3 |     43.44% |     49.31% |     52.29% |     55.00% |
| 最终答案评分器 v2                  | SFT iter86   | **56.25%** | **64.84%** | **70.10%** | **75.00%** |

两种口径使用独立的评分实现，得分并非包含关系，只应在同一评分口径内比较。这是 SFT 数据集的留出评估，并非独立 benchmark 套件。实验汇总未记录完整解码参数，因此这些数值还不能作为配置齐全的评估协议。当前 [`eval_openr1mm.py`](../../../scripts/tools/eval_openr1mm.py) 提供最终答案评估工具，其默认值不代表历史实验参数。

|                       SFT 训练 loss 示例                       |
| :------------------------------------------------------------: |
| ![OpenR1-MM SFT 首段训练 loss](./assets/openr1mm-sft-loss.png) |

上图为其中一段训练记录，不是到 iter86 的完整训练轨迹。128×280G Blackwell 上的上下文容量实验结果如下：

| 全局 batch size | 上下文 | 视觉模型 | 结果             |
| --------------: | -----: | -------- | ---------------- |
|             256 |    64k | 联合训练 | 该次实验稳定训练 |
|             256 |    96k | 联合训练 | step 16 OOM      |
|             256 |    96k | 冻结     | 该次实验稳定训练 |
|             512 |   128k | 冻结     | 该次实验稳定训练 |

脚本：[`run-kimi-k3-openr1mm-128xblackwell.sh`](./scripts/run-kimi-k3-openr1mm-128xblackwell.sh)。

### Pokémon LoRA

64×280G Blackwell LoRA 实验使用 Pokémon GPT-4o captions 的中文数据文件 `pokemon_gpt4o_zh.parquet`。该结果展示图像描述数据上的 LoRA 训练收敛情况，没有对应的留出集准确率。

|                         训练 loss                         |                           梯度范数                            |
| :-------------------------------------------------------: | :-----------------------------------------------------------: |
| ![Pokémon LoRA 训练 loss](./assets/pokemon-lora-loss.png) | ![Pokémon LoRA 梯度范数](./assets/pokemon-lora-grad-norm.png) |

脚本：[`run-kimi-k3-pokemon-lora-64xblackwell.sh`](./scripts/run-kimi-k3-pokemon-lora-64xblackwell.sh)。

### LLaVA-OneVision 长上下文 SFT

128×280G Blackwell 实验冻结视觉模型，全局 batch size 为 512，使用 CP8。训练记录覆盖 step 0–680，在 128k 上下文预算下，packing 后序列通常约 110k token。loss 总体下降，多数单步耗时约 60 秒，初始化和个别尖峰耗时更长。该次实验出现过一次较大的梯度范数尖峰，后续定位为 FLA KDA 问题，记录中报告升级 FLA 0.5.2 后修复。该实验没有报告下游准确率。

|                      训练 loss                      |                     单步耗时（秒）                      |                           packing 后 token 数                            |
| :-------------------------------------------------: | :-----------------------------------------------------: | :----------------------------------------------------------------------: |
| ![OneVision 训练 loss](./assets/onevision-loss.png) | ![OneVision 单步耗时](./assets/onevision-step-time.png) | ![OneVision packing 后序列 token 数](./assets/onevision-pack-tokens.png) |

脚本：[`run-kimi-k3-llava-onevision-128xblackwell.sh`](./scripts/run-kimi-k3-llava-onevision-128xblackwell.sh)。

### OpenR1-MM GRPO

全参多模态 GRPO 使用 128×280G Blackwell。下图所示实验覆盖 step 0–60，rollout reward 从约 0.16 升至 0.44，训推 mismatch KL 维持在 0.002–0.003 左右，logprob 平均绝对差异约为 0.03。这些是训练诊断指标，不是留出集 pass@k。

|                           Rollout reward                            |                           训推 mismatch KL                            |                              Logprob 绝对差异                               |
| :-----------------------------------------------------------------: | :-------------------------------------------------------------------: | :-------------------------------------------------------------------------: |
| ![OpenR1-MM GRPO rollout reward](./assets/openr1mm-grpo-reward.png) | ![OpenR1-MM GRPO mismatch KL](./assets/openr1mm-grpo-mismatch-kl.png) | ![OpenR1-MM GRPO logprob 绝对差异](./assets/openr1mm-grpo-logprob-diff.png) |

优化记录中的代表性迭代耗时从约 **1100 秒降至 770 秒**，降低约 30%；权重同步从约 **270 秒降至 80 秒**，降低约 70%。这些是不同运行中的近似观测值，不是受控的吞吐对比。下方耗时对比包含一条仅记录至 step 8 的优化后短跑；启动开销和序列长度变化都会影响曲线。蓝色为 9 月 29 日的优化后实验，黄色为 9 月 28 日的对照实验。

|                             优化前迭代耗时（秒）                              |                          后续实验迭代耗时（秒）                          |
| :---------------------------------------------------------------------------: | :----------------------------------------------------------------------: |
| ![OpenR1-MM GRPO 优化前迭代耗时](./assets/openr1mm-grpo-step-time-before.png) | ![OpenR1-MM GRPO 后续迭代耗时对比](./assets/openr1mm-grpo-step-time.png) |

脚本：[`run-kimi-k3-openr1mm-128xblackwell-grpo.sh`](./scripts/run-kimi-k3-openr1mm-128xblackwell-grpo.sh)。

## Kimi K3.1 Pro

使用官方 `moonshotai/Kimi-K3.1-Pro` checkpoint，并配置 `--trust-remote-code` 和 `--megatron-to-hf-mode bridge`。Relax 根据 `KimiK31ForConditionalGeneration` / `kimi_k31` 自动选择本地 K3.1 bridge。模型配置位于 `scripts/models/kimi-k3.1-pro.sh`，复用 K3 的主干尺寸。现有 K3 SFT 脚本也可以将 `MODEL_DIR` 指向 K3.1 目录，同时设置新的 `EXP_NAME` 和 checkpoint 目录。

K3.1 保留 93 层主干、KDA、latent MoE、AttnRes 和图像处理流程，在 24 个 MLA 层中增加 NoPE DSA 索引器：32 个头、每头 128 维，每个 query 选择 top-2048 keys。Bridge 为每个 MLA 层映射五个新增索引器张量。SFT/RL 中索引器保持冻结，因为硬 top-k 选择没有语言模型损失梯度；本次接入没有新增索引器蒸馏目标。K3.1 的 HF 仓库省略了 K3 动态加载所需的 modeling 文件，因此使用本地可训练的 MoonViT 和 projector。现有 FLOPs 估算尚未计入稀疏注意力及冻结索引器，K3.1 暂不报告 FLOPs/MFU，仍报告吞吐和耗时。

训练路径同时支持 Core 的 TileLang（`--dsa-kernel-backend tilelang`）与原生 FlashMLA/cuDNN（`--dsa-kernel-backend cudnn`）稀疏注意力后端，并对 K3 的 96 个注意力头按 2 的幂（`96 → 128`）补齐计算块，避免任一后端静默回退到二次方注意力。如果 LoRA 包装了 `kv_b_proj`，则使用展开注意力路径以保留 adapter 梯度和 dropout，但长上下文的内存开销更大。KDA 的固定 CP 依赖两个训练 Dockerfile 都会应用的 Relax Megatron patch：它移除了上游 Bridge 的 CP 拒绝检查，并加入 headwise/chunkwise CP 实现。请使用包含该 patch 的训练镜像；未打 patch 的固定版本 Bridge 不支持 KDA CP。K3.1 DSA 的 CP key gather 和 packed zigzag 重排由 Core 负责。下文 K3 的其他并行限制仍然适用。

### 128 卡 Blackwell SFT 调优经验

在 128×280G Blackwell 上开展的受控多模态 SFT 调优（`GBS=256`、`seq_length=32768`、冻结视觉塔）沉淀出以下已验证的演进路径与工程边界：

| 配方 / 并行配置                                                                                                                      | 精度模式   |              稳态步耗               | 单卡吞吐 (`tok/s/GPU`) | 峰值 MFU (`2250 TF` 口径) |           峰值显存            | 核心收益与要点                                                                                                                                      |
| ------------------------------------------------------------------------------------------------------------------------------------ | ---------- | :---------------------------------: | :--------------------: | :-----------------------: | :---------------------------: | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TP2×PP4[23,24,24,22]×CP4×EP32` + `binpack` + 分块卸载 `0.65`（`run-kimi-k3.1-pro-sft.sh`）                                          | 纯 BF16    |             `~80–84 s`              |       `218–238`        |          `6.8%`           |         `193–211 GiB`         | 结合卸载余量与 `--empty-unused-memory-level 0` 消除 `expandable_segments` 分配器重试风暴；已跑满 100 步精度对齐基线。                               |
| `PP8[11,12×6,10]×TP1×CP8×DP2×EP8` + MoK（`4096`）+ `offload=0.80`                                                                    | 纯 BF16    |             `~65–68 s`              |       `276–293`        |          `8.6%`           |         `209–238 GiB`         | 将原占步耗 `~40–50%` 的跨机 `EP32` all-to-all 收归 8 卡机内 NVLink 岛；依赖 `KimiK3MoELayer.postprocess` 中的 `token_dispatcher is not None` 保护。 |
| `PP16[5,6×14,4]×TP1×CP4×DP2×EP8` + MoK（`8192`）+ `cuDNN` DSA + `full uniform 1` + `offload=1.0`（`run-kimi-k3.1-pro-sft-mxfp8.sh`） | 原生 MXFP8 | `~43–45 s`（纯训练 `~40.6–42.4 s`） |       `430–468`        |          `13.2%`          | `167–237 GiB`（余 `~31 GiB`） | 吞吐较纯 BF16 接近翻倍，长跑稳定保留 `~31 GiB` 显存安全余量，且 loss 曲线紧密贴合 BF16 基线。                                                       |

- **Blackwell 上将 DSA 切换至 `--dsa-kernel-backend cudnn`**：核级 Profiler 定位到 TileLang `sparse_mla_bwd` 在 24 层 DSA 上占 `~19 s/step`。将 K3.1 的 96 头对齐至 128 头后，原生 FlashMLA 前向 + cuDNN 稀疏反向在 `8192` 本地 token 下单 token 提速约 `8×`，DSA 总耗时从 `~19 s` 降至 `~2–3 s`。
- **`PP16×EP8` + MoK + cuDNN 下优先选用 `8192` 而非 `4096` 本地 token/卡**：尽管 `PP16×CP4×DP2`（`8192 tok/GPU`）的流水气泡高于 `PP16×CP8×DP1`（`4096 tok/GPU`），但翻倍本地微批大幅提升 cuDNN 稀疏反向与 MoK GEMM 利用率，端到端反胜约 `10%`。
- **原生 MXFP8 稳定性与显存约束（实验性参考配方）**：配合 `--use-distributed-optimizer --fp8-param-gather --reuse-grad-buf-for-mxfp8-param-ag` 使用零拷贝 FP32 `main_grad` 与 BF16 Adam 状态（`--exp-avg-dtype bf16 --exp-avg-sq-dtype bf16`），将 VL packing 本地对齐至 32 行，并在加载 checkpoint 后、Step 0 前向之前立即卸载分块优化器 master；务必关闭 `--overlap-param-gather`（避免 FP32 master 滞留显存），并在 MXFP8 下关闭 `--moe-router-fusion`（实测叠加 MXFP8 易出现梯度尖峰与 loss 漂移）。注意相比纯 BF16 基线的主要端到端提速来自 `EP8 + MoK + cuDNN DSA`（均适用于纯 BF16）：在 `full uniform 1` 重计算与 `offload=1.0` 约束下，MXFP8 本身当前无单层显存收益（双布局 FP8 缓冲加 FP32 `main_grad` 需使用 `PP16`，高于 BF16 的 `PP8`），纯算力增量有限，且 loss 偏差略大于纯 BF16。
- **流并发与 TF32**：`TP=1` 时建议将 `CUDA_DEVICE_MAX_CONNECTIONS` 设为 `8`（默认 `1` 会串行化多流），并开启 `NVIDIA_TF32_OVERRIDE=1` 消除 FP32 router 的 SIMT GEMM 开销。
- **架构边界**：Block AttnRes（`wide_residual`）当前不支持 VPP 与 `--overlap-moe-expert-parallel-comm`。`PP16` 下存在 15 个在途微批，建议保持 `--recompute-granularity full --recompute-method uniform --recompute-num-layers 1` 与 `offload=1.0` 以留足 `~31 GiB` 长跑安全余量；`selective` 重计算因 AttnRes 快照与非 MoE 投影跨 15 微批常驻，在前半段 PP 容易触发 268 GiB OOM。

当前固定的 Megatron-Bridge 已提供可复用的 K3 主干。Bridge `v0.7.0` 和 main 的 `20874c8db` 均未实现 K3.1，单独升级 Bridge 无法获得支持，因此本次保留依赖版本。可参考[官方模型配置](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json)和 [Bridge 版本差异](https://github.com/NVIDIA-NeMo/Megatron-Bridge/compare/6862ee170a2569607e8ebc5dde91f119779093ca...20874c8dbf87af6eafa8c93c0f44586ddc47fe5a)。

K3.1 的 RL rollout 和推理服务使用 SGLang `v1.0.0` 及 `docker/patch/sglang/v1.0.0.patch` 构建 CUDA 镜像，其中包含 [K3.1 支持](https://github.com/sgl-project/sglang/pull/48415) 和 Relax 在线权重重载适配。下文 K3 专用的离线导出与 streaming LoRA 工具尚未扩展到 K3.1。GPU 数值、分布式 checkpoint 和在线 rollout 权重重载仍需在目标训练镜像及集群验证。

## 训练

在已有 Ray 集群上，从仓库根目录执行命令。`MODEL_DIR` 直接指向原始 HF 模型目录，`DATA_DIR` 指向准备好的数据目录。仍支持原有的 `HF_CHECKPOINT`、`HELLASWAG_DATA_DIR`、`OPENR1MM_DATA_DIR`、`POKEMON_DATA_DIR` 和 `LLAVA_DATA_DIR` 覆盖变量。

```bash
export MODEL_DIR=/shared/models/Kimi-K3
export DATA_DIR=/shared/data/openr1mm
export SAVE_DIR=/shared/checkpoints
export EXP_NAME=kimi-k3-openr1mm-full
DRY_RUN=1 bash examples/models/kimi-k3/scripts/run-kimi-k3-openr1mm-128xblackwell.sh
bash scripts/entrypoint/ray-job.sh \
  examples/models/kimi-k3/scripts/run-kimi-k3-openr1mm-128xblackwell.sh
```

| 脚本文件名                                       |                GPU | 输入                                    |
| ------------------------------------------------ | -----------------: | --------------------------------------- |
| `run-kimi-k3-hellaswag-128xblackwell.sh`         | 128×280G Blackwell | `train.jsonl`、`validation.jsonl`       |
| `run-kimi-k3-hellaswag-128xblackwell-rawtext.sh` | 128×280G Blackwell | 同上；原始 context/target 基线对比      |
| `run-kimi-k3-openr1mm-128xblackwell.sh`          | 128×280G Blackwell | `train.parquet`                         |
| `run-kimi-k3-llava-onevision-128xblackwell.sh`   | 128×280G Blackwell | `train/` 下的 JSONL 分片及 `READY.json` |
| `run-kimi-k3-pokemon-64xblackwell.sh`            |  64×280G Blackwell | `pokemon_gpt4o_zh.parquet`              |
| `run-kimi-k3-pokemon-128xblackwell.sh`           | 128×280G Blackwell | 同上                                    |
| `run-kimi-k3-pokemon-192xgpu-blackwell.sh`       | 192×280G Blackwell | 同上                                    |
| `run-kimi-k3-pokemon-lora-64xblackwell.sh`       |  64×280G Blackwell | 同上；语言主干 LoRA                     |

设置 `SAVE_DIR` 后，脚本在固定的 `${SAVE_DIR}/${EXP_NAME}` 目录保存和加载 checkpoint；不设置则不保存。OpenR1-MM 和 OneVision 默认**仅保存模型权重**，不保留 optimizer 和 scheduler 状态。设置 `SAVE_OPTIMIZER=1` 可保存完整状态，但会明显增加主机内存和存储需求。仅模型 checkpoint 不能精确恢复训练状态。

升级后继续旧实验时，请保持 `SAVE_DIR` 不变，并显式设置 `EXP_NAME` 为原实验名。直接使用新的默认值会改变 checkpoint 目录，可能从 HF 权重重新开始训练，无法接续原 checkpoint。

OpenR1-MM 和 OneVision 默认冻结视觉模型；设置 `FREEZE_VISION_TOWER=0` 可联合训练视觉模型，并需重新验证内存。脚本默认向训练 actor 传递 `FLA_TILELANG=0`，支持通过环境变量显式覆盖。ClearML 使用已有运行环境配置。Ray 默认等待任务结束并跟随日志；设置 `RAY_NO_WAIT=1` 可后台提交，此时提交成功不等于训练成功。

## OneVision 数据准备

处理工具仍位于 `scripts/tools/prepare_llavaonevision.py`。

```bash
python -m scripts.tools.prepare_llavaonevision prepare \
  --output-dir /shared/data/onevision --workers 8
export DATA_DIR=/shared/data/onevision/sft
```

准备过程在 manifest 中固定数据集版本，将内嵌图片提取为共享文件，并在所有分片处理完成后发布 `READY.json`。重复执行会复用已完成的分片。`--subsets` 用于小规模验证，生成的是 `SUBSET_READY.json`，不代表完整数据集已就绪。

也可以用 `sample` 子命令从本地缓存的 Parquet 分片中选取固定数量的有效样本，其图片采用内联 data URI。完整数据集建议使用 `prepare`，并确保提取图片的路径在所有训练节点可见。

## 导出

在兼容的训练镜像中连接 Ray 集群后执行转换。`CKPT_PATH` 必须指向单个 `iter_*` 目录，原始 HF 目录提供模型配置、tokenizer 和原生量化布局。

```bash
export CKPT_PATH=/shared/checkpoints/experiment/iter_0000100
python examples/models/kimi-k3/tools/convert_kimi_k3_torch_dist_to_hf_parallel.py \
  --input-dir "${CKPT_PATH}" --origin-hf-dir "${MODEL_DIR}" \
  --output-dir "${CKPT_PATH}_hf" \
  --world-size 16 --tp 4 --pp 1 --ep 16 --expert-tp 1 \
  --cpus-per-worker 16
```

并行导出要求 PP=1、expert-TP=1、EP=world-size。工具验证输出后才发布；输出目录已存在时默认拒绝，除非显式传入 `--replace-output`。

合并语言 LoRA checkpoint 时，必须使用**训练时完全相同的原始模型**：

```bash
python examples/models/kimi-k3/tools/merge_kimi_k3_lora_to_hf.py \
  --input-dir "${CKPT_PATH}" --origin-hf-dir "${MODEL_DIR}" \
  --output-dir "${CKPT_PATH}_hf" --workers 8 --cpus-per-worker 4
```

该工具先合并 LoRA，再进行原生 MXFP4 量化，输出完整 HF 权重。此合并路径不支持视觉 adapter。同目录下的 `compare_kimi_k3_hf_exports.py` 和 `validate_kimi_k3_parallel_export.py` 提供分片比较与量化检查。

## 验证与部署

临时 SGLang 验证工具需要指定日志目录：

```bash
python examples/models/kimi-k3/tools/validate_kimi_k3_sglang.py \
  --model-path "${CKPT_PATH}_hf" --log-dir "${CKPT_PATH}_serve_logs" \
  --tp-size 8 -- \
  --weight-loader-prefetch-checkpoints --context-length 16384 \
  --max-running-requests 16 --cuda-graph-max-bs 16 --disable-decode-cuda-graph
```

内置检查仅覆盖文本。图片评估使用 `scripts/tools/eval_openr1mm.py`；通过 `--help` 查看服务地址、数据和输出参数。

## 强化学习

Kimi K3 支持共卡 GRPO，rollout 使用原生 MXFP4 权重。训练保留 BF16 专家参数；每次更新后，Bridge 将路由专家转换为成对的 `weight_packed` / E8M0 `weight_scale` 张量。Dense、共享专家和视觉权重保留配置要求的未量化格式。量化配置同时支持顶层和 `text_config` 嵌套结构。

**所有 rollout 节点**都必须安装仓库提供的 SGLang v1.0.0 patch。重载钩子在更新 MXFP4 重打包、融合 decode buffer、MLA 投影和 AttnRes 缓存时保持已捕获的运行时存储地址。Router 支持注销和重新注册 worker，旧请求和健康检查不会影响同 URL 的新 worker。PP 权重转换广播清理后的配置副本，避免权重已收集后再次执行 TP/EP 集合通信。

| 脚本                                                                               | 布局                                                               | 用途                                                        |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ----------------------------------------------------------- |
| `scripts/training/text/run-kimi-k3-5l-8xgpu-grpo.sh`                               | 训练 TP2/EP4/ETP1，rollout TP8；8 卡                               | 5 层/128 专家减配 checkpoint，纯文本 DAPO math 冒烟验证     |
| `examples/models/kimi-k3/scripts/run-kimi-k3-openr1mm-128xblackwell-grpo.sh`       | 训练 TP4/PP4/CP2/EP32/ETP1；128×280G Blackwell                     | 包含视觉联合训练的全参多模 OpenR1-MM GRPO                   |
| `examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-openr1mm-128xblackwell-grpo.sh` | 训练 TP2/PP4\[23,24,24,22\]/CP4/EP32(128 卡) 或 EP64(256 卡)；ETP1 | 全参 Kimi K3.1 Pro GRPO（含 TileLang DSA 复用与融合索引器） |

Kimi K3 全参脚本使用 PP 层数 21/24/24/24、8 个各占 16 卡的 rollout engine（attention TP8/DP2、MoE EP16）、CPU optimizer offload（默认比例 0.9），通过 dummy 初始化 rollout 后完整推送权重，不加载参考模型。它清空继承的 allocator 设置、限制编译线程，并在权重同步时保持 Ray Serve 探针可响应。默认训练 200 个 rollout，每 200 个 rollout 保存一次 model-only checkpoint，只保留一份。未设置 `LOAD_DIR` 时从 HF 初始化；仅模型 checkpoint **不能恢复 optimizer 状态**。

独立的 Kimi K3.1 Pro GRPO 脚本（`run-kimi-k3.1-pro-openr1mm-128xblackwell-grpo.sh`）支持 128 卡（`EP32`，8 引擎）与 256 卡（`NUM_GPUS=256`，自动 `EP64`，16 引擎）弹性扩展，采用均衡 PP 分层 `23/24/24/22`、`TP2/CP4`（`TP*CP=8` 保持机内 NVLink）、CPU 优化器卸载（默认 `OPTIMIZER_OFFLOAD_MODE=cpu` 以兼容共卡 `--selective-offload`；`OPTIMIZER_OFFLOAD_MODE=chunked` 需显式启用）、梯度归约/参数聚合/专家 wgrad 重叠与 `--moe-router-fusion`、`--keep-train-process-groups`、快速 logprob 归一化（`RELAX_LOGPROB_FAST_PATH=1`）以及 Blackwell TileLang DSA 复用与融合索引器。`RELAX_INLINE_OLD_LOG_PROBS=1` 仅在配合 `--loss-type custom_loss --custom-loss-function-path ...` 时生效；设置 `USE_KL_LOSS=1` 可加载参考模型做 KL 约束（自动保留权重备份器不传 `--disable-weights-backuper`）；设置 `ROLLOUT_MAX_CONTEXT_LEN=131072` 并配合目标 `MAX_RESPONSE_LEN` 与 `MAX_TOKENS_PER_GPU=32768` 可跑 128K 长上下文 RL（未显式传 `MAX_PROMPT_LEN` 或为空串时自动按 `ROLLOUT_MAX_CONTEXT_LEN - MAX_RESPONSE_LEN` 推导 `--rollout-max-prompt-len`，并要求剩余预算大于 0）。

```bash
export MODEL_DIR=/shared/models/Kimi-K3.1-Pro
export DATA_DIR=/shared/data/openr1mm
export SAVE_DIR=/shared/checkpoints
export HF_CHECKPOINT="${MODEL_DIR}"
export PROMPT_SET="${DATA_DIR}/train.parquet"

# Kimi K3.1 Pro 128 卡（EP32，8 个 rollout 引擎）：
DRY_RUN=1 bash examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-openr1mm-128xblackwell-grpo.sh
bash scripts/entrypoint/ray-job.sh \
  examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-openr1mm-128xblackwell-grpo.sh

# Kimi K3.1 Pro 256 卡长上下文 KL 约束 RL（EP64，16 个 rollout 引擎）：
NUM_GPUS=256 USE_KL_LOSS=1 ROLLOUT_MAX_CONTEXT_LEN=131072 MAX_RESPONSE_LEN=32768 MAX_TOKENS_PER_GPU=32768 \
  bash scripts/entrypoint/ray-job.sh \
  examples/models/kimi-k3/scripts/run-kimi-k3.1-pro-openr1mm-128xblackwell-grpo.sh
```

全参脚本默认从 `${MODEL_DIR}/Kimi-K3` 读取模型，从 `${DATA_DIR}/multimodal-open-r1-8k-verified/data/train-00000-of-00001_converted_noextract.parquet` 读取数据，字段为 `prompt`、`label` 和 `image`。上例显式设置 `HF_CHECKPOINT` 和 `PROMPT_SET`，以复用 SFT 的目录布局。减配脚本读取 `DATA_DIR` 下的 `dapo-math-17k.jsonl`，`MODEL_DIR` 直接指向减配 checkpoint。其 entropy 系数 0.01 用于在未经重训的冒烟模型 reward 为零时保持梯度，并不构成效果基线。减配脚本可选设置 `SAVE_DIR` 启用完整状态保存和恢复。实验名与 checkpoint 路径固定，时间戳仅用于日志和任务名。ClearML 沿用现有运行环境配置。

全参脚本默认开启按专家路由的权重更新，设置 `COLOCATE_EXPERT_WEIGHT_ROUTING=0` 可使用广播。动态采样过滤默认关闭，可通过显式 CLI 参数开启。

全参 OpenR1-MM 脚本通过 `--custom-rm-path examples.models.kimi-k3.rewards.openr1mm.reward_func` 使用 [`rewards/openr1mm.py`](./rewards/openr1mm.py) 中的 Kimi K3 专属 reward。它对完整的最终答案评分，支持 XML `<answer>...</answer>` 块和 Kimi 原生最终回答通道；未完成或含糊的最终答案计零分。复用该脚本时，使用此 custom path 配置评分。减配 DAPO math 脚本使用 `deepscaler`。

两个脚本都通过 `--train-env-vars` 启用 `OPEN_TRAINING_MXFP4_FAKE_QAT_FLAG=1` 和 `FLA_TILELANG=0`。Fake QAT 使用直通梯度估计：路由专家前向使用与在线 MXFP4 导出相同的量化/反量化网格，梯度回到 BF16 master。其他启动方式默认不启用此钩子。Rollout 每张图片只发送一个原始媒体 token；训练 processor 保留原始 prompt，并独立展开图像特征占位。

### 有界同步 Checkpoint 保存

两个 Dockerfile 都通过 `docker/patch/latest/megatron.patch` 的 `common` 段安装有界同步暂存实现。全参 GRPO 脚本显式启用；设置 `MEGATRON_SYNC_SAVE_BOUNDED_STAGING=0` 可让该脚本回到原同步 writer。其他启动方式默认关闭此优化。异步保存行为不变。

- `MEGATRON_SYNC_SAVE_BOUNDED_STAGING=1`：分批暂存并顺序写入，避免将整个 checkpoint 预载到 CPU。
- `MEGATRON_SYNC_SAVE_STAGE_BYTES`：每个 rank 的活跃暂存预算，默认 1 GiB。窗口为空时允许一个超过预算的大张量，因此边界为 `max(budget, largest_tensor)`。
- 预算 `0` 表示逐张量暂存和写入，**不表示**切回原 writer。
- 预算只约束活跃暂存张量，不约束总 RSS、optimizer/offload 内存、序列化临时空间或文件系统页缓存。降低暂存内存可能牺牲写入吞吐，需在目标存储上测量。

脚本会把两个环境变量传递到训练 actor，启动前应确保所有 rank 的配置一致。旧镜像没有此 patch 时，即使设置变量，也仍使用原保存实现；要获得优化，需要在所有节点统一部署重建后的镜像。已运行的任务不会自动加载新 patch。Checkpoint 格式和加载方式不变。

暂存、写入和清理异常会通过 checkpoint 完成流程向上传递，并保留首次失败；这无法恢复进程死亡或进程组损坏。需要在目标集群验证完整规模的保存和恢复，并测量每个节点的内存；CPU 测试不能证明多节点 GPU 行为正确。

### 训推差异诊断

`examples/models/kimi-k3/tools/probe_mxfp4_mismatch_floor.py` 在相同 token IDs 和相同 SGLang 引擎下，对比原生 MXFP4 与 BF16 反量化副本的 prompt logprob。提供 `--mxfp4-dir`、`--bf16-dir`、`--data`，可选 `--n-prompts`。该工具使用 TP1，因此被测 checkpoint 必须能放入单卡。这是诊断参照，不能独立证明在线推权正确：还需在目标镜像中检查重载存储地址、loss/梯度有限值及多次更新。CPU 测试不构成 CUDA Graph、量化 kernel 或多机保存恢复的正确性证明。

## 边界

- Kimi K3 不支持 MTP、动态 CP、all-gather CP 和 VPP。固定 CP 使用 zigzag 切分，TP 大于一时需要 sequence parallelism。
- 长上下文、视觉联合训练和完整状态 checkpoint 保存需要分别验证容量。这些示例不能作为 256k 上下文已就绪的证明。
- CPU 单测和 Gloo 测试不覆盖 NCCL、多节点 Ray 导出、CUDA 量化或实际图片推理。面向生产合入前，需要在目标镜像和集群完成这些验证。

## 下一步

- [SFT 训练](../../../docs/zh/guide/sft-training.md)
- [模型 Checkpoint 转换](../../../docs/zh/guide/model-conversion.md)
- [LoRA 训练](../../../docs/zh/guide/low-rank-adaptation-training.md)
