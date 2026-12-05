<h1 align="center">ChunkFlow</h1>

<p align="center">长序列分块训练 · 复用原生计算 · 降低显存压力</p>

<p align="center">
  <a href="#实验收益">实验收益</a> ·
  <a href="#开启建议">开启建议</a> ·
  <a href="#快速开启">快速开启</a> ·
  <a href="README.en.md">English</a>
</p>

______________________________________________________________________

## 实验收益

### Dense · Qwen3-4B

> **实验配置**　8 卡 · TP2 / PP4 · GBS8 · chunk4096

数据：5,000 条合成中文 SFT 样本。长度分布：0–2K 占 70%，2–8K 占 20%，8–16K 占 8%，16–32K 占 2%。

| 方法          | 平均训练耗时 | 平均 step time |  训练 MFU | 训练加速比 | 端到端加速比 |
| ------------- | -----------: | -------------: | --------: | ---------: | -----------: |
| Baseline      |       3.08 s |         4.38 s |     23.1% |      1.00× |        1.00× |
| **ChunkFlow** |   **1.86 s** |     **3.10 s** | **38.2%** |  **1.65×** |    **1.40×** |

**显存参考**：LongAlign / 64K / chunk4096 / GBS1 / K1，峰值 allocated 从 **52.28 GiB → 21.01 GiB**，节省 **59.81%**。

### MoE · Qwen3.6-35B-A3B

> **实验配置**　8 卡 · TP2 / PP4 / EP2 · GBS8 · chunk8192 · LongAlign

| 方法          | 平均训练耗时 | 平均 step time |  训练 MFU | 训练加速比 | 端到端加速比 |
| ------------- | -----------: | -------------: | --------: | ---------: | -----------: |
| Baseline      |       16.2 s |         17.5 s |     13.8% |      1.00× |        1.00× |
| **ChunkFlow** |   **17.0 s** |     **18.4 s** | **13.1%** | **0.950×** |   **0.950×** |

**显存参考**：LongAlign / 64K / chunk4096 / GBS8 / K0 ，峰值 allocated 从 **56.38 GiB → 37.79 GiB**，节省 **32.97%**。

______________________________________________________________________

## 开启建议

| 场景                                     | 建议                             |
| ---------------------------------------- | -------------------------------- |
| 长上下文 Dense、小 batch、流水线空闲较多 | 值得做对照，已观察到训练加速收益 |
| 长上下文 MoE、显存紧张                   | 优先尝试，接受可能增加的计算时间 |
| 短序列、显存充足、追求最大吞吐           | 默认不开；先测再决定             |

______________________________________________________________________

## 快速开启

**版本依赖**：当前接入基线固定在 [relax.version](relax.version)，需使用配套训练镜像。上面的实验数据来自 Relax [d548769b](https://github.com/redai-studio/Relax/commit/d548769b77f12e445e464f99d4332290a3e5bd3d)。

```bash
export MODEL_DIR=/path/to/model
export PROMPT_DATA=/path/to/data
```

**Dense · Qwen3-4B**　64K / chunk4096 / K0

```bash
bash examples/chunkflow/scripts/run-qwen3-4B-sft-8xgpu.sh
```

**MoE · Qwen3.6-35B-A3B**　64K / chunk4096 / K0

```bash
KEEP_LAST_K=0 bash examples/chunkflow/scripts/run-qwen36-35B-A3B-sft-8xgpu.sh
```

### Qwen3.8 · 1M 实验脚本

[run-qwen38-1m-chunkflow-mok-muon.sh](../models/qwen3.8-flash-next/scripts/run-qwen38-1m-chunkflow-mok-muon.sh) 默认 32 张 Blackwell、TP1/PP2/CP1/EP8、chunk32768、K0、MOK、Muon 和 MXFP8，PP 两级各放 24 层。K0 保留全部 chunk 激活，关闭 ChunkFlow 重计算。可通过 `PP_SIZE=1` 或 `4` 切换布局，实验和 checkpoint 名称随 PP 隔离。需配置脚本头部列出的模型、数据、保存目录及已有 Ray 集群；EP peers 必须使用相同的 chunk 调度，起步数据使用定长 1M 样本。

QSA 保留原生 FP32 评分和 `torch.topk`，直接输出 IDs，复用 mixed 路径的 CuTe attention，不启用 DoSA 粗选或另一套 packed/radix selector。CuTe 只计算当前 chunk 的 query，保留完整 prefix K/V 及历史梯度。以 1M、4-token block、Top-K=512 为例，selector 输出由约 32 GiB bitset 降到 2 GiB IDs；CuTe 的 query metadata 只覆盖当前 chunk。

此估算不是整模型峰值或测速结果：selector 仍恢复父 pack 几何，QSA/PLE 仍重放完整前缀，原生评分和 `topk` 的工作区与同步也仍存在，PP1 下不能据此保证 1M 能放入显存。IDs 输出格式可能改变原生 GEMM 分块，不承诺与 bits 路径逐位一致。

当前尚未验证该组合的 GPU 数值、1M 显存或 32 卡吞吐。单卡 Blackwell 定向回归入口为 `pytest examples/chunkflow/test/gpu/test_qsa_ids.py`，覆盖原生选集、padding、重算和历史梯度。MoE 加速收益需对相同数据、GBS、并行配置做 warmup 后的 step time 与峰值显存对照；上面的旧 MoE 测量不能代表此配置。

### 接入现有训练脚本

**① 安装接入补丁**

```bash
python3 examples/chunkflow/setup.py
```

**② 添加 ChunkFlow 参数**

```bash
--use-chunkflow \
--chunkflow-chunk-size 4096 \
--chunkflow-keep-last-k 0 \
--no-rope-fusion
```

原脚本已满足下列设置时，无需重复添加：

| 设置                                           | 原因                                                                |
| ---------------------------------------------- | ------------------------------------------------------------------- |
| `--context-parallel-size 1`                    | 当前跨块状态管理不支持 CP 切分                                      |
| `--calculate-per-token-loss`                   | 按 token 统计，避免切块改变样本权重                                 |
| `--no-rope-fusion`                             | 使用支持分块位置偏移的 RoPE 路径                                    |
| `--attention-dropout 0.0 --hidden-dropout 0.0` | 当前适配要求关闭 dropout，避免分块与重放的随机掩码问题              |
| Megatron 重计算兼容性                          | 禁用 full-layer / selective `core_attn`                             |
| RL 策略损失                                    | 暂不支持 GSPO / OPSM / M2PO 等完整序列或 batch 统计目标；不限制 SFT |
| MTP 训练                                       | 暂不支持跨 chunk 的多 token 预测；请关闭 `--enable-mtp-training`    |

### 重要参数

| 参数                      | 建议起点       | 调整方式                                                   |
| ------------------------- | -------------- | ---------------------------------------------------------- |
| `--chunkflow-chunk-size`  | `4096`         | 小于实际长样本长度才会分块；减小后块数与调用开销增加       |
| `--chunkflow-keep-last-k` | `0`            | `0` 不重计算；`1` 只保留最后一块激活，较早块在反向前重计算 |
| `--seq-length`            | 按数据长度设置 | 样本长度上限，不是 chunk 大小；超过上限的样本跳过          |
