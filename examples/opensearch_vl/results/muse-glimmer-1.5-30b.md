# Muse-Glimmer-1.5-30B Benchmark

[汇总](../README.md) · [共用评测协议](../evaluation.md) · [模型脚本](../scripts/run-muse-glimmer-1.5-30B-8xgpu.sh)

## 数值精度验证（HF 原生 vs Relax Megatron）

| 验证项                                    | 精度 / 并行                        | 实测指标                                                            | 结论 |
| ----------------------------------------- | ---------------------------------- | ------------------------------------------------------------------- | ---- |
| 50L 1.8B ViT-G/14 图像前向                | FP32（HF vs Relax）                | `cos = 1.00000000`, `mean = 1e-6`, `p99 = 1e-5`, `max = 1.93e-3`    | PASS |
| 50L 1.8B ViT-G/14 真实视频前向            | FP32（HF vs Relax，Video-MME MP4） | `cos = 1.00000000`, `mean = 5.09e-7`, `max = 2.65e-4`               | PASS |
| 50L ViT-G/14 相对 FP32 真值               | BF16（Relax vs HF）                | Relax-BF16 `cos = 0.99065`（HF-BF16 `0.98926`）                     | PASS |
| ViT Attention（FA3 vs FA2）               | Hopper BF16                        | `max_abs_diff = 0.000000`                                           | PASS |
| 52L Decoder 全栈前向                      | BF16（`TP=2`, TE）                 | `cos = 0.9999427`, `top1_match = 97.11%`, `last_token_top1 = Exact` | PASS |
| 双向权重往返（`HF → Megatron TP=2 → HF`） | BF16 全量 1,436 张量               | 1,435/1,436 bit-exact `0.0`，余 1 项 RMSNorm 为 1 BF16 ULP          | PASS |

## OpenSearch-VL 32K SFT 与 V\*Bench 191 题正式评测

![Muse-Glimmer-1.5-30B OpenSearch-VL 32K SFT Loss & V*Bench](assets/muse-glimmer-1.5-30b-opensearch-vl-curve.png)

采用共用 V\*Bench 191 题本地 crop 协议（`temperature=0`, `32K`, `max_turns=10`, `image_tokens=1024`, `smoke=false`，Base 与 SFT 协议哈希完全一致）：

| 阶段                                                         |    题数 |  正确数 | Pass@1（%） | 去重 Pass@1（%） |     工具调用成功 / 总数 |                                                  失败数 |
| ------------------------------------------------------------ | ------: | ------: | ----------: | ---------------: | ----------------------: | ------------------------------------------------------: |
| Base（`Muse-Glimmer-1.5-30B`）                               |     191 |     114 |     `59.69` |          `59.69` |             `174 / 176` |                     `76`（57 格式转义 + 19 工具格式错） |
| 全参 SFT 50 步（`lr=2e-5`，未冻结 ViT）                      |     191 |      57 |     `29.84` |          `29.84` |             `571 / 586` | `124`（99 `\boxed{文本}` 覆写选项格式 + 23 turn_limit） |
| **冻结 ViT SFT 40 步（`--freeze-vision-model`, `lr=5e-6`）** | **191** | **158** | **`82.72`** |      **`82.72`** | **`374 / 374`（100%）** |           **`10`**（2 格式 + 7 turn_limit + 1 context） |

- 冻结视觉主干（`--freeze-vision-model`）+ `lr=5e-6` 相比 Base 提高 **`+23.04` 个百分点**，工具调用成功率 `374/374 (100%)`，无基础设施错误。
- 默认启动脚本 `examples/opensearch_vl/scripts/run-muse-glimmer-1.5-30B-8xgpu.sh` 已默认开启 `FREEZE_VISION_MODEL=1`、`LR=5e-6`、`TP=2, PP=2 (23|29)`、`SELECTIVE_LOGITS=1` 与 `ATTENTION_BACKEND=flash`。

## 32K Packed SFT 训练性能

| 硬件规模          | 并行与优化配置                                                       | 重算 / Offload      | 稳态步时 |           吞吐（tok/s） | 单卡算力（TFLOPS/GPU） |                   Actor MFU |    峰值显存 |
| ----------------- | -------------------------------------------------------------------- | ------------------- | -------- | ----------------------: | ---------------------: | --------------------------: | ----------: |
| 1×8 H800 80GB     | `TP=2, PP=4 (13\|13\|13\|13)`, `GBS=32`（基线）                      | `full` / `1.0`      | `30.31s` |                `10,947` |                `227.2` |                    `22.97%` |   `~68 GiB` |
| 1×8 H800 80GB     | `TP=2, PP=2 (23\|29), DP=2`, `SELECTIVE_LOGITS=1`, `flash`+FA3 ViT   | `full` / `1.0`      | `28.33s` | `11,292`（峰 `11,860`） |  `234.2`（峰 `246.8`） |     `23.69%`（峰 `24.96%`） |  `60.6 GiB` |
| 1×8 H800 80GB     | 同上 + `FREEZE_VISION_MODEL=1`（ViT `no_grad`）                      | `full` / `1.0`      | `27.28s` | `11,724`（峰 `11,984`） |  `243.3`（峰 `249.4`） | `24.60%`（峰 **`25.22%`**） |  `55.1 GiB` |
| 2×8 275GB (SM103) | `TP=2, PP=1, DP=8`, `GBS=32`, `SELECTIVE_LOGITS=1`                   | `full` / `0.0`      | `7.60s`  | `47,887`（峰 `55,654`） |  `496.8`（峰 `579.1`） |     `22.08%`（峰 `25.74%`） | `124.4 GiB` |
| 2×8 275GB (SM103) | `TP=1, PP=1, DP=16`, `overlap`, `GBS=64`                             | `full` / `0.0`      | `16.89s` | `44,561`（峰 `63,062`） |  `462.6`（峰 `653.9`） |     `20.56%`（峰 `29.06%`） | `239.6 GiB` |
| 2×8 275GB (SM103) | `TP=2, PP=1, DP=8`, `selective (core_attn+mlp)`, `overlap`, `GBS=64` | `selective` / `0.0` | `15.32s` | `51,865`（峰 `64,505`） |  `538.5`（峰 `668.9`） | `23.93%`（峰 **`29.73%`**） | `212.0 GiB` |
