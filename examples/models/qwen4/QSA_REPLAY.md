# Qwen4 QSA rollout replay

本例已在探索版本跑通，但没有测到稳定的 logprob mismatch 收益。它用于复现和继续分析，不代表 Qwen4 的训练与推理已经完全对齐。

## 运行

需要支持原生 Qwen4 的 Relax 镜像及其 SGLang 0.5.21 patch。模型目录包含官方 `Qwen4-35B-A3B`，数据目录包含 `dapo-math-17k/dapo-math-17k.jsonl`（`prompt`、`label` 两列）。本例的数据格式、长度和卡数与同目录 16 卡完整训练 recipe 不同。

```bash
export MODEL_DIR=/path/to/models
export DATA_DIR=/path/to/data
export SAVE_DIR=/path/to/outputs

bash examples/models/qwen4/scripts/run-qwen4-qsa-replay-dapo-8xgpu.sh baseline
bash examples/models/qwen4/scripts/run-qwen4-qsa-replay-dapo-8xgpu.sh replay
```

顺序运行，每组默认 3 次更新。已有集群时设置 `RAY_ADDRESS=<head>:6379` 与 `RAY_DASHBOARD_ADDRESS=http://<head>:8265`；默认阻塞，非阻塞可显式设置 `RAY_NO_WAIT=1`。`NUM_ROLLOUT` 覆盖更新次数。

配置为 8 GPU 共卡，训练 TP1/PP1/CP1/EP8，4 个 TP2/EP2 rollout 引擎；16 prompts × 8 responses，GBS128；prompt/response/context 上限为 4096/8192/12288；BF16 KV，开启 R3，冻结 indexer 和 PLE n-gram 大表。默认不评测、不保存 checkpoint，`SAVE_DIR` 保存日志。本例不支持 MTP、动态图 CP、P/D 分离、DOSA selector 或关闭 chunked prefill。支持 mixed attention 与 torch/radix selector。

baseline 与 replay 只切换 `--use-rollout-indexer-replay`。该开关开启时使用 reference 交付，训练读取 rollout 选出的历史块，只对没有捕获记录的行补算；activation recompute 使用前向保存的选择结果。关闭时不启用 QSA replay。模型布局校验和训练 adapter 位于 `relax/models/qwen4/replay.py`，adapter 路径由 Qwen4 bridge 提供，通用后端不根据压缩比例猜模型。

## 为什么使用 bitmap

QSA 每 4 个 token 合成一个历史块，2048 token 的选择预算对应最多 512 个完整块。捕获的是 SGLang 原生 selector 的逻辑 token ID；编码排除不完整的 causal tail，保留完整 R4 块集合。训练侧再按自己的文档坐标构建 mask 和 causal tail。

`qsa-r4-bitmap-v1` 使用一个 header 加 bitmap words。全部选择连续前缀时只需一个 int32 header；超过预算时 bitmap 保留被选块集合，按块 ID 递增解码。它不用于需要保持 top-k 顺序和重复项的 DSA，后者仍使用 `ordered-u16-v1`。例如 12288 token 的完整历史最多需要 97 个 int32（388 字节/行），比 512 个 int32 块 ID 的 2048 字节更小。支持上下文不超过 262144。

## 已有探索证据（2026-12-09 至 2026-12-10）

以下是本地开发版本的历史实验，代码基于 PR 原 head `6cae2e7` 并带未提交改动；部分对齐实验还包含临时数值修正和诊断 hook。它们不是最终提交的 GPU 回归，也不是最终提交的性能承诺。

第一组 8 卡、GBS128、response cap 8192 的 baseline/replay 各跑通 3 步。排除首步，取第 1、2 步平均：

| 指标               |    Baseline |      Replay |
| ------------------ | ----------: | ----------: |
| Rollout（秒）      |     66.2806 |     66.2567 |
| Logprob（秒）      |     14.4130 |     10.2825 |
| Actor train（秒）  |     31.1158 |     23.3194 |
| 完整更新间隔（秒） |       183.0 |       162.5 |
| Logprob abs diff   |  0.00736674 |  0.00730463 |
| Mismatch KL        | 0.000405913 | 0.000413186 |

这组独立采样的训练 token 总量不同（稳定两步 737858 与 722569）；更新间隔取日志时间，不能冒充严格的同 token 性能测量。这里记录现象，不宣称最终代码获得 11.2% 端到端加速。

后续固定同一批 token、同一次更新前的权重与 R3 路由，直接切换 QSA replay：

| 同轨迹实验                   | Response tokens |  原生 diff | Replay diff | 相对降低 |
| ---------------------------- | --------------: | ---------: | ----------: | -------: |
| 共享专家数值对齐候选         |          390388 | 0.00737091 |  0.00733465 |   0.492% |
| 额外固定 Flex 块遍历顺序候选 |          434330 | 0.00760487 |  0.00759623 |   0.114% |

两组 replay 重复 forward 的噪声均为 0。按 16 个 prompt 分组 bootstrap，diff 降幅的 95% 区间分别为 **−0.136% 至 +1.125%**、**−0.664% 至 +1.013%**，均跨过 0，不能认为 replay 带来稳定收益。

实际 wire 核验覆盖 1680 个 TP/layer/query 行、840 个 owner replay 行和 840 个 TP 对。原生 SG 逻辑 token ID 独立转换出的完整 R4 块集合，与 encoder body、生产训练 decoder 结果均一致，未发现错行、错层、位置偏移或 TP 集合不一致。该核验带临时 GPU copy，完全排除在性能比较之外。它只证明已采样传输数据正确，不能证明更早的 GDN/HC 数值误差已解决。

上述 GDN/HC 数值试验、独立 Flex 顺序修正及临时 dump hook 没有纳入 replay 接入改动。最终提交只做代码/CPU 检查；尚未重跑 GPU、没有 5% 开销结论，PR 保持 Draft。
