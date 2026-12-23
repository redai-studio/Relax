# EAGLE-3 独立 Draft 训练

本文介绍 Relax 中独立的 EAGLE-3 draft 训练流程：从冻结 target 提取特征、训练单层 EAGLE-3 draft（TTT 蒸馏）、导出独立 draft asset，并测量贪心投机解码接受率。

## 当前范围

- **特征来源**：由 `relax.entrypoints.extract_eagle3_features` 从本地 HuggingFace target checkpoint 生成 debug 特征夹具。在线 TransferQueue/SGLang capture 源（`--eagle3-feature-source tq`）为预留接口，目前 fail-closed。
- **训练器**：单进程 PyTorch trainer（`--draft-train-backend local`）；FSDP2 draft 后端尚未接入。
- **已支持项**：单层 draft、完整 target 词表（拒绝裁剪词表 `--draft-vocab-size`）、target cache `logits`/`lazy`、损失 `forward_kl`/`lk_alpha`/`lk_lambda`、从 target 注入并冻结 draft embedding、可选冻结从 target 注入的 LM head（`--draft-freeze-lm-head`）。
- **特征存储 dtype**：debug 夹具支持 `float32`/`float16`。

## 数据格式

训练数据为 JSONL，每行包含 `prompt` + `response`，或 `text`：

```json
{"prompt": "What is 2 plus 2?\nAnswer:", "response": "4."}
```

评估数据只需 prompt；每行包含 `prompt` 或 `text`：

```json
{"prompt": "What is 2 plus 2?\nAnswer:"}
```

## 快速开始

```bash
export MODEL_DIR=/path/to/Qwen3-4B
export DATA_DIR=/path/to/data          # train.jsonl + eval_prompts.jsonl
export SAVE_DIR=/path/to/output

bash scripts/training/draft/run-eagle3-dev.sh
```

dev 配方默认使用 GPU 0 提取特征、GPU 1 训练与评估；可设置 `GPU_EXTRACT` / `GPU_TRAIN`（单卡时均设为 `0`）。已有的特征夹具默认会被拒绝，需显式设置 `REUSE_FEATURES=1` 才复用。依次执行：

1. **提取特征**（`relax.entrypoints.extract_eagle3_features`）：对冻结 target 前向，捕获选定中间层 hidden states（默认 `[1, L // 2 - 1, L - 4]`），使用模型最终的归一化 hidden states 作为 teacher hidden states，写入 debug 特征夹具。
2. **训练 draft**（`relax.entrypoints.train_draft`）：从 target 注入并冻结 draft token embedding（可选冻结 LM head），执行递推式 TTT 蒸馏损失，导出 draft asset。
3. **评估接受率**（`relax.entrypoints.eval_eagle3_draft`）：贪心 draft proposal 经 target 验证，输出 micro 接受指标。

### 分步执行

```bash
# 1) 特征夹具（单卡）
python -m relax.entrypoints.extract_eagle3_features \
  --target-checkpoint "${MODEL_DIR}" \
  --data-path "${DATA_DIR}/train.jsonl" \
  --output-dir "${SAVE_DIR}/features" \
  --max-seq-length 256 --contract-dtype float16 --model-dtype bfloat16 --device cuda

# 2) Draft 训练 + 导出（单卡）
python -m relax.entrypoints.train_draft \
  --draft-algorithm eagle3 \
  --draft-target-checkpoint "${MODEL_DIR}" \
  --eagle3-feature-source debug \
  --eagle3-debug-feature-dir "${SAVE_DIR}/features" \
  --eagle3-ttt-length 3 --eagle3-ploss-weights 1.0 0.8 0.64 \
  --draft-freeze-lm-head \
  --num-steps 800 --batch-size 4 --learning-rate 3e-4 \
  --output-dir "${SAVE_DIR}/draft" --device cuda

# 3) 接受率评估
python -m relax.entrypoints.eval_eagle3_draft \
  --target-checkpoint "${MODEL_DIR}" \
  --draft-asset "${SAVE_DIR}/draft" \
  --data-path "${DATA_DIR}/eval_prompts.jsonl" \
  --ttt-length 3 --max-new-tokens 32 --model-dtype bfloat16 --device cuda \
  --metrics-out "${SAVE_DIR}/metrics.json"
```

## 阶段说明

### Target 特征提取

- `--aux-layer-ids` 为 0-based decoder 层号，默认启发式为 `[1, L // 2 - 1, L - 4]`；从 HuggingFace `outputs.hidden_states[layer_id + 1]` 读取并按特征维拼接。
- Teacher hidden states 为 HuggingFace `outputs.hidden_states[-1]`，其本身已是经过最终归一化、可直接输入 target LM head 的隐藏状态，请勿再施加一次 target final norm；特征契约记录 `teacher_hidden_normed=true`。
- 夹具包含 `index.json`、`safetensors` 分片和特征身份契约（`target_checkpoint_hash`、`target_layer_ids`、hidden size、aux 层数、dtype）。默认不重复保存 target LM head；训练时从 target checkpoint 加载（`lm_head.weight`，缺失时回退到 tied token embedding）。

### Draft 训练与 TTT 对齐

- Draft 位置 `t` 融合投影后的 target aux 特征 `aux_hidden_states[t]` 与 token `t + 1` 的 embedding；第 `k` 深度预测 token `t + k + 2` 的 teacher 分布。`loss_mask` 为 token 级掩码，按 `k + 2` 位移以保持 padding 与序列尾部不被监督。
- 支持 `forward_kl`、`lk_alpha`（`-log(acceptance_rate)`）、`lk_lambda`（`lambda * KL + (1 - lambda) * TV`，`lambda = exp(-eta * mean_alpha)`）。
- 各深度损失按 `--eagle3-ploss-weights` 加权。
- 在 CUDA 且可用 Triton 时，训练使用融合损失算子（`relax/models/eagle3/fused_loss.py`）：`forward_kl` 对 draft/target logits 单遍完成，LK 损失两遍完成，不物化全词表概率或中间损失张量。`--eagle3-target-cache logits` 会在每次前向预计算一次 target log-prob 与 argmax，再按 TTT 深度切片复用。CPU 运行走 eager PyTorch 参考路径。
- draft token embedding 始终从 target checkpoint 复制并冻结；`--draft-freeze-lm-head` 会额外注入并冻结 draft LM head，否则 LM head 从零训练。

### 导出与接受率评估

`train_draft` 导出 `config.json`（兼容 `LlamaForCausalLMEagle3`）、`model.safetensors` 和 `eagle3_provenance.json`（特征契约 identity、TTT/loss 设置、最终 loss）。

`eval_eagle3_draft` 输出：

- **micro accept rate**：`sum(accepted_draft_tokens) / sum(drafted_tokens)`
- **micro accept length**：`sum(completion_tokens) / sum(verify_rounds)`，其中 completion tokens 包含被接受的 draft token 与每轮 1 个 target bonus token。

## 关键参数

| 参数 | 说明 |
| --- | --- |
| `--eagle3-ttt-length` | TTT 递推深度（默认 `3`）。 |
| `--eagle3-ploss-weights` | 各深度损失权重，长度须等于 `--eagle3-ttt-length`。 |
| `--eagle3-loss-type` | `forward_kl`（默认）、`lk_alpha` 或 `lk_lambda`。 |
| `--eagle3-lk-eta` | `lk_lambda` 的调度 `eta`（默认 `3.0`）。 |
| `--eagle3-target-cache` | `logits`（默认）或 `lazy`。 |
| `--draft-freeze-lm-head` | 从 target 注入 draft LM head 并冻结。 |
| `--eagle3-aux-layer-ids` | 覆盖默认 target 捕获层。 |

## 限制

- 在线 TransferQueue/SGLang 特征流与 `--eagle3-materialize-debug` 尚未实现，当前 fail-closed。
- 不支持裁剪 draft 词表；`--draft-vocab-size` 必须等于 target 词表大小。
- dev trainer 为单进程实现，尚未接入分布式 FSDP2 训练。

## 测试

```bash
pytest tests/cpu/engine/draft tests/cpu/models/eagle3 tests/cpu/utils/test_arguments_draft_main.py
pytest tests/models/test_eagle3_fused_loss_cuda.py   # 需要 CUDA 与 Triton
```
