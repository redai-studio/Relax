# SpecForge 数据重生成与采集

SpecForge 示例 Ray Job 可以在分配训练 GPU 前，依次重生成目标模型回复和采集 hidden states。Qwen DFlash 使用目标 tokenizer 的模板；DeepSeek-V4 DSpark 使用目标快照的官方编码器。两个阶段均通过已连接的 Ray 集群管理 SGLang，每个阶段结束时释放其资源。

## 从对话开始

在仓库根目录转换数据，将输入和产物放在各节点可访问的共享目录中。

```bash
python -m examples.specforge.prepare_data \
  --input-format openai-chat --data-path /shared/data/chat.jsonl \
  --output-file /shared/data/chat_prepared.jsonl
```

复制适合目标模型的 `examples/specforge/configs/recipes/*-offline.yaml`，填入模型、draft 配置和输出的绝对路径。在现有的 `specforge_workflow` 下添加以下配置，并将 `data.hidden_states_path` 指向新特征目录。

```yaml
data_preparation:
  source: /shared/data/chat_prepared.jsonl
  target_revision: model-snapshot-v1
  regen:
    server: {tp_size: 1, num_replicas: 1}
    sampling: {temperature: 0.0, max_new_tokens: 512}
```

将 `target_revision` 替换为实际使用的模型版本。保留配方中的 `capture.aux_layer_ids`，按模型和集群容量设置 `capture.tp_size`、`capture.num_replicas`。重生成的 `regen.concurrency` 至少为其副本数；采集的每个副本使用单节点 TP。以下示例使用 8 张训练 GPU，数量须与工作流拓扑一致。

将 `RAY_JOB_ADDRESS` 设为集群的 Ray Jobs HTTP 地址，在仓库根目录提交任务。

```bash
ray job submit --address "$RAY_JOB_ADDRESS" --working-dir . \
  --runtime-env-json '{"env_vars":{"RAY_JOB_STOP_WAIT_TIME_S":"65"}}' \
  -- python3 -m examples.specforge.train --config /shared/config/offline.yaml
```

## 从已有产物开始或恢复

- 已有包含 `text`、`loss_spans` 和 `tokens` 的 JSONL 时，将它设为 `data_preparation.source` 并省略 `regen`。采集会用目标 tokenizer 校验监督区间和 token 数。已有 hidden states 时，省略整个 `data_preparation`，直接设置 `data.hidden_states_path`。
- 重生成结果位于运行目录的 `regen/<输入名>_regen.jsonl`。其中的监督区间只覆盖生成内容。`regen/regen_state/` 保存 SQLite 账本、错误和完成报告；同目录的 `dataset.jsonl` 用于审计。采集后的特征目录包含 `features_manifest.json`，运行目录的 `features.json` 记录样本数和实际长度。
- 中断后保留完整运行目录，使用相同的输入、目标版本和输出目录，设置 `data_preparation.resume: true`；如需重试账本中已记录的错误，设置 `regen.retry_errors: true`。主流程复用已完成的生成事件，并校验已有特征的来源和文件信息。训练 checkpoint 通过 `training.resume_from` 恢复。
