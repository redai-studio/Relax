# DeepSeek V4.1 Flash 多模态权重转换（1017 和 1214）

[English](./README.en.md)

**Relax 已支持 DeepSeek-V4.1-Flash-1214。** 1214 与 1017 的权重转换流程、训练启动方式以及 SFT 和 OpenR1 GRPO 训练配置均一致。

下文以 1017 为例。使用 1214 时，将模型目录名中的 `1017` 替换为 `1214`，启动训练前设置 `export HF_CKPT="$MODEL_DIR/DeepSeek-V4.1-Flash-1214-bf16-vision"`。两个启动脚本的文件名仍保留 `1017`。切换版本时，请使用新的 `EXP_NAME` 或 `SAVE_DIR`，避免从旧版本的 checkpoint 续训。

两个版本的视觉头（包括视觉编码器 ViT 和对齐层 aligner）在 Relax 中默认冻结，目前不支持训练视觉头。

两个 128 卡示例均在 Hopper / CUDA 13 上使用完整的多模态模型进行 BF16 训练，OpenR1 GRPO 的 rollout 也使用 BF16。若单独部署官方 1017 作为 GenRM，可将 judge 的 `model_path` 指向原始混合精度 HF 快照。[Hopper 镜像](../../../../docker/README.md) · [SFT](../scripts/run-deepseek-v4.1-flash-1017-sft-128xh800.sh) · [OpenR1 GRPO](../scripts/run-deepseek-v4.1-flash-1017-openr1mm-128xh800.sh)

SFT 的 `PROMPT_DATA` 和可选的 `VAL_DATA` 指向多模态 JSONL，使用 `messages` 和 `images` 字段，工具定义放在可选的 `tools` 中。OpenR1 原始数据先转换为含 `prompt`、`image`、`label` 的 Parquet，再拆成互不重叠的训练集和验证集，分别传给 `PROMPT_DATA` 和 `EVAL_DATA`。[OpenSearch-VL 数据准备](../../../opensearch_vl/data-preparation.md) · [OpenR1 格式转换](../../../../scripts/tools/process_openr1.py)

## 从官方快照准备 BF16 训练基座

在 Relax 训练环境的仓库根目录执行。将完整的 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 快照放在 `SOURCE_1017`，输出使用所有训练节点都能访问的新目录。[转换脚本](./convert_to_bf16.py)

```bash
export MODEL_DIR=/path/to/models
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
TOOLS="$PWD/examples/models/deepseek-v41/tools"
SOURCE_1017="$MODEL_DIR/DeepSeek-V4.1-Flash-1017"
BASE_1017="$MODEL_DIR/DeepSeek-V4.1-Flash-1017-bf16-vision"
convert=(python "$TOOLS/convert_to_bf16.py" --model-dir "$SOURCE_1017" --save-dir "$BASE_1017")
"${convert[@]}" --check-only
"${convert[@]}"
```

`--check-only` 检查源分片头部和必需资产，估算输出大小。转换默认保留全部 40 层语言模型、冻结视觉塔、aligner、图像标记、图像路由偏置和图像处理器。FP8 稠密权重和 FP4 路由专家权重反量化为 BF16，冻结的 Engram 嵌入表及其 scale 保留原始字节。

完整多模态转换会将官方快照中配置了 `dspark_target_layer_ids` 的 MTP 权重单独转换到输出目录的 `dspark/` 下。主模型的权重索引不包含 MTP。启用 DSpark 时，支持子目录发现的 SGLang 可直接从主模型目录加载草稿模型。纯文本和减层转换跳过草稿模型。

中断后可用相同参数追加 `--resume`。完成时 `conversion.json` 中的 `complete` 为 `true`。两个训练脚本默认读取上面的 `BASE_1017`，自定义目录时设置 `export HF_CKPT="$BASE_1017"`。

## 在 128 卡 Ray 集群上启动

在 head 节点的仓库根目录执行对应的命令，沿用上面的 `MODEL_DIR`。SFT 默认读取 `DATA_DIR/train.jsonl`，如存在 `val.jsonl` 则启用验证。续训已有 SFT 实验时，将 `EXP_NAME` 设为原 checkpoint 目录名。

OpenR1 GRPO 默认采用 Low Thinking、2,048 个提示词 token、6,144 个回答 token 和 CP2。[判分函数](../rewards/openr1mm.py) 只比较 `</think>` 后唯一一对非空 `<answer>...</answer>` 中的答案。默认每 50 步保存一次训练状态到 `${SAVE_DIR}/${EXP_NAME}/checkpoints/`，保留最近两份。

新实验默认训练 MoE Router 权重。续训曾冻结 Router 的 SFT 或 GRPO checkpoint 时，在启动命令末尾追加 `--freeze-params-name-list '\.mlp\.router\.weight$'`，保持可训练参数和优化器状态与原实验一致。1017 和 1214 均适用。

两个脚本都使用固定的实验目录。保持 `SAVE_DIR` 和 `EXP_NAME` 不变即可从已有的训练 checkpoint 续训。开始新实验时，请更换其中一个值。每次启动会为 ClearML 任务名和日志文件名加上时间戳，日志保存在 `${SAVE_DIR}/${EXP_NAME}/logs/submit-<时间戳>.log`。

默认提交后会跟随日志，直到任务结束。若需提交后立即返回，设置 `RAY_NO_WAIT=1`。此时日志文件只记录提交过程。恢复阻塞模式时请取消设置或将其置空，`0` 也是非空值。

```bash
SCRIPTS=examples/models/deepseek-v41/scripts
DATA_DIR=/path/to/sft-jsonl SAVE_DIR=/path/to/sft-runs \
  bash scripts/entrypoint/ray-job.sh "$SCRIPTS/run-deepseek-v4.1-flash-1017-sft-128xh800.sh"

DATA_DIR=/path/to/openr1 SAVE_DIR=/path/to/rl-runs \
  PROMPT_DATA=/path/to/openr1/train.parquet EVAL_DATA=/path/to/openr1/eval.parquet \
  bash scripts/entrypoint/ray-job.sh "$SCRIPTS/run-deepseek-v4.1-flash-1017-openr1mm-128xh800.sh"
```

## 将全参训练的 DCP 导出为 BF16 HF

选择一个训练迭代目录，用 CPU 导出器从 DCP 恢复训练权重，从本次训练使用的 BF16 基座补齐冻结的视觉资产和 Engram 表。请保留该基座，迁移时保留分片修改时间，以便通过训练 checkpoint 的基座校验。[HF 导出脚本](../../../../scripts/tools/convert_checkpoint_to_hf_cpu.py)

全参导出保留 DCP 中训练张量的精度。部分归一化权重和 Engram 投影可能为 FP32。`--dry-run` 输出的 `dtype_changes` 会列出与 BF16 基座有差异的张量。

```bash
DCP_ITER=/path/to/checkpoints/iter_0000100
HF_EXPORT="$MODEL_DIR/DeepSeek-V4.1-Flash-1017-trained-bf16"
export_hf=(python scripts/tools/convert_checkpoint_to_hf_cpu.py
  --input-dir "$DCP_ITER" --origin-hf-dir "$BASE_1017" --output-dir "$HF_EXPORT"
  --allow-base-fallback vision --allow-base-fallback engram)
"${export_hf[@]}" --dry-run
"${export_hf[@]}"
```

## 将 LoRA-only DCP 合并为完整 BF16 HF

对使用 `--save-lora-only` 保存的 1017 权重，将 `--adapter-dir` 指向训练迭代目录，`--base-hf-dir` 指向训练时使用的 BF16 基座。命令会合并注意力和 MoE 中实际训练的 LoRA 增量，并保留视觉塔、Engram 和图像处理文件。输出可直接作为完整 HF 模型加载。[LoRA 合并工具](../../../../scripts/tools/merge_lora_adapter_to_hf.py)

```bash
LORA_ITER=/path/to/lora-checkpoints/iter_0000100
HF_EXPORT="$MODEL_DIR/DeepSeek-V4.1-Flash-1017-lora-merged-bf16"
merge=(python scripts/tools/merge_lora_adapter_to_hf.py
  --base-hf-dir "$BASE_1017" --adapter-dir "$LORA_ITER"
  --output-dir "$HF_EXPORT")
"${merge[@]}" --dry-run
"${merge[@]}"
```

## 将训练结果重新量化为原生 HF 格式（可选）

需要以 1017 原生混合精度部署训练后的模型时，将上一步的 BF16 HF 导出与对应的官方快照一起交给 `convert_to_native.py`。脚本按原始分片布局重新量化有变化的权重块（稠密权重用 FP8，路由专家用 MXFP4），逐字节校验冻结资产，并从官方快照补回未参与训练的 MTP 权重。[原生格式转换脚本](./convert_to_native.py)

将训练后的 BF16 权重直接量化回原生混合精度格式，可能会损失训练收益。

在已有 GPU Ray 集群上运行，所有 worker 需能访问这些路径，并能导入工具目录、Relax 和 Megatron Bridge。输出目录必须尚未创建。将 `PROVENANCE` 指向另行保存的 BF16 导出校验记录。该 JSON 需要包含 `model_path`（指向 `HF_EXPORT`）、`hashes_verified`（已校验，为 `true`）、`files_sha256["model.safetensors.index.json"]`、`completed_updates` 和 `verification.weights_sha256`。

```bash
PROVENANCE=/path/to/verified-bf16-provenance.json
python "$TOOLS/convert_to_native.py" \
  --native "$SOURCE_1017" --trained "$HF_EXPORT" --source-provenance "$PROVENANCE" \
  --output "$MODEL_DIR/DeepSeek-V4.1-Flash-1017-trained-native"
```
