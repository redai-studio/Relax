# DeepSeek V4.1 Flash-1017 多模态权重转换

[English](./README.en.md)

两个 128 卡示例都使用带完整视觉塔的 BF16 基座。Vision SFT 用它训练，OpenR1 GRPO 用它训练和 rollout。若只部署官方 1017 作为 GenRM，直接把 judge 的 `model_path` 指向原始混合精度 HF 快照即可。[Vision SFT](../scripts/run-deepseek-v4.1-flash-1017-vision-sft-128xh800.sh) · [OpenR1 GRPO](../scripts/run-deepseek-v4.1-flash-1017-openr1mm-128xh800.sh)

## 从官方快照准备 BF16 训练基座

在 Relax 训练环境的仓库根目录执行。将完整的 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 快照放在 `SOURCE_1017`，输出使用所有训练节点都能访问的新目录。[转换脚本](./convert_to_bf16.py)

```bash
export MODEL_DIR=/path/to/models
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
TOOLS="$PWD/examples/models/deepseek-v4.1/tools"
SOURCE_1017="$MODEL_DIR/DeepSeek-V4.1-Flash-1017"
BASE_1017="$MODEL_DIR/DeepSeek-V4.1-Flash-1017-bf16-vision"
convert=(python "$TOOLS/convert_to_bf16.py" --model-dir "$SOURCE_1017" --save-dir "$BASE_1017")
"${convert[@]}" --check-only
"${convert[@]}"
```

`--check-only` 检查源分片头部和必需资产，估算输出大小。转换默认保留全部 40 层语言模型、冻结视觉塔、aligner、图像标记、图像路由偏置和图像处理器。FP8 稠密权重和 FP4 路由专家权重反量化为 BF16，冻结的 Engram 嵌入表及其 scale 保留原始字节。训练基座移除用于推测解码的 MTP/DSpark。

中断后可用相同参数追加 `--resume`。完成时 `conversion.json` 中的 `complete` 为 `true`。两个训练脚本默认读取上面的 `BASE_1017`，自定义目录时设置 `export HF_CKPT="$BASE_1017"`。

## 将训练后的 DCP 导出为 HF

选择一个训练迭代目录，用 CPU 导出器从 DCP 恢复训练权重，从本次训练使用的 BF16 基座补齐冻结的视觉资产和 Engram 表。请保留该基座，迁移时保留分片修改时间，以便通过训练 checkpoint 的基座校验。[HF 导出脚本](../../../../scripts/tools/convert_checkpoint_to_hf_cpu.py)

```bash
DCP_ITER=/path/to/checkpoints/iter_0000100
HF_EXPORT="$MODEL_DIR/DeepSeek-V4.1-Flash-1017-trained-bf16"
export_hf=(python scripts/tools/convert_checkpoint_to_hf_cpu.py
  --input-dir "$DCP_ITER" --origin-hf-dir "$BASE_1017" --output-dir "$HF_EXPORT"
  --allow-base-fallback vision --allow-base-fallback engram)
"${export_hf[@]}" --dry-run
"${export_hf[@]}"
```

## 将训练结果重新量化为原生 HF 格式（可选）

需要以 1017 原生混合精度部署训练后的模型时，将上一步的 BF16 HF 导出与对应的官方快照一起交给 `convert_to_native.py`。脚本按原始分片布局重新量化有变化的权重块（稠密权重用 FP8，路由专家用 MXFP4），逐字节校验冻结资产，并从官方快照补回未参与训练的 MTP 权重。[原生格式转换脚本](./convert_to_native.py)

在已有 GPU Ray 集群上运行，所有 worker 需能访问这些路径，并能导入工具目录、Relax 和 Megatron Bridge。输出目录必须尚未创建。将 `PROVENANCE` 指向另行保存的 BF16 导出校验记录。该 JSON 需要包含 `model_path`（指向 `HF_EXPORT`）、`hashes_verified`（已校验，为 `true`）、`files_sha256["model.safetensors.index.json"]`、`completed_updates` 和 `verification.weights_sha256`。

```bash
PROVENANCE=/path/to/verified-bf16-provenance.json
python "$TOOLS/convert_to_native.py" \
  --native "$SOURCE_1017" --trained "$HF_EXPORT" --source-provenance "$PROVENANCE" \
  --output "$MODEL_DIR/DeepSeek-V4.1-Flash-1017-trained-native"
```
