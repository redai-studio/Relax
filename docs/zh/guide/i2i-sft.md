# 图像编辑 SFT

图像编辑监督训练使用 Relax 的标准 `train` 入口、Controller、Actor、RayTrainGroup
和 FSDP2。CPU SFT producer 向 TransferQueue 写入样本索引，训练 worker 读取图片；
head 无需挂载模型和原始图片。模型目录、metadata 和图片必须在所有训练 worker 上可见，
checkpoint 输出目录必须跨 worker 共享。

默认使用 SenseNova U1.5 MoT Edit，支持全参和 LoRA 训练。条件图按顺序提供 source 图和可选的 glyph 图。target 图用于监督，不计入条件图数量。默认像素预算为 1024²，图片保持长宽比并对齐到模型的 patch 大小。

原版 Qwen-Image-Edit 支持单张参考图的 DiT LoRA 训练。该适配器不支持 Edit-Plus。

## 数据

`--prompt-data` 指向 JSON 数组。路径相对于 `data_root`，也可以使用绝对路径：

```json
[
  {
    "image": "target/001.png",
    "edit_image": ["source/001.png", "glyph/001.png"],
    "prompt": "替换图片中的文字"
  }
]
```

无 glyph 时仅保留 `edit_image` 的第一项，设置 `CONDITIONING_IMAGES=1`。
`DATASET_SIZE` 必须等于 metadata 实际行数；worker 会检查数据哈希在所有 rank 一致。

## 启动

请使用专用 Ray 集群。`RELAX_SKIP_CLUSTER_CLEANUP=1` 仅跳过提交前的清理，训练进程退出时仍会关闭集群上的所有 Ray Serve 应用。以下 LoRA 示例需要 PyTorch 2.8 或更高版本及配套的 torchvision。

```bash
MODEL_PATH=/shared/models/SenseNova \
DATA_ROOT=/shared/data \
METADATA_PATH=/shared/data/train.json \
DATASET_SIZE=64 \
SAVE_DIR=/shared/runs/i2i-smoke \
MODE=lora CONDITIONING_IMAGES=1 STEPS=5 RAY_NO_WAIT=1 RELAX_SKIP_CLUSTER_CLEANUP=1 \
bash scripts/entrypoint/ray-job.sh scripts/training/diffusion/run-sensenova-i2i-sft-8xgpu.sh
```

使用 glyph 图进行 SenseNova 全参训练时，设置 `MODE=full CONDITIONING_IMAGES=2`。示例使用 BF16 计算、FP32 梯度归约和 FP32 优化器主权重，前 200 步线性预热，之后保持固定学习率。LoRA 的 rank 和 alpha 默认为 32，学习率为 1e-4。全参文字替换的学习率为 1e-6。

使用 Qwen-Image-Edit 时，将 `MODEL_PATH` 指向本地模型目录，保持 `MODE=lora CONDITIONING_IMAGES=1`，并在命令末尾追加 `--model-adapter-path relax.models.qwen_image.edit_sft.QwenImageEditSFTAdapter`。

## 冻结条件缓存

缓存默认关闭（`CONDITION_CACHE_BYTES=0`）。提示词和参考图重复出现时，可设置 `CONDITION_CACHE_BYTES=2147483648`，让每个 rank 在显存中最多缓存 2 GiB 的条件特征。`CONDITION_CACHE_ENTRIES` 限制每个 rank 的缓存条目数，默认为 128。

SenseNova 的视觉和理解模块参数冻结时，可复用前缀的 K/V 和图像位置 ID。Qwen-Image-Edit 复用提示词嵌入和参考图的潜变量。训练噪声和目标图的 VAE 采样结果均不缓存。

任一 FSDP rank 未命中时，所有 rank 重新编码。可用 `condition_cache/hits` 与 `condition_cache/lookups` 的比值查看有效命中率。恢复训练时缓存为空。

## 恢复与约束

设置 `LOAD_DIR` 指向之前的输出目录，`STEPS` 是恢复后要求达到的总步数。
恢复最新已提交的 `i2i_sft/iter_*`，同时加载 optimizer、scheduler、各 rank RNG 和已完成步数。
Controller 用 Actor 恢复的步数重设 producer，因此预取不会改变恢复后的样本顺序。
数据、卡数、batch、LoRA 或 optimizer 配置变化会拒绝精确恢复。

每个 optimizer step 消费一个全局 batch；micro batch 为 1，全局 batch 必须是卡数的整数倍。
每个 epoch 的末尾重复开头样本补齐全局 batch。只支持同步纯 FSDP 数据并行；
文本 packing、文本 PPL/predict、RL rollout/reward 和 TP/PP/CP 不参与此路径。

SenseNova 适配包含原生模型及预处理，不依赖 DiffSynth 运行时。
改编源码的文件头保留上游版权和来源说明，Apache-2.0 许可证见仓库根目录 `LICENSE`。
模型权重与 tokenizer 由用户另行提供，仍遵循各自的许可证。

## 导出

在独立 CPU 进程中导出已提交 checkpoint：

```bash
python examples/diffusion/export_i2i_sft.py \
  --checkpoint /shared/runs/i2i-smoke/i2i_sft/iter_0000005 \
  --output /shared/exports/adapter.safetensors
```

SenseNova LoRA 导出 BF16 权重，参数名相对于 DiT，要求 alpha 等于 rank。导出全参 checkpoint 时，将 `--output` 指向新目录，用于保存 BF16 模型分片和 tokenizer 配置。

导出 Qwen-Image-Edit LoRA 时，将 `--output` 指向新目录，在 Diffusers 中使用 `pipeline.load_lora_weights(directory, weight_name="pytorch_lora_weights.safetensors")` 加载权重。

导出文件不包含优化器状态。继续训练请使用原始 DCP checkpoint。
