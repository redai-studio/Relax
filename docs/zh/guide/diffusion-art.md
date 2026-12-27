# SenseNova ART 图像编辑 RL

SenseNova ART 图像编辑强化学习使用 SGLang 生成并缓存 ODE 轨迹，再由 FSDP2 Actor 回放轨迹更新 SenseNova-U1.5 模型。

当前支持**单机 8 卡同步 Colocate** 模式（每张卡运行一个 SGLang 推理副本），对生成分支进行全量微调，理解分支保持冻结，固定 `CFG=1` 并关闭思考模式。图像编辑 SFT 和 GRPO 请继续使用各自原有的训练入口。

## 环境与数据准备

### 运行镜像

使用基于 `docker/Dockerfile.cu13` 构建的 CUDA 13 镜像（构建方式见 [Docker 构建指南](../../../docker/README.md)，内置含 SenseNova ART 支持的 SGLang v1.0.0）。如需在自定义环境中单独构建 SGLang，请在安装前对对应版本的 SGLang 源码应用 `docker/patch/sglang/v1.0.0.patch`。

### 奖励服务（TextPecker 示例）

默认脚本使用 TextPecker 作为奖励服务，需要：

- Python 依赖：`openai`、`lpips`
- 离线 AlexNet 权重：放置于 `$TORCH_HOME/hub/checkpoints/alexnet-owt-7be5be79.pth`（或 `torch.hub.get_dir()/checkpoints` 下的对应路径）
- 独立部署的 OpenAI 兼容 TextPecker 服务：提供其 `/v1` 接口地址与服务模型名

训练时，OCR 识别由远端服务完成，LPIPS 在训练主机的 CPU 上计算。

### 模型与数据集

准备所有 worker 节点均可访问的 SenseNova-U1.5 模型目录，以及一份 JSONL 格式的 prompt 清单。清单中的图片路径请使用 worker 可访问的绝对路径，每行包含以下字段：

- `prompt`：图像编辑指令。
- `metadata.images`：按顺序排列的条件图路径列表。
- `metadata.gt_path`：目标真值图路径，不能与 `metadata.images` 中的任意图片重复。
- `metadata.target_texts`：期望 OCR 识别出的目标文本列表。

示例：

```json
{"prompt":"Replace the sign text with NEW","metadata":{"images":["/data/source.png"],"gt_path":"/data/target.png","target_texts":["NEW"]}}
```

## 启动训练

建议使用空闲且独立的 Ray 集群（训练结束时会关闭该集群上的 Ray Serve 应用）。模型目录、数据集、奖励服务地址以及输出目录均需通过环境变量显式指定；`ARTIFACT_ROOT` 和 `SAVE_DIR` 请使用新目录，不要与代码、输入数据或待恢复的 checkpoint 目录混用。

以下示例使用 1024 像素预算，每轮采样 8 条 prompt、每条 8 个候选（共 64 个候选）：

```bash
export MODEL_PATH=/models/SenseNova-U1.5
export PROMPT_SET=/data/train.jsonl
export REWARD_ENDPOINT=http://reward-host:8848/v1
export REWARD_MODEL_NAME=TextPecker
export ARTIFACT_ROOT=/runs/art-example/artifacts
export SAVE_DIR=/runs/art-example/checkpoints
export N_PROMPTS=8 N_SAMPLES=8 RESOLUTION=1024 STEPS=20
export NUM_ROLLOUT=100 SAVE_INTERVAL=50
export ART_TRAIN_STEP_INDICES='[0,10,19]'
export ART_MAX_CACHE_BYTES=34359738368 ART_MAX_REPLAY_BYTES=68719476736

# 配置目标 Ray 集群地址
export RAY_ADDRESS=ray-head:6379
export RAY_DASHBOARD_ADDRESS=http://ray-head:8265

RAY_NO_WAIT=1 bash scripts/entrypoint/ray-job.sh \
  scripts/training/diffusion/run-sensenova-i2i-art-full-8xgpu.sh
```

常用配置说明：

- **采样规模**：8 卡训练要求每条 prompt 的候选数 `N_SAMPLES` 为大于等于 2 的偶数，且 `N_PROMPTS * N_SAMPLES` 能被 16 整除。
- **缓存上限**：`ART_MAX_CACHE_BYTES` 和 `ART_MAX_REPLAY_BYTES` 仅作为内存上限使用，不会预先分配，请结合图像分辨率和主机内存大小调整。
- **推理配置**：默认使用 `scripts/training/diffusion/configs/sglang-sensenova-art-8xgpu.yaml` 启动 8 个单卡引擎，可通过 `SGLANG_CONFIG_PATH` 替换为自定义配置。
- **提交与清理**：设置 `RAY_NO_WAIT=1` 在提交任务后立即返回，不设置则持续输出日志。若集群已提前就绪且不希望入口脚本清理已有 worker，可设置 `RELAX_SKIP_CLUSTER_CLEANUP=1`（该选项仅跳过提交前清理，不代表支持多任务共享 Serve 应用）。
- **追加训练参数**：其余训练参数可直接追加在命令末尾，例如接入监控看板时追加 `--use-clearml --use-metrics-service --tb-project-name <project> --tb-experiment-name <exp>`。

提交前请确认输入图片、离线 AlexNet 权重、奖励服务连通性以及输出目录磁盘空间均已准备就绪。

## 断点续训与评估

### 断点续训

从已有 checkpoint 恢复训练时：

1. 将 `LOAD_DIR` 指向上一次保存的 checkpoint 根目录。
2. 为 `ARTIFACT_ROOT` 和 `SAVE_DIR` 指定新的输出目录。
3. 将 `NUM_ROLLOUT` 设为大于已恢复轮次的总轮数。

仅支持从完整保存的 checkpoint 恢复；恢复时会一并加载模型权重、优化器与学习率状态、随机数状态以及数据进度。续训期间请保持 prompt 清单、引用的图片文件及 tokenizer 不变，否则会在校验阶段中止。

### 留出集评估

留出集评估只请求 ODE 最终生成的图像，并按数据集和候选样本固定初始噪声，确保不同轮次的评估结果可直接对比；训练阶段的采样噪声仍会随轮次变化。

## 使用限制

- **数据源**：仅支持 eager 数据源且要求 `max_staleness=0`，不支持流式数据源或允许数据滞后的异步模式。
- **异常处理**：奖励打分失败时会跳过当前轮次；训练更新中途失败时，请从最近一次完整保存的 checkpoint 恢复。
- **暂不支持的特性**：当前配置不支持 SenseNova LoRA、TP/SP/分布式 CFG 以及可选 FA3 适配。
