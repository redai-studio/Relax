# SenseNova ART 图像编辑 RL

ART 沿用 Relax 中的 SenseNova SFT 模型实现和 FSDP2 Actor。SGLang 负责生成并缓存 ODE 轨迹，Actor 再回放这些轨迹进行训练。

目前只支持单机 8 卡的同步 Colocate 模式，每张卡运行一个 SGLang 副本。训练时全量微调生成分支，理解分支不参与训练，CFG 固定为 1，并关闭思考模式。GRPO 和图像 SFT 仍使用原来的入口。

## 环境与输入

### 镜像

请使用由本分支 `docker/Dockerfile.cu13` 构建的 CUDA 13 镜像，其中的 SGLang **v1.0.0** 已包含 SenseNova ART 支持。如果要自行构建镜像，先取出 Dockerfile 中固定版本的干净 SGLang 源码，一次性打上 `docker/patch/sglang/v1.0.0.patch`，再安装软件包。已经在运行的环境需要重新构建镜像并重启引擎，ART 功能才会生效。

ART 补丁提供 SenseNova 的 ODE 轨迹采集、精确回放条件、FP32 速度缓存、轨迹传输和稠密权重校验，同时保留默认的 RoPE 复用优化和原生注意力分发。SenseNova 专用的 LoRA、TP/SP/分布式 CFG 以及可选的 FA3 适配不在这套配置的支持范围内。原有的通用运行时能力不受影响。

### 奖励服务

可选的 TextPecker 示例还依赖 `openai`、`lpips` 和离线的 AlexNet 权重。权重需放在 `$TORCH_HOME/hub/checkpoints/alexnet-owt-7be5be79.pth`，或 `torch.hub.get_dir()/checkpoints` 下的对应位置。

请另外启动一个兼容 OpenAI 接口的 TextPecker 服务，并提供它的 `/v1` 地址和服务模型名。OCR 由远端服务完成，LPIPS 在训练主机的 CPU 上计算。

### 模型与数据

准备一份所有 worker 都能访问的 SenseNova-U1.5 checkpoint，以及一份 JSONL 格式的 prompt 清单。清单中每行包含以下字段：

- `prompt`：编辑指令。
- `metadata.images`：按顺序排列的条件图路径。
- `metadata.gt_path`：单独的目标图（真值图）路径，不能与任何一张条件图相同。
- `metadata.target_texts`：期望 OCR 识别出的文本。

图片路径请使用 worker 可以访问的绝对路径。

```json
{"prompt":"Replace the sign text with NEW","metadata":{"images":["/data/source.png"],"gt_path":"/data/target.png","target_texts":["NEW"]}}
```

## 启动

模型、prompt 清单、奖励服务和输出目录都需要显式指定。输出目录应使用新目录，不要和代码、输入数据或待恢复的 checkpoint 放在一起。两个缓存预算只是上限，不会预先分配内存，请根据实际分辨率和主机内存大小来设置。

下面的示例使用 1024 像素预算，每轮采样 64 个候选：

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
# 使用空闲且独立的 Ray 集群，并按实际情况配置地址和运行时环境。
export RAY_ADDRESS=ray-head:6379
export RAY_DASHBOARD_ADDRESS=http://ray-head:8265
RAY_NO_WAIT=1 bash scripts/entrypoint/ray-job.sh \
  scripts/training/diffusion/run-sensenova-i2i-art-full-8xgpu.sh
```

这个脚本和 SFT 脚本一样，直接通过 Ray Jobs 提交训练，没有单独的 config、preflight 或 submit 模式。提交前请自行确认输入图片、离线 LPIPS 资源、奖励服务和输出磁盘空间都已就绪，启动器不会再代为检查。算法、轨迹和断点恢复相关的校验仍会在运行时执行。

请使用独立的 Ray 集群，因为训练结束时会关闭集群上的 Serve 应用。如果集群已经准备好，并且希望保留现有 worker，可以在公共入口中设置 `RELAX_SKIP_CLUSTER_CLEANUP=1`。这只是跳过集群清理，并不能保证多个任务安全地共用 Serve 应用。

脚本默认读取 `scripts/training/diffusion/configs/sglang-sensenova-art-8xgpu.yaml`，启动 8 个单卡引擎。需要换用其他配置时，设置 `SGLANG_CONFIG_PATH`。设置 `RAY_NO_WAIT=1` 后，脚本提交完任务就返回；否则会一直跟随任务输出。

其他训练参数可以直接追加在命令末尾，例如开启看板时追加 `--use-clearml --use-metrics-service`，并配合 `--tb-project-name` 和 `--tb-experiment-name`。

### 断点恢复

恢复训练时，把 `LOAD_DIR` 指向上一次的 checkpoint 根目录，换用新的输出目录，并将 `NUM_ROLLOUT` 设为大于已恢复轮次的值。只有两个窗口都训练完成的轮次才能恢复。各 rank 的 RNG、优化器和学习率计数器、模型以及数据游标必须来自同一轮。

保存 checkpoint 时，Actor 先写入本轮的数据游标，再执行 DCP。提交前会一并校验数据游标、训练状态和各 rank 的 RNG，全部通过后才会写入 `COMMITTED`、更新 latest 标记并清理旧的 checkpoint。

ART 要求使用 eager 数据源，且 `max_staleness=0`。流式数据或允许数据滞后的配置会在启动时被拒绝。已经提交的轮次不能改写数据游标：内容相同的重试会沿用原游标，内容冲突的保存会被拒绝。

恢复训练状态之前，运行时会先检查对应的 eager 数据游标。游标缺失、损坏或不一致时，恢复会中止。直接使用 `train.py --load` 也会执行这项检查。新版数据游标还记录了清单内容及顺序、切片、解析方式以及 shuffle 和 seed 配置。数据指纹只在数据源启动时计算一次，之后保存时直接复用。旧版游标没有指纹，加载时会提示数据身份未经校验。清单引用的图片等媒体文件和 tokenizer 资源必须保持不变。

### 评估

留出集评估只请求 ODE 最终生成的图像。SenseNova 和 Qwen-Image 的评估都按数据集和候选固定初始噪声，因此各轮评估使用相同的噪声；实际轮次只用来决定输出目录。训练阶段的噪声仍会随轮次变化。

## 算法与调度限制

- 每个条件组的 K 个候选全部完成打分后，才计算终态协方差。加权后的原始标量奖励直接使用，不做 GRPO 归一化。
- K 必须是偶数。每个 prompt 的候选被平均分到两个互不重叠的窗口，每个窗口 K/2 个。计算全局候选和时间维度的分母时，被 mask 的样本也会计入。
- Actor 每轮执行两次 AdamW 更新，之后只同步一次最新权重。训练不使用 EMA、重新加噪、旧策略前向，也不使用 log-probability 目标。
- 回放时沿用原始的 FP32 timestep、sigma、负 Euler 步长和旧速度，FP16/BF16 状态逐比特保留。奖励计算失败时跳过整轮；更新中途失败时，必须从 checkpoint 恢复。
- 在打过补丁的运行时上，无损 mask 打包、轨迹传输和减少拷贝的优化会自动启用。恢复推理权重之前，所有训练 rank 会先共同确认显存准备就绪。

CPU 测试覆盖了算法计算、流程编排、数据传输以及 DCP/RNG 恢复。GPU 上的端到端效果、显存占用和吞吐，需要在实际部署所用的 checkpoint、运行时镜像和奖励服务上重新验证。
