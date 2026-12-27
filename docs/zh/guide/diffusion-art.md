# SenseNova ART 图像编辑 RL

ART 复用 Relax 的 SenseNova SFT 模型实现和 FSDP2 actor，由 SGLang 生成带缓存的 ODE 轨迹。当前支持的配置是同步 colocate：单机 8 卡、每卡一个 SGLang 副本、生成分支全量微调、CFG=1、关闭思考。这不是对理解分支做全模型微调。GRPO 和图像 SFT 保持原有入口。

## 环境与输入

使用由本分支 `docker/Dockerfile.cu13` 构建的 CUDA 13 镜像。该 CUDA 镜像使用带 SenseNova ART 支持的 SGLang **v1.0.0**。如需单独构建镜像，请在安装软件包之前，将 `docker/patch/sglang/v1.0.0.patch` 一次性应用到 Dockerfile 固定的干净 SGLang 版本。重建镜像并重启已有引擎，以载入 ART 支持。

ART 新增能力包括 SenseNova ODE 采集、精确回放条件、FP32 缓存速度、传输和稠密权重校验。它保留默认 RoPE 复用优化和原生注意力分发。SenseNova 专属 LoRA、TP/SP/分布式 CFG 以及可选 FA3 适配不在本配置范围内；已有的通用运行时能力保持不变。

可选的 TextPecker 示例还需要 `openai`、`lpips`，以及位于 `$TORCH_HOME/hub/checkpoints/alexnet-owt-7be5be79.pth`（或等价的 `torch.hub.get_dir()/checkpoints`）的离线 AlexNet 权重。请单独启动兼容 OpenAI 的 TextPecker 服务，并提供其 `/v1` 端点和 served model 名称。OCR 在远端执行；LPIPS 在训练主机 CPU 上运行。

请提供每个 worker 都能访问的 SenseNova-U1.5 checkpoint，以及一份 JSONL prompt manifest。每一行包含 `prompt`，以及 `metadata.images`（有序条件图路径）、`metadata.gt_path`（单独的真值图）和 `metadata.target_texts`（显式 OCR 目标）。请使用 worker 可见的绝对路径。真值图不能是条件图之一。

```json
{"prompt":"Replace the sign text with NEW","metadata":{"images":["/data/source.png"],"gt_path":"/data/target.png","target_texts":["NEW"]}}
```

## 启动

请显式设置模型、prompt、服务和输出路径。输出目录应新建，并与代码、输入和恢复目录分开。缓存预算是上限，不是预分配；请按实际分辨率和主机内存设置。下面是 1024 像素预算、每次采集 64 个候选的示例：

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
# 使用空闲且隔离的 Ray 集群，并配置其地址和运行时。
export RAY_ADDRESS=ray-head:6379
export RAY_DASHBOARD_ADDRESS=http://ray-head:8265
RAY_NO_WAIT=1 bash scripts/entrypoint/ray-job.sh \
  scripts/training/diffusion/run-sensenova-i2i-art-full-8xgpu.sh
```

该脚本与 SFT 脚本一样，直接通过 Ray Jobs 提交；不再提供独立的 config/preflight/submit 模式。提交前请检查输入图片、离线 LPIPS 资源、奖励服务可用性和输出磁盘余量；这些检查不再由自定义启动器执行。算法、轨迹和恢复校验仍在运行时执行。请使用隔离集群：训练退出会关闭其 Serve 应用。若进入已经准备好的集群并希望保留现有 worker，公共入口支持 `RELAX_SKIP_CLUSTER_CLEANUP=1`；这并不能让共享 Serve 应用变得安全。

脚本默认使用 `scripts/training/diffusion/configs/sglang-sensenova-art-8xgpu.yaml` 启动 8 个单卡引擎；可通过 `SGLANG_CONFIG_PATH` 指定其他配置。设置 `RAY_NO_WAIT=1` 可非阻塞提交，否则脚本会跟随该作业。额外训练参数会继续转发，例如 `--use-clearml --use-metrics-service`，以及 `--tb-project-name` 和 `--tb-experiment-name`。恢复训练时，将 `LOAD_DIR` 设为上一份 checkpoint 根目录，选择新的输出目录，并把 `NUM_ROLLOUT` 设为大于已恢复游标的值。只有完整完成的双窗口采集可以恢复。各 rank 的 RNG、optimizer/LR 计数器、模型和数据游标必须属于同一次采集。保存时，actor 会先落盘同一次采集的数据游标，再执行 DCP；提交门禁会同时校验该游标、训练状态和各 rank RNG。只有通过后才会推进 `COMMITTED`、latest 标记和 checkpoint 保留。ART 要求 eager 数据和 `max_staleness=0`；不支持的流式或过期采集会在启动时被拒绝。已提交采集的游标不可变：匹配的重试会复用原游标，冲突保存会被拒绝。运行时会在恢复训练状态前校验匹配的 eager 数据游标；缺失、损坏或不一致的游标会中止恢复，通用 `train.py --load` 入口也会执行该校验。新的数据游标还会绑定有序 manifest 内容、切片、解析以及 shuffle/seed 配置。指纹只在数据源启动时计算一次，并在保存时复用；没有指纹的旧游标会提示身份未经验证。引用的媒体和 tokenizer 资源必须保持不变。留出评估使用只返回图像的终态 ODE 请求。其显式评估身份会为 SenseNova 和 Qwen-Image 按数据集和候选固定各轮初始噪声；实际轮次仍用于选择输出目录。训练噪声继续随轮次变化。

## 算法与调度边界

- 每个完整的 K 候选条件组都会先完成打分，再计算终态协方差。原始加权标量奖励不会做 GRPO 归一化。
- K 必须为偶数。两个互不重叠的窗口各自包含每个 prompt 的 K/2 个候选；全局候选/时间分母包含被 mask 的行。
- actor 执行两次 AdamW 更新，并只发布一次 live policy。不使用 EMA、重新加噪、旧策略前向或 log-probability 目标。
- 回放保留原始 FP32 timestep、sigma、负 Euler 增量和旧速度，同时按原比特保留 FP16/BF16 状态。奖励失败会跳过整次采集。更新部分失败时必须从 checkpoint 恢复。
- 无损 mask 打包、轨迹传输和减少复制会在打过补丁的运行时上自动启用。恢复推理权重之前，所有训练 rank 会先就内存准备达成一致。

CPU 套件覆盖数学、编排、传输和 DCP/RNG 恢复。GPU 端到端质量、显存和吞吐必须针对部署实际使用的确切 checkpoint、运行时镜像和奖励服务重新验证。
