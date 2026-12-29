# Qwen3.8 128K MoK NVFP4 SFT

在 Relax 源码根目录启动。脚本从自己的路径解析仓库根目录。Ray 驱动和训练进程都从这份源码导入 `relax`，无需实验备份或第二份 Relax。

## 训练范围

| 项目       | 配置                                                                                                                     |
| ---------- | ------------------------------------------------------------------------------------------------------------------------ |
| 硬件       | 4 节点，每节点 8 卡，SM103。EP8 组内需支持跨卡直接访问                                                                   |
| 输入       | 128K 上下文和单卡 token 上限，GBS 1024，MBS 1，动态装箱，Top10，默认 MTP1                                                |
| 并行       | TP2、PP2（默认 26 + 22）、CP1、DP8、EP8、ETP1、EDP2，逐层全重算                                                          |
| 参数与梯度 | MFSDP 切分参数、梯度和 Adam 状态。BF16 参数分片，BF16 梯度通信，FP32 主梯度                                              |
| 路由专家   | MoK NVFP4，双布局权重，FP8 重算 X、反向 dY、FC2 和 dX 写回                                                               |
| 注意力     | GDN 输入输出和 QSA QKV、输出投影采用 TE 张量级 FP8 HYBRID。核心计算、原生 Indexer 和共享专家为 BF16，Indexer 分数为 FP32 |
| 选择器     | 冻结的原生 DoSA boundary，容量 128，重算复用 int32 ID。保留字节成员掩码及长短文档分流                                    |

使用原生展开头的 GDN，前向与重算走相同的训练计算路径。未开启分组头、长短文档统一计算、直接读取块 ID 和 16 位成员掩码。共享专家在训练中保持启用。

## 依赖与构建

使用本分支 `docker/Dockerfile.cu13` 的 Blackwell 训练环境。镜像按 `common`、`cu13`、`blackwell` 的顺序应用 `docker/patch/latest/megatron.patch`。同版本的历史镜像可能缺少分层重算、投影拆分和 MFSDP 接口。不要在使用中的依赖上重复打补丁。

`relax_build` 阶段会对 Transformer Engine 2.18.0 应用 `docker/patch/transformer_engine/2.18.0-cp-padding-no-host-sync.patch`，其中包含 TP2 的 FP8 投影拆分和 NVFP4 分组 GEMM 的 SM 预留接口。仅构建到 `train` 阶段会缺少这些改动。提交环境和所有训练节点都应使用带补丁的 Blackwell 镜像。

还需要 MoK 二进制扩展、cuDNN Frontend 1.30.0、CUTLASS DSL 4.8.0（历史环境为 4.6.2）、FlashInfer 0.6.18、兼容的 FlashQLA 和 cuBLAS 13.4.3.11。各节点须能访问相同版本的源码、库、模型、数据和输出路径。

构建分组量化行列直接写出适配库。`te_checkout` 指向含 `transformer_engine/common` 的 TE 源码根目录，`cutlass_checkout` 指向对应子模块。验证过的版本为 TE `27486e03cfc1fa41f6932dcecdc47c71c47eac3e` 和 CUTLASS `57e3cfb47a2d9e0d46eb6335c3dc411498efa198`。选择未使用的新目录作为 `QWEN38_ADAPTER_DIR`。

```bash
export QWEN38_ADAPTER_DIR="$new_shared_build_dir"
python relax/backends/megatron/mok_nvfp4/native/build.py \
    --te-source "$te_checkout" --cutlass "$cutlass_checkout" \
    --output "$QWEN38_ADAPTER_DIR"
```

## 启动与检查

[训练脚本](scripts/run-qwen38-flash-next-nvfp4-32xgpu-blackwell.sh) 从当前仓库的 `scripts/models/` 加载模型定义。指定所有节点可访问的绝对路径，`MEGATRON` 下应包含 `megatron/core` 和 `megatron/bridge`。使用镜像内置的 TE 时无需设置 `TE_SOURCE`。如需覆盖，设置为含补丁版 `transformer_engine` 包的目录。

```bash
scripts=examples/models/qwen3.8-flash-next/scripts
script="$scripts/run-qwen38-flash-next-nvfp4-32xgpu-blackwell.sh"
export MEGATRON="$patched_megatron_root"
export MODEL_DIR="$initial_hf_checkpoint"
export DATA_DIR="$sft_messages_dataset"
export SAVE_DIR="$shared_output_root"
export QWEN38_CUBLAS_LIB_DIR="$cublas_library_dir"
export TRAIN_STEPS=30
DRY_RUN=1 bash "$script"
bash "$script" --check
```

默认读取文本数据。图文训练请设置 `QWEN38_SFT_MODALITY=multimodal`，数据集提供 `messages` 和 `images` 字段。脚本跳过无效或超长样本。预览模式输出 Ray 环境和训练命令，`--check` 在本地校验共享路径、适配库、cuBLAS 和运行依赖。两种模式都不会提交作业。

```bash
export RAY_JOBS_ADDRESS="$verified_ray_jobs_address"
bash "$script"
```

默认开启 ClearML，使用 `PROJECT_NAME` 和 `EXP_NAME` 修改项目和实验名，`CLEARML=0` 可关闭。脚本默认等待训练结束，`RAY_NO_WAIT=1` 仅等待提交。默认关闭 profiler，`PROFILE=1 PROFILE_UPDATE=5` 采集第 5 次更新的 rank 0、8、16、24。未指定更新号时采集最后一次更新。

`SAVE_INTERVAL` 默认为 0。设为正数时在 `$SAVE_DIR/$EXP_NAME/checkpoints` 定期保存训练状态，保留最近两个检查点。恢复训练时沿用上述目录和配置，把 `TRAIN_STEPS` 设为目标总步数。希望从 HF 初始权重开始时使用新的 `EXP_NAME`。日志、trace 和逐卡记录保存在每次启动单独的 `run_dir` 中，路径见启动输出。

## MTP 与流水线

- 默认启用一层 MTP，初始模型需含 MTP 权重。PP 前段为 26 层，后段为 22 层及 MTP。设置 `Q38_MTP=0` 可关闭 MTP，此时默认 24 + 24。两种模式都可以用 `Q38_PP0_LAYERS` 指定前段为 24、25、26 或 27 层。
- MTP 的损失系数为 0.1，监督 token 不重复计入输入吞吐。MTP 的 QKV 和输出投影采用 TE FP8 HYBRID，路由专家采用 MoK NVFP4。输入混合的 `e_proj` 和 `h_proj` 默认用 BF16，设置 `Q38_MTP_MIX_FP8=1` 可切换到 FP8。
- 开启 MTP 时，默认 `LCE_BWD_VOCAB_SPLIT_SIZE=62208`，主头和 MTP 头的交叉熵反向按两块处理每卡 124,160 列的词表。较小的分块可降低工作区占用，分块大小必须是 256 的正整数倍。关闭 MTP 时默认使用内核分块。
- `Q38_TE_FP8_CACHE_X=1` 额外保留 TP 收集后的完整 FP8 输入，默认关闭。

## 训练后核验

将 `run_dir` 指向这次启动的运行目录，`--steps` 指本次进程实际完成的更新数。检查覆盖各 rank 的优化器更新、权重预取和复用、调度表重放、FP8 写回范围、FC1 融合及投影反向。默认配置使用以下命令。

```bash
python "$scripts/check_qwen38_nvfp4.py" "$run_dir" --steps "$TRAIN_STEPS" --mtp --pp0-layers 26
```

关闭 MTP 时去掉 `--mtp`，按实际布局传入 `--pp0-layers`。混合投影启用 FP8 时加 `--mtp-mix-fp8`。MTP 运行还应检查 `train/mtp_head_tokens` 大于 0，`train/mtp_objective` 约等于 `0.1 × train/mtp_raw_ce`。

## 接入点

- `relax/models/qwen3_8/precision.py` 仅在 MoK 后端显式请求 `fsdp_nvfp4_compute` 时选择这条路径。`mok/` 负责各模块精度、GDN 对齐、单层 checkpoint 重放和投影统计。
- `relax/backends/megatron/fp8/` 提供共享的 Attention 精度策略、投影拆分和反向梯度拼接量化。Qwen3.8 在模型层指定 TP2 分片形状和 QSA 输出投影的输入复用。
- `relax/backends/megatron/mok_nvfp4/training.py` 负责 MFSDP 训练时的共享专家并发和每次更新的审计。
- `relax/backends/megatron/mok_nvfp4/runtime.py` 负责路由专家前反向。`cudnn_fc1/` 和 `peer_gemm.py` 保留上游许可，分别实现 FC1 融合和远端写回。
- `relax/backends/megatron/mok_nvfp4/fsdp/` 负责完整矩阵归属、双布局传输和权重缓存失效。EP8 采用原生专家顺序，EDP2 收集量化权重并按原生顺序归约梯度。当前 MFSDP 配方未启用 UltraEP。
- 脚本在 `PRECISION_ARGS` 中直接指定初始化、训练与评估钩子，在 `ENV_ARGS` 中指定 Ray 驱动和训练进程的环境。
