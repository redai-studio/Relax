# Qwen3.8 128K MoK NVFP4 SFT

在 Relax 源码根目录启动。脚本从自己的路径解析仓库根目录。Ray 驱动和训练进程都从这份源码导入 `relax`，无需实验备份或第二份 Relax。

## 训练范围

| 项目       | 配置                                                                                                                     |
| ---------- | ------------------------------------------------------------------------------------------------------------------------ |
| 硬件       | 4 节点，每节点 8 卡，SM103。EP8 组内需支持跨卡直接访问                                                                   |
| 输入       | 128K 上下文和单卡 token 上限，GBS 1024，MBS 1，动态装箱，Top10，MTP 默认关闭                                             |
| 并行       | TP2、PP2（默认 24 + 24）、CP1、DP8、EP8、ETP1、EDP2，逐层全重算                                                          |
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

`MEGATRON` 为包含 `megatron/core` 和 `megatron/bridge` 的目录。默认使用各节点镜像内的 TE。若需在旧镜像上复现，设置 `TE_SOURCE` 为所有节点共享的、包含已打补丁的 `transformer_engine` 包的绝对目录。该变量只覆盖运行时的 Python 包，构建适配库仍需上文的 TE 和 CUTLASS 源码。若 `--check` 提示缺少 `all_gather_gemm` 或 `sm_margin`，请更新镜像或检查覆盖目录。

```bash
recipe=scripts/training/sft/qwen38_nvfp4
export MEGATRON="$patched_megatron_root"
unset TE_SOURCE
export QWEN38_CUBLAS_LIB_DIR="$cublas_library_dir"
export MODEL_DIR="$initial_hf_checkpoint"
export DATA_DIR="$sft_messages_dataset"
export SAVE_DIR="$shared_output_root"
export TRAIN_STEPS=10 PROFILE=0 CLEARML=0
bash "$recipe/run-32xgpu.sh" --check
```

`--check` 只检查本地依赖、路径和命令。连接已核对的 Ray 集群前，按部署环境设置网络接口。脚本保留已有集群资源，使用独立时间戳目录。

```bash
export RAY_JOBS_ADDRESS="$verified_ray_jobs_address"
export RELAX_SKIP_CLUSTER_CLEANUP=1 RAY_API_SERVER_ADDRESS="$RAY_JOBS_ADDRESS"
export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME="$bootstrap_interface"
bash scripts/entrypoint/ray-job.sh "$recipe/run-32xgpu.sh"
```

默认跑 30 步，开启 ClearML 和 profiler，采集第 4 次更新。使用 `PROFILE=1 PROFILE_UPDATE=5` 采集第 5 次更新的 rank 0、8、16、24。`PROFILE_UPDATE` 从 1 起算。短跑从 HF 权重初始化，不设置定期保存训练 checkpoint。

训练结束后，用实际的 `run_dir` 检查每个 rank 的更新记录。前两次更新重新构建调度表并核对路由，后续重算复用同一微批的调度表。每次重算都会执行 FC2 和加权合并，前向结束后无需为重算单独保留合并输出。检查同时覆盖权重预取、梯度、FP8 写回范围、FC1 融合和投影反向。长跑需要单独验证收敛和恢复。

```bash
python "$recipe/check_run.py" "$run_dir" --steps "$TRAIN_STEPS"
```

## 接入点

- `relax/models/qwen3_8/precision.py` 仅在 MoK 后端显式请求 `fsdp_nvfp4_compute` 时选择这条路径。`mok/` 负责各模块精度、投影梯度融合、GDN 对齐和单层 checkpoint 重放。
- `relax/backends/megatron/mok_nvfp4/runtime.py` 负责路由专家前反向。`cudnn_fc1/` 和 `peer_gemm.py` 保留上游许可，分别实现 FC1 融合和远端写回。
- `relax/backends/megatron/mok_nvfp4/fsdp/` 负责完整矩阵归属、双布局传输和权重缓存失效。EP8 采用原生专家顺序，EDP2 收集量化权重并按原生顺序归约梯度。当前 MFSDP 配方未启用 UltraEP。
- `run-32xgpu.sh` 直接指定初始化、训练和评估 hook。MoK NVFP4 的模块精度由模型配置，旧脚本请移除 `--custom-config-path` 指向的 `policy.yaml` 并使用本脚本中的三个 hook 参数。`environment.json` 固定训练开关，`environment.py` 向 Ray 和训练 actor 传递同一组路径和环境变量。

## 单层 MTP 训练

默认保留 48 层主模型。需要单层 MTP 时，选用含有 MTP 权重的初始模型，使用本分支的 Blackwell Megatron 补丁。嵌套的 HybridStack 需要 `megatron/core/recompute.py` 中的 `_relax_checkpoint_wrapper`。投影拆分和 dX 并发还依赖对应的 TE 适配版本。

在运行上面的环境检查和 Ray 提交命令之前设置以下变量。最后一行是可选的交叉熵反向分块配置。

```bash
export Q38_MTP=1
export Q38_MTP_MIX_FP8=0
export LCE_BWD_VOCAB_SPLIT_SIZE=62208
```

- `Q38_PP0_LAYERS` 指定前段主干层数，可选 24（默认）、25、26 或 27。后段承担剩余主干层和一个额外的 MTP 层（QSA + MoE）。例如，提交前设置 `export Q38_PP0_LAYERS=27`，布局为 `Et*27|t*21mL`。损失系数为 0.1，`--mtp-detach-paths none`。MTP 的监督 token 不重复计入输入吞吐。
- MTP 的 QKV 和输出投影使用 TE FP8 HYBRID，路由专家使用 MoK NVFP4。注意力核心、Indexer、共享专家、输入混合投影及共用词表权重使用 BF16。设置 `Q38_MTP_MIX_FP8=1` 可单独测试输入混合的 `e_proj`、`h_proj` 采用 FP8。
- 主头和 MTP 头共用词表。反向每卡处理 124,160 列，默认每块 3,072 列。设为 62,208 时分两块，每个 8,192 行的 BF16 dLogits 工作区额外使用 924 MiB。dHidden 保留 FP32 累加，归约顺序会变化。取消该环境变量即可使用内核默认分块。
- `Q38_TE_FP8_CACHE_X=1` 用于额外保留 TP 收集后的完整 FP8 X。默认关闭。

训练后，MTP 运行需加 `--mtp` 检查。若还开启了两层输入混合 FP8，另加 `--mtp-mix-fp8`。在训练指标中核对 `train/mtp_head_tokens` 大于 0，以及 `train/mtp_objective` 约等于 `0.1 × train/mtp_raw_ce`。

```bash
python "$recipe/check_run.py" "$run_dir" --steps "$TRAIN_STEPS" --mtp --pp0-layers "${Q38_PP0_LAYERS:-24}"
```
