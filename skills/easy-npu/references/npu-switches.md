# 昇腾 910C 环境变量与训练/推理开关对照（GPU vs NPU）

本指南汇总 Relax 从 GPU 迁移至昇腾 910C（Megatron 与 FSDP Turbo 后端）时必须区分、替换或移除的环境变量与 CLI 开关，供脚本转换与离线 dry run 核对使用。具体算子与 CLI 接口随目标镜像版本演进，上机前请按目标镜像复核。

## 1. 设备、通信与内存分配环境变量

| 类别 | GPU 常见写法 | 昇腾 910C 规范写法 | 关键差异与注意事项 |
| --- | --- | --- | --- |
| 可见设备 | `CUDA_VISIBLE_DEVICES` | `ASCEND_RT_VISIBLE_DEVICES` + `RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1` | Ray 托管集群下切勿硬编码卡号覆盖平台分配；Relax CLI 的 `--num-gpus-per-node` / `--rollout-num-gpus-per-engine` **保留原名**，含义为逻辑 die 数，禁止全局替换 `gpu`→`npu` |
| 通信网卡与超时 | `NCCL_SOCKET_IFNAME` / `NCCL_*` | `HCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME`、`TP_SOCKET_IFNAME`、`HCCL_CONNECT_TIMEOUT=1200`（多机可设 `7200`） | 不可硬编码异构集群网卡名；复用 `runtime-env-npu.sh` 的 `setup_910c_env` 自动按 `HOST_IP` 或默认路由探测 |
| 通信端口与加速 | 无对应项 | `HCCL_HOST_SOCKET_PORT_RANGE=63000-63150`、`HCCL_NPU_SOCKET_PORT_RANGE=64000-64150`、`HCCL_OP_EXPANSION_MODE=AIV`、`TORCH_HCCL_ZERO_COPY=1` | 避免与同机其他任务端口冲突；显式传入 `RUNTIME_ENV_JSON` 时优先级高于脚本默认值 |
| 显存分配器 | `PYTORCH_CUDA_ALLOC_CONF` | `PYTORCH_NPU_ALLOC_CONF` | Megatron 910C 入口默认 `expandable_segments:False`（配合 `TMS_HOOK_MODE=preload` 与 `SGLANG_MEMORY_SAVER_CUDA_GRAPH=false`）；FSDP Turbo 常用 `expandable_segments:True` |
| 算子缓存与异步下发 | 无对应项 | `CPU_AFFINITY_CONF=1`、`TASK_QUEUE_ENABLE=1`、`ACLNN_CACHE_LIMIT=100000`、`ASCEND_COREDUMP_SIGNAL=none` | 提升 910C 下发效率并避免 coredump 占满磁盘 |
| 自定义算子库 | 随 wheel 加载 | `ASCEND_CUSTOM_OPP_PATH` + `LD_LIBRARY_PATH`（如 `fla_npu_transformer`） | 依赖镜像内路径，添加 `[[ -d ... ]]` 守卫 |
| Ray Worker 透传 | 依赖 `local.sh` | 通过 `merge_910c_recipe_runtime_env` / `build_910c_runtime_env` 写入 `RUNTIME_ENV_JSON` 与 `RELAX_PROPAGATE_ENV_VARS` | 仅在提交机 `export` 不会生效到远端 Ray actor；注意 `setup_910c_env` 会 `unset http_proxy https_proxy`，使用外部 HTTP Judge/Tool 时需单独核对 |

## 2. Megatron 训练端开关差异

| 能力项 | GPU 常见开关 | 昇腾 910C 处理规则 | 原因与限制 |
| --- | --- | --- | --- |
| MoE Token 分发 | `--moe-token-dispatcher-type flex` + `--moe-flex-dispatcher-backend deepep`（或 `deepepv2`/`hybridep`） | **必须移除**，改用 `--moe-token-dispatcher-type alltoall` | 910C 不支持 CUDA DeepEP；同时检查避免与模型脚本中的 `--moe-token-dispatcher-type` 重复 |
| 权重同步 | `--use-shard-p2p-weight-sync` | **按目标镜像与后端核对**；未适配时移除并回退原生同步 | 910C Shard P2P 依赖已适配的分支与后端（如 FSDP Turbo / NPU Shard P2P 支持），未适配环境会回退到原生同步；离线 dry run 对此输出警告而非硬拦截 |
| 融合算子 | 默认开启 RoPE / Grad Accum 融合 | 显式添加 `--no-rope-fusion`、`--no-gradient-accumulation-fusion` | 910C Megatron 模板通用兜底；训练端 `--attention-backend flash` 与推理端独立 |
| GDN 线性注意力（如 Qwen3.5） | CUDA FLA / Triton 核 | `MINDSPEED_BRIDGE_GDN_BACKEND=ascendc`、`MINDSPEED_BRIDGE_GDN_USE_TORCH_CONV=1`、`GDN_ATTN_BACKEND_TRITON=0` | 镜像内 Megatron 须支持 `mark_keep_in_fp32`，保证 `Float16Module` 下 `A_log` 保持 FP32 |
| 分布式优化器 CPU 卸载 | `--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer` | 保留同组参数（Adam 在 Relax 中默认启用分布式优化器），并核对镜像含 `docker/npu_patch/megatron.patch` | 旧镜像在混合 FP32/BF16 参数卸载时可能触发 `non-leaf Tensor` 或保存分片区间不匹配 |

## 3. SGLang 推理端开关差异

| 能力项 | GPU 常见开关 | 昇腾 910C 处理规则 | 原因与注意事项 |
| --- | --- | --- | --- |
| 设备与 Attention 后端 | 默认 CUDA + `fa3` / `flashinfer` | **必加** `--sglang-device npu`、`--sglang-attention-backend ascend` | 纯 SFT 不引入任何 `--sglang-*` 参数 |
| Radix Cache | 默认开启 | 模板统一加 `--sglang-disable-radix-cache` | 规避当前 NPU 推理缓存兼容与显存碎片问题 |
| Graph 捕获 | `--sglang-cuda-graph-bs ...` | SGLang-Ascend 仍沿用 `cuda-graph` 命名控制 `torch.npu.NPUGraph`；新版区分 prefill/decode 时改用 `--sglang-cuda-graph-bs-decode` | 勿把解码 batch 列表复制到 prefill |
| Attention DP | `--sglang-enable-dp-attention` / `--sglang-enable-dp-lm-head` | 新版移除前者时改用 `--sglang-attn-dp-size <N>`；单路时省略 | 不能从每引擎 die 数自动推断 attention DP |
| GDN / Mamba 状态缓存精度 | 默认按模型配置（常为 FP32） | 部分 910C 镜像需加 `--sglang-mamba-ssm-dtype bfloat16` | 规避 Ascend `chunk_gdn` prefill 报 `chunk_state dtype must match initial_state`；与训练 `A_log` FP32 独立，需提示用户自检数值 |
| 静态显存池与并发 | `--sglang-mem-fraction-static 0.75–0.85` | 共卡推荐 `0.6`（全异步 `0.7`）+ 显式限制 `--sglang-max-running-requests 256`、`--sglang-chunked-prefill-size`、`--sglang-max-prefill-tokens` | 防止 910C 单 die 64 GiB 在高并发采样阶段 OOM |
| 全异步权重同步 | 标准 SGLang 更新接口 | 须核对目标镜像含 `docker/npu_patch/sglang-npu.patch` | 未打补丁镜像在暂停生成后调用 `update_weights_from_distributed` 会返回 HTTP 400 |

## 4. FSDP Turbo 跨后端开关与边界

- **必需开关**：`--train-backend fsdp_turbo`、`--turbo-config <派生 YAML>`、`--colocate`（纯 SFT 也保留 `--colocate`）。
- **能力边界**：不支持 `--fully-async`、`--hybrid`、LoRA、reference KL、`--entropy-coef != 0`、`--dynamic-context-parallel`；Turbo RL 要求本地引擎共卡 GRPO，`data/tensor` 并行为 1，unpacked GRPO 要求 `ulysses_parallel_size=1`（packed GRPO 设置 `relax_performance.use_packing: true` 时支持 `ulysses_parallel_size > 1`）。
- **配置生效位置**：优化器与学习率由 Turbo YAML 的 `optimizer` 生效，CLI 的 `--lr`/`--weight-decay`/`--adam-beta*` 会被忽略。
- **常用环境变量**：`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`、`RELAX_SFT_ROPE_FP32=1`、`RELAX_SFT_ROUTER_FP32=1`、`RAY_memory_usage_threshold=0.97`。
