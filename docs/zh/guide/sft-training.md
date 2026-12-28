# SFT 训练

纯文本持续预训练请参考 [CPT 训练](cpt-training.md)，通过 `--sft-training-mode cpt` 复用本管线。

本指南展示 Relax 中监督微调（SFT）的完整流程，覆盖 [`scripts/training/sft/`](../../../scripts/training/sft/) 下的生成式 SFT、[`examples/seq_cls_sft/`](../../../examples/seq_cls_sft/) 下的原生序列分类 SFT、模型与数据准备、启动命令以及常用调参方法。

开始之前，请先完成[安装](./installation.md)。

## 概述

SFT 通过 `--loss-type sft` 启用。该模式下，Relax 会启动一个 SFT producer，从 `--prompt-data` 读取数据，用模型的 chat template 渲染样本，将 packed 样本写入 TransferQueue，然后由 Megatron Actor 训练。默认的 `--task-type causal_lm` 训练语言模型头；设置 `--eval-interval` 时运行 PPL 评估，并可通过 `--sft-predict-interval` 使用 Rollout 角色周期性做生成式 predict。原生分类使用 `--task-type seq_cls`，将词表输出头替换为分类头，并在不启动 Rollout 的情况下计算分类 loss 和指标。

当前启动脚本使用 `ray job submit`，并且在没有外部 entrypoint 预先准备 Ray 环境时自动 source [`scripts/entrypoint/local.sh`](../../../scripts/entrypoint/local.sh)。

## 脚本

| 脚本 | 数据集 | 模型 | 默认资源 | 说明 |
| --- | --- | --- | --- | --- |
| [`run-qwen3.5-9B-math-8xgpu.sh`](../../../scripts/training/sft/run-qwen3.5-9B-math-8xgpu.sh) | `OpenMathReasoning-mini` | `Qwen3.5-9B` | 8 GPU Actor，加 SFT producer 和 Rollout | 文本 SFT，使用 `problem` -> `generated_solution`，开启 PPL eval 和 predict。 |
| [`run-qwen3-vl-4B-math-8xgpu.sh`](../../../scripts/training/sft/run-qwen3-vl-4B-math-8xgpu.sh) | `OpenMathReasoning-mini` | `Qwen3-VL-4B-Instruct` | 8 GPU Actor，加 SFT producer 和 Rollout | 使用 VL checkpoint 训练纯文本 math 数据。 |
| [`run-qwen3-vl-4B-pokemon-8xgpu.sh`](../../../scripts/training/sft/run-qwen3-vl-4B-pokemon-8xgpu.sh) | `pokemon-gpt4o-captions` | `Qwen3-VL-4B-Instruct` | 8 GPU Actor，加 SFT producer 和 Rollout | 图像多模态 SFT，使用两个 parquet 文件，并开启预取。 |
| [`run-qwen3-vl-4B-pokemon-1xgpu.sh`](../../../scripts/training/sft/run-qwen3-vl-4B-pokemon-1xgpu.sh) | `pokemon-gpt4o-captions` | `Qwen3-VL-4B-Instruct` | 1 GPU Actor，加 SFT producer | 低资源 Pokemon SFT，开启 CPU optimizer offload。 |
| [`run-qwen3.5-35B-A3B-mtp-sft-16xgpu.sh`](../../../scripts/training/sft/run-qwen3.5-35B-A3B-mtp-sft-16xgpu.sh) | `OpenMathReasoning-mini` | `Qwen3.5-35B-A3B` | 16 GPU Actor，加 SFT producer | 进阶 MTP SFT。多个参数已暴露为环境变量。 |
| [`run-qwen3.5-9B-classification-sft-8xgpu.sh`](../../../examples/seq_cls_sft/run-qwen3.5-9B-classification-sft-8xgpu.sh) | SST-2、AG News 或 GoEmotions | `Qwen3.5-9B` | 8 GPU Actor，加 SFT producer | 全参数二分类、多分类或多标签序列分类 SFT。 |
| [`run-qwen3.5-35B-A3B-classification-lora-sft-8xgpu.sh`](../../../examples/seq_cls_sft/run-qwen3.5-35B-A3B-classification-lora-sft-8xgpu.sh) | SST-2、AG News 或 GoEmotions | `Qwen3.5-35B-A3B` | 8 GPU Actor，加 SFT producer | LoRA 序列分类 SFT，默认使用 GoEmotions。 |
| [`run-qwen38-flash-next-fp8-32xgpu.sh`](../../../examples/models/qwen3.8-flash-next/scripts/run-qwen38-flash-next-fp8-32xgpu.sh) | 用户提供的消息、工具与图像数据 | `Qwen3.8-Flash-Next` | 四节点 32 GPU Actor，加 SFT producer | 主干 MoE 使用 MXFP8，PLE、视觉和 MTP 保持可训练；使用已有 Ray 集群。 |

## Megatron 激活卸载与预取（实验性）

在 Megatron 后端 BF16 训练中，可对任意使用标准全重算路径的解码器块（`TransformerBlock`、`HybridStack` 与 `Qwen3VLTransformerBlock`）启用 `--checkpoint-offload-mib`，与 `--custom-megatron-before-train-step-hook-path` 兼容。该特性需要包含本分支 Megatron 补丁的 Relax 镜像。以 Qwen4-35B-A3B 为例，在已启动 Ray 的单机八卡上设置 `MODEL_DIR` 与含 `messages` 字段的 `DATA_PATH`，在仓库根目录运行：

```bash
bash scripts/training/sft/run-qwen4-35B-A3B-vl-lora-sft-8xgpu-activation-offload.sh
```

在 BF16 训练命令中保留 `--recompute-granularity full`，再加 `--checkpoint-offload-mib 65536`。默认值 `0` 保留原有重计算。正值同时启用卸载和预取，并指定每张卡的主机锁页内存预算（MiB）。八卡样例共需 512 GiB 锁页内存。

| 追加到训练命令的参数 | 可卸载的解码器层 |
| --- | --- |
| `--recompute-method uniform --recompute-num-layers 2` | 所有层，每两层一组，末组可以只有一层。样例默认每层一组。 |
| `--recompute-method block --recompute-num-layers 20` | 每个流水线阶段的前 20 层，其余层常驻 GPU。 |

框架按各 rank 实测的锁页内存用量选择能放下的前几组，其余候选组走原有重计算。首次探测或序列变长时，已开始执行的组可能有部分激活留在 GPU。该预算只限制主机锁页内存，无法保证显存峰值。

反向提前一层预取，从常驻层或回退重算层进入最后一个卸载层时也会触发。使用 `MoEAlltoAllTokenDispatcher` 时，小块路由元数据可通过映射的锁页缓冲区绕开拷贝引擎。门控残差混合仍做局部重算，与解码器共享配置的 MTP 堆叠保留常驻计算图。

八卡样例默认使用固定形状的 QSA 池化，可设置 `RELAX_QWEN38_QSA_CPU_LAYOUT=0` 关闭。样例使用 8 个线程并行注册锁页内存。若已设置 `PYTORCH_ALLOC_CONF` 或 `PYTORCH_CUDA_ALLOC_CONF`，则沿用已有配置。

扩大训练规模前，建议用同一批样本对比常驻、全重算和卸载。保持并行方式与优化器更新一致，逐步核对有效 token 数和补齐后的 token 数。检查梯度、参数更新和所有 rank 的峰值分配显存，分开比较首步和稳态步时。即使预取及时完成，打包和搬运仍有开销。请勿与 FP8/FP4、CUDA Graph、FSDP 或其他激活卸载方式叠加。

## MiMo-V2.6-Pro BF16 SFT

该配方训练语言模型全部 70 层的参数，冻结视觉塔和投影层。请使用可信的 BF16 checkpoint，包含分开的 Q、K、V 投影权重、MiMo 模型代码和 tokenizer。训练镜像需提供 DeepEP 和支持路由融合、排列融合与交叉熵算子的 Transformer Engine。

在已有 Ray 集群上，将 `RAY_ADDRESS` 设为 GCS 地址，`RAY_DASHBOARD_ADDRESS` 设为 Jobs HTTP 地址。设 `DRY_RUN=1` 可仅查看训练参数。所有节点都需能访问权重、数据、图片和输出目录。

```bash
bash scripts/training/sft/run-mimo-v2.6-pro-sft-128k-160xgpu.sh \
    "$MODEL_DIR" "$TRAIN_JSONL" "$SAVE_DIR"
```

160 卡配方使用 TP8、PP5、CP4 A2A 和 EP32，五个流水线阶段分别包含 10、14、14、16、16 层。上下文长度为 128K，默认训练 1 个 epoch，监督最后一条 user 消息之后所有可训练的 assistant 消息，包括工具调用。分布式通信和 TransferQueue 的超时时间均为 30 分钟。

每行数据包含 `messages`，按需提供 `images` 和 `tools`。MiMo 的思考内容可放在 `reasoning_content` 中，也可放在正文开头的 `<think>…</think>` 块中，二选一。模板预填空思考块的样本应将 `metadata.chat_template_kwargs.enable_thinking` 设为 `false`。样本显式指定的 `metadata.apply_chat_template_kwargs.enable_thinking` 优先。

训练日志中的 `perf/actor_train_tflops` 是每张卡的估算吞吐量，`perf/mfu/actor_train` 是该值与设备理论峰值的比值。MiMo V2 按每条样本的实际长度分别计算全注意力和滑窗注意力，并按路由器选中的专家数计算 MoE 前馈层。冻结的视觉塔和投影层只计前向计算，不计填充、重计算或并行副本的额外开销。

## Qwen3.8 Flash Next：MoE FP8 与 PLE、视觉、MTP 训练

该配方在 Blackwell 上对主干 routed/shared expert GEMM 使用 MXFP8。`PARAM_STORAGE=bf16`（默认）保留 BF16 模型参数；`PARAM_STORAGE=fp8` 将选中的专家参数保存为 TE MXFP8 tensor。两种模式的主权重和梯度累积均使用 FP32。GDN、QSA、PLE、视觉和 MTP 保留原有计算精度和参数存储。这个边界有实际形状约束：TP4 下 GDN 投影的本地宽度为 4120，不满足 MXFP8 的 32 元素对齐要求。

完整 PLE n-gram 表及其投影均可训练。脚本关闭将表存为 buffer 的 PLE CPU offload，也关闭要求冻结参数的 streamed PLE 路径。视觉 encoder/projector 保持可训练；一层 MTP 使用 0.1 的 loss scaling 和 `--mtp-detach-paths none`。只有 QSA indexer 按 Mixed Stage-1 attention 的要求冻结。

视觉可训练时保持 `RELAX_DISABLE_VISION_BRANCH_SYNC=0`。即使整个批次都是纯文本，也需要最小 dummy vision 前向及零 loss 依赖，让重叠梯度同步收到所有可训练参数的就绪记录。

脚本通过 `--train-env-vars` 在训练 actor 导入 CUDA 模块前设置 `CUDA_MODULE_LOADING=EAGER`，用于规避原生 checkpoint 恢复后首次 SwiGLU 反向出现的内核加载阻塞。该设置仅作用于训练 actor，可能延长其初始化时间；相关机制见 [CUDA 延迟加载说明](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#lazy-loading)。

环境需要包含 Qwen4Exp 模型、HybridEP 以及 MCore 的 TE 模块精度配置接口。脚本使用 TP2/PP4/CP1/EP8/ETP1、sequence parallelism 和 `Et*12|t*14|t*14|t*8mL` 布局。可通过 `QWEN38_PP_LAYOUT` 调整各阶段层数，为 PLE 表与视觉模型预留显存。QSA 长文档分支使用 grouped 后端，attention 细节见 [Qwen3.8 QSA](./qwen38-qsa.md)。

[Relax 镜像的 Megatron 补丁](../../../docker/patch/megatron/20260915-4a4de8657.patch) 支持保存 MXFP8 分组层时 TE 2.18 返回的空 extra state。

使用本配方的分布式 Adam，从 **Megatron 原生 BF16 checkpoint** 初始化 MXFP8 专家参数时，传入 `--load "$NATIVE_DCP" --no-load-optim --load-main-params-from-ckpt`。这样第一次更新前，优化器直接从保存的 BF16 模型张量初始化 FP32 主权重分片。用 `--finetune` 做此转换时也需要同时传入这两个加载开关。完整原生断点续训应恢复优化器状态。从 HF 基座启动时设置 `MODEL_DIR`，省略 `--load-main-params-from-ckpt`。

在目标 Ray 集群的 head 或 worker 节点上，从仓库根目录启动，并确保本地 Ray 自动发现指向该集群。`ray-job.sh` 会调用 `ray list nodes`，仅设置远端 dashboard 地址不足以从任意机器提交。设置路径及已核实的跨节点通信网卡：

```bash
export MODEL_DIR=/models/Qwen3.8-Flash-Next
export DATA_DIR=/datasets/train.jsonl
export SAVE_DIR=/checkpoints/qwen38-sft
export RAY_JOBS_ADDRESS='http://<ray-head>:8265'
export RELAX_HYBRID_EP_COMMIT='<installed-hybridep-commit>'
export GLOO_SOCKET_IFNAME='<verified-cross-node-interface>'

bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-flash-next-fp8-32xgpu.sh
```

`NCCL_SOCKET_IFNAME` 默认沿用指定的 Gloo 网卡，也可单独设置。启动器通过 `ray-job.sh` 提交，跳过集群级清理，默认等待本次作业结束。请使用空闲且没有冲突 Relax Serve 应用的集群；需要另行监控作业时再设 `RAY_NO_WAIT=1`。`DRY_RUN=1` 只输出有效参数和运行环境，不提交作业。

JSONL 使用 `messages`、`tools` 和可选的 `images` 字段；producer 按 checkpoint 的 chat template 渲染并保留 thinking 内容。producer 与训练 rank 都必须能读取图像路径。无效图像样本会报错，超过上下文限制的样本会跳过，因此选择长度时应检查实际接受的样本数。

配方默认值为 `SEQ_LEN=131072`、`GLOBAL_BATCH_SIZE=128`、`IMAGE_MAX_TOKENS=128`、`NUM_STEPS=50` 和 `SAVE_INTERVAL=50`。先用少量有效样本测量首阶段训练峰值，再增加上下文或 batch。FP8 GEMM 不会消除 PLE 表的 BF16 参数、FP32 梯度和 Adam 状态。该模型包含 FP32 主权重及 Adam moments 的完整 native checkpoint 约为 2.6 TB，应为保留的两个 checkpoint 及新一次写入预留空间。加载完整优化器状态时的临时显存可能高于训练峰值，容量验证也应包含恢复过程。

load/save 使用稳定的 `SAVE_DIR/EXP_NAME`。默认实验名包含精度，因此 `PRECISION=bf16` 会使用独立的对照实验目录；显式命名的独立对照也应使用不同实验名。恢复时保持实验、数据快照、batch/上下文、模板和原计划 `NUM_STEPS` 不变：native checkpoint 恢复 optimizer/scheduler/RNG 状态，SFT data boundary 恢复输入游标。每次启动会创建新的 ClearML task 名称。

各节点使用[基于此版本构建的 CUDA 13 Blackwell 镜像](../../../docker/README.md)。镜像的 Megatron 补丁支持 FP32 主权重初始化、参数同步，以及按原始 scale 导入 Qwen3.8 FP8 checkpoint。在任一集群节点提交以下命令，即可启用 FP8 参数存储：

```bash
PARAM_STORAGE=fp8 bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-flash-next-fp8-32xgpu.sh
```

该模式要求 `PRECISION=mxfp8`。脚本自动启用 `--fp8-param-gather` 和 `--reuse-grad-buf-for-mxfp8-param-ag`，并关闭参数聚合与前向计算的重叠。各优化器组更新后完成参数聚合，再清理复用的梯度缓冲区。默认实验名增加 `-fp8params`；显式设置实验名时，也应为不同存储模式使用不同名称。

`MODEL_DIR` 可以指向 BF16 checkpoint，也可以指向专家权重为 E4M3、使用 128×128 `weight_scale_inv` 分块、PLE 分片表使用标量 `weight_scale` 的 Qwen3.8 FP8 checkpoint。对于 FP8 源权重，Bridge 按原始 scale 计算 `float32(weight) * float32(scale)`，在 TP 映射过程中保留 FP32 结果，并在复制到模型所选存储格式之前，将本地分片保存在 CPU，供优化器主权重初始化。scale 缺失、形状错误、非有限值或非正值都会报错。FP8 源权重配合 `PARAM_STORAGE=bf16` 时也使用这条主权重初始化路径，可用于从同一份源权重开始的 BF16 对照实验。

导入器独立识别主干与 MTP 专家的存储布局，兼容 BF16 合并专家与 FP8 逐专家权重；同一 MTP checkpoint 命名空间内混用两种布局时会报错。

例如，设置好上面的数据、checkpoint 输出和集群变量后：

```bash
export MODEL_DIR=/models/Qwen3.8-Flash-Next-FP8
export PARAM_STORAGE=fp8
DRY_RUN=1 bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-flash-next-fp8-32xgpu.sh
```

准备提交时去掉 `DRY_RUN=1`。训练配方仍为 `PRECISION=mxfp8`：TE 为选中的主干专家生成自己的 MXFP8 行向和列向表示，不直接复用源 checkpoint 的 128×128 格式。PLE 和 MTP 的 FP8 源权重会先反量化，再以既有计算精度参与训练；视觉分支保留原精度。反量化得到的是这份 FP8 checkpoint 所表示的数值，无法恢复它在最初量化时丢失的 BF16 信息。

FP8 源权重训练要求使用 Megatron 分布式优化器和 FP32 主权重，暂不支持 optimizer CPU offload 或 Megatron FSDP。纯 BF16 对照（`PRECISION=bf16 PARAM_STORAGE=bf16`）会由脚本关闭 precision-aware optimizer，使 MCore 实际读取捕获的初始值。不支持的优化器配置会在导入权重前被拒绝。

PLE 加载器预分配本 rank 的 CPU 表，逐片填充。该模型约 512 亿元素的表，仅 FP32 捕获结果在 TP2 下每 rank 约需 102.4 GB 主机内存（TP4 下约为 51.2 GB），此外还有其他权重和加载缓冲区。Native 恢复会加载优化器状态，并从主权重重新生成两种 MXFP8 布局，无需重复 HF 导入。该导入器针对上述源权重布局；保存的 native 训练 checkpoint 不是物理 FP8 推理导出文件。

MXFP8 同时保留行向和列向 FP8 缓冲区及 scale。当前 MCore 参数聚合路径还会使用与梯度存储复用的临时 BF16 缓冲区，因此不能按“每参数总共 1 字节”估算显存，也不能将其理解为全程 FP8 通信。FP32 主权重和 Adam 状态仍需保留。

不要将该精度策略与 TE operation fusion 或另一份 TE precision configuration file 同时使用。FP8 参数存储目前要求各专家分别保存权重，并使用同步参数聚合；模型适配层会检查这些约束。

## YAML 数据配比与分数据集 loss

Megatron 生成式 SFT/CPT 可将 `--prompt-data` 指向 YAML 配比文件。各数据源使用相同的 `--input-key`、`--label-key` 等样本字段配置，例如：

```yaml
datasets:
  general:
    path: /data/general.jsonl
    weight: 0.7
  code:
    path: /data/code.parquet
    weight: 0.3
```

YAML 混合数据自动启用按源训练指标，不需要额外参数。每个 optimizer step 上报：

- `train/dataset/general/loss`：该源的监督 token NLL 总和除以有效监督 token 数。
- `train/dataset/general/tokens`：当前 step 实际参与主语言模型监督的有效 token 数，全卡汇总，非累计值。
- `train/dataset/general/samples`：进入该 step 的实际样本数，包含零监督 token 的样本，排除对齐用 dummy microbatch。
- `train/dataset/general/token_fraction`、`sample_fraction`：过滤后，该源占当前 step 实际 token 数和样本数的比例。

其他源同理。数据集名称采用 URL 百分号编码，例如 `code/python` 对应 `code%2Fpython`。统计先跨 microbatch、DP 和 CP 累加，再按源计算 loss；当某源整步没有监督 token 时，只上报 counts，省略未定义的 loss。分源 loss 仅为增量监控指标：统计复用普通、chunked 或 fused head 已计算并 detach 的 token loss，不参与反向传播、参数更新或后续训练决策；原有整体 `train/loss` 保留其配置的归一化方式，因此不一定等于分源 token loss 的加权平均。

配比按完整逻辑 epoch 的样本配额生效，不保证逐 step 的固定比例；过滤和跳过样本也会影响实际训练配比，可结合各源 `samples`、`tokens` 观察。这些指标针对主语言模型训练 loss，不包含 MTP 辅助 loss，不改变已有 eval 指标；FSDP、序列分类、DPO/RM 和自定义 dataset 不在此分源统计范围内。续训时应保持 YAML 和数据快照不变。

开启 `--use-clearml --use-metrics-service` 后，ClearML SDK 的 title 统一为 `train`：整体 loss 的 series 为 `loss`，分数据集 loss 的 series 为 `loss/<name>`，有效监督 token 数的 series 为 `tokens/<name>`，显示当前 step 的数量；该源没有有效监督 token 时也会上报 `0`。在任务列表的 Scalars 对比视图中展开 `train`，每个 series 对应一张独立图，图名包含数据集名称，与原有训练图并列。分源样本数及占比仍保留在原始训练指标中，不额外生成 ClearML 图表；CPT 复用同一映射。历史任务已写入的旧标题不会自动改名，新任务使用此布局。

### 单份混合数据按 metadata 分组

Megatron 生成式 SFT/CPT 也可从每条样本的 metadata 读取分组标签，无需将不同 domain 拆成 YAML source。例如一份 JSONL 中可混放：

```json
{"messages": [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "回答"}], "metadata": {"domain": "math", "channel": "think"}}
```

保留 `--metadata-key metadata`，通过 `--custom-config-path metrics.yaml` 传入 YAML 配置文件，在文件中增加以下配置，保证 producer 和所有训练 rank 使用同一份任务配置：

```yaml
sft_metric_groups:
  fields: [domain, channel]
```

按 metadata 分组需要使用内置流式数据集。省略 `sft_metric_groups` 即关闭。列表中的字段各自分组，不自动生成 domain × channel 的交叉组合；只看 domain 时配置 `fields: [domain]`。字段值须为非空字符串；缺失或 null 的标签不进入对应分组，但样本仍照常训练。这里是样本级标签，`channel=think` 不会切出样本内部的 reasoning token。

顶层字段、嵌套字段、数字 ID 映射或派生标签可以通过可选 extractor 提取，无需改写数据：

```yaml
sft_metric_groups:
  extractor: my_project.metrics.extract_groups
```

该函数接收原始 row，返回 `dict[str, str]`；`{}` 表示该样本没有标签。函数仅在训练 producer 初始化时加载一次，不会对 eval 行调用。如果同时提供 `fields`，则从 extractor 的结果中选择这些键；不提供 extractor 时，`fields` 从配置的 metadata 对象中取值。不再使用环境变量开关。

原始指标为 `train/group/domain/math/loss`、`tokens` 和 `samples`；ClearML 仍统一放在 `train` 下，series 为 `loss/domain/math`、`tokens/domain/math`，channel 同理。loss 为该组有效监督 token 的 NLL 总和除以 token 数，tokens 为当前 optimizer step 的全卡汇总值，非累计值。进程内已见过的组在缺席的后续 step 上报 tokens=0，省略未定义的 loss；恢复任务后从再次遇到的标签重建此集合。

metadata 分组与 YAML source 统计可同时使用，只复用 detach 后的主语言模型 token loss，不改变数据采样、总 loss、梯度、MTP 或 eval 指标。每步在静态 DP+CP 组仅交换新增指标键，以保证不同 microbatch 和不同 rank 出现不同标签时也能正确归集。已有训练不设置此配置时保持原统计路径。独立 eval 数据和训练集中的 held-out eval 行均跳过分组提取及校验。

## 数据准备

SFT 脚本默认使用 `DATA_DIR=${SCRIPT_DIR}/data`，除非显式覆盖 `DATA_DIR`。对于可复用训练任务，建议把数据放在持久化存储中，并显式设置 `DATA_DIR`。

```bash
cd /root/Relax
export DATA_DIR=/root
mkdir -p "${DATA_DIR}/sft/data"
```

### Math: OpenMathReasoning-mini

math 脚本期望以下文件：

```text
${DATA_DIR}/sft/data/OpenMathReasoning-mini/data/cot-00000-of-00001.parquet
```

从 [unsloth/OpenMathReasoning-mini](https://huggingface.co/datasets/unsloth/OpenMathReasoning-mini) 下载：

```bash
hf download --repo-type dataset unsloth/OpenMathReasoning-mini \
  data/cot-00000-of-00001.parquet \
  --local-dir "${DATA_DIR}/sft/data/OpenMathReasoning-mini"
```

当前 math 脚本配置为：

```bash
--prompt-data "${DATA_DIR}/sft/data/OpenMathReasoning-mini/data/cot-00000-of-00001.parquet"
--input-key problem
--label-key generated_solution
```

设置 `--label-key` 后，每行数据必须在 `problem` 字段中提供 prompt 字符串，并在 `generated_solution` 字段中提供目标回复。Relax 会用 `problem` 构造 user message，并把 `generated_solution` 追加为 assistant message。

最小行结构：

```json
{
  "problem": "Find the value of x.",
  "generated_solution": "We solve the equation step by step..."
}
```

### Pokemon: pokemon-gpt4o-captions

Pokemon 脚本期望以下文件：

```text
${DATA_DIR}/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_en.parquet
${DATA_DIR}/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_zh.parquet
```

从 [llamafactory/pokemon-gpt4o-captions](https://huggingface.co/datasets/llamafactory/pokemon-gpt4o-captions) 下载：

```bash
hf download --repo-type dataset llamafactory/pokemon-gpt4o-captions \
  pokemon_gpt4o_en.parquet pokemon_gpt4o_zh.parquet \
  --local-dir "${DATA_DIR}/sft/data/pokemon-gpt4o-captions"
```

当前 Pokemon 脚本会从两个文件构造 list 形式的 `PROMPT_DATA`：

```bash
TRAIN_FILES=(
    "'${DATA_DIR}/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_en.parquet'"
    "'${DATA_DIR}/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_zh.parquet'"
)
PROMPT_DATA="[$(IFS=,; echo "${TRAIN_FILES[*]}")]"
```

然后配置：

```bash
--prompt-data "${PROMPT_DATA}"
--input-key conversations
--multimodal-keys '{"image":"images"}'
--conversation-key-map '{"from":"role","value":"content","human":"user","gpt":"assistant"}'
```

由于没有设置 `--label-key`，`conversations` 必须是一列完整的消息列表。`--conversation-key-map` 会把 ShareGPT 风格的消息字段和值改写为 SFT 期望的 OpenAI 风格 `{role, content}`。`--multimodal-keys` 告诉 Relax 从每行的 `images` 字段加载图片路径。文本中每个图片条目都应该有对应的 `<image>` 占位符。

最小行结构：

```json
{
  "conversations": [
    {"from": "human", "value": "Identify the object of this image.<image>"},
    {"from": "gpt", "value": "A round, pink Pokemon with a gentle expression."}
  ],
  "images": ["/path/to/pokemon.png"]
}
```

### 验证数据文件

启动前运行下面的检查，提前发现缺文件或列名不匹配：

```bash
python - <<'PY'
from pathlib import Path
import pyarrow.parquet as pq

checks = {
    "math": (
        Path("/root/sft/data/OpenMathReasoning-mini/data/cot-00000-of-00001.parquet"),
        {"problem", "generated_solution"},
    ),
    "pokemon_en": (
        Path("/root/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_en.parquet"),
        {"conversations", "images"},
    ),
    "pokemon_zh": (
        Path("/root/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_zh.parquet"),
        {"conversations", "images"},
    ),
}

for name, (path, required) in checks.items():
    if not path.exists():
        print(f"{name}: missing {path}")
        continue
    names = set(pq.ParquetFile(path).schema_arrow.names)
    missing = required - names
    print(f"{name}: rows={pq.ParquetFile(path).metadata.num_rows}, missing={sorted(missing)}")
PY
```

如果你使用的不是 `/root` 作为 `DATA_DIR`，请同步修改检查脚本中的路径。

## 模型准备

将模型权重下载到持久化存储。math 和 Pokemon 脚本从 `MODEL_DIR` 读取模型路径，而不是从 `EXP_DIR` 读取，因此这几份脚本建议显式设置 `MODEL_DIR`。

```bash
# Math 脚本：run-qwen3.5-9B-math-8xgpu.sh
hf download Qwen/Qwen3.5-9B --local-dir /root/Qwen3.5-9B

# Pokemon 脚本：run-qwen3-vl-4B-pokemon-*.sh
hf download Qwen/Qwen3-VL-4B-Instruct --local-dir /root/Qwen3-VL-4B-Instruct
```

对于 MTP 脚本，默认约定是 `EXP_DIR=/root`，然后 `MODEL_DIR=${EXP_DIR}`、`DATA_DIR=${EXP_DIR}`，除非你单独覆盖它们。

## 序列分类 SFT

序列分类 SFT 训练原生的 `K`-logit 分类头，而不是生成标签文本。示例支持三种任务形式：

| 任务 | 输入标签 | 输出与 loss |
| --- | --- | --- |
| 单标签二分类 | 整数 `0` 或 `1` | 2 logits，使用 CrossEntropy |
| 单标签多分类 | `[0, K)` 范围内的整数 | `K` logits，使用 CrossEntropy |
| 多标签分类 | 类别索引列表，例如 `[0, 2, 5]` | `K` logits，使用 BCEWithLogits |

分类阈值只用于把多标签概率转换成离散的 eval 或推理结果，不参与训练或 eval loss 的计算。

### 1. 配置路径

从 Relax 仓库根目录运行以下命令。脚本期望 Qwen3.5 模型目录直接位于 `MODEL_DIR` 下，并将准备好的数据写入 `${DATA_DIR}/sft/seq_cls`。

```bash
export DATA_DIR=/path/to/relax-workspace
export EXP_DIR=/path/to/relax-workspace/exp
export MODEL_DIR=/path/to/relax-workspace/models
```

9B 脚本使用 `${MODEL_DIR}/Qwen3.5-9B` 下的原始 Hugging Face 模型；35B-A3B LoRA 脚本使用 `${MODEL_DIR}/Qwen3.5-35B-A3B`。

### 2. 准备数据集

数据准备工具会将固定 revision 的 SST-2、AG News 和 GoEmotions simplified 转换成训练脚本使用的 JSONL 格式：

```bash
python examples/seq_cls_sft/tools/prepare_classification_sft_data.py \
  --dataset all \
  --subset full \
  --global-batch-size 64 \
  --output-dir "${DATA_DIR}/sft/seq_cls"
```

使用 `--dataset sst2`、`--dataset ag_news` 或 `--dataset go_emotions` 可以只准备一个任务。启动脚本默认读取 `full` 子集；`DATA_SUBSET=smoke` 和 `DATA_SUBSET=extended` 会选择同一工具生成的较小确定性子集。

自定义单标签数据的 `label` 是整数：

```json
{"messages": [{"role": "user", "content": "This movie is excellent."}], "label": 1}
```

自定义多标签数据的 `label` 是类别索引列表：

```json
{"messages": [{"role": "user", "content": "I feel relieved and excited."}], "label": [4, 17]}
```

设置 `TRAIN_DATA` 和 `EVAL_DATA` 可使用自定义 JSONL 文件。自定义标签空间时，还需设置 `NUM_LABELS`，并将 `PROBLEM_TYPE` 设为 `single_label_classification` 或 `multi_label_classification`。

### 3. 启动训练

Qwen3.5-9B 全参数脚本默认使用 SST-2。通过 `CLASSIFICATION_DATASET` 可切换到 AG News 或 GoEmotions：

```bash
bash examples/seq_cls_sft/run-qwen3.5-9B-classification-sft-8xgpu.sh

CLASSIFICATION_DATASET=ag_news \
  bash examples/seq_cls_sft/run-qwen3.5-9B-classification-sft-8xgpu.sh

CLASSIFICATION_DATASET=go_emotions \
  bash examples/seq_cls_sft/run-qwen3.5-9B-classification-sft-8xgpu.sh
```

Qwen3.5-35B-A3B LoRA 脚本默认使用 GoEmotions：

```bash
bash examples/seq_cls_sft/run-qwen3.5-35B-A3B-classification-lora-sft-8xgpu.sh
```

两个脚本均启用 dynamic batching，使用 8 张训练 GPU，默认训练 10 个 epoch，并每 100 step 保存一次 Megatron native checkpoint。单标签 eval 输出 loss 和 accuracy；多标签 eval 输出 loss、micro precision、micro recall、micro F1 和 subset accuracy。

::: warning 当前范围
序列分类 SFT 当前只支持纯文本同步 SFT，不支持 fully async、hybrid、SFT 生成式 predict、MTP、SFT chunked logits 或在线 `--save-hf`。部署前需要离线导出 native checkpoint。提供的 SGLang adapter 仅支持 tensor parallel，不支持 pipeline parallel。
:::

::: tip 完整导出与部署流程
完整的环境变量覆盖、Megatron 到 Hugging Face 离线导出、SGLang 启动以及单标签和多标签请求示例，请参阅 [`examples/seq_cls_sft` README](../../../examples/seq_cls_sft/README.md)。
:::

## 配置详解

启动脚本按参数块组织。调参时可以直接修改选中的脚本；如果脚本已经暴露了环境变量，也可以通过环境变量覆盖。

### 路径与 checkpoint

对于 math 和 Pokemon 脚本：

```bash
export MODEL_DIR=/root
export DATA_DIR=/root
```

`CKPT_ARGS` 参数块设置：

| 参数 | 作用 |
| --- | --- |
| `--hf-checkpoint` | HF checkpoint，用于 tokenizer、config，以及开启 predict 时初始化 SGLang。 |
| `--ref-load` | 初始参考 checkpoint 路径。 |
| `--load` | 训练加载路径。若这是已有 Megatron checkpoint，则从它恢复训练；否则 bridge 模式从 HF 权重开始。 |
| `--megatron-to-hf-mode bridge` | 使用 Megatron Bridge 完成 HF <-> Megatron 权重转换。 |
| `--save` | Megatron checkpoint 输出目录。 |
| `--save-interval` | 每 N 个训练 step 保存一次。 |
| `--num-epoch` | 数据集 epoch 数。Relax 会根据数据集大小和 global batch size 推导实际训练步数。 |

新训练时，可以保持当前脚本里 `--load` 和 `--save` 指向同一个实验目录。断点续训时，保持同一个 `--save`，并确保目录中存在有效 checkpoint 和 `latest_checkpointed_iteration.txt`。

### MTP 参数

MTP SFT 脚本开启 `--mtp-num-layers ${MTP_NUM_LAYERS:-1}`、`--enable-mtp-training` 和 `--mtp-loss-scaling-factor ${MTP_LOSS_SCALING_FACTOR:-0.2}`。只有模型和 checkpoint 确实包含对应 MTP 层时才调大 `MTP_NUM_LAYERS`；`MTP_LOSS_SCALING_FACTOR` 是辅助 loss 权重，建议从 `0.2` 起调。

联合训练、MTP-only 两阶段训练及 Pokémon 实测结果见 [MTP 训练](./mtp-rl-training.md)。

### SFT 数据参数

SFT 必需参数：

```bash
--loss-type sft
--prompt-data "${PROMPT_DATA}"
--use-dynamic-batch-size
--max-tokens-per-gpu <tokens>
```

SFT 必须使用动态 batching。缺少 `--use-dynamic-batch-size` 时，参数校验会失败。如果没有设置 `--balance-data`，SFT 校验会自动开启它，以保持 SFT producer 和 Megatron 数据路径一致。

数据行格式二选一：

| 格式 | 参数 | 适用场景 |
| --- | --- | --- |
| Prompt 加 label | `--input-key problem --label-key generated_solution` | prompt 和监督答案分别在两列的文本数据。 |
| 完整 messages | `--input-key conversations`，且不设置 `--label-key` | 已包含 user 和 assistant 轮次的对话或多模态数据。ShareGPT 风格字段需加 `--conversation-key-map`。 |

SFT 不需要额外添加 `--apply-chat-template`。SFT 数据集会在内部使用 tokenizer chat template 渲染样本，并从渲染结果构造 assistant loss mask。

### Chat Template 兼容补丁

#### 分发与作用域

渲染 SFT 样本前，Relax 会从显式 `chat_template` override 或 `tokenizer.chat_template` 中确定 effective template，再执行静态的模型专用 patch 注册表。全局 `--apply-chat-template-kwargs` 会与 `sample.metadata["apply_chat_template_kwargs"]` 合并，样本级配置优先。tokenize 的 `render_with_loss_mask` 路径和多模态使用的 `render_to_text` 路径共用同一份结果。

patch 按样本、按调用生效，绝不会修改 `tokenizer.chat_template`。如果没有 patcher 识别 effective template，dispatcher 会严格 no-op：原模板和用户显式提供的 kwargs 均原样透传。模型识别依据是模板内容，而不是 checkpoint 名称。

通用 dispatcher 实现在 [`chat_template_patch.py`](../../../relax/engine/sft/dataset/chat_template_patch.py)，模型专用行为则放在独立模块中，例如 [`qwen_chat_template_patch.py`](../../../relax/engine/sft/dataset/qwen_chat_template_patch.py)。

::: tip 作用域
这些 patch 只影响 SFT 样本渲染，不会修改 Rollout、Agentic Session、SGLang 或其他推理侧的 chat template 行为。
:::

#### Qwen 历史 Thinking

部分 Qwen 模板只保留最后一个普通 user query 之后的 assistant reasoning。在多轮工具数据中，这可能删除更早的监督 assistant 中的 `<think>...</think>`，但仍留下它的 tool call。Relax 会识别 Qwen3.5 的精确旧 history gate，并在当前渲染调用中回填兼容的 `preserve_thinking` gate；已经包含原生 gate 的模板保持不变。

`preserve_thinking` 支持三种状态：

| 配置 | 行为 |
| --- | --- |
| 未配置或 `null` | 默认的按样本自动模式。最后一个普通 user 之前存在 `learn=true` 且文本含 `</think>` 的 assistant 时，Relax 将其设为 `true`；否则保持 Qwen 原生行为。 |
| `true` | 在整个样本渲染中强制保留历史 thinking。哪些渲染 token 计算 loss 仍由 `learn` 控制。 |
| `false` | 关闭自动保留，使用 Qwen 原生的历史 reasoning 压缩。answer、tool call 等非 reasoning 内容仍会正常渲染。 |

完整 messages 格式的 SFT 数据如果没有显式提供 `learn`，assistant message 默认 `learn=true`。如果一个 user message 的完整字符串内容被 `<tool_response>...</tool_response>` 包裹，它不会被视为新的普通 user 边界。自动模式只要被一个可学习的历史 assistant 触发，保留策略就会作用于整个渲染；`learn=false` 的 message 可以保留为上下文，但仍不计算 loss。

由于样本级 kwargs 优先，样本中的 `preserve_thinking: null` 会覆盖全局 `false`，使该样本重新进入自动模式。

请使用 JSON 布尔值，不要使用字符串：

```bash
# 强制保留
--apply-chat-template-kwargs '{"preserve_thinking": true}'

# 关闭自动保留
--apply-chat-template-kwargs '{"preserve_thinking": false}'

# 显式恢复按样本自动模式
--apply-chat-template-kwargs '{"preserve_thinking": null}'
```

::: warning `false` 不会关闭所有 Thinking
`preserve_thinking=false` 只会恢复 Qwen 对最后一个普通 user 之前 assistant 轮次的原生压缩。当前 tool episode 中的 assistant 仍遵循 Qwen 原生模板，可能包含空的 `<think>\n\n</think>` 外壳。这个配置与推理侧的 `enable_thinking` 无关。

历史 reasoning 被压缩后，这些 reasoning token 不会出现在渲染后的训练序列中，因此无法计算 loss；关联的 answer 或 tool call 仍可正常训练。
:::

除了 JSON 布尔值和 `null` 之外的值（例如 `"false"`）会触发 `ValueError`。如果疑似 Qwen 的模板包含重复、冲突或无法识别的 history gate，Relax 会触发 `RuntimeError`，而不是猜测如何 patch。可以通过 SFT 日志中的 `source=qwen_history_thinking (patched|native)` 和最终 `preserve_thinking` 值确认实际分支。

较新的 Qwen3.8 模板用原生 `{% generation %}` 标签标记 assistant 轮次。SFT 渲染时 Relax 会去掉这些标签，token 和 loss mask 与早期 Qwen3.8 模板一致。

### 评估与 predict

**SFT 的生成式评分（包括异步 judge）必须设置 `--sft-predict-interval N`，并配置 `--custom-rm-path` 或 `--rm-type`。** 异步设置只控制评分的执行方式，不会单独触发评测；`--eval-interval` 只控制参考答案的 loss/PPL 评估，不调用 reward 函数。

PPL 评估由以下参数控制：

```bash
--eval-size 0.01
--eval-interval 10
```

`--eval-size` 会使用 `--seed` 对 `--prompt-data` 的行做一次随机切分，固定 eval 子集，并将其从每个 shuffle 后的训练 epoch 中移除。小于 1 的值表示比例；大于等于 1 的值表示绝对样本数。这是 row-level 切分；同一图片的多语言 caption 等关联行不会自动分组。也可以使用 `--eval-prompt-data name path` 提供独立评估集，但 SFT 模式下不要使用 `--eval-config`。

生成式 predict 由以下参数控制：

```bash
--sft-predict-interval 10
--eval-temperature 0.0
--eval-max-response-len 10240
```

设置 `--sft-predict-interval` 后，Relax 会自动拉起 Rollout 角色，并把预测结果写到：

```text
<save>/predict/predictions_step_<train_step>.jsonl
```

math 推理任务通常需要更长的 `--eval-max-response-len`；caption 或图像描述任务可以设短一些。

没有配置 reward 时，predict 仍只保存原有的 `prompt`、`reference`、`completion` 三个字段。要为生成答案评分，在现有 SFT 启动参数中配置以下选项，并确保已设置 `--save`，以及 `--eval-size` 或 `--eval-prompt-data` 二选一的评测数据来源：

```bash
--sft-predict-interval 10
--custom-rm-path your_module.reward_func
--eval-reward-key score
```

也可以用 `--rm-type` 指定内置评分函数。Reward 会收到包含生成回答、token ID、参考答案 `label` 和来源 metadata 的 `Sample`，以及 `evaluation=True`。SFT 训练仍优化监督学习 loss；这些 reward 只用于评测指标。无需 eval YAML 或额外的 metadata 标记。目前 SFT 评分支持每题一个答案（`--n-samples-per-eval-prompt 1`）；自定义 group reward 收到的是每个 prompt 对应的单样本组。

异步 judge 默认对符合条件的 scorer 开启。自定义函数通过以下声明接入；同步 `def` 仍可使用独立的 reward worker 池：

```python
def reward_func(args, sample, **kwargs):
    assert kwargs["evaluation"]
    return {"score": score_answer(sample.response, sample.label)}


reward_func.supports_async_eval = True
```

该声明要求 scorer 只依赖传入的 `Sample` 和独立 CPU / judge 资源，返回真实分数，不依赖实时 policy 引擎或训练时会被 offload 的 GenRM 服务。内置 `remote_rm` 自动符合异步条件；未声明的其他 scorer 仍同步执行。传入 `--disable-eval-async-judge` 可强制同步评分。

权重同步和答案生成仍会阻塞 SFT predict 周期，只有符合条件的评分在后台执行并与后续训练重叠；正常退出前会等待所有评分完成，并传播失败。评分指标记录为 `eval/sft_predict`，step 使用本次评测对应的已完成训练步数，同时保存到 `<save>/rollout_result/eval/<train_step>.jsonl`。设置 `--save-debug-rollout-data` 时也会保存已有的 eval debug dump。`--eval-interval` 继续控制独立的 loss/PPL 评估。

### 并行与资源

脚本中的 `PERF_ARGS` 和 `--resource` 需要与集群 GPU 数一致。

Math 8 GPU 脚本：

```bash
--tensor-model-parallel-size 4
--pipeline-model-parallel-size 2
--context-parallel-size 1
--resource '{"sft": [1, 0], "actor": [1, 8], "rollout": [1, 8]}'
```

Pokemon 8 GPU 脚本：

```bash
--tensor-model-parallel-size 2
--pipeline-model-parallel-size 1
--context-parallel-size 1
--num-data-storage-units 8
--resource '{"sft": [1, 0], "actor": [1, 8], "rollout": [1, 8]}'
```

Pokemon 1 GPU 脚本：

```bash
--tensor-model-parallel-size 1
--pipeline-model-parallel-size 1
--optimizer-cpu-offload
--overlap-cpu-optimizer-d2h-h2d
--use-precision-aware-optimizer
--resource '{"sft": [1, 0], "actor": [1, 1], "rollout": [1, 1]}'
```

`"sft": [1, 0]` 表示 SFT producer 是 CPU-only。Actor 使用训练 GPU。开启周期性 predict 时，Rollout 也需要 GPU 资源。

### SFT 分片 Producer

`RELAX_SFT_TQ_SHARDS` 是 SFT async prepack 的实验性吞吐调优开关，用于把每个全局 SFT batch 拆到多个 TransferQueue 分区。推荐在 Ray 运行时环境中配置：

```yaml
# configs/env.yaml
env_vars:
  RELAX_SFT_TQ_SHARDS: "2"
```

在训练参数中配置在途 step 预算：

```bash
--sft-max-in-flight-steps 4
```

Megatron SFT 自动开启 per-rank fetch。至少允许两个在途 step 时，NCCL、THD、PP=1、CP=1、VPP 关闭且未启用动态 CP 或 routing/indexer replay 的配置自动使用 async prepack；图片数据优先使用图片预取，其他不满足条件的配置使用普通预取。单步预算保持同步。`--sft-max-in-flight-steps 4` 只是预算示例；该环境变量仅在自动选中 async prepack 时生效。

使用 `N` 个 shard 时，`--global-batch-size` 和每个 DP rank 的本地 batch（`global_batch_size / data_parallel_size`）都必须能被 `N` 整除。例如 global batch size 为 32、DP size 为 8 时，本地 batch 为 4，因此可以设置 2 或 4 个 shard，不能设置 3 个。

满足 remote 路径条件时，`N` 个 shard 会为 train batch 启动 `N` 个 Ray producer actor。Eval 可以同时开启：train shard 由远端 producer 生产，coordinator 负责渲染 eval split 或 eval prompt data，并在 eval interval 推送原有的 `sft_eval_<step>_n<N>_<i>` 分区。部分配置（包括序列分类、自定义数据集（`--custom-dataset-class` / `--custom-dataset-class-path`）和允许跳过样本的过滤策略）会使用单个本地 producer，但仍然写入 `N` 个分区。因此，`RELAX_SFT_TQ_SHARDS=2` 并不一定表示有两个 producer actor。可以通过下面的日志确认 remote 路径是否真正启用：

```text
SFT remote shard producer enabled: ... shards=2 ...
```

使用 `--eval-size` 时，每个远端 train producer 都会应用同一份基于 `--seed` 的 holdout split，保证 train 和 eval 行不重叠。直接启动 Python 时也可以使用 `export RELAX_SFT_TQ_SHARDS=2`。通过 Ray Job 启动时，将它写入 `configs/env.yaml` 可以确保 producer 和 consumer 收到相同的值。分区命名、fallback 条件和 worker 分配方式见 [TransferQueue 分片 Producer](./configuration.md#transferqueue-分片-producer)。

## 启动

### 单机

直接运行脚本即可。脚本会 source `local.sh`、启动本地 Ray head node，并提交 Ray job：

```bash
cd /root/Relax
export MODEL_DIR=/root
export DATA_DIR=/root

bash scripts/training/sft/run-qwen3.5-9B-math-8xgpu.sh
bash scripts/training/sft/run-qwen3-vl-4B-pokemon-8xgpu.sh
```

运行 1 GPU Pokemon 脚本：

```bash
cd /root/Relax
export MODEL_DIR=/root
export DATA_DIR=/root
export CUDA_VISIBLE_DEVICES=0
export NUM_GPUS=1

bash scripts/training/sft/run-qwen3-vl-4B-pokemon-1xgpu.sh
```

### 已有 Ray 集群

如果 Ray 集群已经启动，使用 [`scripts/entrypoint/ray-job.sh`](../../../scripts/entrypoint/ray-job.sh)。它会准备运行环境，不会停止 Ray，然后委托给训练脚本：

```bash
cd /root/Relax
export MODEL_DIR=/root
export DATA_DIR=/root
export RAY_ADDRESS=http://127.0.0.1:8265

bash scripts/entrypoint/ray-job.sh scripts/training/sft/run-qwen3-vl-4B-pokemon-8xgpu.sh
```

### 多机

使用 [`scripts/entrypoint/spmd-multinode.sh`](../../../scripts/entrypoint/spmd-multinode.sh)。必需环境变量为 `MASTER_ADDR`、`POD_NAME`、`HOST_IP`、`WORLD_SIZE`；`NUM_GPUS` 默认每节点 8 张。

```bash
cd /root/Relax
export MODEL_DIR=/root
export DATA_DIR=/root
export WORLD_SIZE=2
export NUM_GPUS=8

bash scripts/entrypoint/spmd-multinode.sh \
  scripts/training/sft/run-qwen3.5-35B-A3B-mtp-sft-16xgpu.sh
```

## 调参流程

建议按下面顺序调参，让每次改动都有明确目标。

### 1. 先让显存放得下

如果训练阶段 OOM：

| 参数 | 调整方向 | 作用 |
| --- | --- | --- |
| `--max-tokens-per-gpu` | 调小 | 降低动态 micro-batch 的 token 容量。这是 SFT 首选显存参数。 |
| `--global-batch-size` | 调小 | 降低每次 optimizer update 的样本数，但会改变优化动态。 |
| `--recompute-num-layers` | 调大 | 用更多计算换 activation 显存。 |
| `--optimizer-cpu-offload` | 开启 | 节省 GPU 显存，适合 1 GPU 或显存紧张的 VL 训练。 |
| `--sft-oversize-strategy skip` | 谨慎开启 | 丢弃超过 `max_tokens_per_gpu * context_parallel_size` 的样本。 |

使用 context parallelism 时，容量为 `--max-tokens-per-gpu * --context-parallel-size`。只有模型和 Megatron 配置支持时才建议增加 CP。

### 2. 提升吞吐

如果 GPU 在等 SFT 数据：

| 参数 | 调整方向 | 作用 |
| --- | --- | --- |
| `--sft-prefetch-buffer-size` | 从 256 往上调 | 缓存更多已渲染样本。 |
| `--sft-prefetch-num-workers` | 调大 | 提高图片解码和多模态 I/O 并行度。 |
| `--sft-prefetch-chunk-size` | 调大 | 一次派发更多预取样本，但会增加内存压力。 |
| per-rank fetch | Megatron SFT 自动开启 | 让 TP/PP rank 直接从 TransferQueue 拉数据，需配足 `--num-data-storage-units`。 |
| `--max-staleness` | I/O 重时调大 | 允许 producer 提前生产。Pokemon 8 GPU 脚本使用 `--max-staleness 4`。 |
| `RELAX_SFT_TQ_SHARDS` | 从 2 开始 | 并行化满足条件的 async-prepack producer。仅当数据准备是瓶颈且 batch 满足整除约束时再增加。 |

纯文本 math 任务通常更受序列长度和模型并行影响；Pokemon 任务更容易被图片读取和 processor 工作拖慢。

### 3. 保持效果稳定

先使用脚本默认值，再一次只改一个优化参数：

| 参数 | Math 默认值 | Pokemon 8 GPU 默认值 | 说明 |
| --- | --- | --- | --- |
| `--lr` | `1e-5` | `1e-5` | eval loss 快速上升或从强 checkpoint 恢复时可调低。 |
| `--lr-decay-style` | `cosine` | `cosine` | 1 GPU Pokemon 脚本使用 `constant` 和 `3e-5`，更激进。 |
| `--weight-decay` | `0.1` | `0.1` | 没有系统 sweep 时建议保持不变。 |
| `--clip-grad` | `1.0` | `1.0` | 只有梯度尖峰明显时再调低。 |
| `--num-epoch` | `10` | `10` | smoke test 可调小；想调大必须配合 eval 监控。 |

### 4. 控制评估成本

| 参数 | 调整方向 | 作用 |
| --- | --- | --- |
| `--eval-size` | 调小 | 减少 holdout 数据和 PPL eval 成本。 |
| `--eval-interval` | 调大 | 减少评估轮次。 |
| `--sft-predict-interval` | 调大或关闭 | 减少 SGLang predict 开销。 |
| `--eval-max-response-len` | 调小 | 限制 predict 生成成本。 |

快速 bring-up 时，可以先注释掉 `PREDICT_ARGS`，并使用较小 `--eval-size`。训练循环稳定后再恢复 predict。

## 故障排除

### `--loss-type sft requires --use-dynamic-batch-size`

SFT 会拒绝静态 micro-batch。添加 `--use-dynamic-batch-size`，并设置 `--max-tokens-per-gpu`。

### `Under --loss-type sft with --eval-interval set...`

`--eval-interval` 需要且只能有一个 eval 来源：`--eval-size` 或 `--eval-prompt-data name path`。不要同时设置两者。

### `SFT row missing prompt key`

`--input-key` 和数据列名不匹配。math 使用 `problem`；Pokemon 使用 `conversations`。

### `--label-key is not set ... expects ... messages list`

你传入的是字符串 prompt，但没有设置 `--label-key`。要么为 prompt-plus-label 数据添加 `--label-key`，要么把行数据转换成完整 message list。

### 多模态占位符不匹配

图像 SFT 中，`--multimodal-keys '{"image":"images"}'` 引用的每张图片都必须在 conversation content 中有对应 `<image>` 占位符。图片数量多于或少于占位符都会导致数据处理错误。

### Predict 没有写文件

检查是否设置了 `--sft-predict-interval`、`--save`，并且至少存在一个 eval 来源。预测文件会写到 `<save>/predict/`。

## 扩展 Chat Template 补丁

如需兼容其他模型族，请新增独立的纯函数 patcher。不要把模型专用知识堆回 [`chat_template.py`](../../../relax/engine/sft/dataset/chat_template.py)；新模块应与现有的 [`qwen_chat_template_patch.py`](../../../relax/engine/sft/dataset/qwen_chat_template_patch.py) 放在同一目录。

### Patcher 约定

使用 [`chat_template_patch.py`](../../../relax/engine/sft/dataset/chat_template_patch.py) 中的 `TemplatePatcher` 签名：

下面的私有函数名 `_matches_exact_foo_template` 和 `_patch_exact_foo_template` 只是占位示例。请在新模块中自行实现对应模型的识别逻辑和精确替换逻辑。

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Mapping
from typing import Any

from relax.engine.sft.dataset.chat_template_patch import TemplatePatchResult
from relax.engine.sft.dataset.sample import CanonicalSample


def try_patch_foo_chat_template(
    sample: CanonicalSample,
    template: str | None,
    kwargs: Mapping[str, Any],
) -> TemplatePatchResult | None:
    if not isinstance(template, str):
        return None

    # 匹配精确且属于该模型的 legacy 或 native 模板片段。
    if not _matches_exact_foo_template(template):
        return None

    resolved_kwargs = dict(kwargs)
    patched_template = _patch_exact_foo_template(template)
    return TemplatePatchResult(
        template=patched_template,
        kwargs=resolved_kwargs,
        patch_name="foo_history_compatibility",
        changed=patched_template != template,
    )
```

请遵循以下规则：

1. 所有无关模板必须返回 `None`。使用足够窄且稳定的模板特征，不要依赖模型路径或 tokenizer 类名。
2. 同时识别需要 patch 的 legacy 模板和已经修复的 native 模板，保证重复渲染幂等。
3. 如果模板疑似属于受支持的模型族，但关键片段已经漂移，应给出清晰错误并 fail-fast，不要猜测替换方式。
4. 修改前复制 `kwargs`。不要修改 sample、tokenizer、输入 mapping 或任何全局状态。
5. 返回 effective template 和 kwargs。模板变化时，dispatcher 会把它作为当前调用的 `chat_template` kwarg 注入，并维持 template/kwargs 一致。

### 注册

在 [`chat_template.py`](../../../relax/engine/sft/dataset/chat_template.py) 中导入 patcher，并追加到静态注册表：

```python
_CHAT_TEMPLATE_PATCHERS = (
    try_patch_qwen_chat_template,
    try_patch_foo_chat_template,
)
```

不同 patch 的识别条件必须互斥。dispatcher 会执行所有已注册 patcher；如果同一模板匹配多个 patcher，会触发 `RuntimeError`，注册顺序不是优先级机制。

### 测试

参考 [`test_qwen_chat_template_patch.py`](../../../tests/cpu/engine/sft/dataset/test_qwen_chat_template_patch.py)，至少覆盖：

1. 无关模板严格 no-op。
2. legacy 模板正确 patch，native 模板保持幂等。
3. 模板漂移、重复或冲突时 fail-fast。
4. 显式 kwargs 与默认策略正确，且不修改输入 mapping。
5. `render_with_loss_mask` 与 `render_to_text` 两条路径行为一致。
6. 不修改绑定的 `tokenizer.chat_template`。
7. 不与已有 patcher 发生重叠匹配。

## 下一步

- 按照完整的[序列分类 SFT 示例](../../../examples/seq_cls_sft/README.md)完成 checkpoint 导出和 SGLang 部署。
- 阅读[配置参考手册](./configuration.md)，查看完整 SFT 参数表。
- 阅读[性能调优](./performance-tuning.md)，了解更完整的吞吐优化方法。
- 如果任务在模型加载或训练中 OOM，阅读[OOM 排查](./oom-troubleshooting.md)。


### Gemma4 工具调用轨迹

OpenAI 工具消息保留 `tool_call_id` 和 `name`；缺失的工具名称会根据调用 ID 从对应的工具调用中补齐。助手工具调用允许省略 `content` 或设置为 `null`。以 JSON 对象字符串编码的工具参数会被解析，原始数据行不变。可选的行级字段 `message_loss_mask` 为每条输入消息提供一个 `0` 或 `1`，选择参与监督的消息。

Gemma4 模板补丁通过环境变量显式启用，需要将这些变量传入训练 worker：

- `GEMMA4_SFT_TOOL_TURN_BOUNDARY=1` 在一批工具调用后加入受监督的回合结束标记，内嵌工具响应仅作为上下文。fallback loss mask 支持监督全部助手消息或仅最后一条助手回答，其他监督选择会明确报错。
- `GEMMA4_SFT_THINKING=1` 在每个新模型回合开始时插入空思考结构，不启用独立的系统思考前缀。
- `GEMMA4_SFT_MS_SWIFT_COMPAT=1` 在传给模板的消息中省略工具关联字段，用于显式对齐 ms-swift。

启用模板补丁并导出 HF 模型时，传入 `--save-hf-post-hook-path scripts.tools.gemma4_chat_template_hook.patch_gemma4_chat_template`，并在导出时保留相同环境变量，使 `chat_template.jinja` 为推理保留训练时的回合边界。导出模板同时保存 ms-swift 的关联字段过滤逻辑，重载后的 tokenizer 无需 Relax 预处理或环境变量即可应用。该 hook 只修改模板，视觉权重由现有导出器处理。


### Gemma4 31B 文本 64K SFT

在 worker 环境中显式设置 `RELAX_GEMMA4_FORCE_FLEX_GLOBAL=1`，可为 Gemma4 全局注意力层选择分块 FlexAttention。滑动窗口层继续使用 FlashAttention；不设置该开关时，全局层保留现有 SDPA 路径。packed 样本分别计算注意力。FlexAttention 训练要求 attention dropout 为零，目前仅支持 CP1。

文本启动脚本默认 TP8/PP1/CP1、65,536 tokens，启用分块 logits 及逐块 loss 重计算、完整激活重计算和 optimizer CPU offload。两台各有 8 张 GPU 的节点可设置 `NUM_NODES=2 GPUS_PER_NODE=8`，使用 TP8/DP2。共享 embedding 权重要求保持梯度通信 overlap 关闭。默认 profile 使用 text conversion；图像输入请使用下方独立 profile。

```bash
RAY_NO_WAIT=1 CKPT=/path/to/gemma4 PROMPT_DATA=/path/to/messages.jsonl \
  bash scripts/entrypoint/ray-job.sh \
    scripts/training/sft/run-gemma4-31B-sft-64k-8xgpu.sh
```

`run-gemma4-31B-multiturn-flex64k.sh` 复用上述脚本，使用 messages 输入并非阻塞提交。两个 profile 默认 `GEMMA4_SFT_THINKING=0`，启用工具回合边界，并使用 Gemma4 post-hook 导出对应模板。`DISABLE_CHECKPOINT_SAVE=1` 关闭模型保存，`OPTIMIZER_CPU_OFFLOAD=0` 关闭 CPU offload。默认跳过超长样本（`SFT_OVERSIZE_STRATEGY=skip`）。

Flex 路径需要支持 FlexAttention 和 BlockMask 的 PyTorch 环境。生产使用前，应在目标环境验证 CUDA 前向／反向一致性、真实 64K 峰值显存和训练稳定性；CPU 参考测试不能证明完整模型的 GPU 数值等价。

### Gemma4 31B packed 图像 SFT

Dense 31B 图像 profile 显式选择 `GEMMA4_SFT_CONVERSION_MODE=vl`，复用文本 profile 的 TP8/PP1/CP1、分块 loss 和仅修改模板的导出 hook。视觉塔和 projector 权重沿用现有 checkpoint／导出路径。checkpoint 需要包含视觉塔和 projector 权重；JSONL 每行提供完整 `messages` 和 `images` 列，每张图对应一个 `<image>` 占位符，也支持消息内联的 `image_url` 部分。

```bash
RAY_NO_WAIT=1 CKPT=/path/to/gemma4 PROMPT_DATA=/path/to/image-messages.jsonl \
  bash scripts/entrypoint/ray-job.sh \
    scripts/training/sft/run-gemma4-31B-multimodal-flex64k.sh
```

视觉特征在唯一一次 sequence-parallel scatter 前写入 embedding。processor 插入的图像分隔符和展开的图像 tokens 均不参与 loss。注意力遵循 [Transformers 5.16 Gemma4 mask](https://github.com/huggingface/transformers/blob/v5.16.0/src/transformers/models/gemma4/modeling_gemma4.py)：全局层保持因果；当 `use_bidirectional_attention="vision"` 时，滑窗层采用 `(因果 OR 同图像) AND 滑动窗口`。不同 packed 样本之间保持隔离。

适配器支持 CP1、PP1 的图像输入；音频、视频和 MoE VL 接入不在此 profile 范围内。建议保留默认超长策略 `skip`，保证图像 features 与 tokens 对齐。整模 CUDA 数值一致性、TP8 图像训练、64K 显存／稳定性及训练后视觉权重导出仍需在目标环境验证；CPU 适配器测试仅验证接口与梯度链路。

### FSDPTurbo Profiling

Relax的FSDPTurbo训练后端直接读取`--turbo-config`中的`run.profile`。例如，用以下配置只采集全局rank 0的第5个训练步。

```yaml
run:
  profile:
    enabled: true
    ranks: [0]
    wait_steps: 0
    warmup_steps: 0
    active_steps: 1
    repeat: 1
    skip_first: 4
    output_dir: ./profile
    record_shapes: false
    profile_memory: false
    with_stack: false
```

按actor完成的训练步推进采集，每步可包含多个微批。`ranks: null`采集全部全局rank，`ranks: []`不采集。`output_dir`相对于训练进程工作目录，也可以使用所有采集rank可写的绝对路径。开启`run.profile.enabled`后使用Turbo调度，旧的`RELAX_PROFILE_MB`微批调试路径停用。

显存快照按从 0 开始的 `rollout_id` 计步，覆盖训练微批、优化器更新、本步同步执行的 checkpoint 保存和权重同步，在评估前结束。后台异步写入在本步返回后发生的异常不在采集范围内。

启用 `--record-memory-history` 且 `--profile-target` 包含 `train_overall` 时，命中 rank 过滤条件的 Torch 进程级记录器优先，同一 rank 的 Turbo 窗口采集在本次运行中停用。设置 `--memory-snapshot-num-steps N` 后，进程级记录器在 `rollout_id=N-1` 完成时保存快照。续训起始步已越过该步时不启动进程级记录器，Turbo 窗口仍按自身配置采集。正常提前结束时仅关闭记录器，不补写定时快照。训练异常（包括 DCP 保存失败）会触发一次快照保存尝试，若 CUDA OOM 回调已保存现场，则保留该快照。

AdamWSwap 的 `prefetch_states_at_backward` 建议指定唯一模块名。若匹配多个模块，actor 会告警并沿用遍历时的首个匹配项。该模块可能在反向较晚时才执行，缩短预取与计算重叠的时间。
