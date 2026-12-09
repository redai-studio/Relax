# Qwen3.8 QSA 后端与并行配置

## 可选 CuTe attention 与静态 CP

`cute` 长文档后端移植自 [Megatron-LM PR #7553](https://github.com/NVIDIA/Megatron-LM/pull/7553)，固定到 `b375677531eb8374769260b18458231d26763a34`。请使用本版本构建的 CUDA 13 Blackwell 镜像，其中包含 CuTe DSL 4.6.2，以及 Megatron 分发、MTP 元数据和 PLE 接入补丁。若把 `MEGATRON` 指向旧 checkout，就会绕过镜像中的这些补丁。此后端无需可选的 cuDNN PR1765 包或 MoK。

CuTe 是编写 CUDA kernel 的 DSL；选择该后端只改变 QSA attention，不改变优化器或 MoE 后端。Mixed 适配器要求 CUDA BF16、D256、冻结的 Stage-1 indexer、indexer loss 为 0、R4 selected IDs。本地 Q 头数须能被 KV 头数整除，GQA 组大小为 1–128；GQA 1–4 使用 8-query tile。对于 24Q/2KV 模型，TP1/2/4/8 均满足 kernel 几何要求，TP8 对应本地 3Q/1KV。32 卡 HybridEP 配方支持 TP2/PP4/EP8/ETP1；几何检查通过不等于其他训练拓扑可用。

显存足够时先用 CP1。CP1 默认将不超过 `4*K+3` token 的文档交给 Flash（`K=512` 时为 2051），更长的文档交给 CuTe。`cute` 路线没有中间 Flex 分支。形状不支持或依赖缺失时会报错，不会静默切回 Grouped。

```bash
export MODEL_DIR=/path/to/model
export DATA_DIR=/path/to/sft-data
export SAVE_DIR=/path/to/checkpoints
export MEGATRON=/path/to/image-patched/Megatron-LM
export RAY_JOBS_ADDRESS=http://ray-head:8265
export RAY_ADDRESS="$RAY_JOBS_ADDRESS"
export RELAX_QWEN38_QSA_MIXED_LONG_BACKEND=cute
export EXP_NAME=qwen38-cute-cp1
bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-qsa-sft-32xgpu-blackwell.sh
```

脚本会设置 mixed 路由、关闭旧 fused attention/selector，并把环境配置传给训练 Actor。它仍要求镜像提供 `RELAX_HYBRID_EP_COMMIT`。提交前可设置 `DRY_RUN=1` 查看最终参数和 Actor 环境。

启用静态 CP2 时，保留上述环境，再添加：

```bash
export QWEN38_CP_SIZE=2
export RELAX_QWEN38_QSA_CP=1
export RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE=1
export RELAX_QWEN38_PLE_CP_FUSED_CONV=1
export RELAX_QWEN38_QSA_CP_TP_SELECTOR=1
export RELAX_QWEN38_QSA_SELECTOR_BACKEND=torch
export EXP_NAME=qwen38-cute-cp2
bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-qsa-sft-32xgpu-blackwell.sh
```

CP4 使用 `QWEN38_CP_SIZE=4`，并换一个实验名。在 32 卡 TP2/PP4 下，CP1/2/4 分别对应 DP4/2/1。该路径要求静态、逐文档 zigzag THD packing，显式 TP/CP group，attention dropout 为 0，并关闭 RoPE fusion。脚本已设置 `--no-rope-fusion`。此 CuTe CP 适配器不支持 Dynamic CP 或可训练的 Stage-2 indexer。

| 设置 | 默认值 | 作用 |
| --- | --- | --- |
| `RELAX_QWEN38_QSA_MIXED_LONG_BACKEND` | `grouped` | 显式选择 `cute`；保留 `grouped` 作为 CP1 对照 |
| `QWEN38_CP_SIZE` | 本配方为 `1` | 设置静态 CP 度数；单独设置不会启用 CuTe CP |
| `RELAX_QWEN38_QSA_CP` | `0` | CP>1 时使用本地 Q 的 CuTe attention 及配套 selector |
| `RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE` | `0` | 从 producer CPU 文档边界构建每个 microbatch 的 GDN 布局路由并跨层复用；保留原生 FLA 计算 |
| `RELAX_QWEN38_PLE_CP_FUSED_CONV` | `0` | 在原生 CP 重建之后融合 PLE 卷积尾部；不改变 gather 和输出切片 |
| `RELAX_QWEN38_QSA_CP_TP_SELECTOR` | `0` | 将 CP selector 的查询 tile 分给 TP ranks，再汇集 selected IDs；要求 `torch` selector |
| `RELAX_QWEN38_QSA_SELECTOR_BACKEND` | `torch` | 可为长文档选择 `radix`；CP1 走 TP-selector 路径，radix 不能与 CP TP 分摊同时开启 |

Radix 有启动开销，短文档或长短混合 batch 可能变慢，开启前应按实际长度分布与 `torch` 对照。CP TP 分摊以 512 行 tile 为单位，尾 tile 和短文档可能导致 TP ranks 工作量不均，不能保证负载均衡。

CP 只保留本地 Q 和 attention 输出，汇集完整 K/V 与 indexer 原始 key，并在反向通过求和的 reduce-scatter 归还 K/V 梯度。Packed 文档保留各自的位置和因果尾块。这不是 ring attention，也不会只拉取选中的远端 K/V。GDN 继续使用 chunkwise CP 布局，PLE 默认在卷积前重建完整序列（下文的局部计算可减少这部分开销）。因此 CP 能减少部分 activation/workspace，但会增加通信、减少 DP，短文档 packing 下端到端吞吐不一定提高。支持 CP 本身不代表已具备 1M 训练容量或长上下文质量。

回到 CP1 Grouped 对照时，设置 `QWEN38_CP_SIZE=1`、`RELAX_QWEN38_QSA_CP=0`、`RELAX_QWEN38_QSA_MIXED_LONG_BACKEND=grouped`，关闭三个 CP 优化开关，并保留 `SELECTOR_BACKEND=torch`。做 CP2/4 消融时，保留 `QSA_CP=1` 和 `MIXED_LONG_BACKEND=cute`，逐项切换 CP 优化开关。不同实验使用独立 checkpoint 目录或实验名；对比吞吐时保持数据、token 预算、batch size、重算和 profiling 配置一致。

可选的 cuDNN QSA 后端替换 Qwen3.8 mixed QSA 的长文档 Grouped attention 分支，短文档仍使用因果 Flash Attention。原有 selector 及其四 token block ID 保持不变。

适配器支持 CUDA BF16、D256、CP1 和冻结的 Stage-1 indexer。本地 attention 头数支持 TP1 的 24Q/2KV 和 TP2 的 12Q/1KV。Packed 输入必须携带 producer 提供的 CPU 文档边界；每篇文档独立处理 token 位置和不完整的因果尾块。

## 运行环境

使用兼容的 CUDA 13 Blackwell 训练环境，包含 Megatron/Bridge、HybridEP 和 Flash Attention。可选依赖为 [NVIDIA cuDNN Frontend PR1765](https://github.com/NVIDIA/cudnn-frontend/pull/1765)，固定到 commit **627c23f62e860fe2f76d6b38d2efcc2ee84c70cd**，CuTeDSL 使用 **4.8.1**。

仓库的 CUDA 13 Blackwell 镜像通过 PIP_CONSTRAINT 将 CuTeDSL 固定为 4.6.2，直接安装 4.8.1 会发生约束冲突。仅创建 venv 也不会清除继承的环境变量。应构建 Qwen3.8 NV 专用派生镜像，避免改动正在使用的基础环境。将下面内容保存为 Dockerfile.qsa：

~~~dockerfile
# syntax=docker/dockerfile:1.7
ARG RELAX_BASE_IMAGE
FROM ${RELAX_BASE_IMAGE}

RUN python - <<'PY'
import os
import re
from pathlib import Path

source = Path(os.environ["PIP_CONSTRAINT"])
replaced = re.compile(
    r"^\s*nvidia[-_.](?:cutlass[-_.]dsl|cudnn[-_.]frontend)\s*(?:[<=>!~@]|$)",
    re.IGNORECASE,
)
lines = [line for line in source.read_text().splitlines() if not replaced.match(line)]
lines.append("nvidia-cutlass-dsl==4.8.1")
Path("/etc/relax-qsa-runtime-constraints.txt").write_text("\n".join(lines) + "\n")
PY

ENV PIP_CONSTRAINT=/etc/relax-qsa-runtime-constraints.txt
RUN python -m pip install --no-cache-dir --upgrade \
      'nvidia-cutlass-dsl[cu13]==4.8.1' \
      'nvidia-cudnn-frontend @ git+https://github.com/NVIDIA/cudnn-frontend.git@627c23f62e860fe2f76d6b38d2efcc2ee84c70cd' && \
    python -c 'import importlib.metadata as m; assert m.version("nvidia-cutlass-dsl") == "4.8.1"; from cudnn.QSA.api import qsa_forward, qsa_backward'
~~~

这会复制基础约束，只替换 CuTeDSL 和 frontend 两个包的约束：CuTeDSL 固定版本，frontend 在安装命令中固定源码 commit。Torch、NumPy、Transformer Engine 等其余约束继续生效，不要全局取消 PIP_CONSTRAINT，也不要修改原始约束文件。

~~~bash
docker build --build-arg RELAX_BASE_IMAGE='<your-cu13-blackwell-image>' \
  -f Dockerfile.qsa -t relax-qsa:pr1765 .
~~~

所有 Ray 节点（包括 head）都要使用派生镜像。从源码构建固定版本还需要上游构建依赖和兼容的 cuDNN 安装，具体准备方式见该版本的[上游安装说明](https://github.com/NVIDIA/cudnn-frontend/tree/627c23f62e860fe2f76d6b38d2efcc2ee84c70cd)。仅有名为 cudnn 的其他 Python 包并不足够。Relax 不会自动安装或替换依赖；框架默认仍使用 Grouped，也不会导入这个可选后端。

构建和导入检查只覆盖依赖解析、CuTeDSL 版本及 QSA 入口，不代表已经验证 GPU 数值、TP/PP 重算，或其他 kernel 与新版 CuTeDSL 的兼容性。训练前须在派生镜像中验证相关路径；这份 Qwen3.8 专用环境不能直接视作所有 Blackwell 配方已验证的替代镜像。

## 选择训练入口

两套脚本默认使用 4 节点 × 8 GPU、48 层、global 24Q/2KV、TP2/PP4/CP1/EP8/ETP1 和 sequence parallelism，采用 BF16、GBS512/MB1、每两层一次的 full uniform recompute，以及一层 MTP。

在任一 NV 脚本的命令末尾追加 `--tensor-model-parallel-size 1` 即可选择 TP1。Megatron 会在 TP1 下关闭 sequence parallelism。

| 脚本 | 各 PP 阶段层数 | LR decay iterations | 输入 |
| --- | --- | --- | --- |
| 纯文本 | 14 / 12 / 12 / 10 | 996 | 文本消息和 tool calls |
| 多模态 | 12 / 14 / 14 / 8 | 2023 | 带图像引用的消息 |

纯文本分配让每个 PP 阶段各有三个主干 QSA 层。最后一段还包含 MTP QSA 和输出头，计入后 QSA 数量为 3/3/3/4。多模态脚本保留自身的 PP 分配；调整该布局属于单独的调优工作。

在仓库根目录运行。MODEL_DIR 是完整 HF checkpoint 目录，DATA_DIR 是 JSONL 文件或目录，SAVE_DIR 是所有节点都可访问的持久 checkpoint 根目录：

~~~bash
export MODEL_DIR=/models/qwen38
export DATA_DIR=/datasets/text
export SAVE_DIR=/checkpoints/qwen38
export MEGATRON=/workspace/Megatron-LM
export RELAX_HYBRID_EP_COMMIT='<installed-hybridep-commit>'
export RAY_JOBS_ADDRESS='http://<ray-head>:8265'

EXP_NAME=qsa-text-nv NUM_STEPS=50 \
  bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-qsa-nv-text-sft-32xgpu-blackwell.sh
~~~

进行图文 SFT 时，改为提供多模态 HF checkpoint 和数据，并使用：

~~~bash
EXP_NAME=qsa-mm-nv NUM_STEPS=50 \
  bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-qsa-nv-sft-32xgpu-blackwell.sh
~~~

两套脚本都读取 messages 和 tools 字段。多模态脚本额外把 image 映射到 images、将每张图像限制为 128 token，并在训练 rank 上预处理图像。纯文本脚本省去这三个多模态选项，不会把图像数据转成文本；使用该入口时应提供纯文本数据集。

脚本通过 scripts/entrypoint/ray-job.sh 准备集群，再提交 Ray Job。需要独占 Ray Serve 工作环境；直接调用时发现已有运行作业会拒绝启动，不提供并发作业隔离。默认阻塞等待提交的作业结束；只有需要单独监控返回的 job 时，才设置 RAY_NO_WAIT=1。

可以先查看有效配置，不触发 Ray 初始化、网络访问、GPU 导入或输出目录创建：

~~~bash
DRY_RUN=1 \
  bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-qsa-nv-text-sft-32xgpu-blackwell.sh
~~~

## 分流规则与对照

两套脚本会把相同设置传给 driver 和训练 Actor：

| 设置 | 脚本值 | 含义 |
| --- | --- | --- |
| RELAX_QWEN38_QSA_COMMUNITY_BACKEND | mixed | 沿用现有 selector 和 packed 输入路径 |
| RELAX_QWEN38_QSA_MIXED_LONG_BACKEND | cudnn_pr1765 | 长文档使用 NV |
| RELAX_QWEN38_QSA_MIXED_FLASH_MAX_LEN | 2051 | 不超过 2051 token 的文档使用 Flash |
| RELAX_QWEN38_QSA_MIXED_FLEX_MAX_LEN | 0 | 关闭中间的 Flex 分支 |
| RELAX_QWEN38_QSA_NV_MAX_PACK_TOKENS | 0 | 每篇长文档分别调用 NV |
| NVTE_USE_CUTLASS_GROUPED_GEMM | 0 | 默认关闭独立的 MoE GEMM 选项 |
| CUDA_DEVICE_MAX_CONNECTIONS | 1 | 对齐 TP/sequence-parallel 运行时 |

2051 由 512 个完整四 token block 加最多三个尾部 token 构成；长度 2052 的文档进入稀疏长分支。分流依据 producer 提供的真实单篇文档长度，而不是整个拼接 pack 的长度。

要运行相同纯文本配置的 Grouped 对照，只覆盖长分支和实验身份：

~~~bash
RELAX_QWEN38_QSA_MIXED_LONG_BACKEND=grouped EXP_NAME=qsa-text-grouped \
  bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-qsa-nv-text-sft-32xgpu-blackwell.sh
~~~

不同 arm 要使用不同 EXP_NAME 或 SAVE_DIR，避免从对方的 checkpoint 恢复。可以单独设置 NVTE_USE_CUTLASS_GROUPED_GEMM=1 做 MoE 对照，但它既不选择 QSA 实现，也不能证明某个 MoE kernel 实际执行。NV mini-pack 属于实验选项，两套脚本均保持关闭。

## Checkpoint 与吞吐口径

脚本把 load/save 配置为稳定的 SAVE_DIR/EXP_NAME 路径，每 SAVE_INTERVAL 步保存一次（默认 50），保留两个 Actor checkpoint。恢复同一实验时保持路径不变，不要追加新时间戳；每次启动的 ClearML task 和日志名称会追加时间戳。脚本通过现有 Megatron 后端配置 checkpoint，dry-run 只检查配置，不代表 optimizer/RNG 状态已成功保存和恢复。

两套脚本关闭自定义 record-function 标签和 autotune 日志，默认不启用 PyTorch profiler；producer 队列超时为 120 分钟，自动全局重启次数为零。需要显式采集诊断 trace 时，参考[性能调优](./performance-tuning.md)。

对比 Actor 吞吐时，在相同 step 窗口使用 **有效训练 token 总数 / Actor 训练总秒数 / GPU 数量**。端到端吞吐则使用总 step 秒数，不能混算。保留慢步，将冷编译和 checkpoint 保存单列，并对齐数据、拓扑、packing 和重算设置。QSA 单算子的提速不会等比例转成整个训练流水线的提速。

## Qwen3.8 QSA 算子与 Mixed 配置

QSA 首先由 selector 选择参与计算的历史块，再由 attention 算子完成计算。本文整理当前支持的算子、并行配置条件及开启方式。相关开关仅改变 attention 的执行路径，不改变 selector 的选择结果。

### 算子、并行条件与开启方式

表中的并行条件以当前模型的全局 **24Q/2KV/D256** 为例。TP 决定每张卡的本地头数；CP 决定同一条序列是否沿 token 维度跨卡切分。**CP1 表示不做上下文切分，不表示只使用一张 GPU。**

表中符号说明：

- **Q/KV/D**：每个 TP rank 上的 attention Q 头数、KV 头数和每头维度，不是 selector 的头数。
- **R4**：每个历史块包含 4 个 token。常用的 2048-token 选择预算对应 512 个块 ID，另补当前块内的因果尾部 token。
- **GQA**：Q 头数能被 KV 头数整除。
- 表中 `FUSED_ATTENTION`、`SPARSE_BLOCKMASK`、`MIXED_LONG_BACKEND` 等短名均需加上 **`RELAX_QWEN38_QSA_`** 前缀；`MCORE_QSA_SPARSE_BACKEND` 使用原名。

非 Mixed 路线先清空 community 并关闭 fused attention，避免继承模型脚本的默认开关；然后按表选择。环境变量要在构建模型前设置，并一致传给 driver 和训练 Actor。

```bash
export RELAX_QWEN38_QSA_COMMUNITY_BACKEND=''
export RELAX_QWEN38_QSA_FUSED_ATTENTION=0
```

| 算子 | 具体做法 | 并行配置条件 | 主要限制 | 开启方式 |
| --- | --- | --- | --- | --- |
| cuDNN PR1765 | 将选中的块转换为 byte mask，调用 NVIDIA QSA 算子 | **要求 CP1**，接受 TP1 的 24Q/2KV/D256 和 TP2 的 12Q/1KV/D256 | CUDA BF16；冻结 indexer、indexer loss 为 0；R4、512 列 int32 块 ID；需要额外依赖 | 通过 Mixed 设置 `MIXED_LONG_BACKEND=cudnn_pr1765`，完整配置见下文；`MIXED_FLASH_MAX_LEN=0` 可使所有文档使用 cuDNN |
| Grouped | 对共享同一 KV 头的 Q 头进行分组计算，将选中的块展开为 token 索引，仅访问这些 token | **要求 CP1**；本地 Q 头数能被 KV 头数整除，D256。本模型 TP1/2/4/8 的本地布局均满足头数条件，不固定要求 TP2 | 通过 Mixed 接入；CUDA BF16、冻结 indexer；反向用 FP32 atomic 累加 K/V 梯度 | Mixed 公共配置 + `MIXED_LONG_BACKEND=grouped`，将 Flash 和 Flex 上限都设为 `0` |
| Flash | 对短文档直接执行完整的因果 attention | **要求 CP1**。Grouped 路线接受本模型的 TP1/2/4/8，cuDNN 路线接受 TP1/2。所有文档都走 Flash 时也会检查所选路线的头数 | 仅作为 Mixed 内部分支；不能用它替代长文档的稀疏选择；需要 Flash Attention | 通过 Mixed 的 `MIXED_FLASH_MAX_LEN` 控制，默认自动取选择预算 + 3 |
| Triton v1 | 按 bitset 标记的稀疏块计算 attention，复用 selector 结果 | 本地 Q 头数能被 KV 头数整除，本模型 TP1/2/4/8 满足头数条件；CP1 直接计算，CP>1 由原生框架收集 Q/K/V 后计算，再切分本地输出 | CUDA、R4、D 为 64/128/256；selection 为单行；非 THD 输入要求 batch=1；不满足条件时回退到 Flex | `MCORE_QSA_SPARSE_BACKEND=flex`、`FUSED_ATTENTION=triton` |
| Triton v2 | 沿用 v1 的选择结果，调整循环、tile 和反向计算 | TP 和 CP 条件与 v1 相同：不固定为 TP2；CP>1 通过框架处理通信 | 同 v1 | `MCORE_QSA_SPARSE_BACKEND=flex`、`FUSED_ATTENTION=triton_v2` |
| Triton v3 | 沿用 v2 前向，反向可共享 FP32 dS，减少重复计算 | TP 和 CP 条件与 v1 相同；使用 CP local-query 时不启用共享 dS 优化，仍保留常规反向路径 | 同 v1；共享 dS 另限 SM103/BF16/D256、Q/K 长度不超过 128K，并受地址范围和临时显存限制；不满足时使用常规反向路径 | `MCORE_QSA_SPARSE_BACKEND=flex`、`FUSED_ATTENTION=triton_v3` |
| flex | 根据选择结果生成 mask，调用 PyTorch FlexAttention | 本地 Q 头数能被 KV 头数整除，本模型 TP1/2/4/8 满足头数条件；CP1 直接计算，CP>1 由原生框架收集 Q/K/V、计算并切分输出 | 需要 FlexAttention 和编译支持 | `MCORE_QSA_SPARSE_BACKEND=flex`、`FUSED_ATTENTION=0`、`SPARSE_BLOCKMASK=0` |
| BlockMask Flex | 使用 FlexAttention，优化 BlockMask 的构建 | TP 和 CP 条件与 Flex 相同；BlockMask 优化仅改变 mask 构建，不改变并行布局 | 优化要求 CUDA、R4、非空 bitset，否则回退到原生 Flex | Flex 配置 + `SPARSE_BLOCKMASK=1` |
| id_sparse | 直接读取选中的块 ID，通过原生 Triton kernel 完成计算 | 本地 Q 头数能被 KV 头数整除，本模型 TP1/2/4/8 满足头数条件；CP1 直接计算，CP>1 由原生框架收集 Q/K/V、计算并切分输出 | 连续 CUDA Q/K/V；D 为不超过 256 的 2 的幂；int32 IDs/位置；正 top-k；压缩比不超过 32 且能整除 32 | 清空 community，`MCORE_QSA_SPARSE_BACKEND=id_sparse`、`FUSED_ATTENTION=0` |


并行配置说明：

- **原生与 Mixed 的区别**：原生 `id_sparse` 可接原生 CP 流程；设置 `COMMUNITY_BACKEND=mixed` 后，同一入口的计算由 Mixed 替换，Grouped/cuDNN 路线须遵守 CP1 限制；CuTe 的静态 CP 路径见上文。
- **CP**：原生路径在 CP>1 时先汇集完整 Q/K/V，计算完成后切分为本地输出。Flex/Triton 可配合 `LOCAL_QUERY=1` 只保留本地 Q、汇集 K/V，但要求 THD、CUDA、R4 bitset 和冻结的 Stage-1 indexer 等条件；不满足时回退到原生路径。Grouped/cuDNN Mixed 只允许 CP1；CuTe 可显式启用上述静态 CP 路径。
- **SP**：selector 会按 TP group 汇集序列。SP 不改变表中的本地 attention 头数要求；可选 TP selector 只用于 Mixed，并要求汇集后的序列长度能被 TP 整除。
- **PP / EP**：分别负责层分配和 MoE 通信。Mixed 的 Grouped 和 cuDNN 路线要求 CP1。开启 QSA CP 后，Mixed CuTe 也允许本指南列出的[静态 CP2/4 拓扑](#可选-cute-attention-与静态-cp)和 [32 卡 CP8/16 拓扑](#长上下文-cp-的运行前提)。HybridEP 要求 ETP1、EP4 或 EP8，且总 rank 数须满足所选拓扑的整除条件。EP×ETP 组的 rank 必须在同一台主机上且互相可访问，加载的模块和安装包必须匹配 `RELAX_HYBRID_EP_COMMIT`。

### Mixed 几何与文档长度分流

**Mixed 是按单篇文档的 token 长度选择 attention 算子的分流机制，本身不是独立的计算算子。** 当前有两条路线：**Flash/Flex/Grouped** 和 **Flash/cuDNN**。

第一条路线中，`mixed0` 和 `mixed16k` 是两种配置名称：分别表示关闭 Flex 分支、将 Flex 分支上限设为 16K。Grouped 是该路线中实际执行长文档计算的算子。两种配置使用相同的并行条件，仅分流边界不同。

第二条路线将长文档后端替换为 `cudnn_pr1765`：将 selector 选出的块转换为 byte mask，交给 NVIDIA cuDNN Frontend PR1765 的 QSA 实现计算；短文档仍使用 Flash，没有 Flex 中间分支。它与 Grouped 使用相同的选择结果，区别在于稀疏数据的表示与计算实现。

`mixed0` / `mixed16k` 不是 backend 可选值，两者均设置 `COMMUNITY_BACKEND=mixed`、`MIXED_LONG_BACKEND=grouped`。两条路线都要求 CUDA BF16、CP1、冻结的 Stage-1 indexer，且 indexer loss 为 0。Packed 输入需要携带 producer 提供的准确文档边界，每篇文档各自计算位置和因果尾块。

#### 本地头数与 TP

| Mixed 长文档后端 | 本地 attention 条件 | 对 global 24Q/2KV/D256 模型的含义 |
| --- | --- | --- |
| `grouped` | Q/KV 头数为正，Q 能被 KV 整除，D256 | TP1/2/4/8 分别得到 24Q/2KV、12Q/1KV、6Q/1KV、3Q/1KV，均能通过几何检查 |
| `cute` | 正整数 GQA 1–128、D256；GQA 1–4 使用 8-query tile | TP1/2/4/8 均能通过几何检查 |
| `cudnn_pr1765` | **24Q/2KV/D256** 和 **12Q/1KV/D256** | 分别对应 TP1 和 TP2。仅含短文档的 batch 也适用此检查 |

TP4/8 时，模型投影层会在 TP rank 之间共享 KV 组。TP4 的 6Q/1KV 和 TP8 的 3Q/1KV 均可选择 `RELAX_QWEN38_QSA_MIXED_LONG_BACKEND=grouped` 或 `cute`；整机训练仍需满足 Megatron 和 HybridEP 的拓扑约束。

#### 按单篇文档长度分流

以常用的 **2048-token 选择预算（512 个 R4 块）**为例：

| 路线 | ≤2051 token | 2052～16384 token | >16384 token |
| --- | --- | --- | --- |
| mixed16k：Flash/Flex/Grouped，Flex 上限 16K | Flash | Flex | Grouped |
| mixed0：Flash/Grouped，Flex 上限 0 | Flash | Grouped | Grouped |
| Flash/cuDNN | Flash | cuDNN PR1765 | cuDNN PR1765 |

2051 = 2048 个选中 token + 最多 3 个因果尾部 token。在这个范围内，不需要丢弃可见历史，因而可用完整的因果 Flash attention。长度按**单篇文档**计算：例如 32K 的 pack 里装了多篇 1K 文档，这些文档仍各自走 Flash。

Grouped 路线的自动 Flash 边界随选择预算变化，为 `4 × 块 ID 列数 + 3`；cuDNN 路线固定要求 512 列块 ID，自动边界为 2051。

#### 开启方式

先设置两条 Mixed 路线共用的配置。模型自身仍需设置为冻结 indexer、indexer loss 为 0；这些环境变量只负责选路。

```bash
export RELAX_QWEN38_QSA_COMMUNITY_BACKEND=mixed
export MCORE_QSA_SPARSE_BACKEND=id_sparse
export RELAX_QWEN38_QSA_FUSED_ATTENTION=0
export RELAX_QWEN38_QSA_FUSED_SELECTOR=0
```

**路线一：Flash/Flex/Grouped。** 以下为 mixed16k 配置，在 16K 以内保留 Flex 中间分支；将 `MIXED_FLEX_MAX_LEN` 改为 `0` 即为 mixed0，采用 Flash/Grouped 两段分流。

```bash
export RELAX_QWEN38_QSA_MIXED_LONG_BACKEND=grouped
export RELAX_QWEN38_QSA_MIXED_FLASH_MAX_LEN=-1
export RELAX_QWEN38_QSA_MIXED_FLEX_MAX_LEN=16384
```

**路线二：Flash/cuDNN。** 没有 Flex 中间分支；超过 Flash 边界后使用 cuDNN。

```bash
export RELAX_QWEN38_QSA_MIXED_LONG_BACKEND=cudnn_pr1765
export RELAX_QWEN38_QSA_MIXED_FLASH_MAX_LEN=-1
export RELAX_QWEN38_QSA_MIXED_FLEX_MAX_LEN=0
export RELAX_QWEN38_QSA_NV_MAX_PACK_TOKENS=0
```

cuDNN 路线需要兼容的 CUDA 13 Blackwell 环境，以及额外的 NVIDIA cuDNN Frontend PR1765 包，当前接入固定到 commit `627c23f62e860fe2f76d6b38d2efcc2ee84c70cd`，CuTeDSL 为 `4.8.1`。仓库基础镜像将 CuTeDSL 固定为 `4.6.2`，需使用准备好这些依赖的专用环境。`NV_MAX_PACK_TOKENS=0` 表示逐篇调用 cuDNN。

默认值与配置说明：

- 框架默认长后端是 `grouped`，Flash 上限为 `-1`（自动），Flex 上限为 `16384`；公共 QSA 训练脚本会把 Flex 上限设为 `0`，实际以启动脚本为准。
- Grouped 路线的 Flex 上限范围是 `0..16384`。若显式设置 Flash 上限，必须同时将 Flex 上限设为 `0`；保留 Flex 中间分支时，Flash 上限用 `-1`。
- 公共模型脚本默认开启 fused attention，Mixed 不能与它同时使用，所以公共配置中的 `FUSED_ATTENTION=0` 必须显式设置。

实现入口：[Mixed 分发](https://github.com/fxsc03/Relax/blob/fit/fengxiaoshi/QSA/relax/models/qwen3_8/ops/qsa_mixed_ops/mixed.py)、[几何检查](https://github.com/fxsc03/Relax/blob/fit/fengxiaoshi/QSA/relax/models/qwen3_8/ops/qsa_mixed_ops/geometry.py)、[cuDNN 适配](https://github.com/fxsc03/Relax/blob/fit/fengxiaoshi/QSA/relax/models/qwen3_8/ops/qsa_mixed_ops/cudnn.py)、[Triton 选择](https://github.com/fxsc03/Relax/blob/fit/fengxiaoshi/QSA/relax/models/qwen3_8/qsa_fused.py)。

## 长上下文 CP 的运行前提

新增两种已验证的 32 卡配置：TP1/PP2/CP8/EP8/ETP1 和 TP1/PP2/CP16/EP8/ETP1。两者都要求开启 QSA CP，并选择 mixed 后端及其 CuTe 长序列实现。仍检查每个 EP8 专家组的 8 张卡是否位于同一主机，以及组内 GPU 能否通过 HybridEP 相互通信。

CP16 将 GDN 的 48 个 V heads 分到 16 张卡，每卡只有 3 个 heads。FlashQLA 的 chunk64 累加计算要求 head 数为偶数，因此临时补零至偶数个 heads，计算后裁回原始数量。各 head 独立计算，不改变原有 head 的结果。修复以补丁形式纳入 `docker/Dockerfile.cu13`，随镜像构建安装。

## TP4 与静态 CP2 下的 PLE 分片训练

在训练 worker 环境设置 `RELAX_QWEN38_PLE_SHARDED=1`，即可在本卡的 token 上计算 PLE 投影、门控和卷积。使用本版本附带的 Megatron 补丁、BF16、TP4 序列并行、静态 CP2，以及按文档做 zigzag 切分的 THD 打包。关闭 `QWEN38_PLE_INPUT_HALO_CP` 和 `RELAX_QWEN38_PLE_STREAMED`。该选项默认为 `0`。

卷积仅交换边界激活，投影、归一化和卷积权重均可训练。分片会改变浮点梯度的累加顺序，反向结果可能存在逐位差异。

### Qwen4 多模态 SFT 的 64 卡入口

[`run-qwen4-35B-A3B-64xh800.sh`](../../../scripts/training/sft/run-qwen4-35B-A3B-64xh800.sh) 用于在已有的 8 节点、每节点 8 卡 Ray 集群上运行 BF16 Qwen4-35B-A3B SFT。所有 worker 需要以相同路径访问 Relax、HF 模型、数据、媒体文件和持久化输出目录。使用 CUDA 13 Hopper 运行环境，Megatron 必须包含本版本的配套补丁及 `PerLayerEmbedding.prepare_sharded`，并安装兼容的 Transformer Engine 和 DeepEP。只更新 Relax 不会修补旧 Megatron。脚本的 MoE 预热依赖 TE 2.18.0 / Triton 3.7.1 的 autotune cache 接口，接口不兼容时会报错。

在集群 head 的仓库根目录执行，替换下面的示例路径和 Jobs HTTP 地址：

```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B DATA_DIR=/path/to/train.jsonl SAVE_DIR=/path/to/checkpoints EXP_NAME=qwen4-sft-my-data-3ep NUM_STEPS=557 SCHEDULER_STEPS=557 MEGATRON=/path/to/image-patched/Megatron-LM RAY_JOBS_ADDRESS=http://ray-head:8265 bash scripts/training/sft/run-qwen4-35B-A3B-64xh800.sh
```

脚本自行初始化 `ray-job.sh`，将 `RELAX` 指向当前 checkout，跳过集群级清理，默认阻塞跟随训练日志。它不会释放其他任务占用的 GPU。只有需要异步提交时才设 `RAY_NO_WAIT=1`；`RAY_NO_WAIT=0` 同样是非空值，也会异步提交。在命令前加 `DRY_RUN=1` 可打印实际参数和 worker 环境，不连接 Ray，也不创建输出目录。

`MODEL_DIR` 直接指向初始 HF checkpoint。`DATA_DIR` 可以是 JSONL 文件，也可以是包含 `train.jsonl` 的目录；样本使用 `messages`、可选的 `tools` 及 `images`。所有 worker 都要能读取图片路径。Chat 模板关闭 thinking 生成、保留已有 thinking 内容，并将 assistant media tags 作为文本监督。无效媒体报错，超长样本跳过；数据语义见 [SFT 训练](./sft-training.md)。

| 脚本配置 | 值 |
| --- | --- |
| 并行 | DP8 / TP4 / PP1 / CP2 / EP8 / ETP1，静态 zigzag THD，开启 SP |
| Batch 与 packing | GBS 512、MBS 1、dynamic batching；每个 CP rank 32,768 token，逻辑 pack 预算 65,536 |
| 冻结范围 | Vision、vision projection、QSA indexer 和 PLE lookup 表；PLE 投影、Norm、卷积继续训练 |
| PLE 与 QSA | Lookup 放在 CPU；开启 sharded PLE，关闭 streamed/input-halo PLE；显式 `triton_v2` QSA，开启 local query 和 replay |
| MoE | `flex` + `deepep`、grouped GEMM、`NVTE_USE_CUTLASS_GROUPED_GEMM=1`；关闭 shared expert overlap |
| 重算 | Full / uniform / 1 layer，另对分块 logits/loss 重算 |
| MTP | 训练 1 层，loss scale 0.1，不 detach |
| 优化器 | GPU Adam，状态分块卸载至 CPU，每块 512 MiB；LR 从 1e-5 余弦降至 1e-6，warmup 比例 0.05 |
| 保存与评估 | 每 50 次更新保存 native checkpoint，保留 2 份；预留 512 条评估数据，每 100 次更新评估 |

`--num-epoch 3` 定义数据预算，`NUM_STEPS` 是**总目标步数**，续训时不会额外追加这些步。根据真实训练 split 和完整 batch 策略计算步数；示例的 557 步只适用于 GBS 512、训练 split 为 95,068 行的情况，尾部不足一批不额外产生更新。`SCHEDULER_STEPS` 固定 LR horizon，短跑时可以大于 `NUM_STEPS`；未设置 `NUM_STEPS` 时默认等于该 horizon。续训要保留二者，包括历史上已接受但与数据步数不同的 horizon。

默认 hook 协调 MoE permutation 预热、审计从零计数的 rollout 1，并仅在 forward/backward 和梯度汇总范围开启严格 ATen 模式、关闭未初始化内存填充，在 Adam 前恢复两项设置。这不保证所有自定义 kernel 确定性。脚本将这些变量传入 Actor，关闭 record-function 标签，默认不开 profiler。诊断覆盖项见脚本中的 `QWEN4_SFT_GATE_*` 变量；开启 profiler 后应重新区分吞吐测量条件。

Native load/save 路径固定为 `${SAVE_DIR}/${EXP_NAME}/native`。新实验应确保该目录没有有效 native checkpoint，首次才会从 `MODEL_DIR` 初始化。更换数据集时使用不同的 `EXP_NAME` 或 `SAVE_DIR`，默认 load 始终留在本实验目录内。续训保持数据、模型、实验名、总目标步数和 scheduler horizon 不变，恢复模型、optimizer、scheduler、RNG 和 SFT 游标。重启前确认 checkpoint 与游标完整配对；不要传 `--finetune`、`--no-load-optim` 或其他数据集的 `--load`。每次调用自动生成新的 submission ID 和预热回执目录；显式覆盖时，每次尝试也需提供新值。

`SAVE_INTERVAL`、`MAX_ACTOR_CKPT_TO_KEEP`、`EVAL_INTERVAL` 分别默认 50、2、100。正常训练还会走框架的结束保存路径。日志和 TensorBoard 位于 `${SAVE_DIR}/${EXP_NAME}`；默认开启 ClearML 和 metrics，project 为 `Relax/sft/qwen4`，可覆盖 `PROJECT_NAME`、`EXP_NAME`、`USE_CLEARML`。续训会新建 ClearML task，但保留 native checkpoint 身份。吞吐对比应使用相同步窗口，分别计算 Actor 和端到端 tokens/s，并除以全部 64 张 GPU；仅凭 GEMM 环境变量不能证明实际 kernel 命中或达成吞吐目标。

## 冻结 PLE 的局部计算

静态 CP、TP1、THD packed 输入且所有 PLE 参数冻结时可启用。下面的 32 卡示例使用 **TP1/PP2/CP8/EP8/ETP1**，序列上限 128K；脚本会把两个 PLE 开关同时传入 Ray job 和训练 Actor，无需修改脚本。使用上述已安装 HybridEP 的镜像，并从仓库根目录运行：

```bash
export MODEL_DIR=/path/to/model
export DATA_DIR=/path/to/sft-data
export SAVE_DIR=/path/to/checkpoints
export MEGATRON=/path/to/image-patched/Megatron-LM
export RAY_JOBS_ADDRESS=http://ray-head:8265
export RAY_ADDRESS="$RAY_JOBS_ADDRESS"
export RAY_API_SERVER_ADDRESS="$RAY_JOBS_ADDRESS"
export QWEN38_PLE_INPUT_HALO_CP=1
export QWEN38_PLE_INPUT_HALO_TRANSPORT=adaptive
export RELAX_QWEN38_QSA_MIXED_LONG_BACKEND=cute
export RELAX_QWEN38_QSA_CP=1
export QWEN38_CP_SIZE=8
export QWEN38_PP_LAYOUT='Et*24|t*24mL'
export QWEN38_SFT_MODALITY=text
export QWEN38_CUDA_DEVICE_MAX_CONNECTIONS=1
export EXP_NAME=qwen38-ple-halo-cp8
NUM_STEPS=20 bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-qsa-sft-32xgpu-blackwell.sh \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 2 \
  --linear-cp-mode headwise --global-batch-size 32 --rollout-batch-size 32 \
  --max-tokens-per-gpu 16384 \
  --chunked-optimizer-state-offload --optimizer-state-offload-fraction 1.0
```

命令末尾的 TP/PP 参数覆盖脚本的 TP2/PP4 默认值；Megatron 在 TP1 时关闭 sequence parallelism。脚本已有的冻结参数设置包含全部 PLE 参数。先添加 `DRY_RUN=1` 可检查最终参数；这是 PLE 启动示例，不代表 512K/1M 容量验收。

该功能默认关闭。开启后，每张卡只计算自己负责的输出，以及卷积需要的左侧输入；文档边界仍使用原来的补零规则。数据处理自动记录每篇文档补齐后的边界，无需额外开启 QSA CPU layout。原生 GPT 和 VL Bridge 重计算均按微批保存、恢复 PLE 状态；仅支持按文档的 zigzag 分片；不支持 allgather CP、动态 CP、TP 大于 1 或训练 PLE 参数。

| 通信模式 | 输入通信 | PLE 计算范围 |
| --- | --- | --- |
| `full` | 汇集完整输入 | 本卡输出及其卷积左侧输入 |
| `halo`（开启功能后的默认值） | 交换各卡所需的边界输入 | 本卡输出及其卷积左侧输入 |
| `adaptive` | 每篇文档的 CP 小块均不短于卷积左侧范围时使用 `halo`，否则整个 batch 使用 `full` | 本卡输出及其卷积左侧输入 |

`full` 可用于同输入对照，并非原始的全序列 PLE 计算。边界输入的梯度会归约回持有该输入的卡；BF16 下通信归约次序变化可能产生浮点差异，需按实际数据验证。开启该路径后，原有 PLE streamed/fused-conv 开关不参与执行。

构建 `docker/Dockerfile` 或 `docker/Dockerfile.cu13` 会安装所需 Megatron 补丁。使用外部 Megatron checkout 时也须安装该补丁。512K/1M 训练 recipe 单独提供。

512K/1M 的 32 卡入口、数据构造和保存恢复方式见 [长序列训练 recipe](./qwen38-long-context.md)。
