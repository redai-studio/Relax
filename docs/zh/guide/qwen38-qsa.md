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

本指南覆盖 Megatron 镜像中的训练侧 QSA，源码基线为 `97210aaf5b40db54eb63e80748b5f34b3433fb78`（PR1）。本地 kernel 几何、Relax 适配器准入和已验证训练拓扑是彼此独立的契约。后文 NV 配方只是配置示例，并不保证适用于每一种后端或并行布局。

## 执行分层

selector 选择历史中的**完整块**；attention kernel 消费该选择结果，并补上不完整的因果尾块。TP/SP/CP 围绕这些操作适配投影、token 布局和通信。HybridEP 独立处理 MoE 通信。

```text
Model projections / TP-SP-CP layout
  -> selector -> QSASelection -> QSACoreAttention
       -> all-selected causal shortcut (unless forced sparse / mixed)
       -> dense_masked -> PyTorch SDPA with an explicit mask
       -> flex -> optional fused candidate -> Triton / triton_v2 / triton_v3
               -> otherwise native Flex / optimized BlockMask Flex
       -> id_sparse -> native selected-ID Triton
                    -> community=mixed -> Flash / Flex / Grouped
                                       -> Flash / cuDNN PR1765
```

融合 attention 替换的是 Flex 计算，不会替换 selector。Mixed 包装 selector，并替换 selected-ID attention 入口。未通过 `supports()` 的融合候选会回到 Flex；mixed NV **不会**回退到 Grouped。原生 all-selected 的 CP1 输入可以使用已配置的 dense core；CP>1 有显式的 gathered causal 路径。Mixed 将 `all_selected=False` 绑定，以保留自己的短文档路线。参见 [native core][native]、[dispatch][dispatch]、[operator integration][integration] 和 [mixed entry][mixed]。

### 选择路线

下面的默认值指框架默认值，发生在模型/配方脚本导出覆盖之前。请让 driver 和训练 Actor 保持一致配置。带补丁的 Megatron 实现由 [Docker 构建][docker] 提供，不能依赖任意已安装的 Megatron checkout。

| 路线 / 分层 | 配置 | 入口与默认值 |
| --- | --- | --- |
| 原生 dense 参考 | 清空 `RELAX_QWEN38_QSA_COMMUNITY_BACKEND`；`MCORE_QSA_SPARSE_BACKEND=dense_masked` | `QSACoreAttention._dense_masked_forward`；需显式开启 |
| 原生 Flex | 清空 community；`MCORE_QSA_SPARSE_BACKEND=flex`；关闭 fused attention | `_flex_forward`；原生后端默认是 `flex` |
| 优化 BlockMask 构建 | 原生 Flex 加上 `RELAX_QWEN38_QSA_SPARSE_BLOCKMASK=1` | `qsa_block_mask._sparse_flex_forward`；框架默认关闭；会改变 mask 构建 |
| 融合 attention 实现 | 原生 Flex 加上 `RELAX_QWEN38_QSA_FUSED_ATTENTION=triton`、`triton_v2` 或 `triton_v3` | `qsa_fused.backend`；框架默认关闭；`1`/`true` 也会选择 Triton v1 |
| 原生 selected-ID kernel | 清空 community；`MCORE_QSA_SPARSE_BACKEND=id_sparse` | `_relax_native_id_sparse_forward`；需显式开启 |
| Mixed 组合 | `RELAX_QWEN38_QSA_COMMUNITY_BACKEND=mixed`，关闭 fused attention，原生后端为 `id_sparse` | `qsa_community` 和 `qsa_mixed_ops`；非空 community 默认选择 `id_sparse`，并拒绝冲突的显式后端 |

[共享模型脚本][model-script] 默认开启 BlockMask、local-query、replay、fused selector 和 fused attention；这些与 [环境注册表][env] 默认值不同。community 非空时它会关闭 fused selector，但不会同时关闭 fused attention。因此，只把 community 设为 `mixed` 并继承 fused attention `1`，会触发 mixed producer 的显式拒绝。请使用完整 mixed 配方，或在构建模型前显式设置下面这组组合：

```bash
export RELAX_QWEN38_QSA_COMMUNITY_BACKEND=mixed
export MCORE_QSA_SPARSE_BACKEND=id_sparse
export RELAX_QWEN38_QSA_FUSED_ATTENTION=0
export RELAX_QWEN38_QSA_FUSED_SELECTOR=0
export RELAX_QWEN38_QSA_MIXED_LONG_BACKEND=grouped
```

这只选择路线；模型、冻结 indexer、布局和并行前提仍然适用。

### Attention 输入契约

下面的 `Hq/Hkv/D` 描述的是 **attention** 头，不是 selector 自己的投影。原生适配器接收 THD `[T,H,D]` 或 SBHD `[S,B,H,D]`，并转换为各自 kernel 所需格式。改形状前请核对 [native methods][native]、[fused adapter][fused]、[fused kernel][fused-kernel] 和 [mixed entry][mixed]。

| Attention 实现 | 本地几何 / 选择 | 执行约束 |
| --- | --- | --- |
| 原生 `dense_masked` | 通过复制 K/V 做 GQA；bitset 选择；没有 Relax 的 12/1/D256 特化 | 显式 `[B,S,S]` 布尔 mask 加 SDPA；mask 内存为二次方。设备和 dtype 取决于所选 PyTorch SDPA 实现；Qwen 配方使用 CUDA BF16 |
| 原生 Flex / BlockMask Flex | 通过 `enable_gqa` 做 GQA；带文档 ID 和位置的 bitset；没有 Relax 的 12/1 特化 | 需要 PyTorch FlexAttention/Torch 编译支持。优化 BlockMask 要求 CUDA 和非空 R4 bitset，否则回到原生 Flex。小规模（`S<=4096`）Dynamo 编译失败时可回退到 dense-masked |
| 原生 `id_sparse` Triton | 整数 GQA，`D<=256` 且为 2 的幂；int32 IDs/位置；正 top-k；ratio 能整除 32 且不超过 32 | 连续 CUDA Q/K/V，形状匹配。IDs 必须是互异、可见的完整块，填满 `min(visible,K)` 个槽位，并用 `-1` 填充。该原型没有显式 dtype 白名单；这不等于任意 dtype 的数值验证 |
| 融合 Triton v1 / v2 / v3 | 共享 `supports`：CUDA、原生 `flex`、单行 selection、非空 R4 bitset、`D` 属于 `{64,128,256}`、整数 GQA | kernel 输入为 THD；非 THD 适配器只接受 batch 1，否则回到 Flex。Plan 携带正反向 128-token tile 和可选全局 `query_ids`。`supports` 没有 dtype 或仅 Blackwell 白名单；编译和数值可移植性需另行验证 |
| Mixed Flash / Flex / Grouped | R4 原生 IDs，按文档偏移和不完整尾块展开为 token；几何见下文 | CUDA BF16、CP1、冻结 Stage-1 indexer、indexer loss 为 0。Grouped 使用 BF16 乘积和 FP32 K/V atomic 累加；不要把融合确定性反向的结论套用到它 |
| Mixed Flash / cuDNN | R4 int32 IDs，每个 token 恰好 512 列（2048-token 选择预算）；几何见下文 | CUDA BF16；mixed producer 要求相同。长文档分支导入可选的固定版本软件包；短文档分支仍遵守 NV 适配器几何。见下文运行环境 |

[fused v2][v2]/[v3][v3] 复用基础 `supports()` 和 plan。SM103/BF16/D256 的 tile 选择是特化，不是通用 Blackwell 要求。v3 的 **shared-dS 反向优化** 约束更窄：SM103、BF16、D256、R4、没有本地 `query_ids`、正的 Q/K 长度不超过 131072，以及有界 int32 寻址。其 workspace 策略把共享暂存上限设为 24 GiB；不合格输入或暂存不足时保留常规反向。这些约束并不禁止 v3 的全部 CP 用法。参见 [v3][v3] 中的 `_can_share_ds` 及其 `shared_backward.py`。

### 选择、打包与训练阶段

[QSASelection][native] 保存文档内的 `positions`、`doc_ids`，以及字节 bitset（`selected_bits`）或紧凑完整块 IDs（`selected_ids`）。R4 下 2048 token 预算表示最多 512 个完整块，不是 2048 个块 ID。因果 mask 最多再加入当前不完整块中的三个 token；它不能跨越 packed 文档边界。

| Producer / 适配器 | 配置与要求 | 边界 / 阶段契约 |
| --- | --- | --- |
| 原生 selector | `QSAIndexer` 参数来自 provider 的 indexer 配置；按 attention 后端支持 bits 或 IDs | 重建 CP 序列并处理 SP gather。不要从 attention 的全局 24Q/2KV 推断 selector 头数 |
| 融合 selector 后处理 | `RELAX_QWEN38_QSA_FUSED_SELECTOR=1`（框架默认关闭）；`qsa_select.select_blocks` | CUDA 四头 selector、`bits` 输出、可用 CPU offsets 及其他形状约束；不合格情况走普通 selector。这与 fused attention 相互独立 |
| Mixed TP selector | `RELAX_QWEN38_QSA_TP_SELECTOR=1`（默认 `0`），mixed 后端；可选 `RELAX_QWEN38_QSA_SELECTOR_COMPILE=1`（默认关闭） | CP1、冻结、IDs、selector **4Q/1KV/D128**、R4、正预算能被 4 整除且不超过 2048；zero-centered RMSNorm、BF16 CUDA `[S,1,hidden]`、RoPE、显式 TP/单例 CP group；汇集后的序列非空且能被 TP 整除。分片查询工作，再 all-gather selected IDs |
| Mixed packed 元数据 | `qsa_mixed_ops.forward`、`bind_document_bounds` | 精确的 producer CPU 边界（`qsa_physical_layout_cpu` 绑定或 `qsa_select_offsets_cpu`）；复制后的 selection 在 checkpoint replay 期间保留边界。非 packed 行视为独立文档 |
| Stage-2 indexer loss | 原生 `id_sparse`，正的 `qsa_indexer_loss_coeff` | 独立的有界 KL 路径：汇集后 `S*B<=4096`，attention dropout 为 0，TP>1 时需要显式 TP group；THD 需要真实长度 `qsa_stage2_layout_cpu`。Mixed 拒绝该阶段；冻结 indexer replay 不得 detach 其投影 |

Selector 入口优先级为 mixed wrapper → 若开启则 fused-selector wrapper → replay → TP-selector → CPU-layout/native 阶段。“CPU layout”指元数据处理，不是 CPU attention kernel。这些分支是受门禁控制的函数，不会对每个 batch 全部执行。来源：[dispatch][dispatch]、[selector fusion][select]、[TP selector][tp-selector]、[mixed entry][mixed]、[native loss attachment][native]。

## 并行布局与独立约束

| 维度 | QSA/模型行为 | 限制范围 |
| --- | --- | --- |
| TP | 全局 attention 头被切分；当 TP 超过两个 KV 头时，会复制 KV 组，并在每组内收窄 Q/gate 切片 | 这是模型投影布局，不是 attention-kernel 拓扑测试。见 [projection patch][projection] 和 `qsa_routed_qkv.route_table` |
| CP | 原生 sparse core 重建完整 Q 和可微 K/V，再把输出切回本地切片 | 基线通信路径；每个 CP rank 上仍存在完整 activation。Grouped/cuDNN mixed producer 要求 **CP1**；CuTe 具有上文的可选静态 CP 路径 |
| CP local-query | `RELAX_QWEN38_QSA_LOCAL_QUERY=1` 保留本地 Q，并汇集 K/V，梯度求和 | 仅适用于 CP>1、THD、CUDA、Flex、非空 R4 bitset、Stage-1/无可微 indexer 张量、合适的稀疏选择。不合格调用回到原生 core；它不会让 Grouped/cuDNN mixed 支持 CP>1 |
| SP | 开启 sequence parallelism 时，原生/TP selector 从显式 TP group 汇集 hidden states | 与 attention GQA 正交。TP selector 仍要求汇集后长度能被 TP 整除；脚本中的 `--sequence-parallel` 不是仅 kernel 能力 |
| PP | QSA 在其所属 pipeline 层执行；MTP 可在最后一段再加一层 QSA | attention kernel 没有通用 PP4 约束。层划分、MTP 和重算集成需另行检查 |
| EP / ETP | MoE 通信独立于 attention 头分组 | 即使本地 QSA 形状通过，所选 dispatcher 仍可能施加物理拓扑和软件包约束 |

对全局 24Q/2KV/D256 模型，投影代码得到：

| TP | 本地 attention Q/KV | KV 放置 |
| --- | --- | --- |
| 1 | 24/2 | 两个 KV 组都在本地 |
| 2 | 12/1 | 每个 rank 一个 KV 组 |
| 4 | 6/1 | 每个 KV 组由两个 TP rank 共享 |
| 8 | 3/1 | 每个 KV 组由四个 TP rank 共享 |

当 query 组数少于 TP rank 数时，[projection patch][projection] 会汇集投影分片，按 rank 选择 KV 组，并在该组内切分 Q/gate。可选的 [routed QKV][routed] 路径用显式 TP all-to-all 替换该 gather，并在伴随计算中对共享 KV 梯度求和。它限制为 gated QSA、全局 24/2/D256、TP4/8、CP1、BF16 或 FP32，且非 FP8/FP4/test mode；其他情况使用原始投影。该表描述的是**布局推导**，不是 TP1/2/4/8 训练已经成功。特别是 NV 适配器仍受下文 mixed 几何表限制。

### MoE 拓扑与重算是独立契约

[HybridEP preflight][hybrid] 独立于 QSA 检查 MoE dispatcher。Grouped 和 cuDNN Mixed 路线要求 CP1。开启 QSA CP 后，Mixed CuTe 也允许文档中的[静态 CP2/4 布局](#可选-cute-attention-与静态-cp)和 [32 卡 CP8/16 布局](#长上下文-cp-的运行前提)。HybridEP 要求 ETP1、EP4 或 EP8，以及与所选布局兼容的 world size。EP×ETP 组必须包含同一主机上的不同 rank，且每个成员都能看到预期数量的对端。已安装软件包和已加载模块必须匹配 `RELAX_HYBRID_EP_COMMIT`。

`RELAX_QWEN38_QSA_RECOMPUTE_REPLAY=1` 会在**调用局部**的 checkpoint tape 上缓存冻结的 selection/mask/plan 元数据。可训练 indexer 走普通路径；K/V 保持可微。它不同于 `RELAX_QWEN38_RETAIN_QSA_ATTENTION=1`，后者保留 attention 并 checkpoint MLP。后者的[约束][retain]刻意收得很窄：BF16、full/uniform/one-layer 重算、TP8/PP4/CP1/EP8/ETP1；不允许 FP8/FP4、activation offload、分布式 saved activations、VPP 或 CUDA graphs，并要求已验证的层归属和冻结 indexer。这些是优化约束，不是通用 QSA 上限。

## 证据与验证边界

下表区分源码基线处的实现、测试覆盖和已记录执行。“Cases”表示测试存在，不表示已经运行。仓库审计中没有找到绑定源码版本/硬件/配置的 GPU 数值报告，也没有完整分布式训练验收记录；这些列保持**未确认**。PR1 的会话级 CPU 结果记录在变更说明中，这里不会把它们提升为 GPU 证据。

| 路线 / 能力（已实现） | CPU 契约覆盖 | GPU 数值 / 通信用例 | 已记录 GPU 执行 / 分布式训练 |
| --- | --- | --- | --- |
| 原生 dense / Flex | 仅布局和分发契约；没有 CUDA 数值执行证明 | `test_qsa_block_mask_patch.py`、`test_qsa_cp_patch.py` 覆盖 mask/Flex 行为和参考对比；不是完整的原生 dense/Flex 分发或训练覆盖 | 未确认 / 未确认 |
| 原生 `id_sparse` | community 分发契约 | 本次审计未识别出独立的原生 ID-kernel 数值套件；mixed 测试覆盖的是其替换路径，不是该 kernel | 未确认 / 未确认 |
| 融合 v1/v2/v3 | 开关、tile 配置、v3 workspace 约束 | `test_qsa_fused_attention.py`：输出/梯度、v1/v2 几何、v3 SM103 shared-dS 和回退用例 | 未确认 / 未确认 |
| Mixed Grouped | `test_qsa_mixed_{routes,threshold,checkpoint,cudnn}.py`：几何、分流、边界/replay | `test_qsa_mixed.py`：packed 布局、12/1、24/2、6/1、3/1 和稀疏预算 | 未确认 / 未确认 |
| Mixed NV | `test_qsa_mixed_cudnn.py`：几何拒绝、元数据和 mock 执行梯度 | 同名 GPU 文件：SM100/SM103、固定软件包、12/1/D256/BF16、FP32 输出/QKV 梯度参考 | 未确认 / 未确认 |
| Selector | 动态 kernel 的 CPU interpreter/离线编译和分发用例 | `test_qsa_select_patch.py`；`test_qsa_tp_selector.py` 包含真实双 rank NCCL TP2/CP1 测试 | 未确认 / 未确认 |
| CP local-query / replay | replay 和布局契约 | CP query-ID 测试包含**单卡模拟 rank 切片**；这些不能证明多 rank 通信 | 未确认 / 未确认 |
| Routed QKV / HybridEP | `test_qsa_routed_qkv.py`、`test_qwen38_hybridep.py`：CPU 路由/伴随计算和 mock 传输/preflight | CPU mock 测试不是 NCCL 或物理对端发现的执行记录 | 未确认 / 未确认 |

测试路径位于 [CPU 契约][cpu-tests] 和 [GPU/backend 测试][gpu-tests]。CUDA skip 或缺少软件包导致的 skip 不算通过。后续取证时，请保留源码 commit、镜像/软件包版本、GPU 架构、实际 TP/CP/SP/PP/EP/ETP 布局、后端和选择预算、packed 形状、重算设置、数值/梯度对比以及原始日志。请区分分布式数值测试与完整训练，以及 optimizer/checkpoint 验证。

所提供的性能图描述的是一块 Blackwell GPU、TP2、本地 12Q/1KV/D256/BF16，并明确把 selector/TP 排除在 core timing 之外。这里无法获得其源码 commit 和原始数值/训练日志。它只能描述那次外部基准。`mixed0` 和 `mixed16k` 不是当前 community-backend 取值；不要根据名称推断其确切设置。`pr7553` 和 `TileLang` 是外部基准标签，不是本 checkout 中已启用的实现；community 校验会拒绝旧的 `pr7553`/`tilelang7060` 取值。Flash 是内部短文档 kernel，不是独立的全局 QSA selector。

### 源码对照

这些链接标识仓库实现；上文函数名标识相关约束。约束变化时请同步更新本指南和源码。原生 QSA 来自基础模型补丁加上算子/投影接入，不只来自基础补丁。

- [原生 QSA、selected-ID kernel 和 Stage-2 loss][native]；[构建期算子接入][integration]；[TP/KV 投影补丁][projection]。
- [环境默认值][env]；[执行分发][dispatch]；[融合适配器][fused]；[基础融合 kernel][fused-kernel]；[v3 特化][v3]。
- [Mixed 入口与几何][mixed]；[Grouped 组合][mixed-dispatch]；[NV 适配器][nv]；[TP selector][tp-selector]；[selector 后处理][select]。
- [CP/replay][cp]；[routed QKV][routed]；[attention 保留][retain]；[HybridEP preflight][hybrid]；[共享模型默认值][model-script]。

[native]: https://github.com/redai-studio/Relax/blob/main/docker/patch/megatron/20261118-f78809f6d.patch
[integration]: https://github.com/redai-studio/Relax/blob/main/docker/patch/megatron/20261118-f78809f6d.patch
[projection]: https://github.com/redai-studio/Relax/blob/main/docker/patch/megatron/20261118-f78809f6d.patch
[docker]: https://github.com/redai-studio/Relax/blob/main/docker/Dockerfile.cu13
[env]: https://github.com/redai-studio/Relax/blob/main/relax/utils/env.py
[dispatch]: https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/qsa_dispatch.py
[fused]: https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/qsa_fused.py
[fused-kernel]: https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/ops/qsa_fused_attention.py
[geometry]: https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/ops/qsa_mixed_ops/geometry.py
[v2]: https://github.com/redai-studio/Relax/tree/main/relax/models/qwen3_8/ops/qsa_triton_v2/
[v3]: https://github.com/redai-studio/Relax/tree/main/relax/models/qwen3_8/ops/qsa_triton_v3/
[mixed]: https://github.com/redai-studio/Relax/tree/main/relax/models/qwen3_8/ops/qsa_mixed_ops/
[mixed-dispatch]: https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/ops/qsa_mixed_ops/mixed.py
[nv]: https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/ops/qsa_mixed_ops/cudnn.py
[tp-selector]: https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/ops/qsa_mixed_ops/selector.py
[select]: https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/qsa_select.py
[cp]: https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/qsa_cp.py
[routed]: https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/qsa_routed_qkv.py
[retain]: https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/qsa_attention_recompute.py
[hybrid]: https://github.com/redai-studio/Relax/blob/main/relax/backends/megatron/hybridep_preflight.py
[model-script]: https://github.com/redai-studio/Relax/blob/main/scripts/models/qwen38-flash-next.sh
[cpu-tests]: https://github.com/redai-studio/Relax/tree/main/tests/cpu/backends/megatron/
[gpu-tests]: https://github.com/redai-studio/Relax/tree/main/tests/backends/megatron/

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

实现入口：[Mixed 分发](https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/ops/qsa_mixed_ops/mixed.py)、[几何检查](https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/ops/qsa_mixed_ops/geometry.py)、[cuDNN 适配](https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/ops/qsa_mixed_ops/cudnn.py)、[Triton 选择](https://github.com/redai-studio/Relax/blob/main/relax/models/qwen3_8/qsa_fused.py)。

## 长上下文 CP 的运行前提

新增两种已验证的 32 卡配置：TP1/PP2/CP8/EP8/ETP1 和 TP1/PP2/CP16/EP8/ETP1。两者都要求开启 QSA CP，并选择 mixed 后端及其 CuTe 长序列实现。仍检查每个 EP8 专家组的 8 张卡是否位于同一主机，以及组内 GPU 能否通过 HybridEP 相互通信。

CP16 将 GDN 的 48 个 V heads 分到 16 张卡，每卡只有 3 个 heads。FlashQLA 的 chunk64 累加计算要求 head 数为偶数，因此临时补零至偶数个 heads，计算后裁回原始数量。各 head 独立计算，不改变原有 head 的结果。修复以补丁形式纳入 `docker/Dockerfile.cu13`，随镜像构建安装。

## TP4 与静态 CP 下的 PLE 分片训练

在训练 worker 环境设置 `RELAX_QWEN38_PLE_SHARDED=1`，即可在本卡的 token 上计算 PLE 投影、门控和卷积。使用本版本附带的 Megatron 补丁、BF16、TP4 序列并行、静态 CP 和 THD 打包。CP 卡数不再限定为 2；CP 大于 1 时按文档做 zigzag 切分，每个文档的物理长度须能被 `2 * CP` 整除。CP1 保留原始 token 顺序，允许奇数长度的文档。两种情况下，完整物理 pack 长度都须能被 `TP * CP` 整除。关闭 `QWEN38_PLE_INPUT_HALO_CP` 和 `RELAX_QWEN38_PLE_STREAMED`。该选项默认为 `0`。

卷积仅交换边界激活，投影、归一化和卷积权重均可训练。分片会改变浮点梯度的累加顺序，反向结果可能存在逐位差异。

### Qwen4 多模态 SFT 的 64 卡入口

在已有的 8 节点、每节点 8 卡 Ray 集群 head 上使用 [`run-qwen4-35B-A3B-64xh800.sh`](../../../scripts/training/sft/run-qwen4-35B-A3B-64xh800.sh)。所有 worker 需以相同路径访问代码、HF 模型、数据、媒体和持久化输出目录。使用 CUDA 13 Hopper 运行环境、兼容的 TE/DeepEP 和本版本配套 Megatron 补丁（Bridge `137121984`、Core `f78809f6d`），包含 `PerLayerEmbedding.prepare_sharded`。只更新 Relax 不会修补旧镜像。

在仓库根目录执行，替换示例路径和 Jobs HTTP 地址：

```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B DATA_DIR=/path/to/train.jsonl SAVE_DIR=/path/to/checkpoints EXP_NAME=qwen4-sft-my-data-3ep NUM_STEPS=557 SCHEDULER_STEPS=557 MEGATRON=/path/to/image-patched/Megatron-LM RAY_JOBS_ADDRESS=http://ray-head:8265 bash scripts/training/sft/run-qwen4-35B-A3B-64xh800.sh
```

`MODEL_DIR` 直接指向初始 HF checkpoint。`DATA_DIR` 是 JSONL 文件或包含 `train.jsonl` 的目录，样本使用 `messages`、可选的 `tools` 和 `images`。脚本保留已有 thinking 内容、关闭 thinking 生成，无效媒体报错，超长样本跳过。数据语义见 [SFT 训练](./sft-training.md)。

| 脚本配置 | 值 |
| --- | --- |
| 并行与 batch | DP8 / TP4 / PP1 / CP2 / EP8 / ETP1，静态 zigzag THD，开启 SP；GBS 512、MBS 1；每个 CP rank 32,768 token，逻辑 pack 预算 65,536 |
| 冻结范围 | Vision、vision projection、QSA indexer 和 CPU PLE lookup；PLE 投影、Norm、卷积继续训练 |
| 计算路径 | Sharded PLE、`triton_v2` QSA、selective logits；Flex + DeepEP、CUTLASS grouped GEMM；full/uniform/1 重算；关闭 shared expert overlap |
| MTP 与优化器 | 1 层 MTP，scale 0.1，不 detach；GPU Adam，CPU 状态卸载分块 512 MiB；LR 从 1e-5 余弦降至 1e-6，warmup 比例 0.05 |
| 保存与评估 | 每 50 次更新保存 native，保留 2 份，结束时保存；留出 512 条样本，每 100 次更新评估 |

本入口不执行显式 MoE 预热，前几步可能包含编译和 autotune。脚本设置 `RELAX_MEGATRON_SCOPED_ATEN_NO_FILL=1`，仅在 Megatron 训练的 forward/backward schedule 和梯度汇总期间开启严格 ATen 模式、关闭未初始化内存填充。后端在 Adam 前恢复两项设置，异常时同样恢复；评估不进入该作用域。开关默认 `0`，其他配方的设置保持原样。这不保证所有自定义 kernel 确定性。无需自定义训练 hook，Profiler 和 record-function 标签关闭。

`--num-epoch 3` 定义数据预算。`NUM_STEPS` 是总目标步数，续训不会额外追加；557 只适用于训练 split 为 95,068 行、GBS 512 且丢弃尾部不足一批的情况。`SCHEDULER_STEPS` 固定 LR horizon，`NUM_STEPS` 默认等于它。短跑时可减小 `NUM_STEPS`，保留完整训练的 horizon。续训保持数据、模型、`SAVE_DIR`、`EXP_NAME`、总目标和 horizon 不变。Load/save 为 `${SAVE_DIR}/${EXP_NAME}/native`，新实验没有有效 native checkpoint 时才从 HF 初始化。更换数据集必须更换实验，重启前确认 checkpoint 与游标配对，不传 `--finetune`、`--no-load-optim` 或其他数据集的 `--load`。

脚本自行初始化 `ray-job.sh`，绑定本 checkout，跳过集群级清理，不释放其他任务的 GPU。默认阻塞跟随日志；`RAY_NO_WAIT=1` 异步提交，非空的 `0` 也会异步；命令前加 `DRY_RUN=1` 仅打印配置，不连接 Ray。每次启动生成新 submission ID 和 ClearML task。默认开启 ClearML、metrics 和 TensorBoard，project 为 `Relax/sft/qwen4`，日志位于 `${SAVE_DIR}/${EXP_NAME}`。可覆盖 `PROJECT_NAME`、`USE_CLEARML`、`SAVE_INTERVAL`、`MAX_ACTOR_CKPT_TO_KEEP`、`EVAL_INTERVAL`。对比 input tokens/s/GPU 时使用相同更新窗口，分别记录 Actor 与端到端耗时。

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
