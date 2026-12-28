# Shard P2P 权重同步

在 Megatron + SGLang 的 **Colocate** 与 **Fully Async / Hybrid** RL 训练中，原生权重同步每步需要执行整参 AllGather 拼出完整 HF 参数、向全部 Rollout 引擎广播并由接收端重切分（Colocate 场景还需额外唤醒全量训练侧 NCCL 通信组）。当模型规模达到百亿至千亿级或多机异构部署时，同步耗时与同步窗口显存峰值会成为显著瓶颈。

**Shard P2P** 在统一的 HF 逻辑坐标系上对 Actor 与 Rollout 两端分片直接求交，通过**固定双缓冲**完成同机单句柄 CUDA IPC、**Host-IPC Relay** 同机去重扇出与跨机 NIXL RDMA Write 点对点直传，支持 **BF16** 与在线 **FP8 Blockwise / MXFP4** 量化权重以及 **EPLB** 动态冗余专家，仅将少量未适配参数（常规模型 `<1%`）交还原生路径按需轻量回退。

- **默认关闭**：不显式开启时默认仍使用原生权重传输（注：Fully Async 原生路径同步会并发清理各引擎缓存，并在同一 PP 阶段锁步传播同步错误）。
- **前置要求**：CUDA GPU、Megatron 后端（`--train-backend megatron`）、Bridge 导出（`--megatron-to-hf-mode bridge`），且运行环境需安装包含 `UCX` 插件的 `nixl`。同时支持 **Colocate**（`--colocate`）与 **Fully Async / Hybrid**（`DeviceDirectBackend`），支持 **在线 FP8 Blockwise / MXFP4 量化**、**SGLang EPLB**、**SGLang DP Attention** 与主流多模态/混合架构算子直传。

## 如何开启

在现有 CUDA Megatron（Colocate 或 Fully Async / Hybrid）启动命令中追加 `--use-shard-p2p-weight-sync` 即可开启：

```bash
# 1. 最简开启（Colocate 或 Fully Async / Hybrid 均适用）
--megatron-to-hf-mode bridge \
--use-shard-p2p-weight-sync

# 2. 紧显存场景：调小单槽固定缓冲以压缩常驻显存（默认 128 MiB/槽，可调至 64 或 32）
--shard-p2p-staging-buffer-size 64

# 3. 首次接入新模型或新拓扑时建议开启一次：首轮与原生 Bridge 做全量 64 位位级校验
--check-shard-p2p-weight-consistency
```

### CLI 参数说明

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--use-shard-p2p-weight-sync` | flag | `False` | 开启 Shard P2P 权重同步（支持 Colocate 与 Fully Async / Hybrid）。不满足准入条件时自动记录 warning 日志并回退原生同步。 |
| `--shard-p2p-staging-buffer-size` | int | `128` | 固定双缓冲每个槽位的大小（单位 MiB，最小有效值为 `1`）。Colocate 单机常驻约 `4 × slot_size`（`h2d_buf` + `rx_buf` 各 2 槽），跨机常驻约 `6 × slot_size`（额外增加 `tx_buf` 2 槽）；Fully Async 纯跨机实时 GPU 源省略 `h2d_buf`，Host-IPC Relay 纯 Follower 省略 `rx_buf`，单卡常驻进一步降低。 |
| `--check-shard-p2p-weight-consistency` | flag | `False` | 仅在首轮同步（`v=1`）对全部 CUDA 参数做原生 Bridge 64 位位级指纹校验（混合设备模型跳过未由直传触碰的 CPU 宿主表），并在直传前释放非必要通信组避免首步显存叠加；校验通过后第 2 步起自动切回纯热路径。建议新模型/新拓扑上线前验证一次，稳定运行可关闭。 |

### 确认生效与排查日志

- **生效日志**：
  - Colocate 通信组计划：`Weight sync communicator plan (Shard P2P): retain <N> groups (requested=...)`
  - 调度绑定与覆盖率（含冷启动各阶段耗时与 Relay 链路数）：
    - 驱动侧：`Shard P2P bound schedule fp=<fp> direct=<N> fallback=<M> direct_gib=<G> direct_pct=<P>% local_gib=<L> remote_gib=<R> waves=<W> relay_links=<K> (init=... plan=... prep=... setup=... bind=...)`
    - Colocate：`[Shard P2P] bound fp=<fp> direct_hf=<N> direct_megatron=<M> direct_pct=<P>% ...`
    - Fully Async / Hybrid：`[Shard P2P async] bound fp=<fp> direct_hf=<N> direct_megatron=<M> fallback_hf=<F> direct_gib=<G> direct_pct=<P>% ... live_gpu=<bool> ... waves=<W>`
  - 未覆盖参数汇总（按大小降序打印 Top 8，便于定位局部回退）：`[Shard P2P] fallback_params=<N> fallback_mib=<M> top8=[...]`（或 `[Shard P2P async]`）
  - 单步耗时分解：
    - Colocate：`[Shard P2P] step v=<ver> direct=<t1>s fallback=<t2>s total=<t3>s`
    - Fully Async / Hybrid：`[Shard P2P async] v=<ver> total=<t1>s direct=<t2>s fallback=<t3>s direct_megatron=<N>`
  - 开启校验通过：`[Shard P2P] consistency_check PASSED: checked=<N> mismatches=0 direct_triton_verify=PASS audit_s=<t>`（Fully Async 首轮同时输出 `[Shard P2P async] consistency_check native baseline captured in <t>s`）
- **触发自动回退日志**：
  - 启动准入未满足：
    - Colocate：`Shard P2P disabled by admission check (<reason>); falling back to native weight sync`
    - Fully Async / Hybrid：`Shard P2P disabled in DeviceDirectBackend by admission check (<reason>); falling back to native weight sync`
  - 连接/重连探测未满足：
    - Colocate：`Shard P2P disabled: <reason>; falling back to native weight sync`
    - Fully Async / Hybrid：`Shard P2P disabled in DeviceDirectBackend: <reason>; falling back to native sync`

## 核心优化机制

- **逻辑坐标求交与固定双缓冲**：首步在统一 HF 逻辑坐标系对两端分片求交并校验全覆盖，生成静态计划供稳态步零规划复用；稳态传输复用预分配的 2 槽 GPU 中转缓冲区和 `static_meta`，同机优先单句柄 CUDA IPC、跨机走 NIXL RDMA Write，接收端由 Triton 2D kernel 无损散写，仅 `<1%` 未适配参数按需回退。
- **Colocate 有界备份与免重建通信组**：Actor 采用上限 `512 MiB` 的 Flat Pinned 分块 CPU 备份，主力权重直接从本地 CPU 备份点对点直推，推权期间免拉起全量 `EP / ETP / DP` 训练 NCCL 组（仅按需保留/唤醒回退维度组）并延迟端口冷却，同步窗口显存降低 `7.4–14.8 GB/卡`。
- **Fully Async / Hybrid 接入与纯跨机零 H2D**：`DeviceDirectBackend` 复用同一驱动按拓扑指纹绑定（`actor_fwd` / `reference` 保持原生解耦，拓扑变化或重连自动重建）；无同机 IPC 写入的纯跨机 Live GPU 源直接从 GPU 权重 Pack 至 `tx_buf[2]`，省略 `h2d_buf[2]`。
- **Host-IPC Relay 与多波次防拥塞**：同机多副本共享同一跨机切片时，由 Relay Leader 接收 `1×` 跨机 RDMA 后经零额外显存 CUDA IPC 机内 NVLink 扇出（纯 Follower 延迟跳过 `rx_buf[2]` 与 NIXL Agent）；配合自适应 RX Lane 与多波次错峰缓解多对一 Incast。
- **在线量化直传（FP8 Blockwise / MXFP4）**：发送端在打包流水内通过融合 Triton kernel 在线完成 FP8 块量化（支持 float32 与 UE8M0 scale 布局）或 MXFP4（E2M1 + UE8M0）打包，将量化权重与缩放因子随槽位直接写入 SGLang（覆盖 `Fp8LinearMethod`、`Fp8MoEMethod`、`Mxfp4MoEMethod` 及多精度 IPC），免去整参反量化/全量广播与接收端重切分。
- **动态 EPLB 与广覆盖零回退**：按接收端 `physical_to_logical_map` 将 EPLB 全部冗余物理专家槽位纳入直传，每步轻量校验 EPLB 布局指纹并在重排后自动重绑定（探测不完整时 fail-closed）；同时扩展覆盖 1D–5D 普通参数、Replicated 参数、绑定词表（`PP_last` 与 `lm_head` 共享时交还原生双写）、DeepSeek-V4 融合投影与 Kimi-K3 / K3.1 布局，常规与量化模型直传字节占比均达 **`99.8%–100%`**。
- **大规模集群通信与规划优化**：引入异步 pinned H2D/量化/元数据流水环、压缩元数据与并行规划、宿主亲和副本路由、多播 TX 缓冲去重（含混合 dtype 对齐）、按量化模式/Relay 分组打包、`NCCL_IB_*` RoCEv2 QoS 继承与同 PIX 亲和 RDMA 网卡选择，以及需求加权 Relay Leader 选举。
- **扩展架构覆盖与错误传播**：支持 Rollout `PP=1` 下的 SGLang DP Attention 以及 Qwen3.5 Vision QKV、Gemma-4 `attention_k_eq_v`、分离融合 GDN 投影与 VLM Hybrid（如 `Qwen35VLHybridModel`）非均匀 PP 直传；检测到同步异常后复位绑定并跨 rank 传播错误（若接收端 scatter 前异常导致缺少槽位 ACK，发送端可能先等待默认 `120 s` 无进展超时）。

## 实测效果

### Fully Async & Hybrid H20 端到端 A/B 对照

同硬件、同训练配方，仅开关 `--use-shard-p2p-weight-sync` 测得的完整边界稳态中位数（`perf/update_weights_fully_async_time`，均排除 `v=1` 审计轮且全部通过 `--check-shard-p2p-weight-consistency` 逐位 0 误差校验）：

| 模式与模型 | 拓扑（Actor → Rollout） | 原生基线 | Shard P2P 稳态（核心推权） | 加速比 | 直传覆盖 / 逐位审计 | Rollout NVML 峰值（优化 vs 基线） |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Fully Async · Qwen3.5-35B-A3B** (16×H20 跨机) | `TP4·DP2·EP8` → `4×TP2` | `6.294 s` | **`0.932 s`** (`0.711 s`) | **6.75×** | `99.92%` / `7,248` 项 0 误差 | **`44.82`** vs `46.33 GiB` (`−1.51`) |
| **Fully Async · Qwen3.5-27B** (16×H20 跨机) | `TP4·DP2` → `4×TP2` | `1.923 s` | **`0.751 s`** (`0.549 s`) | **2.56×** | `99.97%` / `7,936` 项 0 误差 | **`63.94`** vs `65.45 GiB` (`−1.51`) |
| **Fully Async · Gemma-4-31B-it** (16×H20 跨机) | `TP8` → `1×TP8` | `2.293 s` | **`0.871 s`** (`0.411 s`) | **2.63×** | `99.64%` / `4,816` 项 0 误差 | **`31.50`** vs `35.25 GiB` (`−3.75`) |
| **Hybrid VLM · Qwen3.5-27B** (8×H20 单机) | `TP2·PP3` → `1×TP2` | `2.516 s` | **`0.642 s`** (`0.428 s`) | **3.92×** | `99.97%` / `1,984` 项 0 误差 | **`69.50`** vs `70.42 GiB` (`−0.92`) |

### Colocate H20 单/双机端到端 A/B 对照

同硬件、同训练配方，仅开关 `--use-shard-p2p-weight-sync` 测得的稳态 `perf/update_weights_time` 与显存对比（全部开启 `--check-shard-p2p-weight-consistency` 且逐位 0 误差）：

| 模型与规模 | 拓扑（Actor → Rollout） | `perf/update_weights_time` | 推权加速比 | 推权期间显存 | 整步 NVML 峰值 | 一致性校验 |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-35B MoE** (8×H20) | `TP2·EP8·DP4` → `2×TP4` | `1.672 s` → **`0.904 s`** | **1.85×** | `33.24` → **`25.80 GB`** (`−7.44 GB`) | `55.10` → **`54.68 GiB`** (`−0.42`) | 通过 |
| **Qwen3.5-27B Dense** (8×H20) | `TP4·DP2` → `4×TP2` | `5.000 s` → **`1.215 s`** | **4.12×** | `48.28` → **`33.52 GB`** (`−14.76 GB`) | `64.78` → `64.78 GiB` (`0.00`) | 通过 |
| **Qwen3.5-122B MoE** (16×H20 跨机) | `TP8·EP16` → `2×TP8` | `18.513 s` → **`2.155 s`** | **8.59×** | `50.94` → **`40.45 GB`** (`−10.49 GB`) | `78.30` → **`77.53 GiB`** (`−0.77`) | 通过 |
| **Gemma-4-31B Dense** (8×H20) | `TP8` → `1×TP8` | `4.454 s` → **`1.818 s`** | **2.45×** | `29.75` → **`17.49 GB`** (`−12.26 GB`) | `38.68` → **`35.94 GiB`** (`−2.74`) | 通过 |

> 注：在启用 Gemma-4 `attention_k_eq_v` 直传与 Host-IPC Relay 后，8×H20 `Gemma-4-31B` Colocate 稳态同步进一步降至 **`1.352 s`**（**3.29×**，`100.00%` 直传，NVML 峰值 `34.17 GiB`）；16×H20 双机 8 副本 `Qwen3.5-35B-A3B`（`TP2·DP8·EP16` → `8×TP2`）稳态同步由 `4.376 s` 降至 **`1.986 s`**（**2.20×**，核心推权 `0.744 s`）。

### 在线量化（FP8 / MXFP4）与 EPLB 实测对照（16×H20 / SGLang v1.0.0）

同硬件、同量化配置下仅开关 `--use-shard-p2p-weight-sync` 测得的稳态同步中位数（`perf/update_weights_time` 或 `perf/update_weights_fully_async_time`，均排除首步并全部通过 `--check-shard-p2p-weight-consistency` 逐位 0 误差校验）：

| 模式与模型（缩层验证版） | 拓扑（Actor → Rollout） | 原生基线 | Shard P2P 稳态（核心推权） | 加速比 | 直传覆盖 / 逐位审计 |
| --- | --- | :---: | :---: | :---: | :---: |
| **Colocate · Kimi-K3.1** (7L 896E MXFP4 Marlin, 16×H20) | `TP2·EP16` → `TP16·DP2·EP16` | `29.84 s`\* | **`19.71 s`**\* (`1.40 s`) | **1.51×**（核心 ~9.5×） | `99.99%` / `5,776` 项 0 误差 |
| **Fully Async · Kimi-K3.1** (4L 896E MXFP4 Marlin, 16×H20) | `8A TP2·EP8` → `8R TP8·EP8` | `9.180 s` | **`1.119 s`** (`0.674 s`) | **8.21×** | `99.99%` / `2,216` 项 0 误差 |
| **Colocate · DeepSeek-V4-Flash** (20L 256E FP8, 16×H20) | `TP1·PP2·EP8` → `2×(DP8·EP8)` | `10.172 s` | **`3.404 s`** (`2.130 s`) | **2.99×** | `99.87%` / `11,424` 项 0 误差 |
| **Fully Async · DeepSeek-V4-Flash** (10L 256E FP8, 16×H20) | `8A TP1·PP2·EP4` → `8R DP8·EP8` | `5.421 s` | **`1.531 s`** (`1.063 s`) | **3.54×** | `99.87%` / `2,832` 项 0 误差 |

> \*注：Kimi-K3.1 Colocate 验证配置开启了 `--disable-weights-backuper`，两侧端到端耗时均包含约 `16.5 s` 共用 CPU 权重哈希开销，扣除后核心推权由 `~13.3 s` 降至 **`~1.4 s`**。
>
> **EPLB 冗余专家直传实测**：在 8×H20 `Qwen3.5-35B-A3B` Colocate 下开启 `--sglang-ep-size 4 --sglang-enable-eplb --sglang-ep-num-redundant-experts 8`，全部冗余物理专家槽位均走直传（**`100.00%`** 直传，`fallback_mib=2.51`），稳态 `perf/update_weights_time` 为 **`1.692 s`**（核心推权 **`0.446 s`**，首轮原生基线采集 `10.25 s`），`7,248` 项逐位校验 0 误差。

::: warning 显存收益与常驻开销边界
- 上表 Colocate「推权期间显存降低 `7.4–14.8 GB/卡`」仅指**权重同步窗口内**（省去重建全量训练通信组与整参聚合），**不代表整步训练的峰值显存必然下降**。
- 固定双缓冲（默认 `128 MiB/槽`：Colocate 单机约 `516 MiB`、跨机 `≤772 MiB`）与 NIXL/UCX 及 CUDA IPC 上下文在训练和 Rollout 全生命周期**常驻不卸载**。如果作业的整步显存峰值原本落在 Actor 训练或 Rollout 阶段，开启 Shard P2P 可能使整步峰值小幅上升约 **`+0.5–1.5 GiB/卡`**。
- 在 **Fully Async / Hybrid** 场景下，缓冲分配遵循通用规则：仅**无同机 IPC 写入的纯跨机** Live GPU 源可省略 `h2d_buf[2]`（同机 Hybrid 或同时存在本地 IPC 与跨机写入的发送 rank 仍会按需分配 `h2d_buf[2]` 与 `tx_buf[2]`），仅作为 Host-IPC Relay 纯 Follower 的接收 rank 可省略 `rx_buf[2]`。同时因免去了 Rollout 侧原生大块接收缓冲与 NCCL 广播峰值，上述实测中 Rollout 节点 NVML 峰值普遍降低 **`0.9–3.8 GiB/卡`**（Actor 侧增加少量常驻缓冲开销，实测约 `+0.2–0.3 GB/卡`）。
- 紧显存作业建议将 `--shard-p2p-staging-buffer-size` 调小至 `64` 或 `32`（跨机场景 `64 MiB/槽` 可比默认再省约 `384 MiB/卡`）。
:::

## 哪些场景建议开启

| 场景 | 建议 | 原因 |
| --- | --- | --- |
| **多机 / 大规模 BF16 或 FP8/MXFP4 量化 RL**（Colocate / Fully Async / Hybrid，含开启 EPLB 的百亿至千亿级 MoE） | **强烈建议开启** | 原生跨机全参聚合、量化与广播随模型和引擎数快速膨胀；Shard P2P 结合在线量化、Host-IPC Relay、EPLB 冗余直传与多波次调度，实测可提速 `2×–8.6×`（规模越大收益越显著）。 |
| **Actor 与 Rollout 拓扑高度异构或开启 SGLang DP Attention**（如训练开 `PP/CP/TP/EP/ETP`，推理切分为多副本不同 `TP/EP/DP`） | **强烈建议开启** | 只传输重叠逻辑区间并在同机做 `1×` RDMA 去重扇出，消除接收端冗余传输与重切分开销。 |
| **权重同步窗口显存紧张 / 推权期易 OOM** | **建议开启** | Colocate 同步窗口无需拉起全部训练 NCCL 组与整参 AllGather（省 `7–15 GB/卡`）；Fully Async Rollout 节点 NVML 峰值也可下降 `0.9–3.8 GiB/卡`。 |
| **单机 8 卡小模型（如 ≤7B）或训练阶段已贴近 OOM 红线** | **按需评估** | 小模型原生推权本身耗时很短，常驻 `0.5–1.5 GiB/卡` 缓冲反而可能压缩训练显存余量；如需尝试建议先配 `--shard-p2p-staging-buffer-size 32` 或 `64`。 |

## 不支持、冲突与回退说明

### 整任务不支持（自动回退原生同步）

命中以下任一条件时，Shard P2P 在启动准入或连接/重连探测阶段会记录 warning 日志并**自动回退到原生权重同步**，不会导致任务直接报错：

| 冲突 / 不支持条件 | 检测阶段 | 说明 |
| --- | --- | --- |
| **非 CUDA 加速器**（Ascend NPU / AMD ROCm / KLX / XPU / PPU / CPU） | 启动准入 & 接收端探测 | 依赖 CUDA IPC 与 NIXL GPU 缓冲。 |
| **外部引擎 / Colocate 混合远端引擎**（`--rollout-external` 或 Colocate 下同时混用共卡与远端引擎） | 启动准入 & 连接阶段 | Colocate 混合远端引擎或外部接入场景自动回退原生同步；纯分离式 / 全异步 / Hybrid 请直接通过 `DeviceDirectBackend` 开启。 |
| **非 Megatron 后端**（`--train-backend fsdp` / `fsdp_turbo`） | 架构范围 | 当前仅接入 Megatron（Colocate `UpdateWeightFromTensor` 与 Fully Async / Hybrid `DeviceDirectBackend`），FSDP / FSDPTurbo 后端忽略该选项。 |
| **非 Bridge 导出模式**（`--megatron-to-hf-mode != bridge`，如 `raw`） | 启动准入 | 逻辑区间映射与回退导出依赖 Megatron Bridge。 |
| **未适配的量化方案**（非 FP8 Blockwise / 非 MXFP4 `compressed-tensors` 的 `quantization_config`，如 INT4/AWQ/GPTQ） | 启动准入 | 已支持在线 FP8 Blockwise（`quant_method="fp8"`）与 MXFP4（`compressed-tensors` `mxfp4-pack-quantized`）；其余量化配置自动回退原生路径。 |
| **LoRA 训练**（Merge 模式与 Adapter 模式） | 启动准入 | LoRA 推权仍使用原生合并/增量同步协议。 |
| **Megatron FSDP**（`--use-megatron-fsdp`） | 启动准入 | 暂不支持 Megatron FSDP 参数切分直传。 |
| **推测解码 / Draft Runner**（`--sglang-speculative-algorithm` 或 `--sglang-config` YAML 中配置 draft model） | 启动准入 & 接收端探测 | CLI 与 YAML 覆盖均会被拦截并回退原生同步。 |
| **SGLang DP Attention + PP > 1**（`--sglang-attn-dp-size > 1` 与 `--sglang-pp-size > 1` 联用，含 YAML 配置） | 启动准入 & 接收端探测 | DP Attention 在 Rollout `PP=1` 时可用，与 Rollout `PP>1` 联用时自动回退原生同步（单独 Rollout `PP>1` 沿用基线准入，不承诺在当前上游 SGLang 版本下可用）。 |
| **MTP 训练**（`--enable-mtp-training`） | 启动准入 | 启用 MTP 头训练时自动回退原生同步。 |
| **重连时接收端布局探测失败** | 重连阶段 | 自动关闭 Shard P2P、清理旧引擎接收状态（Colocate 同步释放受限通信组标记并重新拉起原生 Megatron NCCL 通信组）并切回原生同步。 |

### 与其他权重同步参数的互斥与协同

| 参数 / 配置 | 与 Shard P2P 的关系 | 行为说明 |
| --- | --- | --- |
| `--use-direct-gpu-weight-sync` | **互斥（Shard P2P 优先）** | 二者不叠加运行；当 Shard P2P 通过准入时，自动关闭 Actor GPU 权重保留直传（`actor_weight_retention_requested=False`）。 |
| `--colocate-expert-weight-routing` / 自动专家路由（BF16 / FP8） | **互斥（Shard P2P 替代）** | Shard P2P 已统一覆盖普通 TP 与 BF16 / Blockwise FP8 路由专家直传；启用时自动抑制原生专家路由路径。 |
| `--qwen-ple-skip-frozen-sync` | **兼容** | Shard P2P 遵循 `param_filter`；默认首轮 PLE 大表走原生路径逐分片回退（`iter_ple_shards`），后续步跳过。共卡本地同源的原生 Qwen4（`qwen4_moe` / `qwen4_moe_text`）checkpoint 且 PLE 表已冻结在 CPU 上时，若同时开启 `--sglang-load-format dummy` 与 `--sglang-qwen4-preload-ple`，首轮也会一并跳过（完整条件见 [权重同步参数过滤](./weight-sync-filter.md)）。 |
| `--update-weight-buffer-size` | **仅作用于回退参数** | 仅限制局部回退参数的分桶上限（Colocate 使用 `min(128 MiB, --update-weight-buffer-size)`，Fully Async 使用配置值本身）；主力直传缓冲大小由 `--shard-p2p-staging-buffer-size` 控制。 |
| `UCX_*` 环境变量 | **一般无需手工设置** | Shard P2P 通过 NIXL 局部 `engine_config` 传入 `RCACHE_ENABLE=n,CUDA_IPC_CACHE=n,TLS=^rc_gda`，不污染全局 `os.environ`，避免 UCX `rc_gda` 在多卡 Colocate 下每卡多占约 `3.5 GiB` 跨卡 CUDA Context。 |

### 局部参数自动回退（整任务仍走 Shard P2P）

即使整任务已启用 Shard P2P，以下个别参数会自动交由原生路径导出（Colocate 仅按需唤醒对应维度 `tp / pp / ep / etp` 的最小 NCCL 通信组），其余主力权重仍走直传：

- 非连续张量、未适配的量化内核布局，以及转置 / 带 bias 的专家权重
- `PP_last` 持有 `lm_head` 时的共享词表（`embed_tokens` / `word_embeddings`），交还原生路径确保首尾 PP 阶段双写一致
- 其余未适配的 VLM 视觉塔权重（Qwen3.5 Vision QKV、Gemma-4 `attention_k_eq_v`、分离融合 GDN 投影、DeepSeek-V4 融合投影与 Kimi-K3/K3.1 布局已支持直传）以及 Qwen PLE n-gram 大表
- 融合参数（如 QKV、`gate_up`）同一连通分量中存在未完整覆盖的切片时，整组原子回退原生路径，保证全 rank 数值一致

## 相关文档

- [权重更新流水线优化](./update-weights-pipeline.md) — 原生 Colocate 同步流水线、通信组保留与自动专家路由
- [全异步训练流水线](./fully-async-training.md) — Fully Async 分离式架构与 DCS 权重分发流程
- [Hybrid 混合训练模式](./hybrid-training.md) — Hybrid 架构下复用 DCS 与 Shard P2P 同步权重
- [权重同步参数过滤](./weight-sync-filter.md) — 冻结 Qwen PLE 大表的权重省传配置
- [Distributed Checkpoint](./distributed-checkpoint.md) — 非 Colocate / 全异步部署使用的 DCS 权重同步机制
- [配置说明](./configuration.md) — 完整训练与权重更新参数参考
