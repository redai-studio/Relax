# Shard P2P 权重同步

在 Megatron + SGLang 的 **Colocate** 与 **Fully Async / Hybrid** RL 训练中，原生权重同步每步需要执行整参 AllGather 拼出完整 HF 参数、向全部 Rollout 引擎广播并由接收端重切分（Colocate 场景还需额外唤醒全量训练侧 NCCL 通信组）。当模型规模达到百亿至千亿级或多机异构部署时，同步耗时与同步窗口显存峰值会成为显著瓶颈。

**Shard P2P** 在统一的 HF 逻辑坐标系上对 Actor 与 Rollout 两端分片直接求交，通过**固定双缓冲**完成同机单句柄 CUDA IPC、**Host-IPC Relay** 同机去重扇出与跨机 NIXL RDMA Write 点对点直传，仅将少量未适配参数（常规 BF16 模型 `<1%`）交还原生路径按需轻量回退。

- **默认关闭**：不显式开启时默认仍使用原生权重传输（注：Fully Async 原生路径同步会并发清理各引擎缓存，并在同一 PP 阶段锁步传播同步错误）。
- **前置要求**：CUDA GPU、Megatron 后端（`--train-backend megatron`）、Bridge 导出（`--megatron-to-hf-mode bridge`），且运行环境需安装包含 `UCX` 插件的 `nixl`。同时支持 **Colocate**（`--colocate`）与 **Fully Async / Hybrid**（`DeviceDirectBackend`），并支持 **SGLang DP Attention** 与主流多模态/新架构算子直传。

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

### 高级调优环境变量（一般无需手动配置）

以下环境变量均设有自适应默认值，仅在特殊网络拓扑压测或排障时按需调整：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `RELAX_SHARD_P2P_HOST_IPC_RELAY` | CUDA 下默认开启 | 设为 `0`/`false`/`off` 可关闭 Host-IPC Relay，让每个 Rollout rank 直接接收跨机 RDMA。 |
| `RELAX_SHARD_P2P_WAVE_STRATEGY` | `auto` | 高扇入多波次调度策略，可选 `auto`、`latin`、`sender_grouped`。`auto` 在 CPU 卸载 H2D 主导（`max_local_h2d > max_remote_tx`）时自动选择 `sender_grouped`（每 Actor 仅发 1 波次，消除跨波次重复 H2D），其余场景优先 `latin`（主机级拉丁方错峰，保持全部节点网卡满载）。 |
| `RELAX_SHARD_P2P_MIN_LANE_MIB` | 自动（大槽位下为 `min(8, slot_size / 4)`） | 自适应 RX Lane 最小目标容量（单位 MiB）。设为 `0` 可禁用多波次切分，全部发送端单波次并发。 |
| `RELAX_SHARD_P2P_MAX_INFLIGHT_WRITES` | `4` | 单个发送槽位允许并发在途的跨机 RDMA Write 上限，用于压制瞬时扇出突刺并兼顾高速网卡 BDP；设为 `0` 表示不限制。 |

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

### 1. Fully Async / Hybrid 分离式接入与 Live GPU 零 H2D

- **复用统一驱动，拓扑指纹稳态零规划**：`DeviceDirectBackend` 接入与 Colocate 共享的 `ColocateShardP2PDriver`，首次按 Actor/Rollout 拓扑指纹完成布局探测与规划绑定，后续稳态步零规划复用；`actor_fwd` 与 `reference` 保持原有原生直传解耦。当拓扑变更或弹性扩缩容/重连时，自动回收旧引擎缓冲与 SHM 并重新绑定。
- **Live GPU 零 H2D 路径**：当 Actor 权重常驻 GPU（如 Fully Async 分离训练）且不存在同机 IPC 拷贝时，自动跳过 `h2d_buf[2]` 分配与 CPU→GPU 搬运，直接从 live GPU 权重经 Triton 2D kernel 打包到双缓冲 `tx_buf[2]`。

### 2. Host-IPC Relay（跨机 1× 去重 + 机内 NVLink 扇出）

- **跨机流量与副本数解耦**：当同一 Rollout 节点上存在多个需要相同权重切片的副本或 rank（如多副本 `TP2`、`DP Attention`）时，规划器按负载均衡为每组 `(src_rank, dst_host)` 选举 1 个 Relay Leader。跨机 NIXL RDMA Write 仅向该 Leader 传输 **1 份**切片，随后 Leader 通过**零额外显存**的永久 CUDA IPC 共享 `rx_buf[2]` 与复用 POSIX SHM 环形信号槽（`MultiplexedIpcSignalChannel`），经机内 NVLink 扇出给同机 Follower。
- **纯 Follower 省显存**：若某 Rollout rank 仅作为同机 Follower 接收转发现有切片，会延迟跳过自身 `rx_buf[2]` 与 NIXL Agent 分配，进一步降低 Rollout 常驻显存。

### 3. 多机冷启动加速与多波次防拥塞调度

- **快绑定冷启动**：统一规划按 `(replica_id, pp_rank)` 校验每引擎无缺口均匀覆盖；同构 Rollout 副本布局自动去重，Rank 0 生成紧凑 `int64` 写入数组后由各 Actor rank 并行装箱，配合二进制紧凑 slot 编码与异步并发控制面 RPC 大幅压缩首步绑定耗时。
- **自适应 RX Lane 与多波次错峰**：根据各发送端去重后的远端字节需求，在 `rx_buf` 内按比例无重叠切分 RX Lane（消除轻发送端空占缓冲）；高扇入多机场景下自动划分多波次（`latin` 主机级拉丁方错峰或 Colocate H2D 主导场景 `sender_grouped` 合并搬运），并限制每槽在途 RDMA 写数量以缓解多对一 Incast。
- **跨 rank 防死锁与错误传播**：控制面 RPC 使用有界超时等待并在 rank 间聚合广播异常；准入拦截或模式切换时主动通过 `retire_rollout_engines` 清理旧接收端状态；检测到同步期异常后复位绑定并抛错（若接收端在完成 scatter 前异常导致缺少槽位 ACK，发送端可能先等待无进展超时，默认 `120 s`，再跨 rank 传播错误）；原生 PP-source 转换错误在锁步同步点传播，避免局部异常导致全集群挂起。

### 4. SGLang DP Attention 与 VLM / 新架构算子直传

- **SGLang DP Attention**：支持 Rollout 开启 `--sglang-enable-dp-attention`（`PP=1`），按模型实际并行组自动区分并校验 `(attn_tp_rank, attn_tp_size)` 与全局 `(tp_rank, tp_size)`。
- **扩展模型算子覆盖**：支持 Qwen3.5 Vision Attention QKV（`ConcatenatedQKVMapping`）、Gemma-4 `attention_k_eq_v`、分离融合 GDN 投影存储区间重叠判定，以及基于 `packed_modules_mapping` 的 `gate_up_proj` 切片顺序自动解析。

## 实测效果

### Fully Async & Hybrid H20 端到端 A/B 对照

同硬件、同训练配方，仅开关 `--use-shard-p2p-weight-sync` 测得的完整边界稳态中位数（`perf/update_weights_fully_async_time`，Shard P2P 均排除 `v=1` 审计轮且全部通过 `--check-shard-p2p-weight-consistency` 逐位 0 误差校验；注：DP Attention 行原生基线来自 `v=1` 审计基线采集，含参数清零、指纹采集与同步等待，故对应加速比为估算值）：

| 模式与模型 | 拓扑（Actor → Rollout） | 原生基线 | Shard P2P 稳态（核心推权） | 加速比 | 直传覆盖 / 逐位审计 | Rollout NVML 峰值（优化 vs 基线） |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Fully Async · Qwen3.5-35B-A3B** (16×H20 跨机) | `TP4·DP2·EP8` → `4×TP2` | `6.294 s` | **`0.932 s`** (`0.711 s`) | **6.75×** | `99.92%` / `7,248` 项 0 误差 | **`44.82`** vs `46.33 GiB` (`−1.51`) |
| **Fully Async + DP Attn · Qwen3.5-35B-A3B** (16×H20 跨机) | `TP4·DP2·EP8` → `2×TP4 (DP2·EP4)` | `9.59 s`（首轮审计基线） | **`0.894 s`** (`0.675 s`) | **~10×（估算）** | `99.92%` / `7,248` 项 0 误差 | `73.72 GiB`（含审计） |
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

### 百卡 H800 大规模集群稳态实测

以下为百卡级 H800 生产集群下**纯推权稳态中位数**对比（原生 `[Bridge Fast]` vs Shard P2P，不含前后约 `10–13 s` 的框架外围固定开销）：

| 模型与规模 | 拓扑（Actor → Rollout） | 原生基线 | Shard P2P | 推权加速比 | 整步端到端加速 | 直传占比与有效带宽 | 推权期间显存 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MiMo-V2.6-Pro (1.02T)** (448×H800) | `PP7·TP8·CP4·EP32·DP2` → `11×(TP8·PP5)` | `378.1 s` (占整步 25.4%) | **`18.57 s`** (占 **1.6%**) | **20.4×** | **1.32×** (`−24.2%`) | `20.43 TiB` (99.91%) / `1.42 TB/s` | `67.89` → **`57.24 GB`** (`−10.65 GB`) |
| **MiniMax-M3.1-Flash (427B)** (256×H800) | `PP4·TP4·CP8·EP32·DP2` → `16×(TP16·EP16)` | `143.0 s` (占整步 8.8%) | **`13.10 s`** (占 **0.9%**) | **10.9×** | **1.09×** (`−8.0%`) | `12.43 TiB` (99.73%) / `1.49 TB/s` | `75.26` → **`63.89 GB`** (`−11.37 GB`) |

> 注：MiMo-V2.6-Pro 含框架外围固定开销的端到端同步耗时由 `389.3 s` 降至 `32.2 s`（**12.1×**），363,968 个分片全量逐位校验 0 误差；MiniMax-M3.1-Flash 未开启逐位校验，训练精度与基线对齐。

::: warning 显存收益与常驻开销边界
- 上表 Colocate「推权期间显存降低 `7.4–14.8 GB/卡`」仅指**权重同步窗口内**（省去重建全量训练通信组与整参聚合），**不代表整步训练的峰值显存必然下降**。
- 固定双缓冲（默认 `128 MiB/槽`：Colocate 单机约 `516 MiB`、跨机 `≤772 MiB`）与 NIXL/UCX 及 CUDA IPC 上下文在训练和 Rollout 全生命周期**常驻不卸载**。如果作业的整步显存峰值原本落在 Actor 训练或 Rollout 阶段，开启 Shard P2P 可能使整步峰值小幅上升约 **`+0.5–1.5 GiB/卡`**。
- 在 **Fully Async / Hybrid** 场景下，缓冲分配遵循通用规则：仅**无同机 IPC 写入的纯跨机** Live GPU 源可省略 `h2d_buf[2]`（同机 Hybrid 或同时存在本地 IPC 与跨机写入的发送 rank 仍会按需分配 `h2d_buf[2]` 与 `tx_buf[2]`），仅作为 Host-IPC Relay 纯 Follower 的接收 rank 可省略 `rx_buf[2]`。同时因免去了 Rollout 侧原生大块接收缓冲与 NCCL 广播峰值，上述实测中 Rollout 节点 NVML 峰值普遍降低 **`0.9–3.8 GiB/卡`**（Actor 侧增加少量常驻缓冲开销，实测约 `+0.2–0.3 GB/卡`）。
- 紧显存作业建议将 `--shard-p2p-staging-buffer-size` 调小至 `64` 或 `32`（跨机场景 `64 MiB/槽` 可比默认再省约 `384 MiB/卡`）。
:::

## 哪些场景建议开启

| 场景 | 建议 | 原因 |
| --- | --- | --- |
| **多机 / 百卡级 BF16 Colocate 或 Fully Async / Hybrid RL**（尤其 30B+ 稠密或 100B+ MoE） | **强烈建议开启** | 原生跨机全参聚合与广播随模型和引擎数快速膨胀；Shard P2P 结合 Host-IPC Relay 与多波次调度，实测可提速 `2.5×–20×`。 |
| **Actor 与 Rollout 拓扑高度异构或开启 SGLang DP Attention**（如训练开 `PP/CP/TP/EP/ETP`，推理切分为多副本不同 `TP/EP/DP`） | **强烈建议开启** | 只传输重叠逻辑区间并在同机做 `1×` RDMA 去重扇出，消除接收端冗余传输与重切分开销（DP Attention 相对首轮审计基线估算提速约 `10×`）。 |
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
| **量化推权**（启用 `quantization_config`，如 FP8 / MXFP4 / compressed-tensors） | 启动准入 | 当前直传路径面向 BF16 权重，量化推权自动走原生路径。 |
| **LoRA 训练**（Merge 模式与 Adapter 模式） | 启动准入 | LoRA 推权仍使用原生合并/增量同步协议。 |
| **Megatron FSDP**（`--use-megatron-fsdp`） | 启动准入 | 暂不支持 Megatron FSDP 参数切分直传。 |
| **推测解码 / Draft Runner**（`--sglang-speculative-algorithm` 或 `--sglang-config` YAML 中配置 draft model） | 启动准入 & 接收端探测 | CLI 与 YAML 覆盖均会被拦截并回退原生同步。 |
| **SGLang DP Attention + PP > 1**（`--sglang-enable-dp-attention` 与 `--sglang-pp-size > 1` 联用，含 YAML 配置） | 启动准入 & 接收端探测 | DP Attention 在 Rollout `PP=1` 时可用，与 Rollout `PP>1` 联用时自动回退原生同步（单独 Rollout `PP>1` 沿用基线准入，不承诺在当前上游 SGLang 版本下可用）。 |
| **MTP 训练**（`--enable-mtp-training`） | 启动准入 | 启用 MTP 头训练时自动回退原生同步。 |
| **重连时接收端布局探测失败** | 重连阶段 | 自动关闭 Shard P2P、清理旧引擎接收状态（Colocate 同步释放受限通信组标记并重新拉起原生 Megatron NCCL 通信组）并切回原生同步。 |

### 与其他权重同步参数的互斥与协同

| 参数 / 配置 | 与 Shard P2P 的关系 | 行为说明 |
| --- | --- | --- |
| `--use-direct-gpu-weight-sync` | **互斥（Shard P2P 优先）** | 二者不叠加运行；当 Shard P2P 通过准入时，自动关闭 Actor GPU 权重保留直传（`actor_weight_retention_requested=False`）。 |
| `--colocate-expert-weight-routing` / 自动 BF16 专家路由 | **互斥（Shard P2P 替代）** | Shard P2P 已统一覆盖普通 TP 与 BF16 路由专家直传；启用时自动抑制原生专家路由路径。 |
| `--qwen-ple-skip-frozen-sync` | **兼容** | Shard P2P 遵循 `param_filter`；首轮 PLE 大表走原生路径逐分片回退（`iter_ple_shards`），后续步同样跳过。 |
| `--update-weight-buffer-size` | **仅作用于回退参数** | 仅限制局部回退参数的分桶上限（Colocate 使用 `min(128 MiB, --update-weight-buffer-size)`，Fully Async 使用配置值本身）；主力直传缓冲大小由 `--shard-p2p-staging-buffer-size` 控制。 |
| `UCX_*` 环境变量 | **一般无需手工设置** | Shard P2P 通过 NIXL 局部 `engine_config` 传入 `RCACHE_ENABLE=n,CUDA_IPC_CACHE=n,TLS=^rc_gda`，不污染全局 `os.environ`，避免 UCX `rc_gda` 在多卡 Colocate 下每卡多占约 `3.5 GiB` 跨卡 CUDA Context。 |

### 局部参数自动回退（整任务仍走 Shard P2P）

即使整任务已启用 Shard P2P，以下个别参数会自动交由原生路径导出（Colocate 仅按需唤醒对应维度 `tp / pp / ep / etp` 的最小 NCCL 通信组），其余主力权重仍走直传：

- 非 BF16 参数、非连续张量，以及量化 / 转置 / 带 bias 的专家权重
- 开启 **EPLB**（动态专家负载均衡）时的路由专家（常规非专家参数仍直传，回退占比会相应上升）
- 其余未适配的 VLM 视觉塔权重（Qwen3.5 Vision QKV、Gemma-4 `attention_k_eq_v` 与分离融合 GDN 投影已支持直传）以及 Qwen PLE n-gram 大表
- 融合参数（如 QKV、`gate_up`）同一连通分量中存在未完整覆盖的切片时，整组原子回退原生路径，保证全 rank 数值一致

## 相关文档

- [权重更新流水线优化](./update-weights-pipeline.md) — 原生 Colocate 同步流水线、通信组保留与自动 BF16 专家路由
- [全异步训练流水线](./fully-async-training.md) — Fully Async 分离式架构与 DCS 权重分发流程
- [Hybrid 混合训练模式](./hybrid-training.md) — Hybrid 架构下复用 DCS 与 Shard P2P 同步权重
- [权重同步参数过滤](./weight-sync-filter.md) — 冻结 Qwen PLE 大表的权重省传配置
- [Distributed Checkpoint](./distributed-checkpoint.md) — 非 Colocate / 全异步部署使用的 DCS 权重同步机制
- [配置说明](./configuration.md) — 完整训练与权重更新参数参考
