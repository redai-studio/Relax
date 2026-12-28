# FSDPTurbo 模型开启 Shard P2P 权重同步适配指南

- [1. 什么时候需要适配](#1-什么时候需要适配)
- [2. 核心接口与不变量](#2-核心接口与不变量)
- [3. 模型侧最小适配步骤](#3-模型侧最小适配步骤)
- [4. SGLang 接收端检查](#4-sglang-接收端检查)
- [5. 启动参数与 910C 关键配置](#5-启动参数与-910c-关键配置)
- [6. 提高直传覆盖率与压缩 Fallback 长尾](#6-提高直传覆盖率与压缩-fallback-长尾)
- [7. 验收清单与排障](#7-验收清单与排障)

## 1. 什么时候需要适配

与 Megatron 通过 `Megatron-Bridge` 统一声明训练参数到 HF 参数的映射不同，FSDPTurbo 没有全局 Bridge 映射层。Shard P2P 在规划期不触发 `full_tensor()` 聚合，而是直接基于元数据计算“训练卡局部片 → SGLang 推理卡局部片”的零拷贝交集，因此需要提前知道每个训练参数对应的 HF 逻辑名与切片区间。

按模型在 FSDPTurbo 中的命名与融合方式判断是否需要写适配代码：

| 训练侧参数形态 | 是否需要写代码 | 生效路径 |
| --- | --- | --- |
| 参数名与 HF 一致，无私有融合（含 FSDPTurbo 通用 3D 融合专家 `.mlp.experts.gate_up_proj` / `.mlp.experts.down_proj`） | **否（零适配）** | 直接复用 [`default_fsdp_turbo_export_spec`](../../../relax/distributed/checkpoint_service/backends/shard_p2p/fsdp_turbo_source.py) |
| 训练侧存在私有融合或改名（如合并 `qkv_proj` / `gate_up_proj`、自定义子模块名、非标准 3D 专家），或有参数必须保持 FP32 同步 | **是（约 20–40 行）** | 提供 `export_descriptor`（及可选 `preserve_fp32_predicate`）接入 `UnifiedFSDPTurboSource` |

> [!NOTE]
> 不满足直传条件的单个参数（如 0D 标量、MTP/NextN 层、未共享存储的 draft `embed_tokens`/`lm_head`、融合 `conv1d`、非连续局部片或被 SGLang 接收端拒绝的参数）会交由原生权重同步流发送。需注意当前原生 `_iter_weight_chunks` 不消费 `export_descriptor` 或 `preserve_fp32_predicate`，只会剥去外层 `model.` 前缀并将浮点张量统一 cast 到 `target_dtype` 后按原名发送；因此私有融合拆分、改名与保 FP32 必须先在原生同步路径完成兼容，否则回退参数会以未拆分原名或目标精度送达接收端。适配的目标是在原生路径正确的基础上，让占权重体积 >95% 的大矩阵和 MoE 专家全部命中直传。

## 2. 核心接口与不变量

核心描述符定义在 [`fsdp_turbo_source.py`](../../../relax/distributed/checkpoint_service/backends/shard_p2p/fsdp_turbo_source.py)，通过 [`weight_update.py`](../../../relax/backends/fsdp_turbo/weight_update.py) 中的 `_run_unified_shard_p2p_direct(...)` 传入 `UnifiedFSDPTurboSource`：

```python
@dataclass(frozen=True, slots=True)
class FSDPTurboExportPart:
    hf_name: str
    global_shape: tuple[int, ...]
    raw_slices: tuple[slice, ...]
    squeeze_dim0: bool = False


@dataclass(frozen=True, slots=True)
class FSDPTurboExportSpec:
    raw_name: str
    parts: tuple[FSDPTurboExportPart, ...]
    fallback_only: bool = False
    atomic_pair_key: str | None = None
```

编写自定义 `export_descriptor(raw_name: str, global_shape: tuple[int, ...]) -> FSDPTurboExportSpec` 时必须满足以下契约：

- **入参 `raw_name` 已去掉外层 `model.` 前缀**：由 `weight_update.py` 通过 `_strip_turbo_param_prefix` 统一剥离，描述符内部只需匹配模型内部参数名。
- **纯元数据无计算**：描述符只在规划期调用一次，只能基于 `raw_name`、`global_shape` 和加载阶段记录/从模块属性推导的静态元数据返回切片，禁止访问张量数据或触发通信。
- **`raw_slices` 维度与 `squeeze_dim0` 语义**：`len(raw_slices)` 必须等于 `len(global_shape)`。`squeeze_dim0=True` 仅用于 3D 融合专家 `[E, R, C]` 按单个专家 `slice(e, e + 1)` 拆为 2D `[R, C]`。
- **原子性保证**：同一个 `raw_name` 拆出的多个 `parts` 会自动绑定为原子组（全直传或全回退）。若两个不同的 `raw_name` 在 SGLang 侧会合并为同一融合权重（如 MLA 的 `q_a_proj.weight` 与 `kv_a_proj_with_mqa.weight`），必须给它们赋予相同的 `atomic_pair_key`，避免拆成一半直传、一半走原生加载器导致 SGLang 侧 `cached_a_proj` 残留。
- **主动回退**：需要非切片数值变换、或 SGLang 端不适合直传的参数（如融合 `conv1d`），显式设 `fallback_only=True`。
- **精度与在线 cast 约束**：`UnifiedFSDPTurboSource` 根据 `target_dtype` 与 `preserve_fp32_predicate(hf_name)` 推导每个逻辑参数的传输精度 `wire_dtype`。同一 `raw_name` 的所有 `parts` 必须具有相同的 `wire_dtype`，且仅支持同精度传输或 `torch.float32 -> torch.bfloat16 / torch.float16` 在线 cast。
- **DTensor 与 NPU 格式要求**：仅接纳由 `Shard` / `Replicate` 构成的连续局部张量（拒绝 `Partial`、`_StridedShard` 或非连续视图）；在 Ascend NPU 上局部张量必须为 `ACL_FORMAT_ND`（`format_id == 2`，非 `FRACTAL_NZ`）。

## 3. 模型侧最小适配步骤

### Step 1: 编写声明式导出描述符

在模型目录下（例如 `relax/backends/fsdp_turbo/models/<model>/weights.py`）实现 `describe_<model>_export`，处理本模型的私有融合、改名和特殊 3D 专家布局，其余标准参数直接委托给 `default_fsdp_turbo_export_spec`：

```python
from collections.abc import Mapping

from relax.distributed.checkpoint_service.backends.shard_p2p.fsdp_turbo_source import (
    FSDPTurboExportPart,
    FSDPTurboExportSpec,
    default_fsdp_turbo_export_spec,
)


def _split_dim0(
    raw_name: str,
    shape: tuple[int, ...],
    hf_names: tuple[str, ...],
    sizes: tuple[int, ...],
    *,
    fallback_only: bool = False,
) -> FSDPTurboExportSpec:
    tail = tuple(slice(0, d) for d in shape[1:])
    parts, offset = [], 0
    for hf_name, size in zip(hf_names, sizes, strict=True):
        parts.append(FSDPTurboExportPart(hf_name, (size, *shape[1:]), (slice(offset, offset + size), *tail)))
        offset += size
    return FSDPTurboExportSpec(raw_name, tuple(parts), fallback_only=fallback_only)


def describe_my_model_export(
    name: str,
    global_shape: tuple[int, ...],
    split_sizes: Mapping[str, tuple[int, ...]] | None = None,
) -> FSDPTurboExportSpec:
    shape = tuple(int(d) for d in global_shape)
    full = tuple(slice(0, d) for d in shape)

    # 1. Uneven dim-0 fused projection (e.g., GQA/KDA qkv_proj)
    if name.endswith(".self_attn.qkv_proj.weight"):
        prefix = name[: -len("qkv_proj.weight")]
        sizes = split_sizes[name]  # e.g., (q_dim, k_dim, v_dim)
        keys = (prefix + "q_proj.weight", prefix + "k_proj.weight", prefix + "v_proj.weight")
        return _split_dim0(name, shape, keys, sizes)

    # 2. Even dim-0 fused projection (e.g., dense or shared_experts gate_up_proj)
    if name.endswith((".mlp.gate_up_proj.weight", ".mlp.shared_experts.gate_up_proj.weight")):
        prefix = name[: -len("gate_up_proj.weight")]
        half = shape[0] // 2
        keys = (prefix + "gate_proj.weight", prefix + "up_proj.weight")
        return _split_dim0(name, shape, keys, (half, half))

    # 3. 1:1 parameter rename
    if ".self_attn.forget_gate." in name:
        hf_name = name.replace(".self_attn.forget_gate.", ".self_attn.", 1)
        return FSDPTurboExportSpec(name, (FSDPTurboExportPart(hf_name, shape, full),))

    # 4. Fused parameter explicitly routed to native fallback (e.g., conv1d);
    # native weight sync must handle splitting/renaming this parameter before fallback
    if name.endswith(".self_attn.conv1d.weight"):
        prefix = name[: -len("conv1d.weight")]
        keys = (prefix + "q_conv1d.weight", prefix + "k_conv1d.weight", prefix + "v_conv1d.weight")
        return _split_dim0(name, shape, keys, split_sizes[name], fallback_only=True)

    # 5. Delegate standard 1:1 params, 3D fused experts, and MLA a_proj pairs to default spec
    return default_fsdp_turbo_export_spec(name, shape)
```

对于存在私有融合、改名或需保留 FP32 的模型，须先确保原生权重同步路径已对这些回退参数完成拆分/改名与精度保留（建议原生路径的 `export_<model>_weight(name, tensor)` 与 `describe_<model>_export` 共享同一份映射规则，避免漂移）。若 SGLang 端存在必须保持 FP32 的参数（如线性注意力衰减系数 `A_log`、router gate 或门控参数），同时提供纯函数 `is_<model>_fp32_sync_param(hf_name: str) -> bool`。

### Step 2: 在 `weight_update.py` 注入回调

`_run_unified_shard_p2p_direct(...)` 已提供 `export_descriptor` 与 `preserve_fp32_predicate` 关键字参数并透传给 `UnifiedFSDPTurboSource`。接入新模型时，在 [`relax/backends/fsdp_turbo/weight_update.py`](../../../relax/backends/fsdp_turbo/weight_update.py) 的 `update_weights()` 调用处按 `hf_config.model_type` 构造回调并传入 `_run_unified_shard_p2p_direct(...)`（同时确保原生回退流已对该模型完成兼容）：

```python
export_descriptor = None
preserve_fp32_predicate = None
if getattr(hf_config, "model_type", None) == "<my_model_type>":
    from .models.<model> import describe_my_model_export, is_my_model_fp32_sync_param, resolve_my_model_split_sizes

    model_splits = resolve_my_model_split_sizes(self.model)
    export_descriptor = lambda name, shape: describe_my_model_export(name, shape, model_splits)
    preserve_fp32_predicate = is_my_model_fp32_sync_param

direct_raw_params = self._run_unified_shard_p2p_direct(
    device=device,
    audit=audit,
    timings=timings,
    export_descriptor=export_descriptor,
    preserve_fp32_predicate=preserve_fp32_predicate,
)
```

## 4. SGLang 接收端检查

SGLang 接收端 [`tp_shard_adapters.py`](../../../relax/backends/sglang/tp_shard_adapters.py) 已按“层类型/模块自省”实现模型无关适配，绝大多数新模型**无需改动接收端**：

- **标准层**：`q_proj` / `k_proj` / `v_proj` → `qkv_proj`、`gate_proj` / `up_proj` → `gate_up_proj`、MoE 路由专家 `w13_weight` / `w2_weight`、`o_proj` / `down_proj` / `embed_tokens` / `lm_head`。
- **通用完整拷贝层（`full_copy_module`）**：无量化的 `RMSNorm` / `LayerNorm` / `Conv1d` / `Conv3d` / `nn.Embedding` / `nn.Linear` / `ReplicatedLinear`。
- **MLA 与线性注意力通用融合**：`_mla_fused_target` 已覆盖 `fused_qkv_a_proj_with_mqa` 与 `wqkv_a`；`_FUSED_LINEAR_GROUPS` 已覆盖 KDA/GDN 常见融合投影（`fused_qkvg_proj`、`fused_qkvbfg_a_proj`、`fused_bfg_a_proj`、`fused_fg_b_proj`）。

只有在日志显示大块权重未能直传时，才按需扩展 [`tp_shard_adapters.py`](../../../relax/backends/sglang/tp_shard_adapters.py) 的三处通用表：

1. **SGLang 新增了新的融合线性层名**：在 `_FUSED_LINEAR_GROUPS` 登记 `(fused_name, (src_1, src_2, ...))`，前提是该模块暴露可验证的 `output_sizes` / `output_partition_sizes`。
2. **模型存在非标后缀的 TP 线性层**：在 `_KNOWN_LINEAR_OR_EMBED_STEMS` 补充后缀（例如视觉塔的 `.attn.proj`、`.merger.proj`），下游仍会由 `tp_shard_layout` 严格校核模块类型与分片维度。
3. **SGLang 权重加载后存在派生缓存刷新**：若 SGLang 模型在 `load_weights` 末尾刷新内部权重缓存（如 MLA / DeepSeek / GLM-5 / Qwen 衍生架构），确认其模块路径已包含在 `_KNOWN_POST_LOAD_REFRESH_MODS` 中。

## 5. 启动参数与 910C 关键配置

- **CLI 开关**：在训练启动命令中添加 `--use-shard-p2p-weight-sync` 即可，无需设置额外的 Shard P2P 专属环境变量（910C 上自动启用 `transport=hixl` 与 `scatter=triton`）。`--shard-p2p-staging-buffer-size` 默认 `128`（MiB，双缓冲单槽大小）即开箱可用；大规模集群（高 sender 扇入）且单卡显存充裕时可调至 `256`，以摊大每条 RX lane 并减少 slot 轮数。
- **910C 强烈建议设置 `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1`**：SGLang-Ascend 默认可能将 Linear / MoE 权重转为昇腾私有 `FRACTAL_NZ` 格式（`format_id != 2`）。在 Shard P2P 中，直传路径只写入 `ACL_FORMAT_ND`；对于 `FRACTAL_NZ` 的 `FusedMoE` 权重，未适配安全原生 NZ 热更的布局会在 `plan_and_bind` 阶段直接抛出 `RuntimeError` fail-closed 中断绑定（防止热更损坏权重），仅满足 `_supports_native_nz_reload` 的已验证布局（例如 `docker/npu_patch/fsdp_turbo/sglang.patch` 支持的 BF16 gated、`moe_tp_size=1`、非 padded 专家，或显式声明 `supports_nz_weight_reload=True`）才会安全回退原生 NZ 热更。将 `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1` 透传给所有 Rollout 引擎以保持 `ACL_FORMAT_ND`，既可避免未适配 NZ 布局绑定报错，又能让线性层和专家权重走 Shard P2P 直传。
- **910C 建议保留 `FSDPTURBO_SYNC_CPU_SHM=1`**：98%+ 权重走 HIXL 直传后，剩余 `<2%` 的小张量/回退参数仍走原生通道；在 910C 上保留 `1` 可避免回退通道触发动态 NPU IPC 故障，且传输量极小（约 1 秒级）。其余 Colocate / TMS 环境变量保持原样即可。

## 6. 提高直传覆盖率与压缩 Fallback 长尾

初版跑通后，打开 `RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING=1` 对比 `unified_direct_s`（Shard P2P 直传耗时）与总 `perf/weight_sync_time`。如果 `direct_pct` 偏低，或剩余 fallback 参数的同步耗时接近甚至超过直传主体，按以下三步收拢：

1. **定位回退大头**：对照 `Shard P2P bound schedule` 的 `direct` / `fallback` 统计与训练侧 `rejected_raw_reasons`，先按字节数找出未直传的前几类参数，优先处理占比高的大矩阵与路由专家，忽略极小的 0D/1D 标量。
2. **按根因对症放行**：
   - **源侧映射或格式缺失**：补齐 `export_descriptor` 中的融合拆分、改名或 3D 专家规则；910C 上若大量线性层/专家回退，先确认已透传 `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1`。
   - **因保 FP32 误标 `fallback_only=True`**：改用 `preserve_fp32_predicate`，由直传通道直接保持 FP32 发送，避免拖入原生分桶。
   - **因刷新派生缓存误标 `fallback_only=True`**：确认 SGLang 模型实现 `post_load_weights()` 并满足 [`tp_shard_adapters.py`](../../../relax/backends/sglang/tp_shard_adapters.py) 的 `needs_native_refresh` 条件，直传结束后会自动统一刷新一次缓存。
   - **SGLang 接收端保守拦截**：若大投影因后缀未收录、新融合层名或 `_UNSAFE_DIRECT_TOKENS` 被拒，先核实该层确属无数值重排的标准拷贝/TP 分片，再按层类型扩展 `tp_shard_adapters.py`。
3. **压缩残余分桶并审计验真**：
   - 若残余 fallback 分成了过多小 chunk，检查是否设置了过小的 `FSDPTURBO_SYNC_DENSE_BUCKET_MB`（默认 `0` 沿用 `--update-weight-buffer-size`）；大集群显存充裕时可按需将 `--shard-p2p-staging-buffer-size` 调至 `256`。
   - 每次放行新参数进入直传后，临时开启 `--check-shard-p2p-weight-consistency` 跑 1–2 步，确认 `mismatches=0` 且 `direct_triton_verify=PASS` 后再关闭审计开关投入正式训练。

## 7. 验收清单与排障

### 1. CPU 离线验证（上机前必跑）

1. **描述符一致性**：对每类私有融合/改名参数，校验 `describe_<model>_export` 给出的切片从完整张量切出的结果与原生 `export_<model>_weight` 逐元素一致。
2. **DTensor 交集验证**：用小尺寸模拟 `Shard(0)`、`Shard(1)` 与 3D 专家嵌套 `Shard` 构建 `UnifiedFSDPTurboSource.build()`，确认目标大权重均出现在 `candidate_specs` 且 `rejected_raw_reasons` 仅包含预期回退项（如 0D 标量、`conv1d`）。

### 2. 2 步端到端实机核对

跑 2 步完整共卡 RL 后，从训练日志核对以下四项：

| 检查项 | 日志关键字 | 预期结果 |
| --- | --- | --- |
| 直传覆盖率与后端 | `Shard P2P bound schedule` | `transport=hixl`（910C）或 `nixl/ipc`（GPU），`direct_pct` ≥ 95%（例如 GLM-5.3-Flash 为 98.2%） |
| 稳态传输与缓存命中 | `[Shard P2P] rank0_sender v=2` | `meta_hit` 为 `N/N`（100%），稳态 `perf/weight_sync_time` 降至数秒级 |
| 同步显存峰值（需 `RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY=1`） | `[turbo-wsync-peak]` | 连续步次 `peak_allocated_GB` / `peak_reserved_GB` 恒定无增长，低于原生同步峰值（耗时拆解 `[turbo-wsync-timing]` 对应 `RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING=1`） |
| 训推一致性无损 | `train/train_rollout_logprob_pearson`、`lp_diff_64p` | 与关闭 `--use-shard-p2p-weight-sync` 的同配置基线持平，无 NaN / reward 跳变 |

### 3. 常见绑定与运行期报错

- **`export_describe failed` 或 `Partial split on direct raw param`**：检查 `split_sizes` 总和是否严格等于 `global_shape[0]`，以及同一融合组在 SGLang 侧是否部分被拒（跨 `raw_name` 的融合对确认已设置相同的 `atomic_pair_key`）。
- **`unsupported dtype mapping`**：检查 `preserve_fp32_predicate` 是否对同一 `raw_name` 拆出的不同子参数返回了不一致的布尔值，或出现非 `FP32 -> BF16/FP16` 的跨精度转换。
- **`layout drifted or invalid`**：训练期某参数的 DTensor placement、stride 或 NPU 格式在绑定后发生变化，检查模型前反向或自定义优化器是否原地替换/转换了该参数存储。
