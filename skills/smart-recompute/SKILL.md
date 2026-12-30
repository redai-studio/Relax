---
name: smart-recompute
description: 给 Relax Megatron 的 PP1 智能重算接入新算子或子模块。用于扩展 adaptive activation offload、选择性复用重算时的 kernel 输出、拆分 saved_tensors_hooks 候选，或排查候选未命中与梯度偏差。
---

# 给智能重算接入新算子

先从实际训练配置追到 decoder 层、目标算子的 `forward` 和 `backward`。确认哪个调用最耗时、反向依赖哪些张量、重算时哪些输入和副作用会变化。沿用 `--adaptive-activation-offload` 的 PP1、BF16、full/uniform 约束，检查 [validate_adaptive_offload](../../relax/utils/arguments.py) 和 [安装入口](../../relax/backends/megatron/checkpoint_offload_plan.py) 对目标后端的限制。

## 选接入方式

- 希望在 checkpoint 重算时跳过昂贵且确定的局部计算，使用 `replay=True`。原 checkpoint 仍然重放，命中时只替换目标计算。单张量的纯计算可直接用 `ops.wrap`。
- 希望保留一段完整的计算图，先检查 [boundaries](../../relax/backends/megatron/adaptive_offload_submodules.py) 识别的 attention、MLP 或 hybrid 边界。默认路径通过 `saved_tensors_hooks` 管理反向所需的激活。已有边界合适时无需注册。只有需要独立调度内部区域时才拆分。

同一 checkpoint 组的所有层都接受算子复用时，运行时才安装该组的替换。其余组走通用路径。边界无法识别、层被共享或已有 Megatron 激活复用时保留原生 checkpoint。不要在同一组嵌套两套机制。运行时会为候选选择 GPU 常驻、CPU 卸载后预取或重算。

## 复用局部算子输出

当前内置的 Qwen4 路径对照 TP4、SP、PP1、CP1、BF16、DeepEP、Triton V2 QSA 和关闭共享专家并行的配置验证。QSA 复用注意力核心和输入、输出投影，GDN 复用两侧投影，MoE 覆盖路由、Top-K、共享专家投影、专家 FC1/FC2 和 Combine。保持 GDN 递推核心和 DeepEP Dispatch 原生执行。

参考 [算子接口](../../relax/backends/megatron/adaptive_offload_ops.py) 和 [Qwen 模型适配](../../relax/models/qwen3_8/adaptive_offload.py)。按 decoder 层的精确类型，在各 rank 首次安装运行时之前注册一次。将模型专属逻辑留在模型目录。外部扩展可通过 [RELAX_EXTRA_MODULES](../../relax/backends/megatron/__init__.py) 加载注册模块。显式注册优先于内置工厂，给已有适配加算子时直接扩展原工厂。

假设 `MyDecoderLayer.forward` 调用 `Projection.apply(x, self.weight, self.gemm)`，其中 `self.gemm = torch.mm`。`Projection.forward(ctx, x, weight, gemm)` 保存 `x` 和 `weight` 后调用 `gemm(x, weight)`，返回单个张量。示例仅为无 dropout 的实现启用复用。

```python
from relax.backends.megatron.adaptive_offload_ops import OperatorReplay
from relax.backends.megatron.adaptive_offload_submodules import register_offload_adapter


def adapt(layer: MyDecoderLayer, ops: OperatorReplay) -> bool | None:
    if layer.dropout_p:
        return None
    ops.bind(layer, "gemm", ops.wrap("projection", layer.gemm))
    return True


register_offload_adapter(MyDecoderLayer, adapt, replay=True)
```

- 只包自定义 `autograd.Function.forward` 内部的纯计算。保持 `apply`、`ctx.save_for_backward`、反向元数据和原生 `backward` 在每次重放中生效。直接返回脱离计算图的模块输出会切断梯度。
- 工厂用 `ops.bind` 暂存替换，支持时返回 `True`，不支持返回 `None`。每层的候选名稳定、唯一，每次前向只调用一次。保留原函数供未命中时调用，避免从已替换的属性递归调用。
- 将随机数消耗、TP/CP/EP 通信、路由、状态更新留在 `ops.wrap` 外。只复用可连续存放、无需维持别名关系的结果。相同 shape 无法保证专家分组或 token 顺序一致。不要在热路径用 `.item()` 或 `.tolist()` 检查 GPU 内容。

复杂算子参考 `bind_qwen4` 的 `ops.declare` 和 [运行时](../../relax/backends/megatron/adaptive_offload_runtime.py) 的 `hit/read/finish`。先明确缓存内容和命中时必须恢复的状态，不能保证等价时保留原计算。

| 场景 | 参考实现与检查点 |
| --- | --- |
| 反向依赖多个输出 | `_triton_fwd` 同时保留输出、residual 和 LSE，重放时用当前 Q/K/V 重建 `ctx`。 |
| 专家分组动态变化 | `_expert_gemm` 核对 splits 和输出形状，命中后写回调用方缓冲区。`dynamic=True, copies=2` 计入大小波动和额外拷贝。 |
| 依赖其他候选 | `_cached_topk` 依赖 router 命中。先声明 router，再用 `requires="router"` 声明 topk。只复用索引，用当前 scores 做 gather 保留梯度。 |
| 复用会跳过通信 | `_project` 声明 `collective=True`，各 rank 必须一致命中或一致重放，禁止单卡自行回退。 |

## 拆分通用候选

用 `register_offload_adapter(ModuleType, adapter)` 匹配边界内模块的精确类型。`adapter(module, original, wrap)` 返回等价的边界函数，或返回 `None` 沿用默认边界。`original` 可能是整段 Megatron 子层，包含归一化和残差。按原签名传入参数，保留返回结构、RNG 和通信顺序。使用 `wrap("project", fn)` 标记互不重叠、各执行一次的区域。组拆分后，未包裹的代码会保留计算图，需计入峰值显存。不要自行安装 saved-tensor hooks。

## 验证

1. 参考 [投影算子注册示例](../../tests/cpu/backends/megatron/test_adaptive_offload_registration.py) 和 [调度回归](../../tests/cpu/backends/megatron/test_adaptive_offload_plan.py)，用未接入的原生路径作对照。固定权重、输入、随机状态和上游梯度，对比输出、输入梯度及参数梯度。覆盖实际命中和一次有针对性的回退，例如路由变化或预算不足。上例每个微批命中时只做一次前向 GEMM，未命中时在 checkpoint 重放中再做一次，两条路径都执行原生反向。
2. 在具备依赖的环境中从仓库根目录执行相关用例。GPU 上再验证真实搬运与缓冲区复用，涉及通信时在目标并行拓扑上检查各 rank 的选择和执行顺序。

   ```bash
   CUDA_VISIBLE_DEVICES="" pytest -q tests/cpu/backends/megatron/test_adaptive_offload_{registration,plan}.py tests/cpu/backends/megatron/test_qwen4_offload_adapter.py
   pytest -q tests/backends/megatron/test_adaptive_offload_gpu.py
   ```

3. 有授权和硬件时，在模型、数据、并行度及内存预算相同的条件下对比接入前后。排除前三步校准、影子校验和采集 profile 的步。结合 `ADAPTIVE_OFFLOAD_PLAN`、`ADAPTIVE_OFFLOAD_SHADOW`、`ADAPTIVE_OFFLOAD_ACTUAL` 区分计划、拒绝和实际复用。报告稳态秒/步、吞吐、峰值显存、回退与回读等待。标明未验证的配置，短跑 loss 无法证明梯度等价。
