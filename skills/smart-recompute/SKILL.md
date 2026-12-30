---
name: smart-recompute
description: 给 Relax Megatron 的 PP1 智能重算接入新算子或子模块，用 offload 静态指定 CPU 卸载、GPU 常驻或重算，并验证输出与梯度。
---

# 给智能重算接入算子

先追踪目标算子的前向、重放和反向依赖，确认 `--adaptive-activation-offload` 的 [PP1、BF16 和 full/uniform 限制](../../relax/utils/arguments.py)。在各 rank 首次安装运行时前，按精确类型注册一次。模型专属实现放在模型目录。

## 注册时选策略

[`offload`](../../relax/backends/megatron/adaptive_offload_ops.py) 只影响作用域内的注册，可嵌套，退出后恢复外层策略。不要在 `forward` 中切换。

- `recompute` 为默认值，重放时执行原计算。
- `resident` 将张量留在 GPU，按实际用量占显存。
- `cpu` 从源张量直接异步拷到锁页内存，反向按需预取。激活走 DMA，路由等小元数据可走 SM 通道。`--checkpoint-offload-mib` 控制每卡锁页池，容量不足会报错。

`--activation-gpu-pool-gib` 用作前向在途字节预算和反向预取上限，不预分配 GPU 池。超预算时前向排队，反向按需取回。常驻张量、单次大张量和反向实际使用的显存可能超过这个值。

## 复用算子输出

在 decoder 层注册 `replay=True`。例如 `Projection.apply(x, weight, self.gemm)` 中，`Projection.forward` 保存输入和权重后调用 `gemm`。只包装这个返回单张量的纯计算，保留原生 `apply`、`ctx` 和反向。

```python
from relax.backends.megatron.adaptive_offload_ops import OperatorReplay, offload
from relax.backends.megatron.adaptive_offload_submodules import register_offload_adapter


def bind(layer: MyDecoderLayer, ops: OperatorReplay) -> bool | None:
    if layer.dropout_p:
        return None
    with offload("cpu"):
        ops.bind(layer, "gemm", ops.wrap("projection", layer.gemm))
    return True


register_offload_adapter(MyDecoderLayer, bind, replay=True)
```

多输出参考 [Qwen 适配](../../relax/models/qwen3_8/adaptive_offload.py)。在 `with offload("cpu")` 内用 `key = ops.declare("core")` 声明一次。`replay and runtime.hit(key)` 时用 `runtime.read(key)` 恢复输出和反向辅助量，其他情况执行原计算并调用 `runtime.finish(key, replay, (out, residual, lse))`。复用会跳过通信时声明 `collective=True`，所有参与 rank 必须一致命中或一致重放。

## 管理子模块的反向激活

[通用适配](../../relax/backends/megatron/adaptive_offload_submodules.py) 用 `saved_tensors_hooks` 保存反向所需张量。通过 `register_offload_adapter(ModuleType, adapter)` 注册。在 `adapter(module, original, wrap)` 的 `with offload("cpu")` 内调用 `wrapped = wrap("project", fn)`，用它构造与原边界等价的函数并返回。不支持时返回 `None`。保留归一化、残差、RNG 和通信顺序。

两种路径在同一 checkpoint 组内互斥。每层使用唯一名称，每个区域只执行一次。禁止原地修改已保存的张量或其别名，异步搬运期间源数据必须保持不变。不能保证路由、状态或通信一致时保留重算。

## 验证

```bash
CUDA_VISIBLE_DEVICES="" pytest -q tests/cpu/backends/megatron/test_adaptive_offload_*.py tests/cpu/backends/megatron/test_qwen4_offload_adapter.py
pytest -q tests/backends/megatron/test_adaptive_offload_gpu.py
```

用相同权重、输入、随机状态和上游梯度对照原生重算，比较输出、输入和参数梯度。跨微批换输入，检查命中时少一次前向计算。用真实 GPU 验证异步搬运和预取，涉及通信时在目标拓扑核对各 rank 的执行顺序。
