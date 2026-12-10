# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Native head eligibility without importing the optional CUDA training
runtime."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture
def heads(monkeypatch):
    class Column(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = None
            self.gather_output = False
            self.config = SimpleNamespace(defer_embedding_wgrad_compute=False)

    class Native(Column):
        pass

    class Adapter(Column):
        pass

    class NativeAdapter(Native):
        pass

    for name in ("megatron", "megatron.core", "megatron.core.tensor_parallel", "megatron.core.transformer"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    layers = ModuleType("megatron.core.tensor_parallel.layers")
    layers.ColumnParallelLinear = Column
    monkeypatch.setitem(sys.modules, layers.__name__, layers)
    native = ModuleType("megatron.core.transformer.linear_cross_entropy")
    native.LinearCrossEntropyModule = Native
    monkeypatch.setitem(sys.modules, native.__name__, native)
    # Load the full implementation without running the GPU-only backend initializer.
    path = Path(__file__).resolve().parents[4] / "relax/backends/megatron/fused_linear_ce.py"
    spec = importlib.util.spec_from_file_location("fused_linear_ce", path)
    fused_linear_ce = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fused_linear_ce)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (10, 0))
    device = torch.device("cuda:0")
    hidden = SimpleNamespace(is_cuda=True, device=device, shape=(8, 1, 64))
    weight = SimpleNamespace(device=device, dtype=torch.bfloat16, ndim=2, shape=(512, 64), is_contiguous=lambda: True)
    return SimpleNamespace(
        supported=lambda layer: fused_linear_ce.supported(layer, hidden, weight),
        weight=weight,
        Column=Column,
        Native=Native,
        Adapter=Adapter,
        NativeAdapter=NativeAdapter,
        module=fused_linear_ce,
    )


def test_native_logits_head_retains_fused_ce_eligibility(heads):
    assert heads.supported(heads.Column())
    assert heads.supported(heads.Native())
    assert not heads.supported(heads.Adapter())
    assert not heads.supported(heads.NativeAdapter())


@pytest.mark.parametrize("guard", ["bias", "hook", "gather_output", "disable_grad_reduce", "defer_wgrad"])
def test_native_head_preserves_fused_ce_safety_guards(heads, guard):
    layer = heads.Native()
    if guard == "bias":
        layer.bias = torch.nn.Parameter(torch.zeros(1))
    elif guard == "hook":
        layer.register_forward_pre_hook(lambda module, inputs: inputs)
    elif guard == "defer_wgrad":
        layer.config.defer_embedding_wgrad_compute = True
    else:
        setattr(layer, guard, True)
    assert not heads.supported(layer)


def test_old_runtime_without_native_head_remains_supported(heads, monkeypatch):
    monkeypatch.delitem(sys.modules, "megatron.core.transformer.linear_cross_entropy")
    assert heads.supported(heads.Column())
    assert not heads.supported(heads.Adapter())


@pytest.mark.parametrize(
    "runtime_available,backend", [(False, "fused_linear_ce"), (True, "fused_linear_ce"), (True, "te")]
)
def test_hopper_requires_quack_epilogue_runtime(heads, monkeypatch, runtime_available, backend):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
    monkeypatch.setattr(heads.module, "_hopper_runtime_available", lambda: runtime_available)
    layer = heads.Native()
    assert heads.supported(layer) is runtime_available
    layer.weight = heads.weight
    layer.gradient_accumulation_fusion = True
    heads.module.enable_mfsdp_persistent_head()
    monkeypatch.setattr(heads.module, "_mfsdp_nonunit_bucket", lambda *args, **kwargs: (object(), 0))
    heads.module.configure_mfsdp_persistent_head(layer, backend=backend)
    assert layer.gradient_accumulation_fusion is (not runtime_available or backend != "fused_linear_ce")


def test_other_architectures_retain_native_head_fallback(heads, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 0))
    assert not heads.supported(heads.Native())
