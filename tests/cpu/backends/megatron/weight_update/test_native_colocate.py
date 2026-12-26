# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.megatron.weight_update.utils import (
    agree_actor_weight_retention,
    validate_sglang_weight_sync_support,
)
from relax.backends.sglang.weight_loader import NATIVE_SYNC_FENCE_LOADER, fence_native_weights
from relax.utils.training.tensor_backuper import _TensorBackuperNormal


@pytest.mark.parametrize("supports_fence", [False, True])
def test_cold_receiver_can_fall_back_but_live_receiver_cannot_lose_its_fence(monkeypatch, supports_fence):
    quantization = {"quant_method": "fp8"}
    receiver = {
        "device": "cuda",
        "tp_size": 1,
        "custom_weight_loader": [NATIVE_SYNC_FENCE_LOADER] if supports_fence else [],
        "quantization_config": quantization,
    }
    reason = validate_sglang_weight_sync_support(
        ["node"], ["node"], [1], [0], [receiver], 1, quantization_config=quantization
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    assert agree_actor_weight_retention(True, [(reason, False)], None) is supports_fence
    if not supports_fence:
        with pytest.raises(RuntimeError, match="lost its capability"):
            agree_actor_weight_retention(True, [(reason, True)], None)


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_receiver_fence_waits_for_cuda_reads(monkeypatch, device_type):
    raw_get_device_module = getattr(torch.get_device_module, "__wrapped__", torch.get_device_module)
    monkeypatch.setattr(torch, "get_device_module", raw_get_device_module)
    cuda_module = ModuleType("torch.cuda")
    cuda_synchronize = Mock()
    cuda_module.synchronize = cuda_synchronize
    monkeypatch.setattr(torch, "cuda", cuda_module)
    npu_module = ModuleType("torch.npu")
    npu_synchronize = Mock()
    npu_module.synchronize = npu_synchronize
    monkeypatch.setattr(torch, "npu", npu_module, raising=False)
    monkeypatch.setitem(sys.modules, "torch.npu", npu_module)
    monkeypatch.setattr(
        torch._C, "_accelerator_getAccelerator", lambda: SimpleNamespace(type=device_type), raising=False
    )
    monkeypatch.setattr(torch._C, "_get_accelerator", lambda: SimpleNamespace(type=device_type), raising=False)
    cache_clear = getattr(raw_get_device_module, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()
    try:
        with pytest.raises(ValueError):
            fence_native_weights(None, [("weight", torch.ones(1))])
        cuda_synchronize.assert_not_called()
        npu_synchronize.assert_not_called()
        fence_native_weights(None, [])
    finally:
        if cache_clear is not None:
            cache_clear()
    if device_type == "cuda":
        cuda_synchronize.assert_called_once_with()
        npu_synchronize.assert_not_called()
    else:
        npu_synchronize.assert_called_once_with()
        cuda_synchronize.assert_not_called()


def test_actor_cpu_backup_is_published_only_when_complete():
    initial = torch.arange(4).float()
    backup = _TensorBackuperNormal(lambda: [("weight", initial)])
    backup.get("actor")["weight"] = initial.clone()
    backup.mark_actor_backup_pending()
    with pytest.raises(RuntimeError, match="awaiting completion"):
        backup.copy(src_tag="actor", dst_tag="actor")
    with pytest.raises(ValueError, match="shape/dtype"):
        backup.reuse_actor_cpu_backup({"weight": torch.zeros(5)})
    with pytest.raises(RuntimeError, match="awaiting completion"):
        backup.get("actor")
    snapshot = {"weight": initial + 1}
    backup.reuse_actor_cpu_backup(snapshot)
    assert backup.get("actor") is snapshot
