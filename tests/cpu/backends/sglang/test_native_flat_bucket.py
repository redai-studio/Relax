# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater
from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

from relax.backends.sglang import native_flat_bucket as module


@pytest.mark.parametrize("receive_only", [False, True])
def test_native_flat_bucket_reconstructs_mixed_dtype_views(monkeypatch, receive_only):
    values = [
        ("weight", torch.arange(4, dtype=torch.bfloat16).view(2, 2)),
        ("scale", torch.tensor([0, 128, 255, 1], dtype=torch.uint8)),
        ("bias", torch.tensor([-1.25], dtype=torch.float32)),
    ]
    packed = FlattenedTensorBucket(named_tensors=values).get_flattened_tensor()
    names = [name for name, _ in values]
    dtypes = [str(value.dtype).removeprefix("torch.") for _, value in values]
    shapes = [list(value.shape) for _, value in values]
    process_group, broadcasts, loaded = object(), [], []

    def broadcast(buffer, *, src, group):
        assert src == 0 and group is process_group
        broadcasts.append(buffer)
        buffer.copy_(packed)

    monkeypatch.setattr(module.dist, "broadcast", broadcast)
    groups = {"native": process_group}
    if receive_only:
        if not hasattr(WeightUpdater, "receive_weights_from_distributed"):
            pytest.skip("SGLang receives and loads weights in one call")
        method = "_receive_bucketed_weights_from_distributed"
        monkeypatch.setattr(WeightUpdater, method, getattr(WeightUpdater, method))
        module.install_native_flat_bucket()
        model = torch.nn.Module()
        updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=None,
            recapture_cuda_graph=None,
            get_model_runner=None,
            _model_update_group=groups,
        )
        manager = SimpleNamespace(_select_runners=lambda _: [("target", SimpleNamespace(weight_updater=updater))])
        model._relax_native_weight_guard = SimpleNamespace(manager=manager)
        assert module.native_flat_bucket_supported(model)
        loaded = updater.receive_weights_from_distributed(
            names=names, dtypes=dtypes, shapes=shapes, group_name="native", load_format="flattened_bucket"
        )
    else:
        updater = SimpleNamespace(
            device="cpu", _model_update_group=groups, get_model=lambda: SimpleNamespace(load_weights=loaded.extend)
        )
        assert module.receive_flat_bucket(updater, names, dtypes, shapes, "native")[0]
    assert len(broadcasts) == 1 and [name for name, _ in loaded] == names
    for (_, expected), (_, weight) in zip(values, loaded, strict=True):
        assert weight.dtype == expected.dtype and weight.shape == expected.shape
        assert torch.equal(weight.view(torch.uint8), expected.view(torch.uint8))
        assert weight.untyped_storage().data_ptr() == broadcasts[0].data_ptr()
    assert module.aligned_bucket(values)
    assert not module.aligned_bucket([("packed", torch.ones(3, dtype=torch.uint8)), ("scale", torch.ones(1))])
