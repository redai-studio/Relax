# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch

from tests.backends.sglang.weight_loading_utils import (
    load_triton_weights,
    packed_layer,
    reload_packed_weights,
    repack_method,
    triton_experts,
)


def test_mxfp4_triton_reload_preserves_runtime_storage_and_updates_values() -> None:
    with triton_experts("cpu") as (method, layer):
        assert torch.all(layer.w13_weight_bias == 0)
        assert torch.all(layer.w2_weight_bias == 0)
        runtime = dict(layer.named_parameters())
        pointers = {name: param.data_ptr() for name, param in runtime.items()}
        for name in ("w13_weight", "w2_weight"):
            loader = layer._mxfp4_pristine_params[name]
            assert loader is not runtime[name]
            assert loader.data_ptr() == pointers[name]

        # E2M1 codes 4 and 6 represent 2 and 4, UE8M0 exponents have bias 127.
        for byte, exponent, expected in [(0x04, 128, 4), (0x06, 126, 2)]:
            load_triton_weights(method, layer, byte, exponent)
            method.process_weights_after_loading(layer)
            assert {name: param.data_ptr() for name, param in layer.named_parameters()} == pointers
            assert all(getattr(layer, name) is param for name, param in runtime.items())
            assert torch.all(layer.w13_weight_bias == 0)
            assert torch.all(layer.w2_weight_bias == 0)
            assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.bfloat16
            assert not hasattr(layer, "w13_weight_scale")
            assert not hasattr(layer, "w2_weight_scale")
            # The low nibble is unpacked first. The high nibble encodes signed zero.
            for weight, value in ((layer.w13_weight, expected), (layer.w2_weight, -expected)):
                assert torch.all(weight[..., 0::2] == value)
                assert torch.all(weight[..., 1::2] == 0)


@pytest.mark.parametrize("backend", ["sm90", "deep_gemm", "megamoe"])
def test_mxfp4_reload_preserves_runtime_storage_and_updates_values(backend: str) -> None:
    method, layer = repack_method(backend), packed_layer()
    method.process_weights_after_loading(layer)
    runtime = dict(layer.named_parameters())
    pointers = {name: param.data_ptr() for name, param in runtime.items()}
    workspace = layer.workspace
    for prefix in ("w13", "w2"):
        loader_weight = layer._mxfp4_pristine_params[f"{prefix}_weight"]
        target = runtime[f"{prefix}_weight"]
        assert loader_weight.data_ptr() == target.data_ptr()
        assert loader_weight is not target

    for value in (3, 5):
        reload_packed_weights(method, layer, value)
        method.process_weights_after_loading(layer)
        # A duplicate postprocess must not quantize/reorder runtime data again.
        method.process_weights_after_loading(layer)
        assert {name: param.data_ptr() for name, param in layer.named_parameters()} == pointers
        assert all(getattr(layer, name) is param for name, param in runtime.items())
        assert layer.workspace is workspace
        assert torch.all(layer.w13_weight_bias == 0)
        expected = value if method.use_deep_gemm else (value + 1) * 2
        assert torch.all(layer.w13_weight == expected)
        if method.use_deep_gemm:
            assert layer.w13_weight_scale.dtype == torch.int32
            assert torch.all(layer.w13_weight_scale == (128 + value) * 4)
        if backend == "megamoe":
            assert layer.mega_l1_weights[0].data_ptr() == layer.w13_weight.data_ptr()
            assert layer.mega_l1_weights[1].data_ptr() == layer.w13_weight_scale.data_ptr()
            assert layer.mega_l2_weights[0].data_ptr() == layer.w2_weight.data_ptr()


def test_mxfp4_reload_resets_discarded_padding_and_bias() -> None:
    method, layer = repack_method("sm90"), packed_layer()
    method.with_bias = True
    layer.w13_weight_bias.fill_(2)
    method.process_weights_after_loading(layer)
    # Emulate sleep discarding the serialized buffers, including unpushed bias.
    for param in layer._mxfp4_pristine_params.values():
        param.fill_(77)
    method.restore_weights_before_loading(layer)
    assert torch.all(layer.w13_weight == 0)
    assert torch.all(layer.w13_weight_scale == 127)
    assert torch.all(layer.w13_weight_bias == 2)
    assert torch.all(layer.w2_weight_bias == 0)


def test_mxfp4_reload_invalidates_discarded_flashinfer_permutations(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.srt.layers.quantization import mxfp4

    method, layer = repack_method("sm90"), packed_layer()
    method.process_weights_after_loading(layer)
    caches = [{}, {}]
    monkeypatch.setattr(mxfp4, "_flashinfer_mxfp4_permute_indices_cache", caches[0])
    monkeypatch.setattr(mxfp4, "_flashinfer_mxfp4_permute_indices_device_cache", caches[1])
    for cache in caches:
        cache["discarded"] = torch.zeros(8, dtype=torch.int64)
    method.restore_weights_before_loading(layer)
    assert all(not cache for cache in caches)
    # A repeated restore inside the same upload must not invalidate fresh indices.
    for cache in caches:
        cache["fresh"] = torch.arange(8)
    method.restore_weights_before_loading(layer)
    assert all("fresh" in cache for cache in caches)


def test_mxfp4_loading_storage_reuse_checks_offset_and_capacity() -> None:
    method = repack_method("sm90")
    layer = torch.nn.Module()
    loader = torch.nn.Parameter(torch.zeros(4, dtype=torch.uint8), requires_grad=False)
    layer._mxfp4_pristine_params = {"w13_weight": loader}
    allocation = torch.zeros(8, dtype=torch.int32)
    target = allocation[2:4]
    layer._mxfp4_runtime_params = {"w13_weight": target}
    method._reuse_mxfp4_loading_storage(layer)
    assert loader.data_ptr() == target.data_ptr()
    assert loader.dtype == torch.uint8
    assert loader.shape == (4,)
    # A broadcast view's logical numel does not describe its storage capacity.
    small = torch.zeros(1, dtype=torch.uint8).expand(4)
    layer._mxfp4_runtime_params["w13_weight"] = small
    previous_ptr = loader.data_ptr()
    method._reuse_mxfp4_loading_storage(layer)
    assert small.untyped_storage().nbytes() == 1
    assert loader.data_ptr() == previous_ptr


def test_mxfp4_reload_rejects_changed_runtime_layout() -> None:
    method, layer = repack_method("sm90"), packed_layer()
    method.process_weights_after_loading(layer)
    pack = method._process_mxfp4_weights_after_loading

    def changed_pack(layer: torch.nn.Module) -> None:
        pack(layer)
        layer.w13_weight.data = layer.w13_weight.data[:, :2].contiguous()

    method._process_mxfp4_weights_after_loading = changed_pack
    reload_packed_weights(method, layer, 3)
    with pytest.raises(RuntimeError, match="runtime layout changed"):
        method.process_weights_after_loading(layer)
