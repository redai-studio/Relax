# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""MoE weight reloads and native/legacy weight update sessions."""

from __future__ import annotations

from importlib.util import find_spec
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
if find_spec("sglang") is None:
    pytest.skip("SGLang is not installed", allow_module_level=True)


@pytest.mark.parametrize(
    "backend,weight_name,is_gated",
    [("flashinfer_trtllm", "w13_weight", True), ("flashinfer_trtllm_routed", "w2_weight", False)],
)
def test_bf16_moe_hot_copy_preserves_storage(backend: str, weight_name: str, is_gated: bool) -> None:
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
    from sglang.srt.runtime_context import get_flags

    from tests.backends.sglang.weight_loading_utils import empty_module

    layer = empty_module(FusedMoE)
    layer.num_local_experts = 2
    layer.hidden_size = 128
    layer.intermediate_size_per_partition = 256
    layer.moe_runner_config = SimpleNamespace(is_gated=is_gated)
    layer.runner_backend = MoeRunnerBackend(backend)
    layer._set_runner_flags()
    with get_flags().moe.override(runner_backend=layer.runner_backend):
        method = UnquantizedFusedMoEMethod(use_flashinfer_trtllm_moe=layer.use_flashinfer_trtllm_moe)

    # Supply a non-self-inverse FlashInfer row order. SGLang must undo it and the column blocking.
    method._trtllm_bf16_row_permutation = lambda layer, name, tile: torch.arange(tile.shape[0]).roll(1)
    restore = method.maybe_restore_flashinfer_trtllm_bf16_weight_shape_for_load
    if weight_name == "w13_weight":
        shape = (2, 256 * (2 if is_gated else 1), 128)
    else:
        shape = (2, 128, 256)
    expected = torch.arange(shape[0] * shape[1] * shape[2]).reshape(shape).remainder(127).to(torch.bfloat16)

    def blocked(tensor):
        return torch.stack(tensor.roll(1, dims=1).split(64, dim=2), dim=1)

    param = torch.nn.Parameter(blocked(expected.clone()), requires_grad=False)
    pointer = param.data_ptr()
    previous = expected
    for value in (1, 3):
        restore(layer, param, f"model.layers.0.mlp.experts.{weight_name}")
        assert layer._relax_trtllm_bf16_needs_repack
        assert tuple(param.shape) == shape
        assert param.data_ptr() == pointer
        torch.testing.assert_close(param, previous, rtol=0, atol=0)
        param.copy_(expected + value)
        # Later buckets must not reinterpret or overwrite the values already copied.
        restore(layer, param, f"model.layers.0.mlp.experts.{weight_name}")
        torch.testing.assert_close(param, expected + value, rtol=0, atol=0)
        assert param.data_ptr() == pointer
        previous = expected + value
        packed = blocked(previous)
        param.data = param.data.reshape_as(packed)
        param.copy_(packed)


def _manager(target, draft):
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
    from sglang.srt.runtime_context import get_parallel

    with get_parallel().override(tp_group=SimpleNamespace(cpu_group=object())):
        return SchedulerWeightUpdaterManager(
            tp_worker=SimpleNamespace(
                weight_update_runners=lambda: [("target", target)], deserialize_own_rank=lambda value: value
            ),
            draft_worker=SimpleNamespace(weight_update_runners=lambda: [("draft", draft)]),
            memory_saver_adapter=None,
            flush_cache=None,
            is_fully_idle=None,
            scheduler=SimpleNamespace(
                wait_for_launched_forward=lambda: None,
                record_weight_version_change=lambda new_version: None,
            ),
        )


def test_bf16_moe_legacy_resume_repacks_once() -> None:
    layer = torch.nn.Module()
    layer._relax_trtllm_bf16_needs_repack = True
    layer.register_parameter("weight", torch.nn.Parameter(torch.arange(64.0).reshape(1, 8, 8), requires_grad=False))
    pointer = layer.weight.data_ptr()
    calls = []

    def pack(module):
        calls.append(module)
        module.weight.data = module.weight.reshape(1, 2, 4, 8)
        module._relax_trtllm_bf16_needs_repack = False

    layer.quant_method = SimpleNamespace(process_weights_after_loading=pack)
    untouched = torch.nn.Module()
    untouched.quant_method = SimpleNamespace(
        process_weights_after_loading=lambda module: pytest.fail("unmodified layer")
    )
    manager = _manager(
        SimpleNamespace(model=torch.nn.Sequential(layer)), SimpleNamespace(model=torch.nn.Sequential(untouched))
    )
    manager.finalize_pending_bf16_weights()
    manager.finalize_pending_bf16_weights()
    assert calls == [layer]
    assert tuple(layer.weight.shape) == (1, 2, 4, 8)
    assert layer.weight.data_ptr() == pointer
    torch.testing.assert_close(layer.weight.flatten(), torch.arange(64.0), rtol=0, atol=0)


_NAMES = ("w13_weight_packed", "w13_weight_scale", "w2_weight_packed", "w2_weight_scale")


def _scheme():
    from compressed_tensors import CompressionFormat
    from compressed_tensors.quantization import QuantizationArgs
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_mxint4_moe import (
        CompressedTensorsMxInt4MoE,
    )
    from sglang.srt.runtime_context import get_flags

    config = SimpleNamespace(quant_format=CompressionFormat.pack_quantized.value)
    weights = QuantizationArgs(num_bits=4, strategy="group", group_size=32, symmetric=True)
    with get_flags().moe.override(runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM):
        scheme = CompressedTensorsMxInt4MoE(config, weights)
    scheme._cache_permute_indices["stale"] = torch.tensor([99])
    scheme.calls = 0

    def prepare(w13, w2, s13, s2, num_experts):
        assert not scheme._cache_permute_indices
        scheme._cache_permute_indices["temporary"] = torch.arange(4)
        scheme.calls += 1
        return _converted(w13, w2, s13, s2)

    scheme.prepare_static_weights_for_kernel = prepare
    layer = torch.nn.Module()
    loader = object()
    scheme.create_weights(layer, 2, 256, 128, torch.bfloat16, weight_loader=loader)
    return scheme, layer, loader


def _converted(w13, w2, s13, s2):
    # Stand in for the kernel-specific layout conversion with a different shape and dtype.
    return (
        w13.clone().view(torch.uint8).flatten(1),
        s13.clone().flatten(1),
        w2.clone().view(torch.uint8).flatten(1),
        s2.clone().flatten(1),
    )


def _fill(layer, value: int) -> None:
    for name in _NAMES:
        getattr(layer, name).data.fill_(value)


def test_mxint4_three_updates_preserve_loader_and_runtime_identity() -> None:
    scheme, layer, loader = _scheme()
    serialized = dict(layer._mxint4_serialized_params)
    metadata_params = {name: getattr(layer, name) for name in ("w13_weight_shape", "w2_weight_shape")}
    runtime = None
    pointers = None
    for cycle in range(3):
        scheme.restore_weights_before_loading(layer)
        assert all(getattr(layer, name) is param for name, param in serialized.items())
        assert all(param.weight_loader is loader for param in serialized.values())
        _fill(layer, cycle + 1)
        # A second restore between buckets must leave already received values intact.
        scheme.restore_weights_before_loading(layer)
        assert torch.all(layer.w13_weight_packed == cycle + 1)
        expected = _converted(
            layer.w13_weight_packed, layer.w2_weight_packed, layer.w13_weight_scale, layer.w2_weight_scale
        )
        scheme.process_weights_after_loading(layer)
        if runtime is None:
            runtime = dict(layer._mxint4_runtime_params)
            pointers = {name: param.data_ptr() for name, param in runtime.items()}
        for name, value in zip(_NAMES, expected, strict=True):
            assert getattr(layer, name) is runtime[name]
            assert getattr(layer, name).data_ptr() == pointers[name]
            torch.testing.assert_close(getattr(layer, name), value, rtol=0, atol=0)
        assert not layer._mxint4_loading
        assert not scheme._cache_permute_indices
        scheme.process_weights_after_loading(layer)
        assert scheme.calls == cycle + 1
    for name, param in metadata_params.items():
        assert getattr(layer, name) is param
        assert param.weight_loader is loader


def test_mxint4_conversion_failure_keeps_serialized_state_for_retry() -> None:
    scheme, layer, _ = _scheme()
    _fill(layer, 1)
    scheme.process_weights_after_loading(layer)
    scheme.restore_weights_before_loading(layer)
    _fill(layer, 2)
    runtime_before = {name: param.clone() for name, param in layer._mxint4_runtime_params.items()}
    prepare = scheme.prepare_static_weights_for_kernel

    def fail(*args, **kwargs):
        scheme._cache_permute_indices["failed"] = torch.arange(4)
        raise RuntimeError("conversion failed")

    scheme.prepare_static_weights_for_kernel = fail
    with pytest.raises(RuntimeError, match="conversion failed"):
        scheme.process_weights_after_loading(layer)
    assert layer._mxint4_loading
    assert not scheme._cache_permute_indices
    assert all(getattr(layer, name) is param for name, param in layer._mxint4_serialized_params.items())
    for name, value in runtime_before.items():
        torch.testing.assert_close(layer._mxint4_runtime_params[name], value, rtol=0, atol=0)
    scheme.prepare_static_weights_for_kernel = prepare
    scheme.process_weights_after_loading(layer)
    assert not layer._mxint4_loading


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.managers import mm_schedule
    from sglang.srt.model_executor.model_runner_components import weight_updater

    from tests.backends.sglang.weight_loading_utils import cpu_weight_runner

    packed_roles = []

    def expert(role: str) -> torch.nn.Module:
        model = torch.nn.Module()
        model.quant_method = UnquantizedLinearMethod()
        model.packed = False

        def pack(module):
            assert not module.packed, f"{role} weights were packed twice"
            module.packed = True
            packed_roles.append(role)

        model.quant_method.process_weights_after_loading = pack
        model.quant_method.restore_weights_before_loading = lambda module: setattr(module, "packed", False)
        model.load_weights = lambda tensors: setattr(model, "packed", False)
        return model

    # Run the scheduler, updater and loader without TP peers, IPC or a shared embedding cache.
    monkeypatch.setattr(torch.distributed, "barrier", lambda *, group: None)
    monkeypatch.setattr(weight_updater, "monkey_patch_torch_reductions", lambda: None)
    monkeypatch.setattr(mm_schedule, "embedding_cache", None)
    with cpu_weight_runner(expert("target")) as target, cpu_weight_runner(expert("draft")) as draft:
        yield _manager(target, draft), target, packed_roles


def _post(manager, *, restore=False, quant=True):
    from sglang.srt.managers.io_struct import PostProcessWeightsReqInput

    return manager.post_process_weights(
        PostProcessWeightsReqInput(restore_weights_before_load=restore, post_process_quantization=quant)
    )


def _load(manager):
    from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput

    return manager.update_weights_from_tensor(
        UpdateWeightsFromTensorReqInput(serialized_named_tensors=[], selector="all", flush_cache=False)
    )


def test_weight_update_protocol_packs_each_cycle_once(session) -> None:
    from sglang.srt.managers.io_struct import BeginWeightUpdateReqInput, EndWeightUpdateReqInput

    manager, _, packed_roles = session
    for cycle in (1, 2):
        assert _post(manager, restore=True, quant=False).success
        assert manager.begin_weight_update(BeginWeightUpdateReqInput()).success
        assert _load(manager).success
        assert _post(manager).success
        assert manager.end_weight_update(EndWeightUpdateReqInput()).success
        assert manager._session is None
        assert packed_roles.count("target") == cycle
        assert packed_roles.count("draft") == cycle


def test_new_weights_invalidate_legacy_postprocessing(session) -> None:
    from sglang.srt.managers.io_struct import BeginWeightUpdateReqInput, EndWeightUpdateReqInput

    manager, _, packed_roles = session
    assert manager.begin_weight_update(BeginWeightUpdateReqInput()).success
    assert _load(manager).success
    assert _post(manager).success
    assert manager._session.post_processed
    assert sorted(packed_roles) == ["draft", "target"]
    assert _load(manager).success
    assert not manager._session.post_processed
    assert manager.end_weight_update(EndWeightUpdateReqInput()).success
    assert packed_roles.count("target") == 2
    assert packed_roles.count("draft") == 2


def test_failed_postprocess_does_not_mark_session_complete(session) -> None:
    from sglang.srt.managers.io_struct import BeginWeightUpdateReqInput

    manager, target, packed_roles = session
    assert manager.begin_weight_update(BeginWeightUpdateReqInput()).success
    target.post_process_weights = lambda **kwargs: (False, "injected failure")
    result = _post(manager)
    assert not result.success
    assert result.message == "injected failure"
    assert not manager._session.post_processed
    assert not packed_roles


@pytest.mark.parametrize("load_format", [None, "flattened_bucket"])
def test_tensor_update_finishes_copy_before_sender_reuses_storage(monkeypatch, load_format):
    from sglang.srt.model_executor.model_runner_components import weight_updater

    from tests.backends.sglang.weight_loading_utils import cpu_weight_runner

    source = torch.arange(4)
    pending, received = [], []
    model = torch.nn.Module()
    model.load_weights = lambda tensors: pending.extend(tensor for _, tensor in tensors)

    def finish_copies():
        received.extend(tensor.clone() for tensor in pending)
        pending.clear()

    # The CPU device boundary models a deferred copy. The actual updater must finish it before replying.
    monkeypatch.setattr(torch.cpu, "synchronize", finish_copies)
    monkeypatch.setattr(weight_updater, "monkey_patch_torch_reductions", lambda: None)
    payload = [("weight", source)]
    if load_format == "flattened_bucket":
        bucket = weight_updater.FlattenedTensorBucket(named_tensors=payload)
        source = bucket.get_flattened_tensor()
        payload = {"flattened_tensor": source, "metadata": bucket.get_metadata()}
    with cpu_weight_runner(model) as runner:
        success, _ = runner.weight_updater.update_weights_from_tensor(payload, load_format=load_format)
        assert success
        source.fill_(-1)
    finish_copies()
    (copied,) = received
    torch.testing.assert_close(copied, torch.arange(4))
