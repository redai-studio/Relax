# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SGLang v1 host-side Qwen3.8 post-load and EAGLE weight update hooks."""

from types import SimpleNamespace

import pytest
import torch

from tests.backends.sglang.weight_loading_utils import empty_module, qwen38_model


def test_qwen38_dummy_restores_scale_and_builds_hc_cache() -> None:
    from sglang.srt.model_loader.loader import post_load_weights
    from sglang.srt.model_loader.weight_utils import initialize_dummy_weights
    from sglang.srt.runtime_context import get_context

    model = qwen38_model("cpu")
    initialize_dummy_weights(model)
    assert not torch.equal(model.ple.ngram_embedding.weight_scale, torch.ones(1))
    with get_context().override_server_args(load_format="dummy"):
        post_load_weights(model)
        assert model.hc._mix_up_weight_padded is not None
        assert model.ple.ngram_embedding.weight_scale.item() == 1


@pytest.mark.parametrize("load_format", ["auto", "safetensors", "sharded_state", "remote_instance"])
def test_qwen38_real_checkpoint_scale_survives_post_load(load_format: str) -> None:
    from sglang.srt.model_loader.loader import post_load_weights
    from sglang.srt.runtime_context import get_context

    model = qwen38_model("cpu")
    model.ple.ngram_embedding.weight_scale.fill_(0.25)
    with get_context().override_server_args(load_format=load_format):
        post_load_weights(model)
    assert model.ple.ngram_embedding.weight_scale.item() == 0.25


def test_qwen38_reload_finalization_preserves_received_fp8_scale() -> None:
    from sglang.srt.model_loader.loader import post_load_weights
    from sglang.srt.model_loader.weight_utils import initialize_dummy_weights
    from sglang.srt.runtime_context import get_context

    model = qwen38_model("cpu")
    with get_context().override_server_args(load_format="dummy"):
        initialize_dummy_weights(model)
        post_load_weights(model)
        model.ple.ngram_embedding.weight_scale.fill_(0.25)
        model._finalize_fused_in_proj()
    assert model.ple.ngram_embedding.weight_scale.item() == 0.25


def test_qwen38_mtp_post_load_initializes_hc_and_reload_preserves_storage() -> None:
    from sglang.srt.model_loader.loader import post_load_weights
    from sglang.srt.model_loader.weight_utils import initialize_dummy_weights
    from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

    model = empty_module(Qwen4ExpForCausalLMMTP)
    model.hc = qwen38_model("cpu").hc
    initialize_dummy_weights(model)
    assert model.hc._mix_up_weight_padded is None
    post_load_weights(model)
    cache = model.hc._mix_up_weight_padded
    weight = model.hc.input_mix_weight_up.weight
    # Two branches of two rows are interleaved by feature index, with
    # zero padding after the four input channels.
    assert torch.equal(cache[:, :4], weight[[0, 2, 1, 3]])
    assert torch.count_nonzero(cache[:, 4:]) == 0
    received = torch.arange(16, dtype=weight.dtype).reshape(4, 4)
    with torch.no_grad():
        model.hc._load_mix_up_weight(weight, received)
        assert torch.equal(cache[:, :4], received[[0, 2, 1, 3]])
        post_load_weights(model)
    assert model.hc._mix_up_weight_padded.data_ptr() == cache.data_ptr()
    assert torch.equal(cache[:, :4], received[[0, 2, 1, 3]])
    assert torch.count_nonzero(cache[:, 4:]) == 0


def test_eagle_v2_post_process_uses_native_runner_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.srt.managers.io_struct import PostProcessWeightsReqInput
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
    from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater
    from sglang.srt.runtime_context import get_context, get_parallel
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker

    calls = []

    def runner(role: str) -> SimpleNamespace:
        def process_weights(**kwargs: bool) -> tuple[bool, str]:
            calls.append((role, kwargs))
            return True, role + " processed"

        return SimpleNamespace(
            weight_updater=WeightUpdater.__new__(WeightUpdater),
            model=torch.nn.Module(),
            post_process_weights=process_weights,
        )

    target, draft = runner("target"), runner("draft")
    check_cache = WeightUpdater._assert_weight_cache_inactive

    def check_before_update(updater: WeightUpdater, operation: str) -> None:
        check_cache(updater, operation)
        calls.append((updater, operation))

    monkeypatch.setattr(WeightUpdater, "_assert_weight_cache_inactive", check_before_update)
    worker = BaseSpecWorker()
    worker._draft_worker = SimpleNamespace(draft_runners=[draft])
    group = object()
    monkeypatch.setattr(torch.distributed, "barrier", lambda *, group: calls.append(("barrier", group)))
    with (
        get_context().override_server_args(weight_cache_mode="off"),
        get_parallel().override(tp_group=SimpleNamespace(cpu_group=group)),
    ):
        manager = SchedulerWeightUpdaterManager(
            tp_worker=SimpleNamespace(weight_update_runners=lambda: [("target", target)]),
            draft_worker=worker,
            memory_saver_adapter=None,
            flush_cache=None,
            is_fully_idle=None,
        )
        options = {"restore_weights_before_load": True, "post_process_quantization": True}
        result = manager.post_process_weights(PostProcessWeightsReqInput(**options))
    assert result.success
    assert result.message == "draft processed"
    # Both runners must pass the cache guard before either can mutate shared weights.
    assert calls == [
        (target.weight_updater, "post_process_weights"),
        (draft.weight_updater, "post_process_weights"),
        ("target", options),
        ("draft", options),
        ("barrier", group),
    ]


@pytest.mark.parametrize(
    ("session", "options", "expected"),
    [
        (None, {}, (2, 2)),
        ("all", {"disable_draft_model": False}, (2, 2)),
        (None, {"disable_draft_model": True}, (2, 0)),
        ("target", {"disable_draft_model": False}, (2, 0)),
        (None, {"selector": "draft"}, (0, 2)),
    ],
)
def test_eagle_tensor_reload_updates_selected_models(
    monkeypatch: pytest.MonkeyPatch, session: str | None, options: dict, expected: tuple[int, int]
) -> None:
    from unittest.mock import Mock

    from sglang.srt.managers.io_struct import BeginWeightUpdateReqInput, UpdateWeightsFromTensorReqInput
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
    from sglang.srt.model_executor.model_runner_components import weight_updater
    from sglang.srt.runtime_context import get_context, get_parallel
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker

    def runner() -> SimpleNamespace:
        model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(model.weight)
        updater = weight_updater.WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=None,
            recapture_cuda_graph=None,
            get_model_runner=None,
        )
        return SimpleNamespace(model=model, weight_updater=updater)

    target, draft = runner(), runner()
    worker = BaseSpecWorker()
    worker._draft_worker = SimpleNamespace(draft_runners=[draft])
    monkeypatch.setattr(torch.distributed, "barrier", lambda *, group: None)
    monkeypatch.setattr(weight_updater, "monkey_patch_torch_reductions", lambda: None)
    with (
        get_context().override_server_args(weight_cache_mode="off"),
        get_parallel().override(tp_group=SimpleNamespace(cpu_group=object()), tp_rank=0),
    ):
        manager = SchedulerWeightUpdaterManager(
            tp_worker=SimpleNamespace(
                weight_update_runners=lambda: [("target", target)],
                deserialize_own_rank=lambda _: [("weight", torch.tensor([[2.0]]))],
            ),
            draft_worker=worker,
            memory_saver_adapter=None,
            flush_cache=None,
            is_fully_idle=None,
            scheduler=Mock(),
        )
        if session:
            assert manager.begin_weight_update(BeginWeightUpdateReqInput(selector=session)).success
        request = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=[], load_format="direct", flush_cache=False, **options
        )
        assert manager.update_weights_from_tensor(request).success
    assert (target.model.weight.item(), draft.model.weight.item()) == expected
