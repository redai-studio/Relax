# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Frozen vision can bypass extra DP synchronization without removing
wrappers."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


_SOURCE = Path(__file__).resolve().parents[4] / "relax/backends/megatron/conditional_branch_sync.py"
_SPEC = importlib.util.spec_from_file_location("conditional_branch_sync_under_test", _SOURCE)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = torch.nn.ModuleDict({"encoder": torch.nn.Linear(3, 3), "merger": torch.nn.Linear(3, 3)})
        self.calls = 0

    def forward(self, values):
        self.calls += 1
        return values + 1


@pytest.mark.parametrize("trainable_projection", [False, True])
def test_frozen_vision_sync_checks_projection_and_preserves_forward(monkeypatch, trainable_projection):
    model = _Model()
    monkeypatch.setattr(_MODULE, "_is_qwen3vl_with_conditional_vision", lambda _: True)
    monkeypatch.setattr(_MODULE, "_rank0_log_info", lambda _: None)
    _MODULE.install_conditional_branch_sync(
        SimpleNamespace(use_megatron_fsdp=False, overlap_param_gather=True, overlap_grad_reduce=False), model
    )
    wrapper = model.forward
    # Freeze after installation, matching the provider/name-based freeze order.
    for parameter in model.vision_model.parameters():
        parameter.requires_grad_(False)
    if trainable_projection:
        model.vision_model["merger"].weight.requires_grad_(True)
    _MODULE.disable_frozen_conditional_branch_sync(model)
    assert model.forward == wrapper
    assert model._relax_conditional_branch_sync_active is trainable_projection
    if not trainable_projection:
        monkeypatch.setattr(_MODULE, "_first_tensor_device", lambda *_: pytest.fail("extra sync path was entered"))
        values = torch.randn(5, 3)
        torch.testing.assert_close(model(values), values + 1)
        assert model.calls == 1


def test_frozen_vision_does_not_disable_unknown_adapter():
    model = _Model()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model._relax_conditional_branch_sync_installed = True
    model._relax_conditional_branch_sync_active = True
    model._relax_conditional_branch_sync_specs = ("other_branch",)
    _MODULE.disable_frozen_conditional_branch_sync(model)
    assert model._relax_conditional_branch_sync_active


@pytest.mark.parametrize("strategy", ["optim", "optim_grads", "optim_grads_params"])
@pytest.mark.parametrize("overlap_grad_reduce", [False, True])
@pytest.mark.parametrize("has_image", [False, True])
def test_frozen_fsdp_keeps_vision_before_text(monkeypatch, strategy, overlap_grad_reduce, has_image):
    order = []

    class Model(_Model):
        def forward(self, input_ids, pixel_values=None):
            if pixel_values is not None:
                order.append("vision")
                self.vision_model["encoder"](pixel_values)
            order.append("text")
            return input_ids + 1

    model = Model()
    args = SimpleNamespace(
        use_megatron_fsdp=True,
        data_parallel_sharding_strategy=strategy,
        overlap_grad_reduce=overlap_grad_reduce,
        overlap_param_gather=False,
    )
    monkeypatch.delenv("RELAX_DISABLE_VISION_BRANCH_SYNC", raising=False)
    monkeypatch.setattr(_MODULE, "_is_qwen3vl_with_conditional_vision", lambda _: True)
    monkeypatch.setattr(_MODULE, "_run_dummy_vision", lambda model, device: order.append("dummy") or torch.tensor(1.0))
    _MODULE.install_conditional_branch_sync(args, model)
    model.vision_model.requires_grad_(False)
    _MODULE.disable_frozen_conditional_branch_sync(model)

    inputs = torch.randn(2, 3, requires_grad=True)
    output = model(inputs, pixel_values=inputs.detach() if has_image else None)
    assert order == ["vision" if has_image else "dummy", "text"]
    torch.testing.assert_close(output, inputs + 1)
    output.sum().backward()
    torch.testing.assert_close(inputs.grad, torch.ones_like(inputs))


@pytest.mark.parametrize("native", [True, False])
def test_frozen_fsdp_skips_dummy_only_during_embedding_replay(monkeypatch, native):
    import sys

    from relax.distributed.replay_manager.backend import mm_megatron as mm

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = torch.nn.Module()
            self.patch_embed.proj = torch.nn.Linear(3, 3)

        def forward(self, hidden_states, grid_thw):
            return self.patch_embed.proj(hidden_states), []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = Vision()
            self.config = SimpleNamespace(hidden_size=2048, context_parallel_size=1)
            self.vision_transformer_config = SimpleNamespace(
                spatial_merge_size=1, in_channels=3, temporal_patch_size=1, patch_size=1
            )

        if native:

            def _token_embedding(self, input_ids, position_ids):
                return input_ids

            def _combined_embeddings(self, input_ids):
                raise AssertionError("Replay should use the supplied decoder input")

        def forward(self, input_ids, pixel_values=None, image_grid_thw=None, decoder_input=None):
            if decoder_input is not None:
                return decoder_input
            if pixel_values is None:
                return input_ids
            return self.vision_model(pixel_values, image_grid_thw)[0]

    monkeypatch.setattr(sys.modules[__name__], "reorganize_inputs", lambda *_: None, raising=False)
    monkeypatch.setattr(_MODULE, "_is_qwen3vl_with_conditional_vision", lambda _: True)
    monkeypatch.delenv("RELAX_DISABLE_VISION_BRANCH_SYNC", raising=False)
    args = SimpleNamespace(
        use_megatron_fsdp=True,
        data_parallel_sharding_strategy="optim_grads_params",
        overlap_grad_reduce=False,
        overlap_param_gather=False,
    )
    model = Model()
    _MODULE.install_conditional_branch_sync(args, model)
    model.vision_model.requires_grad_(False)
    _MODULE.disable_frozen_conditional_branch_sync(model)
    mm.install_vision_replay(model)
    calls = []
    model.vision_model.patch_embed.proj.register_forward_pre_hook(lambda *_: calls.append("vision"))
    tokens = torch.ones(1, 3)
    image = dict(pixel_values=tokens, image_grid_thw=torch.ones(1, 3))
    payload = mm.VisionReplayInput(torch.zeros(1, 2048), ())
    token = mm._active_reader.set(SimpleNamespace(enabled=True))
    try:
        replay = {"decoder_input": payload.embeddings} if native else {"_relax_mm_embedding_replay": payload}
        assert model(tokens, **image, **replay) is payload.embeddings
        torch.testing.assert_close(model(tokens), tokens)
        assert calls == []
        with mm.native_vision_forward():
            assert model(tokens) is tokens
            assert calls == ["vision"]
            model(tokens, **image)
            assert calls == ["vision", "vision"]
        model(tokens)
        assert len(calls) == 2
    finally:
        mm._active_reader.reset(token)
    assert model(tokens) is tokens
    assert len(calls) == 3
