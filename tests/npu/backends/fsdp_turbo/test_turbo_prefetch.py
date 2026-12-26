# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from relax.backends.fsdp_turbo.model_utils import _configure_qwen4_forward_prefetch


def test_qwen_prefetch_follows_text_and_expert_order(monkeypatch):
    from fsdp_turbo.distributed.fully_shard_parallel import fully_shard_parallel as fsp
    from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig

    waits = []
    prefetched = []

    class Unit(nn.Module):
        def set_modules_to_forward_prefetch(self, targets):
            self.targets = targets

        def set_modules_to_backward_prefetch(self, targets):
            self.backward_targets = targets

        def forward(self):
            prefetched.extend(self.targets)

    root = nn.Module()
    model = root.model = nn.Module()
    vision = model.visual = Unit()
    vision.block = Unit()
    language = model.language_model = Unit()
    embed = language.embed_tokens = Unit()
    model.get_input_embeddings = lambda: embed
    language.layers = nn.ModuleList([Unit(), Unit()])
    first, second = language.layers
    first.experts = nn.Module()
    root.lm_head = Unit()
    plan = FSDPPlanConfig(
        apply_modules={name: {} for name, unit in root.named_modules() if isinstance(unit, Unit)},
        num_to_forward_prefetch=1,
        num_to_backward_prefetch=1,
        prefetch_wait_a2a=True,
    )
    ep = SimpleNamespace(apply_efsdp_modules={"model.language_model.layers.0.experts": {}})
    # Isolate the device sharding boundary while running Turbo's real ownership and hook registration.
    strategy = SimpleNamespace(get_unified_fully_shard_fn=lambda: lambda module, **kwargs: None)
    monkeypatch.setattr(fsp, "get_fsdp_strategy", lambda impl: strategy)
    monkeypatch.setattr(fsp, "_get_module_state", lambda module: object())
    monkeypatch.setattr(fsp, "wait_last_expert_a2a_before_prefetch", waits.append)
    fsp.fully_shard_parallel_modules(root, None, plan, ep)
    _configure_qwen4_forward_prefetch(root, SimpleNamespace(fsdp_plan=plan, ep_plan=ep))

    for multimodal in (False, True):
        prefetched.clear()
        waits.clear()
        embed()
        if multimodal:
            vision()
            vision.block()
        language()
        first()
        second()
        root.lm_head()
        assert prefetched[0] is language
        assert vision not in prefetched
        assert (vision.block in prefetched) == multimodal
        assert first in prefetched and first.experts in first.targets
        assert waits == [second, root.lm_head]
    assert second.backward_targets == [first]


@pytest.mark.parametrize("forward_depth", [0, 1])
def test_moe_backward_prefetch_uses_nearest_sharded_layer(monkeypatch, forward_depth):
    from fsdp_turbo.distributed.fully_shard_parallel import fully_shard_parallel as fsp
    from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig

    unsharded = []

    class Unit(nn.Module):
        def set_modules_to_forward_prefetch(self, targets):
            self.forward_targets = targets

        def set_modules_to_backward_prefetch(self, targets):
            self.backward_targets = targets

    root = nn.Module()
    model = root.model = nn.Module()
    language = model.language_model = Unit()
    language.layers = nn.ModuleList([Unit(), Unit()])
    model.get_input_embeddings = lambda: None
    first, second = language.layers
    for layer in language.layers:
        layer.mlp = nn.Identity()
        layer.mlp.experts = nn.Module()

    def module_state(unit):
        group = SimpleNamespace(use_training_state=nullcontext, unshard=lambda: unsharded.append(unit))
        return SimpleNamespace(_fsdp_param_group=group)

    plan = FSDPPlanConfig(
        apply_modules={name: {} for name, unit in root.named_modules() if isinstance(unit, Unit)},
        num_to_forward_prefetch=forward_depth,
        num_to_backward_prefetch=1,
        backward_prefetch_on_moe_input=True,
    )
    ep = SimpleNamespace(apply_efsdp_modules={"model.language_model.layers.{*}.mlp.experts": {}})
    strategy = SimpleNamespace(get_unified_fully_shard_fn=lambda: lambda module, **kwargs: None)
    monkeypatch.setattr(fsp, "get_fsdp_strategy", lambda impl: strategy)
    monkeypatch.setattr(fsp, "_get_module_state", module_state)
    fsp.fully_shard_parallel_modules(root, None, plan, ep)
    _configure_qwen4_forward_prefetch(root, SimpleNamespace(fsdp_plan=plan, ep_plan=ep))

    second.mlp(torch.ones(1, requires_grad=True)).sum().backward()
    assert unsharded == [first.mlp.experts, first]
