# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Verify the installed Megatron shared-gate publication ordering."""

from types import SimpleNamespace

import pytest
import torch
from megatron.core import utils as megatron_utils
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("gate", [False, True])
def test_gate_publication_precedes_stream_wait(monkeypatch, gate, enabled):
    monkeypatch.setenv("RELAX_SFT_RESIDENT_PARAM_OVERLAP", "1" if enabled else "0")
    assert SharedExpertMLP.shared_gate_param_readiness_version == 1
    events = []
    gate_weight = object()
    current_stream = object()
    monkeypatch.setattr(megatron_utils, "ensure_params_ready", lambda params: events.append(("publish", params)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current_stream)
    instance = SimpleNamespace(
        use_shared_expert_gate=gate,
        gate_weight=gate_weight,
        stream=SimpleNamespace(wait_stream=lambda stream: events.append(("wait", stream))),
    )
    SharedExpertMLP.wait_current_stream(instance)
    assert events == ([("publish", [gate_weight])] if gate and enabled else []) + [("wait", current_stream)]
