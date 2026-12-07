# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.sglang import shard_p2p_weight_loader as loader
from relax.backends.sglang.weight_loader import (
    COLOCATE_NIXL_LOADER,
    normalize_shard_control_response,
    shard_probe_commands,
)


@pytest.mark.parametrize("persistent_targets", [None, False, True])
def test_shard_probe_addresses_every_tp_rank_and_preserves_target_mode(persistent_targets):
    def serialize(values, *, output_str):
        ((header, tensor),) = values
        assert output_str and tensor.numel() == 0
        return json.loads(header)

    commands = shard_probe_commands(serialize, "session", 3, 2, persistent_targets=persistent_targets)
    assert [command["tp_rank"] for command in commands] == [0, 1]
    for command in commands:
        assert command["op"] == "probe_nixl" and command["geometry"] == {"tp_size": 2}
        assert command["session"] == "session" and command["engine"] == 3 and command["version"] == 0
        if persistent_targets is None:
            assert "persistent_targets" not in command
        else:
            assert command["persistent_targets"] is persistent_targets


def test_dp_control_requires_agreement_between_schedulers():
    reply = '{"shard_p2p_nixl_capabilities":[{"supported":true}]}'
    response = {"success": True, "message": f"{reply} | {reply}"}
    assert normalize_shard_control_response(response, COLOCATE_NIXL_LOADER)["message"] == reply
    response["message"] += ' | {"shard_p2p_nixl_capabilities":[{"supported":false}]}'
    with pytest.raises(ValueError, match="schedulers disagree"):
        normalize_shard_control_response(response, COLOCATE_NIXL_LOADER)


def test_cold_plan_registers_only_remote_span_and_reuses_it(monkeypatch):
    monkeypatch.setenv("RELAX_COLOCATE_PINNED_NIXL_TARGET", "1")
    original_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: original_empty(*a, **(kw | {"pin_memory": False})))
    agent = SimpleNamespace(get_reg_descs=lambda values: values, register_memory=Mock(), deregister_memory=Mock())
    state = dict(
        nixl_agent=agent,
        delivery=dict(routes=dict(nixl=["r"])),
        writes=[dict(id="r", param="w", dst_offset=8, rows=2, dst_stride=8, row_bytes=4)],
    )
    loader._prefetch_pinned_targets(state, {"w": torch.empty(12, dtype=torch.bfloat16)})
    pinned = loader._finish_pinned_prefetch(state)
    assert pinned.sizes == {"w": 24} and pinned.spans == {"w": (8, 20)}
    assert pinned.buffer.numel() == 8
    assert loader._finish_pinned_prefetch(state) is pinned
    agent.register_memory.assert_called_once()
    assert "pinned_future" not in state and "pinned_pool" not in state
    pinned.registration.release()
    agent.deregister_memory.assert_called_once()


@pytest.mark.parametrize("enabled,remote", [(False, True), (True, False)])
def test_unused_cold_plan_does_not_start_allocation(monkeypatch, enabled, remote):
    monkeypatch.setenv("RELAX_COLOCATE_PINNED_NIXL_TARGET", str(int(enabled)))
    state = dict(nixl_agent=object(), delivery=dict(routes=dict(nixl=["remote"] if remote else [])))
    loader._prefetch_pinned_targets(state, {})
    assert "pinned_future" not in state and "pinned_pool" not in state
