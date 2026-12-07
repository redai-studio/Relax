# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json

import pytest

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
