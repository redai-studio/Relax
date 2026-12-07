# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.sglang import shard_p2p_weight_loader as loader
from relax.backends.sglang.weight_loader import (
    COLOCATE_NIXL_LOADER,
    EXPERT_SLICE_LOADER,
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


@pytest.mark.parametrize("enabled,backend", [(False, "triton"), (True, "auto")])
def test_async_probe_preserves_expert_slice_capability(monkeypatch, enabled, backend):
    from relax.backends.megatron.weight_update.expert_layout import DirectExpertLayout
    from relax.utils import misc

    model = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
    if backend == "auto":
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.moe.utils import MoeRunnerBackend
        from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

        layer = FusedMoE.__new__(FusedMoE)
        torch.nn.Module.__init__(layer)
        method = UnquantizedFusedMoEMethod.__new__(UnquantizedFusedMoEMethod)
        torch.nn.Module.__init__(method)
        method.runner = SimpleNamespace(runner_backend=MoeRunnerBackend.TRITON)
        layer.quant_method = method
        model.add_module("experts", layer)
    model._relax_native_weight_guard = SimpleNamespace(models=[model])
    model._relax_nixl_agent = object()
    args = SimpleNamespace(
        model_path="fixture",
        tp_size=8,
        pp_size=1,
        ep_size=1,
        moe_dp_size=1,
        enable_lora=False,
        speculative_algorithm=None,
        moe_runner_backend=backend,
        disable_shared_experts_fusion=True,
        custom_weight_loader=[EXPERT_SLICE_LOADER] if enabled else [],
    )
    monkeypatch.setattr(
        misc, "get_hf_config", lambda _: SimpleNamespace(num_experts=256, hidden_size=3072, moe_intermediate_size=1024)
    )
    monkeypatch.setattr(torch.version, "cuda", "12.9")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    monkeypatch.setattr(
        torch.distributed, "all_gather_object", lambda result, value, *, group: result.__setitem__(0, value)
    )
    command = dict(op="probe_nixl", geometry=dict(tp_size=args.tp_size), tp_rank=0, persistent_targets=True)
    loader._control_tp(model, [(json.dumps(command), torch.empty(0))], args, 0, None)
    reply = json.loads(model._relax_weight_sync_reply)["shard_p2p_nixl_capabilities"][0]
    assert reply["layout"]["moe_runner_backend"] == "triton"
    assert DirectExpertLayout.from_receiver(reply["layout"]).supports_expert_slices is enabled


def test_nextn_probe_reports_unsupported_without_poisoning_native_model(monkeypatch):
    model = torch.nn.Linear(2, 2)
    lease = SimpleNamespace(fail=Mock())
    model._relax_native_weight_guard = SimpleNamespace(models=[model], lease=lease)
    args = SimpleNamespace(tp_size=1, pp_size=1, enable_lora=False, speculative_algorithm="NEXTN")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    monkeypatch.setattr(
        torch.distributed, "all_gather_object", lambda result, value, *, group: result.__setitem__(0, value)
    )
    command = dict(op="probe_nixl", geometry=dict(tp_size=1), tp_rank=0)
    loader._control_tp(model, [(json.dumps(command), torch.empty(0))], args, 0, None)
    reply = json.loads(model._relax_weight_sync_reply)["shard_p2p_nixl_capabilities"][0]
    assert reply["supported"] is False
    lease.fail.assert_not_called()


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


@pytest.mark.parametrize("enabled,remote,resident", [(False, True, False), (True, False, False), (True, True, True)])
def test_cold_plan_skips_pinned_buffers_when_unused_or_resident(monkeypatch, enabled, remote, resident):
    monkeypatch.setenv("RELAX_COLOCATE_PINNED_NIXL_TARGET", str(int(enabled)))
    from relax.distributed.checkpoint_service.backends.shard_p2p.remote import transport

    writer = Mock()
    monkeypatch.setattr(transport, "PersistentPinnedTargets", writer)
    state = dict(
        persistent_targets=resident,
        nixl_agent=object(),
        delivery=dict(routes=dict(nixl=["remote"] if remote else [])),
        writes=[dict(id="remote", param="weight", dst_offset=0, rows=2, dst_stride=4, row_bytes=4)],
    )
    loader._prefetch_pinned_targets(state, {"weight": torch.empty(2, 2, dtype=torch.bfloat16)})
    assert not {"pinned_future", "pinned_pool", "pinned_targets"} & state.keys()
    writer.assert_not_called()


@pytest.mark.parametrize("busy,release_fails", [(False, False), (True, False), (False, True)])
def test_persistent_registration_retires_only_after_completion(busy, release_fails):
    registration = Mock()
    if release_fails:
        registration.release.side_effect = RuntimeError("deregister")
    model = torch.nn.Linear(2, 2)
    model._relax_expert_ipc = dict(
        persistent_targets=True,
        failed=False,
        epoch=object() if busy else None,
        persistent_registration=registration,
        persistent_parameters={"weight": model.weight},
        persistent_storage_ids={"weight": model.weight.untyped_storage()._cdata},
    )
    if busy or release_fails:
        with pytest.raises(RuntimeError, match="pending" if busy else "deregister"):
            loader.retire_persistent_targets(model)
        if busy:
            registration.release.assert_not_called()
        assert model._relax_expert_ipc["persistent_registration"] is registration
    else:
        loader.retire_persistent_targets(model)
        loader.retire_persistent_targets(model)
        registration.release.assert_called_once()
        assert "persistent_parameters" not in model._relax_expert_ipc


@pytest.mark.parametrize("fails", [False, True])
def test_retirement_preserves_prepared_registration_until_release_succeeds(fails):
    model = torch.nn.Linear(2, 2)
    registration = Mock()
    pending = dict(state=dict(persistent_registration=registration))
    model._relax_persistent_target_prefetch = pending

    def release():
        assert model._relax_persistent_target_prefetch is pending
        if fails:
            raise RuntimeError("deregister")

    registration.release.side_effect = release
    if fails:
        with pytest.raises(RuntimeError, match="deregister"):
            loader.retire_persistent_targets(model)
        assert model._relax_persistent_target_prefetch is pending
    else:
        loader.retire_persistent_targets(model)
        assert not hasattr(model, "_relax_persistent_target_prefetch")
    registration.release.assert_called_once()


@pytest.mark.parametrize("replace_parameter", [False, True])
def test_prepared_resident_registration_adopts_only_original_storage_without_waiting(replace_parameter):
    from threading import Event

    entered, proceed = Event(), Event()
    model = torch.nn.Linear(2, 2, bias=False)

    def register(value):
        entered.set()
        assert proceed.wait(5)

    agent = SimpleNamespace(
        get_reg_descs=lambda values: values,
        register_memory=Mock(side_effect=register),
        deregister_memory=Mock(),
    )
    model._relax_nixl_agent = agent
    binding = model._relax_expert_delivery = dict(delivery=dict(routes=dict(nixl=["remote"])))
    command = dict(
        persistent_targets=True,
        writes=[dict(id="remote", param="weight")],
        geometry=dict(expert_enabled=False, ordinary_targets=dict(weight=(2, 2))),
    )
    try:
        loader._prepare_persistent_targets(model, command, binding)
        pending = model._relax_persistent_target_prefetch
        registration = pending["state"]["persistent_registration"]
        assert entered.wait(5)
        state = dict(persistent_targets=True, nixl_agent=agent, failed=False, epoch=None)
        if replace_parameter:
            model.weight = torch.nn.Parameter(model.weight.detach().clone())
            with pytest.raises(RuntimeError, match="accepted native seed"):
                loader._adopt_persistent_targets(model, state, dict(model.named_parameters()))
            assert model._relax_persistent_target_prefetch is pending
        else:
            assert loader._adopt_persistent_targets(model, state, dict(model.named_parameters()))
            assert state["persistent_registration"] is registration
            assert not hasattr(model, "_relax_persistent_target_prefetch")
            model._relax_expert_ipc = state
        assert not registration._registration_future.done()
    finally:
        proceed.set()
        loader.retire_persistent_targets(model)
    agent.register_memory.assert_called_once()
    agent.deregister_memory.assert_called_once()


def test_replica_completion_requires_matching_receipts_and_gpu_completion():
    from relax.backends.sglang.replica_weight_sync import validate_replica_completion
    from relax.distributed.checkpoint_service.backends.shard_p2p.plan import fingerprint

    state = dict(replicas={}, epoch=dict(replica_ready=dict(receipt_hash=fingerprint([]))))
    with pytest.raises(RuntimeError, match="GPU collective"):
        validate_replica_completion(state, [])
    state["epoch"]["replica_complete"] = "completed"
    validate_replica_completion(state, [])
    with pytest.raises(RuntimeError, match="GPU collective"):
        validate_replica_completion(state, [dict(version=2)])
