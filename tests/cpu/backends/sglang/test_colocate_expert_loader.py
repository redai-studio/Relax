# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.weight_update.shard_p2p_source import plan_expert_views
from relax.backends.sglang.shard_p2p_weight_loader import apply_command
from relax.distributed.checkpoint_service.backends.shard_p2p.plan import fingerprint


@pytest.fixture
def transfer(monkeypatch):
    from relax.distributed.checkpoint_service.backends.shard_p2p import ipc

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(ipc, "import_tensor", lambda payload, device: payload)
    geometry = dict(num_experts=8, hidden_size=4, intermediate_size=4, tp_size=2, num_layers=1, source_world_size=8)
    prefix = "model.layers.0.mlp.experts."
    parameters = {
        prefix + "w13_weight": torch.empty(8, 4, 4, dtype=torch.bfloat16),
        prefix + "w2_weight": torch.empty(8, 4, 2, dtype=torch.bfloat16),
    }
    writes, bindings = [], []
    for rank in range(8):
        flat = torch.empty(48, dtype=torch.bfloat16)
        for projection in range(3):
            flat[projection * 16 : (projection + 1) * 16].fill_(rank * 3 + projection)
        canonical = {
            prefix + f"{rank}.gate_proj.weight": flat[:16].view(4, 4),
            prefix + f"{rank}.up_proj.weight": flat[16:32].view(4, 4),
            prefix + f"{rank}.down_proj.weight": flat[32:].view(4, 4),
        }
        sources, plans = plan_expert_views(
            canonical, num_experts=8, hidden_size=4, intermediate_size=4, tp_size=2, source_rank=rank
        )
        writes.extend(plans[0])
        bindings.extend(dict(source_rank=rank, source=key, payload=value) for key, value in sources.items())
        # Independent native-reference layout, not produced by the planner.
        parameters[prefix + "w13_weight"][rank, :2].fill_(rank * 3)
        parameters[prefix + "w13_weight"][rank, 2:].fill_(rank * 3 + 1)
        parameters[prefix + "w2_weight"][rank].fill_(rank * 3 + 2)
    model = SimpleNamespace(named_parameters=lambda: parameters.items())
    expected = {name: value.clone() for name, value in parameters.items()}
    seed = dict(
        op="seed",
        version=7,
        session="session",
        engine=0,
        tp_rank=0,
        nonce="seed",
        geometry=geometry,
        writes=writes,
        plan_hash=fingerprint(dict(geometry=geometry, writes=writes)),
        audit_native=True,
    )
    update = dict(
        op="apply",
        version=7,
        session="session",
        engine=0,
        tp_rank=0,
        nonce="update7",
        plan_hash=seed["plan_hash"],
        bindings=bindings,
    )

    def validate_regions(targets, bindings, metadata_builder, *, verify_native):
        metadata_builder(bindings, targets)

    monkeypatch.setattr(ipc, "_apply_ipc_regions", validate_regions)
    return model, parameters, expected, seed, update


def _endpoint(rank, *, remote=False):
    return dict(
        boot_id="00000000-0000-0000-0000-00000000000" + str(int(remote)),
        hostname="same-container-name",
        pid=100 + rank,
        gpu_uuid=f"GPU-{rank}",
        device_index=0,
        generation=f"worker-{rank}",
    )


@pytest.fixture
def delivery(monkeypatch):
    from relax.backends.sglang import shard_p2p_weight_loader as loader

    identity = _endpoint(20)
    monkeypatch.setattr(loader, "worker_identity", lambda generation, device: identity.copy())
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    monkeypatch.setattr(
        torch.distributed, "all_gather_object", lambda output, value, group: output.__setitem__(0, value)
    )
    sources = [dict(rank=rank, endpoint=_endpoint(rank)) for rank in range(8)]
    args = SimpleNamespace(
        tp_size=2,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        quantization=None,
        enable_dp_attention=False,
        enable_lora=False,
        speculative_algorithm=None,
    )

    def control(model, command):
        loader._control_tp(model, [(json.dumps(command), torch.empty(0))], args, 0, "cpu-control")

    return sources, control


def _seed(transfer, delivery, *, audit_native=True):
    model, _, _, seed, update = transfer
    sources, control = delivery
    control(model, dict(seed, op="prepare", sources=sources))
    reply = json.loads(model._relax_weight_sync_reply)["shard_p2p_receivers"][0]
    confirm = {key: value for key, value in seed.items() if key not in ("geometry", "writes")}
    confirm.update(delivery_hash=reply["plan_hash"], audit_native=audit_native)
    control(model, confirm)
    update["delivery_hash"] = reply["plan_hash"]
    return confirm


@pytest.mark.parametrize("corrupt", [False, True], ids=["native-bytes", "corrupt-byte"])
def test_remote_uint8_seed_audits_received_bytes(monkeypatch, corrupt):
    from relax.backends.sglang import shard_p2p_weight_loader as loader
    from relax.backends.sglang.weight_sync_guard import _WorkerWeightGuard

    raw = bytes((0, 127, 128, 255))
    native = torch.tensor(list(raw), dtype=torch.uint8).view(2, 2)
    model = torch.nn.Module()
    model.packed = torch.nn.Parameter(native.clone(), requires_grad=False)
    model._relax_nixl_agent = SimpleNamespace(
        get_reg_descs=tuple, register_memory=lambda _: None, get_agent_metadata=lambda: b"receiver"
    )
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=model))
    _WorkerWeightGuard(SimpleNamespace(tp_worker=worker, draft_worker=None)).refresh()
    geometry = dict(
        tp_size=1,
        source_world_size=1,
        expert_enabled=False,
        ordinary_targets={"packed": dict(shape=[2, 2], dtype="torch.uint8")},
    )
    writes = [
        dict(
            target="0",
            id="w",
            param="packed",
            source="s",
            source_rank=0,
            rows=2,
            row_bytes=2,
            dst_offset=0,
            dst_stride=2,
            src_offset=0,
            src_stride=2,
        ),
    ]
    command = dict(
        op="seed",
        session="s",
        version=1,
        engine=0,
        tp_rank=0,
        nonce="seed",
        audit_native=True,
        persistent_targets=True,
        geometry=geometry,
        writes=writes,
        sources=[dict(rank=0, endpoint=_endpoint(0, remote=True))],
        plan_hash=fingerprint(dict(geometry=geometry, writes=writes)),
    )
    monkeypatch.setattr(loader, "worker_identity", lambda *_: _endpoint(1))
    monkeypatch.setattr(torch.nn.Parameter, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    model._relax_expert_delivery = loader._prepare_delivery(model, command)
    command["delivery_hash"] = model._relax_expert_delivery["plan_hash"]
    apply_command(model, command, 0)

    assert model.packed.flatten().tolist() == [value ^ 0xFF for value in raw]

    bound = loader._bind_epoch(model, command, 0)
    model.packed.copy_(native)
    if corrupt:
        model.packed[0, 0] = 1
    receipt = dict(
        source_rank=0,
        version=1,
        generation=bound["generation"],
        plan_hash=fingerprint(dict(writes=writes)),
        writes=["w"],
    )
    update = dict(command, op="apply", nonce="update", bindings=[], source_receipts=[receipt])
    if corrupt:
        with pytest.raises(RuntimeError, match="differs from the native-loader reference"):
            apply_command(model, update, 0)
    else:
        apply_command(model, update, 0)


def test_planned_tied_head_binds_under_its_negotiated_name():
    from relax.backends.sglang.shard_p2p_weight_loader import _parameters, target_shapes
    from relax.distributed.checkpoint_service.backends.shard_p2p.ipc import validate_target_layouts

    model = torch.nn.Module()
    model.first = torch.nn.Linear(2, 3, bias=False, dtype=torch.bfloat16)
    model.lm_head = torch.nn.Linear(2, 3, bias=False, dtype=torch.bfloat16)
    model.lm_head.weight = model.first.weight
    geometry = dict(expert_enabled=False, ordinary_targets={"lm_head.weight": [3, 2]})

    parameters = _parameters(model, geometry)
    assert validate_target_layouts(parameters, target_shapes(geometry)) == {"lm_head.weight": {"nbytes": 12}}
    expected = torch.full((3, 2), 7, dtype=torch.bfloat16)
    with torch.no_grad():
        parameters["lm_head.weight"].copy_(expected)
    assert torch.equal(model.first.weight, expected)
    assert torch.equal(model.lm_head.weight, expected)


def test_compact_seed_publishes_version_after_apply(transfer, delivery):
    model, parameters, _, _, update = transfer
    for parameter in parameters.values():
        parameter.fill_(float("nan"))
    confirm = _seed(transfer, delivery, audit_native=False)
    assert not hasattr(model, "_relax_expert_delivery")
    assert model._relax_expert_ipc["seed_pending"]
    assert model._relax_expert_ipc["version"] == 6
    assert all(torch.isnan(value).all() for value in parameters.values())
    apply_command(model, update, 0)
    assert not model._relax_expert_ipc["seed_pending"]
    confirm.update(version=8, previous_version=7, nonce="no-prepare")
    with pytest.raises(ValueError, match="not prepared"):
        apply_command(model, confirm, 0)
    assert model._relax_expert_ipc["version"] == 7 and not model._relax_expert_ipc["failed"]


@pytest.mark.parametrize("fault", ["remote", "missing_owner", "logical_hash"])
def test_bind_delivery_failure_does_not_poison_native_seed(transfer, delivery, fault):
    model, parameters, expected, seed, _ = transfer
    sources, control = delivery
    probe = dict(seed, op="prepare", sources=sources)
    if fault == "remote":
        probe["sources"][0]["endpoint"] = _endpoint(0, remote=True)
    elif fault == "missing_owner":
        probe["sources"].pop()
    else:
        probe["plan_hash"] = "wrong-plan"
    with pytest.raises(RuntimeError, match="receiver failed"):
        control(model, probe)
    assert not hasattr(model, "_relax_weight_sync_reply")
    assert not hasattr(model, "_relax_expert_ipc")
    assert all(torch.equal(parameters[name], value) for name, value in expected.items())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("invalid", ["tp_rank", "session", "version", "delivery_hash", "nonce"])
def test_stale_or_misrouted_update_rejected_before_writes(transfer, delivery, invalid):
    model, parameters, _, _, update = transfer
    _seed(transfer, delivery, audit_native=False)
    for parameter in parameters.values():
        parameter.fill_(float("nan"))
    if invalid in ("tp_rank", "version"):
        update[invalid] += 1
    else:
        update[invalid] = "seed" if invalid == "nonce" else "wrong"
    with pytest.raises((ValueError, RuntimeError)):
        apply_command(model, update, 0)
    assert all(torch.isnan(parameter).all() for parameter in parameters.values())


@pytest.mark.parametrize("invalid", ["duplicate_binding", "overlapping_target"])
def test_failed_transfer_cannot_publish_or_accept_later_updates(transfer, delivery, invalid):
    model, parameters, _, _, update = transfer
    _seed(transfer, delivery)
    if invalid == "duplicate_binding":
        update["bindings"].append(update["bindings"][0])
    else:
        w13, w2 = parameters
        parameters[w2] = parameters[w13].as_strided((8, 4, 2), (8, 2, 1), storage_offset=1)
    match = "Duplicate expert IPC source binding" if invalid == "duplicate_binding" else "physically overlap"
    with pytest.raises(ValueError, match=match):
        apply_command(model, update, 0)
    assert model._relax_expert_ipc["failed"]
    assert model._relax_expert_ipc["version"] == 6
    update.update(version=8, nonce="update8")
    with pytest.raises(RuntimeError, match="failed"):
        apply_command(model, update, 0)


def test_completed_session_can_reseed_after_full_native_recovery(transfer, delivery):
    model, parameters, expected, seed, update = transfer
    _seed(transfer, delivery)
    apply_command(model, update, 0)
    # Model the completed full native update before direct transfer resumes.
    for name, parameter in parameters.items():
        parameter.copy_(expected[name] + 1)
    for binding in update["bindings"]:
        binding["payload"].add_(1)
    seed.update(previous_version=7, version=8, nonce="reseed8")
    _seed(transfer, delivery)
    update.update(version=8, nonce="recovery8")
    apply_command(model, update, 0)
    assert model._relax_expert_ipc["version"] == 8
    assert "audit_native" not in model._relax_expert_ipc


def _tp_control_error_worker(rank, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from relax.backends.sglang.shard_p2p_weight_loader import _control_tp
    from relax.distributed.checkpoint_service.backends.shard_p2p.lifecycle import NativeWeightLease

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    args = SimpleNamespace(
        tp_size=2,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        quantization=None,
        enable_dp_attention=False,
        enable_lora=False,
        speculative_algorithm=None,
    )
    try:
        for fault in ("decode", "copy"):
            model = torch.nn.Linear(2, 2, bias=False)
            original = model.weight.detach().clone()
            model._relax_expert_ipc = dict(geometry=dict(tp_size=2), tp={}, version=6, failed=False)
            lease = NativeWeightLease()
            model._relax_native_weight_guard = SimpleNamespace(lease=lease)
            command = dict(op="apply", session="s", engine=0, tp_rank=rank, version=7, nonce="n")
            payload = "{" if fault == "decode" and rank == 1 else json.dumps(command)
            applied = []

            def apply(*args):
                applied.append(True)
                if rank == 1:
                    raise RuntimeError("copy or fence failed")

            with patch("relax.backends.sglang.shard_p2p_weight_loader.apply_command", side_effect=apply):
                with pytest.raises(RuntimeError, match="receiver failed"):
                    _control_tp(model, [(payload, torch.empty(0))], args, rank, dist.group.WORLD)
            assert model._relax_expert_ipc["failed"] and lease.failed
            assert model._relax_expert_ipc["version"] == 6 and torch.equal(model.weight, original)
            if fault != "copy":
                assert not applied
            marker = torch.tensor(1)
            dist.all_reduce(marker, group=dist.group.WORLD)
            assert marker.item() == 2 and not torch.cuda.is_initialized()
    finally:
        dist.destroy_process_group()


def test_tp_control_malformed_peer_fails_without_stranding_other_ranks(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_tp_control_error_worker, args=((tmp_path / "rdzv").as_uri(),), nprocs=2, join=True)
