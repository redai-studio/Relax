# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Versioned local expert updates with native seed parity and cold TP error
agreement."""

import base64
import hashlib
import json
import re
from collections.abc import Sequence
from contextlib import suppress
from typing import Any
from uuid import uuid4

import torch

from relax.backends.sglang.weight_loader import COLOCATE_NIXL_LOADER as COLOCATE_NIXL_LOADER
from relax.backends.sglang.weight_loader import EXPERT_IPC_LOADER as EXPERT_IPC_LOADER
from relax.backends.sglang.weight_loader import TP_IPC_LOADER as TP_IPC_LOADER
from relax.backends.sglang.weight_loader import supports_expert_shard_layout, supports_tp_shard_ipc
from relax.distributed.checkpoint_service.backends.shard_p2p.common import worker_identity
from relax.distributed.checkpoint_service.backends.shard_p2p.ipc import (
    CompiledIPC,
    target_shape_and_dtype,
    validate_target_layouts,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.layout import ExpertGeometry
from relax.distributed.checkpoint_service.backends.shard_p2p.plan import bind_delivery, fingerprint
from relax.distributed.checkpoint_service.backends.shard_p2p.rectangle_batch import IPC_DTYPES
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


_NATIVE_EXPERT = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(w13_weight|w2_weight)$")
logger = get_logger(__name__)


def expert_shapes(geometry: dict) -> dict[str, tuple[int, int, int]]:
    """Describe actual MoE layers, including nonconsecutive layers in a hybrid
    model."""
    e, h, i, tp, count = (
        geometry[key] for key in ("num_experts", "hidden_size", "intermediate_size", "tp_size", "num_layers")
    )
    if any(type(value) is not int or value <= 0 for value in (e, h, i, tp, count)) or i % tp:
        raise ValueError("Invalid receiver expert geometry")
    layers = geometry.get("expert_layers", list(range(count)))
    if (
        not isinstance(layers, (list, tuple))
        or not layers
        or any(type(layer) is not int or not 0 <= layer < count for layer in layers)
        or list(layers) != sorted(set(layers))
    ):
        raise ValueError("Expert layers must be nonempty, unique, ordered model layer indices")
    layout = ExpertGeometry(e, h, i, tp)
    return {
        f"model.layers.{layer}.mlp.experts.{projection}": layout.native_shape(kind)
        for layer in layers
        for projection, kind in (("w13_weight", "gate_up"), ("w2_weight", "down"))
    }


def infer_expert_layers(writes: list[dict], geometry: dict) -> list[int]:
    """Infer source layer IDs; the receiver must still prove exact native
    coverage."""
    layers = sorted(
        {int(match[1]) for write in writes if (match := _NATIVE_EXPERT.fullmatch(write["param"])) is not None}
    )
    expert_shapes(dict(geometry, expert_layers=layers))
    return layers


def target_shapes(geometry: dict) -> dict:
    """Union native expert and ordinary targets in the same IPC plan."""
    shapes = expert_shapes(geometry) if geometry.get("expert_enabled", True) else {}
    ordinary = geometry.get("ordinary_targets", {})
    if not isinstance(ordinary, dict) or set(ordinary) & set(shapes):
        raise ValueError("Invalid or overlapping ordinary target inventory")
    for name, spec in ordinary.items():
        shape = spec.get("shape") if isinstance(spec, dict) else spec
        if not isinstance(name, str) or not shape or any(type(size) is not int or size <= 0 for size in shape):
            raise ValueError("Invalid ordinary target shape")
        if isinstance(spec, dict) and spec.get("dtype") not in IPC_DTYPES:
            raise ValueError("Invalid quantized target dtype")
        shapes[name] = spec if isinstance(spec, dict) else tuple(shape)
    return shapes


def _parameters(model: torch.nn.Module, geometry: dict) -> dict:
    shapes = target_shapes(geometry)
    parameters = {
        name: value
        for name, value in model.named_parameters()
        if name in shapes or geometry.get("expert_enabled", True) and _NATIVE_EXPERT.fullmatch(name)
    }
    # The plan can select a name that enumeration deduplicated.
    for name in shapes.keys() - parameters.keys():
        with suppress(AttributeError):
            parameters[name] = model.get_parameter(name)
    return parameters


def _pinned_remote_spans(parameters: dict[str, torch.Tensor], writes: list[dict], remote_ids: set[str]) -> dict:
    spans = {}
    for write in writes:
        if write["id"] not in remote_ids:
            continue
        name = write["param"]
        begin = write["dst_offset"]
        end = begin + (write["rows"] - 1) * write["dst_stride"] + write["row_bytes"]
        if name not in parameters or begin < 0 or end > parameters[name].numel() * parameters[name].element_size():
            raise RuntimeError("Colocate NIXL remote span exceeds its native parameter")
        previous = spans.get(name, (begin, end))
        spans[name] = (min(begin, previous[0]), max(end, previous[1]))
    if set(spans) != set(parameters):
        raise RuntimeError("Colocate NIXL remote span inventory changed")
    return spans


def _prefetch_pinned_targets(state: dict, parameters: dict[str, torch.Tensor]) -> None:
    """Create one registration for the cold plan's remote spans only."""
    if state.get("persistent_targets") or not Envs.RELAX_COLOCATE_PINNED_NIXL_TARGET or "nixl_agent" not in state:
        return
    from concurrent.futures import ThreadPoolExecutor

    from relax.distributed.checkpoint_service.backends.shard_p2p.remote.transport import PersistentPinnedTargets

    remote = set(state["delivery"]["routes"]["nixl"])
    if not remote:
        return
    if "pinned_future" in state or "pinned_targets" in state:
        raise RuntimeError("Pinned targets are already initialized for this cold plan")
    names = {write["param"] for write in state["writes"] if write["id"] in remote}
    targets = {name: value for name, value in parameters.items() if name in names}
    spans = _pinned_remote_spans(targets, state["writes"], remote)
    # The worker must not retain CUDA tensors after SGLang offloads its model.
    sizes = {name: value.numel() * value.element_size() for name, value in targets.items()}
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="p2p-pinned-target")
    state["pinned_pool"] = pool
    state["pinned_future"] = pool.submit(
        PersistentPinnedTargets,
        state["nixl_agent"],
        sizes=sizes,
        spans=spans,
        writes=[write for write in state["writes"] if write["id"] in remote],
    )


def _finish_pinned_prefetch(state: dict) -> Any:
    """Drain the one cold-plan task before bind or safe session retirement."""
    future = state.get("pinned_future")
    if future is not None:
        try:
            pinned = future.result()
        finally:
            state["pinned_pool"].shutdown(wait=True)
        state["pinned_targets"] = pinned
        del state["pinned_future"], state["pinned_pool"]
    return state.get("pinned_targets")


def refresh_native_metadata(model: torch.nn.Module, geometry: dict) -> None:
    """Preserve a cold-qualified native lazy-cache invalidation after
    writes."""
    if geometry.get("native_refresh", False):
        model.load_weights([])


def _digests(parameters: dict[str, torch.Tensor]) -> dict[str, str]:
    return {
        name: hashlib.sha256(parameter.detach().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
        for name, parameter in parameters.items()
    }


def _delivery_identity(command: dict) -> dict:
    return {key: command[key] for key in ("session", "engine", "tp_rank", "version", "nonce")}


def _prepare_delivery(model: torch.nn.Module, command: dict) -> dict:
    """Read-only cold negotiation against the native seed."""
    if (
        type(command.get("version")) is not int
        or command["version"] < 0
        or type(command.get("engine")) is not int
        or command["engine"] < 0
        or type(command.get("persistent_targets", False)) is not bool
        or any(not isinstance(command.get(key), str) or not command[key] for key in ("session", "nonce"))
    ):
        raise ValueError("Invalid expert delivery identity")
    parameters = _parameters(model, command["geometry"])
    layouts = validate_target_layouts(parameters, target_shapes(command["geometry"]))
    devices = {value.device for value in parameters.values()}
    if len(devices) != 1:
        raise ValueError("Expert delivery requires one actual receiver device")
    binding = bind_delivery(
        command["writes"],
        command["geometry"],
        command["sources"],
        worker_identity(uuid4().hex, next(iter(devices))),
        layouts=layouts,
    )
    if binding["logical_plan_hash"] != command["plan_hash"]:
        raise ValueError("Expert delivery logical checksum differs")
    if binding["delivery"]["routes"]["nixl"] and getattr(model, "_relax_nixl_agent", None) is None:
        raise ValueError("Remote shard delivery requires a successful receiver probe")
    prepared = dict(
        identity=_delivery_identity(command),
        geometry=command["geometry"],
        writes=command["writes"],
        persistent_targets=command.get("persistent_targets", False),
        **binding,
    )
    if prepared["persistent_targets"]:
        from .replica_weight_sync import replica_parameters

        prepared["replica_parameters"] = replica_parameters(parameters)
    return prepared


def validate_epoch_continuation(guard, command: dict | None) -> None:
    """Allow only this epoch's transfer RPCs through the native allocation
    guard."""
    from relax.distributed.checkpoint_service.backends.shard_p2p.remote.common import layout_of

    from .weight_sync_guard import _native_models

    epoch = guard.colocate_owner
    model = epoch["model"]
    state = getattr(model, "_relax_expert_ipc", None)
    if (
        command is None
        or command.get("op") not in ("apply", "replica_ready", "replica_gather")
        or tuple(_native_models(guard.manager)) != guard.models
        or len(guard.models) != 1
        or guard.models[0] is not model
        or state is None
        or state.get("epoch") is not epoch
        or guard.lease.failed
        or guard.lease.active != epoch["identity"]
        or guard.lease.pending != {epoch["token"]}
        or any(command.get(key) != state[key] for key in ("session", "engine"))
        or command.get("version") != epoch["version"]
        or command.get("delivery_hash") != state["delivery_hash"]
        or command.get("epoch_generation") != epoch["generation"]
    ):
        raise RuntimeError("Colocate NIXL allocation has an unrelated native request")
    registration = epoch["registration"]
    current = _parameters(model, state["geometry"])
    if any(current.get(name) is not value for name, value in epoch["parameters"].items()):
        raise RuntimeError("Colocate NIXL target parameter was replaced during registration")
    if (
        "gpu_layouts" in epoch
        and {name: layout_of(value) for name, value in current.items() if name in epoch["parameters"]}
        != epoch["gpu_layouts"]
    ):
        raise RuntimeError("Colocate NIXL target storage changed during the allocation epoch")
    if registration is not None:
        registration.validate({name: current[name] for name in epoch["parameters"]})


def _prefetch_persistent_targets(state: dict, parameters: dict) -> None:
    """Register actual resident targets while replica setup and fallback
    run."""
    if not state.get("persistent_targets") or "nixl_agent" not in state:
        return
    if "persistent_registration" in state:
        raise RuntimeError("Persistent registration is already owned by this session")
    from relax.distributed.checkpoint_service.backends.shard_p2p.remote.transport import RegisteredMemory

    remote = set(state["delivery"]["routes"]["nixl"])
    names = {write["param"] for write in state["writes"] if write["id"] in remote}
    if not names:
        return
    targets = {name: parameters[name] for name in names}
    registration = RegisteredMemory(state["nixl_agent"], targets)
    state.update(
        persistent_registration=registration,
        persistent_parameters=targets,
        persistent_storage_ids={name: value.untyped_storage()._cdata for name, value in targets.items()},
        persistent_registration_key=uuid4().hex,
    )
    registration.register(batched=True, asynchronous=True)


def _prepare_persistent_targets(model: torch.nn.Module, command: dict, binding: dict) -> None:
    """Start the initial resident registration after the exact plan agrees."""
    if (
        command.get("persistent_targets") is not True
        or getattr(model, "_relax_expert_ipc", None) is not None
        or not binding["delivery"]["routes"]["nixl"]
    ):
        return
    if getattr(model, "_relax_persistent_target_prefetch", None) is not None:
        raise RuntimeError("A prepared resident registration must be retired before replacement")
    state = dict(
        persistent_targets=True,
        nixl_agent=model._relax_nixl_agent,
        delivery=binding["delivery"],
        writes=command["writes"],
    )
    # Keep live resources outside the JSON delivery identity, and own them
    # before registration can fail. No writes are possible before seed/bind.
    model._relax_persistent_target_prefetch = dict(binding=model._relax_expert_delivery, state=state)
    _prefetch_persistent_targets(state, _parameters(model, command["geometry"]))


def _adopt_persistent_targets(model: torch.nn.Module, state: dict, parameters: dict) -> bool:
    """Transfer the checked prepare's registration without waiting for it."""
    pending = getattr(model, "_relax_persistent_target_prefetch", None)
    if pending is None:
        return False
    from relax.distributed.checkpoint_service.backends.shard_p2p.remote.common import layout_of

    prepared = pending["state"]
    owners = prepared["persistent_parameters"]
    if (
        not state["persistent_targets"]
        or pending["binding"] is not model._relax_expert_delivery
        or state["nixl_agent"] is not prepared["nixl_agent"]
        or any(parameters.get(name) is not value for name, value in owners.items())
        or {name: layout_of(parameters[name]) for name in owners} != prepared["persistent_registration"].layouts
        or {name: value.untyped_storage()._cdata for name, value in owners.items()}
        != prepared["persistent_storage_ids"]
    ):
        raise RuntimeError("Prepared resident registration differs from the accepted native seed")
    for key in (
        "persistent_registration",
        "persistent_parameters",
        "persistent_storage_ids",
        "persistent_registration_key",
    ):
        state[key] = prepared[key]
    del model._relax_persistent_target_prefetch
    return True


def retire_persistent_targets(model: torch.nn.Module) -> None:
    """Retire an idle registration before native reload or allocation
    changes."""
    pending = getattr(model, "_relax_persistent_target_prefetch", None)
    if pending is not None:
        registration = pending["state"].get("persistent_registration")
        if registration is not None:
            registration.release()
        del model._relax_persistent_target_prefetch
    state = getattr(model, "_relax_expert_ipc", None)
    if state is None or not state.get("persistent_targets"):
        return
    if state.get("epoch") is not None or state["failed"]:
        raise RuntimeError("Cannot retire a pending or uncertain direct transfer")
    registration = state.get("persistent_registration")
    if registration is not None:
        registration.release()
        state.pop("persistent_registration")
    for key in (
        "persistent_parameters",
        "persistent_storage_ids",
        "persistent_registration_key",
        "persistent_agent_metadata",
    ):
        state.pop(key, None)


def refresh_persistent_targets(model: torch.nn.Module) -> None:
    """Keep registrations only when native post-processing preserved
    targets."""
    state = getattr(model, "_relax_expert_ipc", None)
    if state is None or not state["persistent_targets"]:
        return
    previous = state.get("persistent_registration")
    # Native post-processing may write in place without changing storage.
    # Fence even if repacking retired the previous round's registration.
    live = previous.parameters.values() if previous is not None else model.parameters()
    if any(value.is_cuda for value in live):
        torch.cuda.synchronize()
    if previous is None:
        return
    from .quantized_expert_layout import mxfp4_loading_parameter

    owners = state["persistent_parameters"]
    parameters = {name: value for name, value in model.named_parameters() if name in owners}
    # MXFP4 repacking switches to runtime parameters and retains the serialized
    # buffers for the next load. Validate those buffers against the registration.
    for name, owner in owners.items():
        if parameters.get(name) is not owner and mxfp4_loading_parameter(model, name) is owner:
            parameters[name] = owner
    if (
        {name: value.untyped_storage()._cdata for name, value in parameters.items()} != state["persistent_storage_ids"]
        or set(parameters) != set(owners)
        or any(owners[name] is not value for name, value in parameters.items())
    ):
        retire_persistent_targets(model)
    else:
        previous.validate(parameters)


def _bind_epoch(model: torch.nn.Module, command: dict, tp_rank: int) -> dict:
    """Register only remote target parameters in this fresh onload epoch."""
    from relax.distributed.checkpoint_service.backends.shard_p2p.remote.common import layout_of
    from relax.distributed.checkpoint_service.backends.shard_p2p.remote.plan import PACKED_TARGET_ENCODING
    from relax.distributed.checkpoint_service.backends.shard_p2p.remote.transport import RegisteredMemory

    from .weight_sync_guard import native_weight_lease

    state = getattr(model, "_relax_expert_ipc", None)
    if (
        state is None
        or state["failed"]
        or state.get("epoch") is not None
        or command["session"] != state["session"]
        or command["engine"] != state["engine"]
        or command["version"] != state["version"] + 1
        or command["delivery_hash"] != state.get("delivery_hash")
        or "delivery" not in state
    ):
        raise RuntimeError("Colocate NIXL epoch has no matching remote delivery")
    guard = model._relax_native_weight_guard
    if guard.colocate_owner is not None or len(guard.models) != 1:
        raise RuntimeError("Colocate NIXL requires one guarded native model")
    remote = set(state["delivery"]["routes"]["nixl"])
    names = {write["param"] for write in state["writes"] if write["id"] in remote}
    all_parameters = _parameters(model, state["geometry"])
    parameters = {name: value for name, value in all_parameters.items() if name in names}
    shapes = target_shapes(state["geometry"])
    if set(parameters) != names or any(
        not value.is_cuda
        or not value.is_contiguous()
        or (tuple(value.shape), value.dtype) != target_shape_and_dtype(shapes[name])
        for name, value in parameters.items()
    ):
        raise RuntimeError("Colocate NIXL target storage differs from the native seed")
    agent = state.get("nixl_agent") if parameters else None
    if parameters and agent is None:
        raise RuntimeError("Colocate NIXL session has no negotiated receiver agent")
    persistent = state["persistent_targets"]
    use_pinned = agent is not None and not persistent and Envs.RELAX_COLOCATE_PINNED_NIXL_TARGET
    spans = _pinned_remote_spans(parameters, state["writes"], remote) if use_pinned else {}
    registration = RegisteredMemory(agent, parameters) if agent is not None and not use_pinned else None
    if persistent and registration is not None:
        previous = state.get("persistent_registration")
        identities = {name: value.untyped_storage()._cdata for name, value in parameters.items()}
        owners = state.get("persistent_parameters", {})
        if previous is not None and (
            state["persistent_storage_ids"] != identities
            or set(owners) != set(parameters)
            or any(owners[name] is not value for name, value in parameters.items())
        ):
            retire_persistent_targets(model)
            previous = None
        if previous is None or "persistent_agent_metadata" not in state:
            if "replicas" in state:
                from .replica_weight_sync import replica_parameters

                if not set(state["replicas"]["config"]["parameters"]) <= set(replica_parameters(parameters)):
                    raise RuntimeError("Replica alias layout changed; native reseeding is required")
        if previous is not None:
            previous.validate(parameters)
            registration = previous
        else:
            registration.register(batched=True)
            state.update(
                persistent_registration=registration,
                persistent_parameters=parameters,
                persistent_storage_ids=identities,
                persistent_registration_key=uuid4().hex,
            )
        if "persistent_agent_metadata" not in state:
            state["persistent_agent_metadata"] = base64.b64encode(agent.get_agent_metadata()).decode()
    gpu_layouts = {name: layout_of(value) for name, value in parameters.items()}
    generation = uuid4().hex
    lease = native_weight_lease(model)
    identity = lease.begin(state["session"], command["version"], state["delivery_hash"])
    token = (state["engine"], tp_rank, generation)
    lease.add(token, command["version"])
    epoch = dict(
        model=model,
        identity=identity,
        token=token,
        version=command["version"],
        generation=generation,
        parameters=parameters,
        gpu_layouts=gpu_layouts,
        registration=registration,
        pinned=None,
        ready=False,
    )
    state["epoch"] = guard.colocate_owner = epoch
    if use_pinned:
        pinned = _finish_pinned_prefetch(state)
        if pinned is None:
            raise RuntimeError("Pinned targets were not prepared by the cold plan")
        pinned.validate(parameters, spans=spans)
        epoch["pinned"] = pinned
    if registration is not None and not persistent:
        registration.register(batched=True)
    pinned = epoch["pinned"]
    return dict(
        generation=generation,
        version=command["version"],
        tp_rank=tp_rank,
        gpu_id=torch.cuda.current_device(),
        target_memory_type="DRAM" if pinned is not None else "VRAM",
        target_device_id=0 if pinned is not None else torch.cuda.current_device(),
        persistent_registration_key=(
            pinned.registration_key if pinned is not None else state.get("persistent_registration_key")
        ),
        agent_metadata=(
            state.get("persistent_agent_metadata")
            if persistent
            else base64.b64encode(agent.get_agent_metadata()).decode()
            if agent is not None
            else None
        ),
        params=pinned.layouts(parameters) if pinned is not None else gpu_layouts,
        **(
            dict(target_encoding=PACKED_TARGET_ENCODING, packed_regions_hash=pinned.regions_hash)
            if pinned is not None
            else {}
        ),
    )


def _accept_delivery(model: torch.nn.Module, command: dict) -> dict:
    pending = getattr(model, "_relax_expert_delivery", None)
    if (
        pending is None
        or pending["identity"] != _delivery_identity(command)
        or pending["plan_hash"] != command.get("delivery_hash")
        or pending["logical_plan_hash"] != command["plan_hash"]
        or pending["persistent_targets"] is not command.get("persistent_targets", False)
    ):
        raise ValueError("Expert delivery was not prepared by this receiver")
    return pending


@torch.no_grad()
def apply_command(model: torch.nn.Module, command: dict, tp_rank: int) -> None:
    """Validate session and monotonic version before any source import."""
    if "tp" in command or "remote" in command:
        raise ValueError("Unsupported shard delivery command fields")
    if (
        command.get("tp_rank") != tp_rank
        or type(command.get("version")) is not int
        or command["version"] < 0
        or not isinstance(command.get("session"), str)
        or not command["session"]
        or not isinstance(command.get("nonce"), str)
        or not command["nonce"]
    ):
        raise ValueError("Invalid expert IPC target or transfer identity")
    state = getattr(model, "_relax_expert_ipc", None)
    if command["op"] == "seed":
        if state is not None and (
            state["failed"]
            or state["seed_pending"]
            or command["session"] != state["session"]
            or command["engine"] != state["engine"]
            or tp_rank != state["tp_rank"]
            or command.get("previous_version") != state["version"]
            or command["version"] != state["version"] + 1
            or command["nonce"] == state["nonce"]
        ):
            raise RuntimeError("An expert IPC session is already bound or cannot be safely reseeded")
        binding = _accept_delivery(model, command)
        geometry, writes = binding["geometry"], binding["writes"]
        if (
            type(geometry.get("tp_size")) is not int
            or geometry["tp_size"] <= 0
            or type(geometry.get("source_world_size")) is not int
            or geometry["source_world_size"] <= 0
            or type(tp_rank) is not int
            or not 0 <= tp_rank < geometry["tp_size"]
        ):
            raise ValueError("Expert IPC requires valid source and receiver coordinates")
        parameters = _parameters(model, geometry)
        remote_ids = frozenset(binding["delivery"]["routes"]["nixl"])
        compiled_plan = CompiledIPC(
            parameters,
            writes,
            geometry,
            target_shapes=target_shapes(geometry),
            owner_rotation=command["engine"] * geometry["tp_size"] + tp_rank,
            write_ids=frozenset(binding["delivery"]["routes"]["cuda_ipc"]) if remote_ids else None,
        )
        if command["plan_hash"] != compiled_plan.plan_hash:
            raise ValueError("Expert IPC seed plan checksum differs")
        torch.cuda.synchronize()
        if state is not None:
            if state["persistent_targets"]:
                from .replica_weight_sync import retire_replica_group

                retire_replica_group(state)
                retire_persistent_targets(model)
            if (pinned := _finish_pinned_prefetch(state)) is not None:
                pinned.registration.release()
        state = dict(
            session=command["session"],
            engine=command["engine"],
            tp_rank=tp_rank,
            version=command["version"] - 1,
            nonce=command["nonce"],
            geometry=geometry,
            writes=writes,
            plan_hash=compiled_plan.plan_hash,
            compiled_plan=compiled_plan,
            audit_native=command["audit_native"],
            seed_pending=True,
            failed=False,
            delivery=binding["delivery"],
            delivery_hash=binding["plan_hash"],
            persistent_targets=binding["persistent_targets"],
        )
        model._relax_expert_ipc = state
        if remote_ids:
            from relax.distributed.checkpoint_service.backends.shard_p2p.remote.plan import ReceiptValidator

            state["nixl_agent"] = model._relax_nixl_agent
            state["remote_receipt_validator"] = ReceiptValidator(
                dict(writes=[write for write in writes if write["id"] in remote_ids])
            )
            if state.pop("audit_native"):
                state["native_reference"] = _digests(parameters)
                for parameter in parameters.values():
                    parameter.view(torch.uint8).bitwise_not_()
                torch.cuda.synchronize()
            _prefetch_pinned_targets(state, parameters)
            if state["persistent_targets"] and not _adopt_persistent_targets(model, state, parameters):
                _prefetch_persistent_targets(state, parameters)
        del model._relax_expert_delivery
        return
    if command["op"] != "apply":
        raise ValueError("Unknown expert IPC operation")
    if (
        state is None
        or state["failed"]
        or command["session"] != state["session"]
        or command["engine"] != state["engine"]
        or tp_rank != state["tp_rank"]
        or command["version"] != state["version"] + 1
        or command["nonce"] == state["nonce"]
        or command["plan_hash"] != state["plan_hash"]
        or command.get("delivery_hash") != state.get("delivery_hash")
    ):
        raise RuntimeError("Stale, failed or misrouted expert IPC update")
    state["failed"] = True
    geometry = state["geometry"]
    parameters = _parameters(model, geometry)
    epoch = state.get("epoch")
    if epoch is not None:
        from relax.distributed.checkpoint_service.backends.shard_p2p.remote.rpc_receipts import index_receipts

        receipts = command.get("source_receipts")
        if not isinstance(receipts, list):
            raise RuntimeError("Colocate NIXL requires actual owner completion receipts")
        validator = state.get("remote_receipt_validator")
        if validator is not None:
            validator.validate(index_receipts(receipts), epoch["generation"], command["version"])
        elif receipts:
            raise RuntimeError("Local-only receiver received unexpected NIXL receipts")
        if state["persistent_targets"]:
            from .replica_weight_sync import validate_replica_completion

            validate_replica_completion(state, receipts)
        if epoch["pinned"] is not None:
            epoch["pinned"].copy_to(epoch["parameters"])
    elif state["delivery"]["routes"]["nixl"]:
        raise RuntimeError("Colocate NIXL update has no registered allocation epoch")
    bindings = {}
    for item in command["bindings"]:
        key = (item["source_rank"], item["source"])
        if key in bindings:
            raise ValueError("Duplicate expert IPC source binding")
        bindings[key] = item["payload"]
    compiled_plan = state["compiled_plan"]
    if compiled_plan.plan_hash != state["plan_hash"]:
        raise RuntimeError("Compiled expert IPC plan identity changed")
    verify_native = state.get("audit_native", False)
    compiled_plan.apply(parameters, bindings, verify_native=verify_native)
    if (reference := state.get("native_reference")) is not None and _digests(parameters) != reference:
        raise RuntimeError("Colocate NIXL differs from the native-loader reference")
    if verify_native or reference is not None:
        logger.info(
            "COLOCATE_EXPERT_IPC_AUDIT engine=%d tp=%d version=%d parameters=%d exact=True",
            state["engine"],
            tp_rank,
            command["version"],
            len(parameters),
        )
        logger.info(
            "COLOCATE_EXPERT_IPC_COMPILED engine=%d tp=%d version=%d rectangles=%d cpu_template_bytes=%d",
            state["engine"],
            tp_rank,
            command["version"],
            *compiled_plan.template_statistics,
        )
    refresh_native_metadata(model, state["geometry"])
    if epoch is not None:
        torch.cuda.synchronize()
        if epoch["registration"] is not None and not state["persistent_targets"]:
            epoch["registration"].release()
        model._relax_native_weight_guard.lease.complete(epoch["token"])
        epoch["ready"] = True
        return
    state.pop("audit_native", None)
    state.update(version=command["version"], nonce=command["nonce"], failed=False, seed_pending=False)


def _complete_epoch(model: torch.nn.Module, command: dict, group) -> None:
    from .weight_sync_guard import commit_native_weight_lease

    state = model._relax_expert_ipc
    epoch = state.get("epoch")
    if epoch is None or not epoch["ready"] or epoch["version"] != command["version"]:
        raise RuntimeError("Colocate NIXL completion has no fenced allocation epoch")
    commit_native_weight_lease(model, epoch["identity"], group)
    model._relax_native_weight_guard.colocate_owner = None
    state.pop("epoch")
    state.pop("audit_native", None)
    state.pop("native_reference", None)
    state.update(version=command["version"], nonce=command["nonce"], failed=False, seed_pending=False)


def _decode_command(model: torch.nn.Module, weights: Sequence[tuple[str, torch.Tensor]], args) -> dict:
    if len(weights) != 1 or weights[0][1].numel() != 0:
        raise ValueError("Expert IPC control requires exactly one empty tensor")
    command = json.loads(weights[0][0])
    if command["op"] != "probe_nixl" and not supports_tp_shard_ipc(lambda name: getattr(args, name)):
        raise ValueError("Shard receiver requires TP/PP1 without LoRA or speculative decoding")
    if command["op"] == "seed":
        geometry = getattr(model, "_relax_expert_delivery", {}).get("geometry", {})
    elif command["op"] in ("describe_tp", "prepare", "probe_nixl", "retire"):
        geometry = command.get("geometry", {})
    else:
        geometry = getattr(model, "_relax_expert_ipc", {}).get("geometry", {})
    if geometry.get("tp_size") != args.tp_size:
        raise ValueError("Expert IPC layout differs from the running receiver TP")
    if (
        command["op"] not in ("probe_nixl", "retire")
        and geometry.get("expert_enabled", True)
        and not supports_expert_shard_layout(lambda name: getattr(args, name))
    ):
        raise ValueError("Direct experts require plain BF16 TP/DP1/EP1")
    return command


def control(model: torch.nn.Module, weights: Sequence[tuple[str, torch.Tensor]]) -> None:
    # A failed warm loader must not strand successful TP peers at SGLang's
    # outer completion barrier. Decode failures join the same agreement too.
    control_tp(model, weights)


def control_remote(model: torch.nn.Module, weights: Sequence[tuple[str, torch.Tensor]]) -> None:
    """Use the checked allocation epoch only for cross-node shard rounds."""
    control_tp(model, weights)


def control_tp(model: torch.nn.Module, weights: Sequence[tuple[str, torch.Tensor]]) -> None:
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.runtime_context import get_parallel, get_server_args

    _control_tp(model, weights, get_server_args(), get_parallel().tp_rank, get_tp_group().cpu_group)


def _selected_default_moe_runner(model: torch.nn.Module) -> str | None:
    try:
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
    except ImportError:
        return None
    runners = set()
    for layer in model.modules():
        if not isinstance(layer, FusedMoE):
            continue
        method = getattr(layer, "quant_method", None)
        backend = getattr(getattr(method, "runner", None), "runner_backend", None)
        if type(method) is not UnquantizedFusedMoEMethod or backend is None:
            return None
        runners.add(backend.value)
    return next(iter(runners)) if len(runners) == 1 else None


def _resident_layout(model: torch.nn.Module, args, native_flat_bucket: bool) -> dict:
    layout = getattr(model, "_relax_async_shard_layout", None)
    if layout is not None:
        return layout
    from relax.utils.misc import get_hf_config

    config = get_hf_config(args.model_path)
    config = getattr(config, "text_config", None) or config
    keys = (
        "pp_size",
        "tp_size",
        "ep_size",
        "moe_dp_size",
        "dwdp_size",
        "enable_eplb",
        "ep_num_redundant_experts",
        "init_expert_location",
        "ep_join_mode",
        "elastic_ep_backend",
        "speculative_algorithm",
        "speculative_draft_model_path",
        "moe_runner_backend",
        "json_model_override_args",
        "quantization",
        "enable_lora",
        "disable_shared_experts_fusion",
        "enforce_shared_experts_fusion",
        "kt_weight_path",
        "custom_weight_loader",
    )
    layout = {key: getattr(args, key) for key in keys if hasattr(args, key)}
    layout.update(
        is_cuda=torch.version.cuda is not None and torch.version.hip is None,
        dtype=str(next(model.parameters()).dtype).removeprefix("torch."),
        num_experts=getattr(config, "num_experts", None) or getattr(config, "n_routed_experts", None),
        hidden_size=getattr(config, "hidden_size", None),
        moe_intermediate_size=getattr(config, "moe_intermediate_size", None),
        quantization_config=getattr(config, "quantization_config", None),
        native_flat_bucket_v1=native_flat_bucket,
    )
    if layout["is_cuda"] and layout.get("moe_runner_backend") == "auto":
        layout["moe_runner_backend"] = _selected_default_moe_runner(model)
    model._relax_async_shard_layout = layout
    return layout


def _control_tp(
    model: torch.nn.Module, weights: Sequence[tuple[str, torch.Tensor]], args, tp_rank: int, group
) -> None:
    """Agree before mutation and after completion, including decoding
    failures."""
    import torch.distributed as dist

    guard = getattr(model, "_relax_native_weight_guard", None)
    if guard is not None and getattr(guard, "current_control", None) is not None:
        guard.control_entry_seen = True

    def agree(error, header=None):
        try:
            errors = [None] * dist.get_world_size(group)
            dist.all_gather_object(errors, (error, header), group=group)
            if any(item[0] is not None or item[1] != errors[0][1] for item in errors):
                raise RuntimeError(f"Colocate expert receiver failed: {errors}")
        except Exception:
            state = getattr(model, "_relax_expert_ipc", None)
            if state is not None:
                state["failed"] = True
            if guard is not None:
                guard.lease.fail()
            raise

    replies_by_op = {
        "describe_tp": "shard_p2p_tp_targets",
        "prepare": "shard_p2p_receivers",
        "probe_nixl": "shard_p2p_nixl_capabilities",
        "bind_epoch": "shard_p2p_epochs",
        "replica_bootstrap": "shard_p2p_replica_bootstrap",
        "replica_ready": "shard_p2p_replica_ready",
    }
    error, header, command, delivery = None, None, None, None
    try:
        command = _decode_command(model, weights, args)
        if (
            command.get("tp_rank") != tp_rank
            or (
                command.get("op") not in replies_by_op
                and command.get("op") not in ("seed", "apply", "retire", "replica_configure", "replica_gather")
            )
            or command.get("op") == "seed"
            and "delivery_hash" not in command
            or "tp" in command
            or "remote" in command
        ):
            raise ValueError("Missing or misrouted cold expert command")
        header = tuple(command.get(key) for key in ("session", "engine", "op", "version", "previous_version"))
        header += ("delivery_hash" in command, command.get("persistent_targets", False))
        if command["op"] == "seed":
            audit_native = command.get("audit_native")
            if type(audit_native) is not bool:
                raise ValueError("Expert native audit must be an explicit boolean")
            header += (audit_native,)
        if command["op"] == "describe_tp":
            if command.get("description_hash") != fingerprint(command["description"]):
                raise ValueError("Ordinary TP description checksum differs")
        elif command["op"] == "prepare":
            delivery = _prepare_delivery(model, command)
        elif command["op"] == "seed":
            _accept_delivery(model, command)
        elif command["op"] == "retire":
            state = getattr(model, "_relax_expert_ipc", None)
            if state is not None and (
                not state["persistent_targets"]
                or state["failed"]
                or state.get("epoch") is not None
                or state["seed_pending"]
                or "native_reference" in state
                or any(command.get(key) != state[key] for key in ("session", "engine", "version", "tp_rank"))
            ):
                raise RuntimeError("Cannot retire an incomplete or unrelated Async session")
            pending = getattr(model, "_relax_persistent_target_prefetch", None)
            if pending is not None and any(
                command.get(key) != pending["binding"]["identity"][key]
                for key in ("session", "engine", "version", "tp_rank")
            ):
                raise RuntimeError("Cannot retire an unrelated prepared resident registration")
    except Exception as exc:
        error = str(exc)
    agree(error, header)
    error = None
    try:
        if command["op"] == "describe_tp":
            from .tp_shard_layout import describe_tp_targets

            try:
                reply = describe_tp_targets(model, command["description"], tp_rank)
            except NotImplementedError as exc:
                logger.info("Ordinary TP native fallback: %s", exc)
                reply = dict(
                    description_hash=command["description_hash"],
                    tp_rank=tp_rank,
                    selected_hf=[],
                    components=[],
                    target_shapes={},
                    target_hf={},
                    writes=[],
                    native_refresh=False,
                )
            reply.update({key: command[key] for key in ("session", "engine", "version", "nonce")})
        elif command["op"] == "prepare":
            reply = dict(
                identity=delivery["identity"],
                receiver=delivery["delivery"]["receiver"],
                logical_plan_hash=delivery["logical_plan_hash"],
                plan_hash=delivery["plan_hash"],
            )
            if delivery["persistent_targets"]:
                reply["replica_parameters"] = delivery["replica_parameters"]
            model._relax_expert_delivery = delivery
            _prepare_persistent_targets(model, command, delivery)
        elif command["op"] == "retire":
            state = getattr(model, "_relax_expert_ipc", None)
            if state is not None:
                from .replica_weight_sync import retire_replica_group

                retire_replica_group(state)
            retire_persistent_targets(model)
            model.__dict__.pop("_relax_expert_ipc", None)
            model.__dict__.pop("_relax_expert_delivery", None)
        elif command["op"] == "probe_nixl":
            from relax.distributed.checkpoint_service.backends.shard_p2p.remote.common import create_agent

            from .native_expert_layout import describe_native_fp8_experts

            try:
                if not supports_tp_shard_ipc(lambda name: getattr(args, name)):
                    raise NotImplementedError("Shard receiver requires TP/PP1 without LoRA or speculative decoding")
                guard = getattr(model, "_relax_native_weight_guard", None)
                if guard is None or len(guard.models) != 1 or guard.models[0] is not model:
                    raise NotImplementedError("Colocate NIXL requires one guarded native model")
                if getattr(model, "_relax_nixl_agent", None) is None:
                    model._relax_nixl_agent = create_agent()
            except Exception as exc:
                # Unsupported UCX is a capability result, not an uncertain
                # native write. Do not quarantine an otherwise usable model.
                reply = dict(supported=False, reason=str(exc))
            else:
                reply = dict(supported=True)
                if "persistent_targets" in command:
                    from .native_flat_bucket import native_flat_bucket_supported

                    reply["native_flat_bucket_v1"] = native_flat_bucket_supported(model)
                    if command["persistent_targets"]:
                        state = getattr(model, "_relax_expert_ipc", None)
                        reply.update(
                            layout=_resident_layout(model, args, reply["native_flat_bucket_v1"]),
                            session=state["session"] if state else None,
                        )
                else:
                    try:
                        native_experts = describe_native_fp8_experts(model)
                    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
                        logger.info("Native FP8 expert layout is unavailable: %s", exc)
                        native_experts = None
                    if native_experts is not None:
                        reply["native_fp8_experts"] = native_experts
        elif command["op"] == "bind_epoch":
            reply = _bind_epoch(model, command, tp_rank)
        elif command["op"].startswith("replica_"):
            from .replica_weight_sync import control_replica

            state = model._relax_expert_ipc
            reply = control_replica(model, command, _parameters(model, state["geometry"]))
        else:
            apply_command(model, command, tp_rank)
    except Exception as exc:
        logger.exception("Shard IPC receiver command failed: %s", command["op"])
        error = str(exc)
    agree(error)
    if command["op"] == "apply" and "epoch_generation" in command:
        _complete_epoch(model, command, group)
    if command["op"] in replies_by_op:
        replies = [None] * dist.get_world_size(group)
        dist.all_gather_object(replies, reply, group=group)
        # The scheduler guard forwards this one-shot reply through SGLang's
        # existing success/message response, after the native RPC completes.
        model._relax_weight_sync_reply = json.dumps({replies_by_op[command["op"]]: replies}, separators=(",", ":"))
