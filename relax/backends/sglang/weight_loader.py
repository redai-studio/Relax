# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""In-place native expert slices for SGLang's custom weight loader API."""

import json
import re
from collections.abc import Callable, Sequence
from uuid import uuid4

import torch


EXPERT_SLICE_LOADER = "relax.backends.sglang.weight_loader.load_expert_slices"
EXPERT_IPC_LOADER = "relax.backends.sglang.shard_p2p_weight_loader.control"
TP_IPC_LOADER = "relax.backends.sglang.shard_p2p_weight_loader.control_tp"
COLOCATE_NIXL_LOADER = "relax.backends.sglang.shard_p2p_weight_loader.control_remote"
NATIVE_SYNC_FENCE_LOADER = "relax.backends.sglang.weight_loader.fence_native_weights"
_SLICE_PREFIX = "relax.expert_slice.v1:"
_PARAMETER = re.compile(r"model\.layers\.\d+\.mlp\.experts\.(w13_weight|w2_weight)")


def shard_probe_commands(
    serialize: Callable[..., str], session: str, engine: int, tp_size: int, *, persistent_targets: bool | None = None
) -> list[str]:
    base = dict(op="probe_nixl", session=session, engine=engine, version=0, geometry=dict(tp_size=tp_size))
    if persistent_targets is not None:
        base["persistent_targets"] = persistent_targets
    return [
        serialize([(json.dumps(dict(base, tp_rank=tp, nonce=uuid4().hex)), torch.empty(0))], output_str=True)
        for tp in range(tp_size)
    ]


def supports_tp_shard_ipc(get: Callable[[str], object]) -> bool:
    tp_size = get("tp_size")
    return (
        type(tp_size) is int
        and tp_size > 0
        and get("pp_size") == 1
        and not get("enable_lora")
        and get("speculative_algorithm") is None
    )


def supports_expert_shard_layout(get: Callable[[str], object]) -> bool:
    return (
        (get("dp_size"), get("ep_size")) == (1, 1) and get("quantization") is None and not get("enable_dp_attention")
    )


def normalize_shard_control_response(response: dict | None, load_format: str | None) -> dict | None:
    """DP schedulers can return the same TP-group reply separated by pipes."""
    if load_format not in (COLOCATE_NIXL_LOADER, EXPERT_IPC_LOADER, TP_IPC_LOADER):
        return response
    if not response or response.get("success") is not True:
        return response
    message = response.get("message", "").lstrip()
    if not message.startswith("{"):
        return response

    decoder = json.JSONDecoder()
    reply, end = decoder.raw_decode(message)
    first_reply = message[:end]
    remaining = message[end:].strip()
    if not remaining:
        return response
    while remaining:
        if not remaining.startswith("|"):
            raise ValueError("Invalid SGLang shard control reply separator")
        remaining = remaining[1:].lstrip()
        duplicate, end = decoder.raw_decode(remaining)
        if duplicate != reply:
            raise ValueError("SGLang DP schedulers disagree on the shard control reply")
        remaining = remaining[end:].strip()
    return {**response, "message": first_reply}


def fence_native_weights(model: torch.nn.Module, weights: Sequence[tuple[str, torch.Tensor]]) -> None:
    """Wait for CUDA reads before SGLang acknowledges this empty weight update.

    Each TP worker waits for all streams on its current device. This loader
    does not load tensors or release Actor memory; its import path is part of
    the sender/receiver compatibility check.
    """
    if weights:
        raise ValueError("A native weight fence must not contain tensors")
    torch.cuda.synchronize()


def expert_slice_name(name: str, start: int, shape: Sequence[int]) -> str:
    """Encode the receiver-local offset and expected full parameter shape."""
    return _SLICE_PREFIX + json.dumps([name, start, list(shape)], separators=(",", ":"))


@torch.no_grad()
def load_expert_slices(model: torch.nn.Module, weights: Sequence[tuple[str, torch.Tensor]]) -> None:
    """Validate a complete request, then copy into existing parameter storage.

    Resolve parameters on every call: rollout memory may have been released and
    restored since the previous update. No model handles or GPU buffers
    persist.
    """
    copies, ranges = [], {}
    for descriptor, tensor in weights:
        if not descriptor.startswith(_SLICE_PREFIX):
            raise ValueError("Unsupported expert slice descriptor")
        name, start, shape = json.loads(descriptor[len(_SLICE_PREFIX) :])
        if (
            not isinstance(name, str)
            or _PARAMETER.fullmatch(name) is None
            or type(start) is not int
            or not isinstance(shape, list)
            or len(shape) != 3
            or any(type(value) is not int or value <= 0 for value in shape)
        ):
            raise ValueError("Invalid expert slice metadata")
        parameter = model.get_parameter(name)
        if (
            tuple(parameter.shape) != tuple(shape)
            or parameter.dtype != torch.bfloat16
            or tensor.dtype != parameter.dtype
            or tensor.device != parameter.device
            or tensor.ndim != 3
            or tuple(tensor.shape[1:]) != tuple(shape[1:])
            or not 0 <= start < start + tensor.shape[0] <= shape[0]
        ):
            raise ValueError(f"Expert slice does not match receiver parameter: {name}")
        end = start + tensor.shape[0]
        previous = ranges.setdefault(name, [])
        if any(start < other_end and other_start < end for other_start, other_end in previous):
            raise ValueError(f"Overlapping expert slices: {name}")
        previous.append((start, end))
        copies.append((parameter.narrow(0, start, tensor.shape[0]), tensor))
    for destination, tensor in copies:
        destination.copy_(tensor)
