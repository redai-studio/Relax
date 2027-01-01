# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""FSDP2 runtime helpers: sharding, offload/onload, trajectory sidecar I/O.

Kept separate from the actor so the wrapping policy and the sidecar contract
can be unit-tested without a full Ray training loop. Design references: full-FT
FSDP state (10.1), owner state machine offload/onload (3.2), group trajectory
sidecar write order (5.3).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from collections.abc import Iterable


logger = get_logger(__name__)

__all__ = [
    "resolve_block_classes",
    "resolve_fine_grained_modules",
    "fsdp2_wrap",
    "upcast_trainable_params",
    "offload_module_to_cpu",
    "onload_module_to_device",
    "offload_optimizer_to_cpu",
    "onload_optimizer_to_device",
    "write_trajectory_sidecar",
    "hydrate_trajectory_sidecar",
]

_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def resolve_block_classes(model: torch.nn.Module) -> list[type[torch.nn.Module]]:
    """Discover transformer block classes to shard, via ``_no_split_modules``.

    HF-style transformers declare ``_no_split_modules`` (e.g.
    ``("QwenImageTransformerBlock",)``); each named class found on any
    submodule is a shard boundary. Falls back to the model's direct
    ``ModuleList`` children when the attribute is absent.
    """
    names = set(getattr(model, "_no_split_modules", None) or [])
    classes: list[type[torch.nn.Module]] = []
    seen = set()
    for module in model.modules():
        cls = type(module)
        if cls.__name__ in names and cls not in seen:
            seen.add(cls)
            classes.append(cls)
    if not classes:
        for module in model.modules():
            if isinstance(module, torch.nn.ModuleList) and len(module) > 0:
                cls = type(module[0])
                if cls not in seen:
                    seen.add(cls)
                    classes.append(cls)
    return classes


def resolve_fine_grained_modules(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Resolve explicitly marked inner FSDP boundaries.

    Model policies may set ``_fsdp_fine_grained`` on selected submodules. These
    modules are nested inside the transformer block boundary and must be
    sharded before their parents. Instance markers avoid sharding every module
    of a broad class such as ``Linear``.
    """
    return [module for module in model.modules() if getattr(module, "_fsdp_fine_grained", False)]


@torch.no_grad()
def upcast_trainable_params(model: torch.nn.Module, dtype: torch.dtype) -> int:
    """Promote only the TRAINABLE parameters to ``dtype``; return the count.

    Under LoRA the base is frozen and only the adapter carries gradients, so
    this raises the precision of the optimizer's master copy without touching
    the frozen bulk. It must run before any ``fully_shard`` (DTensors are
    skipped, and they cannot be re-cast this way afterwards).

    This is not a micro-optimization: with a bf16 master, the ~1e-4 relative
    updates a diffusion RL run produces round off the mantissa on every step,
    so the policy stops moving while grad norm and loss still look healthy.
    ``MixedPrecisionPolicy.param_dtype`` is deliberately left alone, so the copy
    that participates in the forward is still bf16 and the arithmetic -- hence
    the GRPO ratio -- matches full FT exactly.
    """
    from torch.distributed.tensor import DTensor

    count = 0
    for param in model.parameters():
        if isinstance(param, DTensor) or not param.dtype.is_floating_point or not param.requires_grad:
            continue
        if param.dtype != dtype:
            param.data = param.data.to(dtype)
            count += 1
    return count


def fsdp2_wrap(
    model: torch.nn.Module,
    *,
    device_mesh=None,
    param_dtype: str = "bf16",
    reduce_dtype: str = "fp32",
    reshard_after_forward: bool = True,
    cpu_offload: bool = False,
    activation_checkpointing: bool = False,
    master_dtype: str | None = None,
    cast_root_forward_inputs: bool = True,
) -> torch.nn.Module:
    """Apply FSDP2 ``fully_shard`` per transformer block, then to the root.

    Only the trainable transformer is passed here; frozen VAE / text-encoder
    modules live outside and carry no gradients (design doc 10.1). Each block
    is sharded first so the root wrap only holds the leftover parameters.

    When ``activation_checkpointing`` is set, each transformer block is wrapped
    with a non-reentrant checkpoint FIRST (so the block's forward activations are
    recomputed in backward instead of stored) and then sharded — this is the
    dominant lever for the FlowGRPO replay, whose grad graph otherwise holds the
    full-resolution activations of every trained SDE step.

    ``master_dtype`` (LoRA runs: ``fp32``) upcasts the trainable parameters
    before sharding; see :func:`upcast_trainable_params`. ``None`` -- the
    default -- leaves full FT bit-identical.

    FSDP2 shards each parameter individually, so a block holding trainable LoRA
    adapters alongside frozen base weights is fine (unlike FSDP1's FlatParameter,
    which required uniform ``requires_grad`` per unit).
    """
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

    mp_policy = MixedPrecisionPolicy(
        param_dtype=_DTYPES[param_dtype],
        reduce_dtype=_DTYPES[reduce_dtype],
    )
    offload_policy = CPUOffloadPolicy() if cpu_offload else None
    kwargs = {"mp_policy": mp_policy, "reshard_after_forward": reshard_after_forward}
    if device_mesh is not None:
        kwargs["mesh"] = device_mesh
    if offload_policy is not None:
        kwargs["offload_policy"] = offload_policy

    if master_dtype is not None:
        promoted = upcast_trainable_params(model, _DTYPES[master_dtype])
        logger.info(f"fsdp2_wrap: promoted {promoted} trainable param(s) to {master_dtype} optimizer masters")

    block_classes = tuple(resolve_block_classes(model))
    fine_grained_modules = resolve_fine_grained_modules(model)
    shard_targets: tuple = block_classes
    if block_classes and activation_checkpointing:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl,
            CheckpointWrapper,
            apply_activation_checkpointing,
            checkpoint_wrapper,
        )

        def _wrap(module: torch.nn.Module) -> torch.nn.Module:
            return checkpoint_wrapper(module, checkpoint_impl=CheckpointImpl.NO_REENTRANT)

        apply_activation_checkpointing(
            model, checkpoint_wrapper_fn=_wrap, check_fn=lambda m: isinstance(m, block_classes)
        )
        # After AC the blocks are wrapped, so shard the CheckpointWrappers.
        shard_targets = (CheckpointWrapper,)

    for module in fine_grained_modules:
        fully_shard(module, **kwargs)
    if block_classes:
        for module in model.modules():
            if isinstance(module, shard_targets):
                fully_shard(module, **kwargs)
    # ART keeps FP32 timestep/noise-scale metadata at the root. Child blocks
    # still receive the usual mixed-precision activation cast. The adapter owns
    # the dtype of actual root activations (BF16 in the reference recipe).
    root_kwargs = dict(kwargs)
    root_kwargs["mp_policy"] = MixedPrecisionPolicy(
        param_dtype=_DTYPES[param_dtype],
        reduce_dtype=_DTYPES[reduce_dtype],
        cast_forward_inputs=cast_root_forward_inputs,
    )
    fully_shard(model, **root_kwargs)
    logger.info(
        f"FSDP2 wrapped model; fine-grained modules: {len(fine_grained_modules)} "
        f"({sorted({type(m).__name__ for m in fine_grained_modules})}); "
        f"block classes: {[c.__name__ for c in block_classes]}; "
        f"activation_checkpointing={activation_checkpointing}, cpu_offload={cpu_offload}, "
        f"master_dtype={master_dtype}"
    )
    return model


_PIN_MEMORY = os.environ.get("RELAX_FSDP_OFFLOAD_PIN_MEMORY", "1") == "1"


def _storage_carrier(t: torch.Tensor) -> torch.Tensor:
    """The tensor that actually owns the bytes.

    For an FSDP2 parameter this is the DTensor's local shard; for a plain
    tensor it is the tensor itself.
    """
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:  # pragma: no cover - torch built without DTensor
        return t
    return t._local_tensor if isinstance(t, DTensor) else t


def _wrap_like_dtensor(template: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
    """Wrap ``local`` with ``template``'s DTensor spec without moving devices.

    ``DTensor.from_local`` moves ``local`` onto ``device_mesh.device_type``
    (pulling a CPU buffer right back to CUDA). Constructing ``DTensor`` with
    the original ``_spec`` keeps ``local`` on CPU so VRAM is genuinely freed
    while preserving sharding metadata for ``get_state_dict`` / ``dcp.save``.
    """
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:  # pragma: no cover - torch built without DTensor
        return local
    if isinstance(template, DTensor):
        return DTensor(local, template._spec, requires_grad=False)
    return local


@torch.no_grad()
def _stage_offload_storage(
    t: torch.Tensor,
    seen_storages: set[int],
) -> tuple[torch.Tensor, torch.UntypedStorage, int] | None:
    """Queue an async D2H copy of ``t``'s storage; return ``(local, storage, nbytes)``.

    The tensor object, its device and its metadata are left untouched — only
    the underlying allocation will be released after synchronization. That
    distinction is the whole point: FSDP2's ``FSDPParam._sharded_param_data``
    (the buffer ``all_gather_inputs`` reads) ALIASES the same storage as the
    parameter's ``_local_tensor``, so resizing that one storage moves both
    views together. Rebinding ``_local_tensor`` to a CPU tensor instead would
    desynchronize them and the forward would silently keep reading the stale
    pre-offload weights forever.

    Reassigning ``param.data`` does not work either: ``.data`` on a DTensor
    parameter returns a fresh alias whose ``_local_tensor`` is a different
    object, so the write never reaches the parameter and the offload is a
    no-op (the previous implementation freed exactly zero bytes under
    ``fully_shard``).

    The host copy is pinned and reused across sleep/wake cycles: pinned memory
    lets the driver DMA straight from the device instead of staging through a
    bounce buffer, and reusing the buffer avoids re-paying the page-locking
    cost plus the transient 2x host peak a reallocation would cause. Mirrors
    :class:`relax.backends.megatron.weight_update.train_offload._SelectiveOffloadStrategy`.

    Returns ``None`` when ``t`` is already on CPU, already offloaded, or shares
    an underlying storage already staged in this pass. The caller must
    synchronize every staged CUDA device before recording
    ``local._relax_offload_bytes`` and calling ``storage.resize_(0)`` so every
    queued D2H copy completes before its source memory is reclaimed.
    """
    local = _storage_carrier(t)
    if local.device.type == "cpu":
        return None
    storage = local.untyped_storage()
    nbytes = storage.size()
    if nbytes == 0:  # already offloaded
        return None
    ptr = storage.data_ptr()
    if ptr in seen_storages:
        return None
    seen_storages.add(ptr)
    cpu_data = getattr(local, "_relax_cpu_data", None)
    if (
        cpu_data is None
        or cpu_data.shape != local.shape
        or cpu_data.dtype != local.dtype
        or cpu_data.stride() != local.stride()
    ):
        cpu_data = torch.empty_like(local, device=torch.device("cpu"), pin_memory=_PIN_MEMORY)
        local._relax_cpu_data = cpu_data
    cpu_data.copy_(local, non_blocking=True)
    return local, storage, nbytes


@torch.no_grad()
def _onload_storage(t: torch.Tensor) -> torch.device | None:
    """Reallocate ``t``'s device storage and restore it from the CPU copy.

    Returns the destination device when an async H2D copy was queued, or
    ``None`` when ``t`` was not offloaded.
    """
    local = _storage_carrier(t)
    nbytes = getattr(local, "_relax_offload_bytes", None)
    if nbytes is None:  # never offloaded by us
        return None
    storage = local.untyped_storage()
    if storage.size() == 0:
        storage.resize_(nbytes)
    local.copy_(local._relax_cpu_data, non_blocking=True)
    del local._relax_offload_bytes
    return local.device


@torch.no_grad()
def offload_module_to_cpu(module: torch.nn.Module) -> None:
    """Release a module's parameter/buffer device memory (ROLLOUT / REWARD
    phases).

    Pairs with :func:`onload_module_to_device`. Between the two the module is
    unusable — every parameter has zero-sized storage — which is exactly the
    contract the colocate owner state machine wants.

    Uses a two-phase batch (queue all async D2H copies into pinned host
    buffers, synchronize each involved CUDA device once, then release every
    storage) so PCIe DMA transfers pipeline instead of synchronizing per
    parameter.
    """
    seen_storages: set[int] = set()
    pending: list[tuple[torch.Tensor, torch.UntypedStorage, int]] = []
    devices: set[torch.device] = set()
    for p in module.parameters(recurse=True):
        staged = _stage_offload_storage(p, seen_storages)
        if staged is not None:
            pending.append(staged)
            if staged[0].device.type == "cuda":
                devices.add(staged[0].device)
    for b in module.buffers(recurse=True):
        staged = _stage_offload_storage(b, seen_storages)
        if staged is not None:
            pending.append(staged)
            if staged[0].device.type == "cuda":
                devices.add(staged[0].device)
    if pending:
        for dev in devices:
            torch.cuda.synchronize(dev)
        for local, storage, nbytes in pending:
            local._relax_offload_bytes = nbytes
            storage.resize_(0)
        pending.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def onload_module_to_device(module: torch.nn.Module, device: torch.device) -> None:
    """Restore a module's parameters and buffers onto ``device``.

    ``device`` is accepted for symmetry and validated against where the
    storages actually live: offload never moved the tensors, so they come back
    exactly where they were.
    """
    devices: set[torch.device] = set()
    for p in module.parameters(recurse=True):
        dev = _onload_storage(p)
        if dev is not None and dev.type == "cuda":
            devices.add(dev)
    for b in module.buffers(recurse=True):
        dev = _onload_storage(b)
        if dev is not None and dev.type == "cuda":
            devices.add(dev)
    for dev in devices:
        torch.cuda.synchronize(dev)


@torch.no_grad()
def offload_optimizer_to_cpu(optimizer: torch.optim.Optimizer) -> None:
    """Offload optimizer state tensors to reusable pinned CPU buffers.

    Unlike :func:`offload_module_to_cpu`, this leaves each ``optimizer.state``
    entry pointing at a live CPU tensor (or CPU-backed DTensor) instead of a
    zero-sized GPU storage. ``_sync_save_and_release`` saves DCP checkpoints
    while the optimizer is offloaded to CPU, so ``get_state_dict`` /
    ``dcp.save`` must still read valid host tensors directly.

    Reusing pinned host buffers across sleep/wake cycles avoids per-step
    pageable host allocations and enables pipelined async D2H/H2D DMA.
    """
    cache: dict[torch.Tensor, dict[object, torch.Tensor]] | None = getattr(
        optimizer, "_relax_pinned_state_cache", None
    )
    if cache is None:
        cache = {}
        optimizer._relax_pinned_state_cache = cache

    pending: list[tuple[dict, object, torch.Tensor, torch.Tensor]] = []
    devices: set[torch.device] = set()
    for param, state in optimizer.state.items():
        param_cache = cache.get(param)
        for key, val in state.items():
            if not isinstance(val, torch.Tensor):
                continue
            local = _storage_carrier(val)
            if local.device.type == "cpu":
                continue
            if param_cache is None:
                param_cache = {}
                cache[param] = param_cache
            cpu_buf = param_cache.get(key)
            if (
                cpu_buf is None
                or cpu_buf.shape != local.shape
                or cpu_buf.dtype != local.dtype
                or cpu_buf.stride() != local.stride()
            ):
                cpu_buf = torch.empty_like(local, device=torch.device("cpu"), pin_memory=_PIN_MEMORY)
                param_cache[key] = cpu_buf
            cpu_buf.copy_(local, non_blocking=True)
            pending.append((state, key, val, cpu_buf))
            if local.device.type == "cuda":
                devices.add(local.device)

    if pending:
        for dev in devices:
            torch.cuda.synchronize(dev)
        for state, key, val, cpu_buf in pending:
            state[key] = _wrap_like_dtensor(val, cpu_buf)
        pending.clear()
        del val, local
        if devices:
            torch.cuda.empty_cache()


@torch.no_grad()
def onload_optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    """Restore optimizer state tensors from CPU onto ``device``.

    Preserves 0-D CPU ``step`` counters created by non-capturable/non-fused
    ``AdamW`` (moving them to CUDA adds needless host syncs), while restoring
    ``step`` onto ``device`` for ``capturable`` / ``fused`` parameter groups
    (or any ``step`` previously offloaded from a device) alongside all sharded
    state tensors.
    """
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    cuda_step_param_ids = {
        id(param)
        for group in optimizer.param_groups
        if group.get("capturable") or group.get("fused")
        for param in group["params"]
    }
    cache: dict[torch.Tensor, dict[object, torch.Tensor]] | None = getattr(
        optimizer, "_relax_pinned_state_cache", None
    )

    sync_devices: set[torch.device] = set()
    for param, state in optimizer.state.items():
        cached_param_state = cache.get(param) if cache is not None else None
        for key, val in state.items():
            if not isinstance(val, torch.Tensor):
                continue
            local = _storage_carrier(val)
            if (
                key == "step"
                and local.ndim == 0
                and local.device.type == "cpu"
                and id(param) not in cuda_step_param_ids
                and (cached_param_state is None or key not in cached_param_state)
            ):
                continue
            if local.device == target:
                continue
            gpu_buf = torch.empty_like(local, device=target)
            gpu_buf.copy_(local, non_blocking=True)
            state[key] = _wrap_like_dtensor(val, gpu_buf)
            if target.type == "cuda":
                sync_devices.add(target)
            if local.device.type == "cuda":
                sync_devices.add(local.device)

    for dev in sync_devices:
        torch.cuda.synchronize(dev)


# ---------------------------------------------------------------------------
# Trajectory sidecar I/O (safetensors, atomic write order)
# ---------------------------------------------------------------------------


def write_trajectory_sidecar(
    path: str,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> str:
    """Write a group trajectory sidecar with the fixed atomic order.

    ``.tmp -> fsync -> atomic rename`` (design doc 5.3) so a manifest that
    references the sidecar is only committed after the file is durable. Tensors
    are moved to CPU and made contiguous for safetensors.
    """
    from safetensors.torch import save_file

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    tmp = path + ".tmp"
    save_file(cpu_tensors, tmp, metadata=metadata)
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    return path


def hydrate_trajectory_sidecar(
    path: str,
    keys: Iterable[str] | None = None,
    device: str = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load a trajectory sidecar; optionally only the requested ``keys``.

    Returns ``(tensors, metadata)``. Uses safetensors lazy loading so a replay
    step can hydrate just the tensors it needs.
    """
    from safetensors import safe_open

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(path, framework="pt", device=device) as f:
        metadata = dict(f.metadata() or {})
        wanted = list(keys) if keys is not None else list(f.keys())
        for k in wanted:
            tensors[k] = f.get_tensor(k)
    return tensors, metadata
