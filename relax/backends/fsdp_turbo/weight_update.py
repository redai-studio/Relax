# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Synchronize FSDPTurbo weights to colocated SGLang engines.

Ordinary tensors are gathered and bucketed; replicated CPU PLE tables are
streamed as HF row shards. Both use per-engine Gloo gather and Ray IPC with
Megatron's ``flattened_bucket`` protocol. Colocate-only deployments have no
distributed-broadcast path.

Dense full-tensor chunks are byte-identical. A single-node engine shares one
host copy. For a multi-node engine in CPU shared-memory mode one sender per
host publishes its copy for the local slots. Per-rank streams keep separate
payloads because they can carry different experts or PLE shards.

Fused expert tensors always take the per-expert stream: experts are streamed
as HF per-expert names — never fused-name full-tensor chunks, whose engine
load path was never validated — and SGLang's stock MoE loaders filter them per
engine slot. The engines' resolved expert layout (including ``--sglang-config``
overrides) is queried once per connection. When an engine's IPC gather group
coincides with one EP group and the engine shards experts across that whole
group, only the EFS-dim shards are gathered and each rank streams its EP
group's experts, so every engine receives the union of its gather ranks'
experts. Otherwise (e.g. EP=256 while one engine's gather group holds 16
ranks, or a TP-only engine with the default ``ep_size=1``) the stream
switches to full coverage: each rank materializes the whole expert tensor
and streams the contiguous expert block its engine slot maps to
(``[block_id * E / ep, (block_id + 1) * E / ep)`` with
``block_id = group_rank // (group_size // ep)`` for an engine expert
parallelism of ``ep``). SGLang orders worker slots as [MoE DP, EP, MoE TP],
and the per-expert update path hands slot *i* to engine worker *i* and
applies only that worker's own contiguous EP block, so a strided assignment
would be silently dropped and a worker sharing its EP block with MoE TP
peers needs the same block replicated across that sub-group. The blocks
still cover every global expert exactly once per engine. Ranks without a
colocated rollout engine (GenRM split bundles: rollout + genrm GPUs sum to
the actor budget) join the covered ranks' expert branch for its mesh-wide
collectives under a dummy partition and submit nothing.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

import ray
import torch
import torch.distributed as dist
from ray import ObjectRef
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Replicate, Shard

from relax.backends.megatron.sglang import FlattenedTensorBucket, FlattenedTensorMetadata, MultiprocessingSerializer
from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.backends.megatron.weight_update.utils import raise_if_any_rank_failed
from relax.utils.device import device_module, make_current_torch_device
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.logging_utils import get_logger
from relax.utils.memory_utils import print_memory


if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Callable, Iterable, Sequence

    from ray.actor import ActorHandle

    from relax.distributed.checkpoint_service.backends.shard_p2p.fsdp_turbo_source import FSDPTurboExportSpec


logger = get_logger(__name__)

# FSDPTurbo prefixes HF parameter names with ``model.``; SGLang expects plain HF names.
_TURBO_PARAM_PREFIX = "model."
_PLE_TABLE_SUFFIX = ".ple.ple_embedding.ngram_embedding.weight"
# FSDPTurbo stores a layer's routed experts fused in one tensor
# (``gate_up_proj``: [E, 2I, H], ``down_proj``: [E, H, I]). MTP layers are
# excluded: SGLang's NEXTN draft loading is a separate path.
_FUSED_EXPERT_MARKERS = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")
# Per-expert buckets stay small: bucket_bytes only bounds the chunking
# granularity. The stream's peak resident weight memory is the larger of
# one layer's gathered contiguous copy for this rank's EP group and
# bucket_bytes.
_LOCAL_EXPERT_BUCKET_BYTES = 256 * 1024**2

# NPU IPC handles can fault during engine weight loads. FSDPTURBO_SYNC_CPU_SHM=1
# instead sends host tensors via /dev/shm and lets the engine copy them to device.
_SYNC_CPU_SHM = bool(int(os.environ.get("FSDPTURBO_SYNC_CPU_SHM", "0") or 0))

# Bounded wait for the engine's background memory inflows (TMS weights swap-in
# keeps DMAing device pages after resume_memory_occupation returns) to settle
# before the first chunk submit. 0 disables the wait.
_SETTLE_TIMEOUT_S = float(os.environ.get("FSDPTURBO_SYNC_SETTLE_TIMEOUT_S", "12") or 0)

# Two consecutive device-free samples within this slack count as settled.
_SETTLE_SLACK_BYTES = 32 * 1024**2

# Cap the dense stream's chunk bucket (bytes) below update_weight_buffer_size.
# Each in-flight window keeps roughly chunk + flatten copy + full_tensor unshard
# buffer resident on the train side, and the engine deserialize holds its own
# bucket-sized copy per slot; the double-window pipeline overlaps two windows.
# Smaller buckets cut the sync-window device peak linearly at the cost of more
# per-chunk roundtrips. 0 keeps update_weight_buffer_size unchanged.
_DENSE_BUCKET_CAP_MB = int(os.environ.get("FSDPTURBO_SYNC_DENSE_BUCKET_MB", "0") or 0)

# Per-stream weight-sync timing, sharing the actor's
# RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING switch so one env var lights up both.
_WSYNC_TIMING = os.environ.get("RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING") == "1"
# Device memory snapshot at weight-sync end: current usage plus the sync's
# allocator peaks (reset at entry, read at exit).
_WSYNC_MEMORY = os.environ.get("RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY") == "1"


@contextmanager
def _wsync_stage(timings: dict[str, float] | None, name: str):
    """Accumulate wall-clock into ``timings[name]`` across repeated enters."""
    if timings is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - started


def _wait_engine_memory_settle(timeout_s: float, poll_s: float = 0.5) -> float:
    """Block until this rank's device free stops dropping, bounded by
    timeout_s.

    The engine resumes its offloaded weights via TMS swap-in that keeps DMAing
    device pages in the background after resume_memory_occupation returns,
    while the chunk stream is already loading weights: the draft (MTP) fused-
    expert path allocates a param-sized ~200MB layout temporary per chunk and
    dies when the device floor reaches zero mid-stream (16-machine run, weight-
    sync v68). Waiting here lets the residual inflow drain before the first
    chunk submit; rank 0's first-chunk serialize already overlapped most of the
    window. Returns the seconds waited.
    """
    if timeout_s <= 0:
        return 0.0
    dev = device_module.current_device()
    prev_free = device_module.mem_get_info(dev)[0]
    waited = 0.0
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        time.sleep(poll_s)
        waited += poll_s
        free = device_module.mem_get_info(dev)[0]
        if abs(free - prev_free) <= _SETTLE_SLACK_BYTES:
            break
        prev_free = free
    return waited


def _strip_turbo_param_prefix(name: str) -> str:
    return name.removeprefix(_TURBO_PARAM_PREFIX)


def _is_fused_expert_param(name: str) -> bool:
    """Whether ``name`` is a fused routed-expert tensor handled by the local
    expert stream."""
    if "mtp" in name:
        return False
    # The consumer (_iter_local_expert_chunks) accepts these names by
    # endswith; a substring match would also capture suffixed names
    # (gate_up_proj.weight, LoRA adapters, quant scales) and route them
    # into a stream that rejects them outright.
    return any(name.endswith(marker) for marker in _FUSED_EXPERT_MARKERS)


def _engine_retains_weights_across_offload(args: Namespace) -> bool:
    """Whether the rollout engines provably keep their weights across
    ``release/resume_memory_occupation`` cycles.

    ``--offload-rollout`` frees the engine's GPU weight pages after every
    generation round; they only come back intact when SGLang runs with a
    weights CPU backup. ``_compute_server_args`` force-enables that backup for
    ``--qwen-ple-skip-frozen-sync`` and for LoRA adapter mode (base weights are
    pushed exactly once there), and the ``--sglang-*`` ServerArgs mirror passes
    ``--sglang-enable-weights-cpu-backup`` straight through. ``--sglang-config``
    overrides apply after all of those and can flip the backup off for any
    engine group - the ``--qwen-ple-skip-frozen-sync`` path being the
    exception, whose startup guard rejects such an override - so a YAML's
    presence means the CLI alone cannot confirm retention. V4.1 checks
    the resolved engine reports separately. Without one of the
    confirmations above the frozen-weight skips must stay off so every round
    re-sends the tensors the offload dropped.
    """
    if not args.offload_rollout:
        return True
    if args.qwen_ple_skip_frozen_sync:
        return True
    if args.sglang_config:
        return False
    if args.lora_adapter_mode and args.lora_rank:
        return True
    return bool(getattr(args, "sglang_enable_weights_cpu_backup", False))


class _ExpertShardInfo(NamedTuple):
    """Local rank's slice of the expert dimension."""

    ep_dim: int  # mesh dimension holding the Shard(dim=0) placement
    num_local: int  # experts owned per EP group
    gid_start: int  # first global expert id of this rank's EP group


def _expert_shard_info(tensor: DTensor) -> _ExpertShardInfo | None:
    """Resolve this rank's global expert range from the DTensor layout.

    ``None`` when the expert dimension is not EP-sharded (every rank would hold
    every expert) or this rank has no coordinate on the mesh.
    """
    shard_dims = [
        mesh_dim
        for mesh_dim, placement in enumerate(tensor.placements)
        if isinstance(placement, Shard) and placement.dim == 0
    ]
    if len(shard_dims) != 1:
        return None
    ep_dim = shard_dims[0]
    mesh = tensor.device_mesh
    coord = mesh.get_coordinate()
    if coord is None:
        return None
    ep_size = mesh.size(ep_dim)
    num_experts = tensor.shape[0]
    if num_experts % ep_size:
        return None
    num_local = num_experts // ep_size
    return _ExpertShardInfo(ep_dim=ep_dim, num_local=num_local, gid_start=coord[ep_dim] * num_local)


def _mesh_ep_group_ranks(mesh, ep_dim: int) -> list[int]:
    """Ranks sharing this rank's EP group: the mesh axis slicing the expert
    dim, in mesh order."""
    coord = mesh.get_coordinate()
    index = [slice(None)] * mesh.ndim
    for dim, value in enumerate(coord):
        index[dim] = value
    index[ep_dim] = slice(None)
    return mesh.mesh[tuple(index)].tolist()


def _expert_local_geometry(tensor: DTensor, ipc_group) -> tuple[bool, str]:
    """Whether per-expert local sync covers the engine from this rank's
    placement.

    Feasible when an engine's IPC gather group coincides with one EP group: the
    training ranks under an engine then cover each global expert exactly once,
    and the engine's own EP filter keeps exactly its local experts. Non-expert
    shard dims must tile evenly so the gathered experts are whole.
    """
    info = _expert_shard_info(tensor)
    if info is None:
        return False, "the expert dimension is not sharded across an EP group"
    mesh = tensor.device_mesh
    for mesh_dim, placement in enumerate(tensor.placements):
        if isinstance(placement, Shard) and placement.dim != 0:
            if tensor.shape[placement.dim] % mesh.size(mesh_dim):
                return False, f"expert tensor dim {placement.dim} shards unevenly across its mesh axis"
    if ipc_group is None:
        return False, "rollout engines are not colocated for IPC weight sync"
    ep_ranks = _mesh_ep_group_ranks(mesh, info.ep_dim)
    ipc_ranks = dist.get_process_group_ranks(ipc_group)
    # Ordered comparison: the EFS gather delivers the EP axis in mesh order,
    # and engine slot i only applies the contiguous expert block worker i
    # owns, so a rank-order mismatch would silently misroute the blocks.
    if ep_ranks != ipc_ranks:
        return False, f"EP group ranks {ep_ranks} do not match the engine IPC gather group {ipc_ranks}"
    return True, ""


def _unshard_expert_group(tensor: DTensor) -> torch.Tensor:
    """All-gather the EFS-dim shards while keeping the expert dim EP-sharded.

    ``redistribute`` replicates every non-expert placement, so the only
    collectives are all-gathers on the EFS axes; ``to_local()`` then holds this
    rank's EP group of complete experts instead of the whole layer.
    """
    placements = [
        Replicate() if isinstance(placement, Shard) and placement.dim != 0 else placement
        for placement in tensor.placements
    ]
    return tensor.redistribute(placements=placements).to_local()


def _gather_experts_to_host(tensor: DTensor, info: _ExpertShardInfo) -> torch.Tensor:
    """Gather bounded groups of local experts into one complete CPU projection."""
    mesh = tensor.device_mesh
    local = tensor.to_local()
    host = torch.empty((info.num_local, *tensor.shape[1:]), dtype=tensor.dtype, device="cpu")
    # The EFS all-gather and its reordered result can coexist on device.
    # Each EP rank takes the same slice within its own contiguous expert block.
    experts_per_tile = max(1, (128 * 1024**2) // host[0].nbytes)
    for start in range(0, info.num_local, experts_per_tile):
        part = local[start : start + experts_per_tile]
        tile = DTensor.from_local(
            part,
            mesh,
            tensor.placements,
            shape=torch.Size((part.size(0) * mesh.size(info.ep_dim), *tensor.shape[1:])),
            stride=tensor.stride(),
            run_check=False,
        )
        host[start : start + part.size(0)].copy_(_copy_bucket_to_host(_unshard_expert_group(tile).contiguous()))
    return host


def _query_engine_layouts(engines: Sequence[ActorHandle], group) -> tuple[list[dict], list[dict]]:
    """Fetch every engine's resolved expert layout and server_info, including
    overrides.

    The expert stream's coverage depends on the engines' effective expert
    parallelism and placement, which ``--sglang-config`` YAML can rewrite after
    the CLI mirror; ``args.sglang_ep_size`` alone cannot confirm them. One rank
    queries every engine's resolved server-info layout — the same
    ``/server_info`` merge the megatron expert-routing path reads, without its
    regular-only guard so P/D disaggregated groups answer too — and the verdict
    (layouts, server_infos, or the failure) is broadcast so every rank decides
    identically.
    """
    if not engines:
        return [], []
    status: list[Any] = [None]
    if dist.get_rank(group=group) == 0:
        try:
            results = ray.get([engine.get_server_info_layout.remote() for engine in engines])
            status[0] = (
                [layout for layout, _info in results],
                [dict(info or {}) for _layout, info in results],
                None,
            )
        except Exception as error:
            status[0] = ([], [], f"{type(error).__name__}: {error}")
    dist.broadcast_object_list(status, src=0, group=group)
    layouts, infos, error = status[0]
    if error is not None:
        raise RuntimeError(f"failed to query the rollout engines' expert layout: {error}")
    return layouts, infos


def _make_shard_p2p_rpc_launcher(
    engines: Sequence[Any],
    engine_gpu_counts: Sequence[int],
) -> Callable[[Any, list[tuple[str, torch.Tensor]]], Any]:
    """Build an RPC launcher matching SGLangEngine's per-slot
    ``MultiprocessingSerializer`` contract for ``SHARD_P2P_LOADER``."""
    from relax.distributed.checkpoint_service.backends.shard_p2p.common import SHARD_P2P_LOADER

    count_by_engine = {id(eng): max(1, int(cnt)) for eng, cnt in zip(engines, engine_gpu_counts, strict=True)}

    def _launch(engine: Any, cmd: list[tuple[str, torch.Tensor]]) -> Any:
        serialized = MultiprocessingSerializer.serialize(cmd, output_str=True)
        return engine.update_weights_from_tensor.remote(
            serialized_named_tensors=[serialized] * count_by_engine[id(engine)],
            load_format=SHARD_P2P_LOADER,
            flush_cache=False,
            selector="target",
            disable_draft_model=True,
        )

    return _launch


def _engine_layout_is_static(config: dict) -> bool:
    """Whether the engine's resolved expert layout keeps the stock static
    expert-to-worker mapping the per-expert stream relies on."""
    return not (
        config.get("pp_size") not in (None, 1)
        or int(config.get("moe_dp_size") or 1) != 1
        or int(config.get("dwdp_size") or 1) != 1
        or config.get("enable_eplb")
        or config.get("ep_num_redundant_experts")
        or config.get("init_expert_location") not in (None, "trivial")
        or config.get("ep_join_mode")
        or config.get("elastic_ep_backend")
    )


def _flatten_weight_bucket(
    named_tensors: list[tuple[str, torch.Tensor]], *, allow_view: bool
) -> FlattenedTensorBucket:
    # A single FP32 vocab matrix exceeds the bucket cap. Avoid torch.cat's
    # second 2.47 GiB allocation when a separate host copy will own the IPC data.
    if allow_view and len(named_tensors) == 1 and FlattenedTensorMetadata is not None:
        name, tensor = named_tensors[0]
        if tensor.is_contiguous() and getattr(FlattenedTensorBucket, "supports_multi_dtypes", False):
            metadata = FlattenedTensorMetadata(name, tensor.shape, tensor.dtype, 0, tensor.nbytes, tensor.nbytes)
            return FlattenedTensorBucket(flattened_tensor=tensor.view(-1).view(torch.uint8), metadata=[metadata])
    return FlattenedTensorBucket(named_tensors=named_tensors)


def _copy_bucket_to_host(flat: torch.Tensor) -> torch.Tensor:
    """Bound pinned host memory even when a single parameter exceeds the bucket limit."""
    if flat.device.type == "cpu":
        return flat
    # A V4.1 vocab matrix is 2525 MiB in FP32 even with 256 MiB buckets.
    # Pinning that entire tensor on Ascend asks the driver for 4 GiB per
    # sender after the rollout weights have already been backed up on CPU.
    elements = (64 * 1024**2) // flat.element_size()
    if flat.device.type != "npu" or flat.numel() <= elements:
        return torch.empty_like(flat, device="cpu", pin_memory=True).copy_(flat)
    host = torch.empty_like(flat, device="cpu")
    staging = torch.empty(elements, device="cpu", dtype=flat.dtype, pin_memory=True)
    for src, dst in zip(flat.view(-1).split(elements), host.view(-1).split(elements), strict=True):
        part = staging[: src.numel()]
        part.copy_(src)
        dst.copy_(part)
    return host


def _serialize_payload(tensor_data: dict) -> str:
    """Serialize a bucket, using /dev/shm names for CPU shared memory.

    ``file_system`` sharing survives Gloo gather and Ray hops; raw file
    descriptors do not. Host (CPU) payloads always need it; NPU payloads keep
    the default strategy unless FSDPTURBO_SYNC_CPU_SHM forces host sharing.
    """
    if not (_SYNC_CPU_SHM or tensor_data["flattened_tensor"].device.type == "cpu"):
        return MultiprocessingSerializer.serialize(tensor_data, output_str=True)
    prev_strategy = torch.multiprocessing.get_sharing_strategy()
    torch.multiprocessing.set_sharing_strategy("file_system")
    try:
        return MultiprocessingSerializer.serialize(tensor_data, output_str=True)
    finally:
        torch.multiprocessing.set_sharing_strategy(prev_strategy)


# SGLang engine parameter dtypes accepted by --sglang-dtype.
_SGLANG_DTYPES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def _sglang_param_dtype(args: Namespace) -> torch.dtype | None:
    """Resolve the rollout engine's parameter dtype, if configured.

    Master weights may be FP32 (Megatron-parity master dtype); engines load
    BF16 by default, so IPC chunks must be cast before serialization.
    """
    name = str(getattr(args, "sglang_dtype", "") or "").lower()
    return _SGLANG_DTYPES.get(name)


def _v41_export_descriptor(name: str, shape: tuple[int, ...]) -> FSDPTurboExportSpec:
    """Only send projections that can be copied directly into BF16 SGLang storage."""
    from relax.distributed.checkpoint_service.backends.shard_p2p.fsdp_turbo_source import (
        default_fsdp_turbo_export_spec,
    )

    spec = default_fsdp_turbo_export_spec(name, shape)
    if _is_fused_expert_param(name) or name in ("embed.weight", "head.weight"):
        return spec
    if len(shape) == 2 and name.endswith(".weight"):
        stem, _, proj = name.removesuffix(".weight").rpartition(".")
        # A fused destination cannot be split between direct and native writes.
        if stem.endswith(".attn"):
            if proj in ("wq_a", "wkv"):
                return replace(spec, atomic_pair_key=f"v41_attn:{stem}")
            if proj in ("wq_b", "wo_a", "wo_b"):
                return spec
        if stem.endswith(".ffn.shared_experts"):
            if proj in ("w1", "w3"):
                return replace(spec, atomic_pair_key=f"v41_gate_up:{stem}")
            if proj == "w2":
                return spec
    # Norms, mHC, sinks, Engram and compressor weights rely on the native
    # loader's dtype handling, packing or derived caches.
    return replace(spec, fallback_only=True)


def _gather_rows_to_host(tensor: DTensor, device: torch.device, max_bytes: int) -> torch.Tensor:
    """Gather a row-sharded matrix by columns without holding the full matrix on device."""
    rows, cols = tensor.shape
    width = max(1, max_bytes // (rows * tensor.element_size()))
    host = torch.empty((rows, cols), dtype=tensor.dtype, device="cpu")
    # All ranks split the same unsharded dimension, including a short last tile.
    # Preserve the DTensor placements so uneven row shards retain their padding rules.
    for offset, part in enumerate(tensor.to_local().split(width, dim=1)):
        start = offset * width
        tile = DTensor.from_local(
            part.to(device=device).contiguous(),
            tensor.device_mesh,
            tensor.placements,
            shape=torch.Size((rows, part.size(1))),
            stride=(part.size(1), 1),
            run_check=False,
        )
        host[:, start : start + part.size(1)].copy_(_copy_bucket_to_host(tile.full_tensor().contiguous()))
    return host


def _iter_weight_chunks(
    named_params_getter: Callable[[], Iterable[tuple[str, torch.Tensor]]],
    buffer_size_bytes: int,
    device: torch.device,
    target_dtype: torch.dtype | None = None,
    skip_frozen: bool = False,
    skip_experts: bool = False,
    skip_raw_params: frozenset[str] | None = None,
    gather_large_to_host: bool = False,
):
    """Yield full-tensor chunks bounded by ``buffer_size_bytes``.

    ``full_tensor()`` is collective, so every rank must walk parameters in the
    same deterministic order. Floating-point tensors are cast to
    ``target_dtype`` (the rollout engine's parameter dtype) at the local-shard
    level before the gather, so FP32 master weights all-gather as BF16 at half
    the volume; chunk sizing counts the cast bytes. ``skip_frozen`` drops
    ``requires_grad`` params: steady-state RL sync re-sends only trainable
    weights because the freeze regexes are applied identically on every rank,
    keeping the collective walk rank-consistent. ``skip_experts`` routes
    DTensor fused expert tensors to the separate per-expert stream; a fused
    expert that somehow never became a DTensor stays here as a plain tensor.
    """
    from relax.distributed.checkpoint_service.backends.shard_p2p.fsdp_turbo_source import _mla_a_proj_pair_key

    candidates: list[tuple[str, torch.Tensor, str | None]] = []
    pair_counts: dict[str, int] = {}
    for raw_name, param in named_params_getter():
        if skip_raw_params and raw_name in skip_raw_params:
            continue
        name = _strip_turbo_param_prefix(raw_name)
        if name.endswith(_PLE_TABLE_SUFFIX):
            continue
        if skip_experts and _is_fused_expert_param(name) and isinstance(param.detach(), DTensor):
            continue
        if skip_frozen and not param.requires_grad:
            continue
        pair_key = _mla_a_proj_pair_key(name)
        if pair_key is not None:
            pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1
        candidates.append((name, param, pair_key))

    chunk: list[tuple[str, torch.Tensor]] = []
    chunk_bytes = 0
    pending_mla: dict[str, tuple[str, torch.Tensor, int]] = {}
    for name, param, pair_key in candidates:
        tensor = param.detach()
        cast = target_dtype is not None and tensor.is_floating_point() and tensor.dtype != target_dtype
        if (
            gather_large_to_host
            and not cast
            and pair_key is None
            and isinstance(tensor, DTensor)
            and tensor.ndim == 2
            and tensor.nbytes > buffer_size_bytes
            and all(p.is_replicate() or p.is_shard(0) for p in tensor.placements)
        ):
            # A single V4.1 vocabulary matrix is 2525 MiB in FP32. The CPU SHM
            # loader needs one complete matrix, but the colocated NPU cannot fit it.
            if chunk:
                yield chunk
                chunk = []
                chunk_bytes = 0
            yield [(name, _gather_rows_to_host(tensor, device, min(buffer_size_bytes, 64 * 1024**2)))]
            continue
        if isinstance(tensor, DTensor):
            local = tensor.to_local()
            if local.device != device or cast:
                local = local.to(device=device, dtype=(target_dtype if cast else local.dtype)).contiguous()
                tensor = DTensor.from_local(
                    local,
                    tensor.device_mesh,
                    tensor.placements,
                    shape=tensor.shape,
                    stride=tensor.stride(),
                    run_check=False,
                )
            tensor = tensor.full_tensor()
        elif tensor.device != device or cast:
            tensor = tensor.to(device=device, dtype=(target_dtype if cast else tensor.dtype))
        tensor = tensor.contiguous()
        item_bytes = tensor.numel() * tensor.element_size()
        if pair_key is not None and pair_counts.get(pair_key, 0) >= 2:
            partner = pending_mla.pop(pair_key, None)
            if partner is None:
                pending_mla[pair_key] = (name, tensor, item_bytes)
                continue
            p_name, p_tensor, p_bytes = partner
            items = [(p_name, p_tensor), (name, tensor)]
            group_bytes = p_bytes + item_bytes
        else:
            items = [(name, tensor)]
            group_bytes = item_bytes
        if chunk and chunk_bytes + group_bytes > buffer_size_bytes:
            yield chunk
            chunk = []
            chunk_bytes = 0
        chunk.extend(items)
        chunk_bytes += group_bytes
    while pending_mla:
        _, (p_name, p_tensor, p_bytes) = pending_mla.popitem()
        if chunk and chunk_bytes + p_bytes > buffer_size_bytes:
            yield chunk
            chunk = []
            chunk_bytes = 0
        chunk.append((p_name, p_tensor))
        chunk_bytes += p_bytes
    if chunk:
        yield chunk


def _iter_local_expert_chunks(
    named_params_getter: Callable[[], Iterable[tuple[str, torch.Tensor]]],
    buffer_size_bytes: int,
    device: torch.device,
    target_dtype: torch.dtype | None = None,
    skip_frozen: bool = False,
    expert_partition: tuple[int, int] | None = None,
    whole_projection: bool = False,
    skip_raw_params: frozenset[str] | None = None,
):
    """Yield per-expert chunks covering this rank's share of the experts.

    Fused expert DTensors are emitted under HF per-expert names
    (``...experts.{gid}.gate_proj.weight`` and friends) with the global id,
    which SGLang's stock MoE weight loaders route through their own EP filter.
    With ``expert_partition`` unset — an engine's IPC gather group coincides
    with one EP group — only the EFS-dim shards are gathered
    (``_unshard_expert_group``), each rank materializes its EP group's experts,
    and every engine receives the union of its gather ranks' experts. With
    ``expert_partition`` set to ``(block_id, ep)`` — the engine does not shard
    experts across the whole gather group — every rank materializes the whole
    expert tensor through ``full_tensor()`` and streams the contiguous expert
    block ``[block_id * E / ep, (block_id + 1) * E / ep)``; the caller
    resolves ``block_id`` from the gather rank (``group_rank // moe_tp`` with
    ``moe_tp = group_size // ep``) so every worker receives exactly the
    experts its own ``moe_ep_rank`` owns, replicated across its MoE TP peers,
    and ``ep == 1`` degenerates to every rank streaming the full set. Views
    share the gathered buffer's storage; the bucket flattening copies them
    out. The stream's peak resident weight memory is the
    larger of one materialized expert tensor and bucket_bytes.
    ``redistribute``/``full_tensor`` are collective, so every rank must walk
    parameters in the same deterministic order and take the same branch.
    """
    bucket_bytes = min(buffer_size_bytes, _LOCAL_EXPERT_BUCKET_BYTES)
    chunk: list[tuple[str, torch.Tensor]] = []
    chunk_bytes = 0
    for raw_name, param in named_params_getter():
        if skip_raw_params and raw_name in skip_raw_params:
            continue
        name = _strip_turbo_param_prefix(raw_name)
        tensor = param.detach()
        if not (_is_fused_expert_param(name) and isinstance(tensor, DTensor)):
            continue
        if skip_frozen and not param.requires_grad:
            continue
        cast = target_dtype is not None and tensor.is_floating_point() and tensor.dtype != target_dtype
        local = tensor.to_local()
        if local.device != device or cast:
            local = local.to(device=device, dtype=(target_dtype if cast else local.dtype)).contiguous()
            tensor = DTensor.from_local(
                local,
                tensor.device_mesh,
                tensor.placements,
                shape=tensor.shape,
                stride=tensor.stride(),
                run_check=False,
            )
        if expert_partition is None:
            info = _expert_shard_info(tensor)
            if info is None:
                raise RuntimeError(f"expert parameter {name} lost its EP shard layout during local sync")
            if whole_projection and _SYNC_CPU_SHM and device.type == "npu":
                gathered = _gather_experts_to_host(tensor, info)
            else:
                gathered = _unshard_expert_group(tensor).contiguous()
            expert_rows = ((info.gid_start + expert, expert) for expert in range(info.num_local))
        else:
            # Full-coverage mode: this engine's workers do not each own a
            # distinct EP shard of the whole gather group, so this rank's
            # local experts alone cannot cover its engine. Materialize every
            # expert and keep the contiguous block the caller indexed by
            # engine slot: the engine's per-expert update path hands slot i to
            # engine worker i and applies only that worker's own contiguous
            # EP block, so the blocks must tile the expert dim in worker
            # order — a strided assignment would be silently dropped.
            block_id, ep_parts = expert_partition
            num_experts = tensor.shape[0]
            if num_experts % ep_parts:
                raise ValueError(
                    f"per-expert full coverage needs the expert count {num_experts} to divide "
                    f"evenly across the {ep_parts} expert shards of each engine: {name}"
                )
            block = num_experts // ep_parts
            gathered = tensor.full_tensor().contiguous()
            start = block_id * block
            expert_rows = ((gid, gid) for gid in range(start, start + block))
        # Layout contract: fused gate_up_proj is [E, 2I, H] with [gate; up]
        # concatenated along dim 1 (not interleaved); FSDPTurbo's fused
        # expert construction is the source of truth. A wrong contract would
        # fail silently, so synced expert values must be compared against the
        # train-side reference during on-hardware validation.
        is_gate_up = name.endswith(".mlp.experts.gate_up_proj")
        if not is_gate_up and not name.endswith(".mlp.experts.down_proj"):
            raise RuntimeError(f"unexpected fused expert parameter name: {name}")
        intermediate = gathered.shape[1] // 2 if is_gate_up else None
        stem = name.removesuffix(".gate_up_proj" if is_gate_up else ".down_proj")
        for gid, row in expert_rows:
            if is_gate_up:
                items = (
                    (f"{stem}.{gid}.gate_proj.weight", gathered[row, :intermediate]),
                    (f"{stem}.{gid}.up_proj.weight", gathered[row, intermediate:]),
                )
            else:
                items = ((f"{stem}.{gid}.down_proj.weight", gathered[row]),)
            for item_name, view in items:
                item_bytes = view.numel() * view.element_size()
                if not whole_projection and chunk and chunk_bytes + item_bytes > bucket_bytes:
                    yield chunk
                    chunk = []
                    chunk_bytes = 0
                chunk.append((item_name, view))
                chunk_bytes += item_bytes
        if whole_projection and chunk:
            # The NPU engine packs one local projection into a single NZ
            # allocation. All of its per-expert names must arrive together.
            yield chunk
            chunk = []
            chunk_bytes = 0
    if chunk:
        yield chunk


def _iter_ple_weight_chunks(
    named_params_getter: Callable[[], Iterable[tuple[str, torch.Tensor]]],
    buffer_size_bytes: int,
    device: torch.device,
    num_shards: int,
    group_rank: int,
    tp_size: int,
    initialized: bool,
    dp_attention: bool,
    target_dtype: torch.dtype | None = None,
):
    """Send one PLE shard at a time to the TP ranks that overlap it."""
    shard_device = torch.device("cpu") if _SYNC_CPU_SHM else device
    for raw_name, param in named_params_getter():
        name = _strip_turbo_param_prefix(raw_name)
        if not name.endswith(_PLE_TABLE_SUFFIX):
            continue
        if isinstance(param, DTensor) or param.device.type != "cpu":
            raise ValueError("PLE weight sync currently requires a replicated CPU table; VP tables are unsupported.")
        if initialized and not param.requires_grad:
            continue
        if num_shards < 1 or tp_size < 1:
            raise ValueError("PLE shard count and rollout TP size must be positive")
        rows = param.size(0)
        if not rows:
            continue
        dtype = target_dtype if target_dtype is not None and param.is_floating_point() else param.dtype
        element_size = torch.empty((), dtype=dtype).element_size()
        shard_rows = (rows + num_shards - 1) // num_shards
        shard_bytes = min(rows, shard_rows) * param.size(1) * element_size
        if shard_bytes > buffer_size_bytes:
            raise ValueError(
                f"PLE HF shard requires {shard_bytes} bytes, exceeding update_weight_buffer_size={buffer_size_bytes}"
            )
        # The engine group ranks every TP*PP*DP slot; the shard mapping only
        # depends on the TP position, so fold PP stages into it - stage >= 1
        # ranks would otherwise fall outside [0, tp_size) and never ship
        # their shards. The uncovered-rank sentinel must stay negative:
        # Python's modulo would fold -1 back into a valid TP rank and route
        # a whole-table range onto a rank with no engine.
        tp_rank = group_rank % tp_size if group_rank >= 0 else group_rank
        first_shard, end_shard = _ple_shard_range(rows, shard_rows, tp_rank, tp_size, dp_attention)
        # Keep the global error check aligned across engines and ranks with no payload.
        rounds = torch.tensor(end_shard - first_shard, device="cpu")
        dist.all_reduce(rounds, op=dist.ReduceOp.MAX, group=get_gloo_group())
        table = param.detach()
        for offset in range(int(rounds)):
            shard = first_shard + offset
            if shard >= end_shard:
                yield []
                continue
            start = shard * shard_rows
            end = min(start + shard_rows, rows)
            shard_name = f"{name.removesuffix('.weight')}.shard_{shard}.weight"
            yield [(shard_name, table[start:end].to(device=shard_device, dtype=dtype).contiguous())]


def _ple_shard_range(rows: int, shard_rows: int, rank: int, tp_size: int, dp_attention: bool) -> tuple[int, int]:
    from sglang.srt.layers.vocab_parallel_embedding import DEFAULT_VOCAB_PADDING_SIZE, pad_vocab_size

    if not 0 <= rank < tp_size:
        return 0, 0
    # Attention DP may use a separate TP subgroup for PLE. Let SGLang filter the full sequence.
    if dp_attention:
        return 0, (rows + shard_rows - 1) // shard_rows
    padded_rows = pad_vocab_size(rows)
    if padded_rows % tp_size:
        padded_rows = pad_vocab_size(rows, DEFAULT_VOCAB_PADDING_SIZE * tp_size)
    local_rows = padded_rows // tp_size
    start = rank * local_rows
    end = min(start + local_rows, rows)
    if start >= end:
        return 0, 0
    return start // shard_rows, (end + shard_rows - 1) // shard_rows


class FSDPTurboUpdateWeight:
    """Pushes FSDPTurbo-trained HF weights into colocated SGLang engines."""

    def __init__(self, args: Namespace, model: torch.nn.Module) -> None:
        self.args = args
        self.model = model
        self._native_v41 = getattr(model, "forward_policy_log_probs", None) is not None
        self.weight_version = 0
        self.param_filter = WeightSyncFilter(args, [model])
        self._ple_tables_initialized = False
        self._frozen_params_synced = False
        self._ple_tp_size = 1
        self._ipc_gather_group = None
        self._ipc_group_ranks: tuple[tuple[int, ...], ...] | None = None
        self._ipc_gather_src: int | None = None
        self._ipc_same_node = True
        self._ipc_dense_slots: tuple[int, ...] | None = None
        self._ipc_engine: ActorHandle | None = None
        self._ipc_engine_index: int | None = None
        self._engine_gpu_counts: list[int] = []
        self.rollout_engines: list[ActorHandle] = []
        self._expert_sync_mode_local: bool | None = None
        self._expert_partition: tuple[int, int] | None = None
        self._engine_layouts: list[dict[str, Any]] = []
        self._engine_server_infos: list[dict[str, Any]] = []
        self._shard_p2p_unified_driver: Any = None
        self._shard_p2p_unified_source: Any = None
        self._shard_p2p_unified_rpc_launcher: Any = None
        self._shard_p2p_unified_has_fallback_experts: bool = True
        self._shard_p2p_mode_decision: str | None = None
        self._shard_p2p_sync_seq: int = 0

    def _close_unified_shard_p2p(
        self,
        *,
        retire_engines: bool = False,
        new_rollout_engines: Sequence[ActorHandle] | None = None,
    ) -> None:
        driver = self._shard_p2p_unified_driver
        launcher = self._shard_p2p_unified_rpc_launcher
        try:
            if driver is not None:
                engines_to_retire: list[ActorHandle] = []
                exp_counts: list[int] | None = None
                if retire_engines and self.rollout_engines and launcher is not None:
                    if new_rollout_engines is not None:
                        surviving = [
                            (eng, self._engine_gpu_counts[i] if i < len(self._engine_gpu_counts) else None)
                            for i, eng in enumerate(self.rollout_engines)
                            if any(eng == new_eng for new_eng in new_rollout_engines)
                        ]
                        engines_to_retire = [eng for eng, _ in surviving]
                        if surviving and all(cnt is not None for _, cnt in surviving):
                            exp_counts = [int(cnt) for _, cnt in surviving if cnt is not None]
                    else:
                        engines_to_retire = list(self.rollout_engines)
                        if len(self._engine_gpu_counts) == len(engines_to_retire):
                            exp_counts = list(self._engine_gpu_counts)
                retire = bool(engines_to_retire)
                driver.close(
                    retire_engines=retire,
                    rollout_engines=engines_to_retire if retire else None,
                    expected_gpu_counts=exp_counts if retire else None,
                    rpc_launcher=launcher,
                    rpc_waiter=lambda refs: ray.get(list(refs)),
                )
        finally:
            self._shard_p2p_unified_driver = None
            self._shard_p2p_unified_source = None
            self._shard_p2p_unified_rpc_launcher = None
            self._shard_p2p_unified_has_fallback_experts = True
            self._shard_p2p_mode_decision = None

    # ------------------------------------------------------------------
    # Engine connection
    # ------------------------------------------------------------------

    def connect_rollout_engines(
        self,
        rollout_engines: Sequence[ActorHandle],
        rollout_engine_lock: ActorHandle,
        engine_gpu_counts: Sequence[int] | None = None,
        engine_gpu_offsets: Sequence[int] | None = None,
    ) -> None:
        """Map training ranks to colocated engines and create Gloo groups.

        Every engine must share a Ray node with a training actor.
        """
        self._close_unified_shard_p2p(
            retire_engines=bool(self.rollout_engines),
            new_rollout_engines=rollout_engines,
        )
        if list(rollout_engines) != self.rollout_engines:
            self.param_filter.reset()
        self.rollout_engines = list(rollout_engines)
        self._ple_tables_initialized = False
        self._frozen_params_synced = False
        self._expert_sync_mode_local = None
        self._expert_partition = None
        self._engine_layouts = []
        self._engine_server_infos = []

        if engine_gpu_counts is None:
            engine_gpu_counts = [self.args.rollout_num_gpus_per_engine] * len(rollout_engines)
        self._engine_gpu_counts = [int(c) for c in engine_gpu_counts]
        if engine_gpu_offsets is None:
            engine_gpu_offsets = []
            offset = 0
            for count in engine_gpu_counts:
                engine_gpu_offsets.append(offset)
                offset += count

        engine_node_ids = [
            info.get("node_id", "")
            for info in ray.get([engine.get_pid_and_node_id.remote() for engine in rollout_engines])
        ]
        local_actor_node_id = ray.get_runtime_context().get_node_id()
        group = get_gloo_group()
        rank = dist.get_rank(group)
        gathered_actor_node_ids: list[str | None] = [None] * dist.get_world_size(group)
        dist.all_gather_object(gathered_actor_node_ids, local_actor_node_id, group=group)
        actor_node_id_set = {node_id for node_id in gathered_actor_node_ids if node_id}
        for engine_node_id in engine_node_ids:
            if not engine_node_id or engine_node_id not in actor_node_id_set:
                raise RuntimeError(
                    "fsdp_turbo weight sync requires all rollout engines to be colocated with the train actors; "
                    f"found engine on node {engine_node_id!r} outside the actor node set."
                )

        group_ranks = tuple(
            tuple(range(offset, offset + count)) for offset, count in zip(engine_gpu_offsets, engine_gpu_counts)
        )
        if self._ipc_group_ranks is not None and group_ranks != self._ipc_group_ranks:
            raise RuntimeError("fsdp_turbo weight sync does not support changing IPC rank topology during recovery")
        if self._ipc_group_ranks is None:
            for ranks in group_ranks:
                new_group = dist.new_group(ranks=list(ranks), backend="gloo")
                if rank in ranks:
                    self._ipc_gather_group = new_group
                    self._ipc_gather_src = ranks[0]
            self._ipc_group_ranks = group_ranks
        self._ipc_dense_slots = None
        self._ipc_same_node = True
        if self._ipc_gather_group is not None:
            ranks = dist.get_process_group_ranks(self._ipc_gather_group)
            nodes = [gathered_actor_node_ids[r] for r in ranks]
            self._ipc_same_node = len(set(nodes)) == 1
            if _SYNC_CPU_SHM and not self._ipc_same_node:
                # Dense full tensors match on every rank, but /dev/shm only
                # spans one host. Its first rank publishes for the local slots.
                # Keep the IPC order even with interleaved host placement.
                slots = tuple(i for i, node in enumerate(nodes) if node == local_actor_node_id)
                self._ipc_dense_slots = slots if dist.get_rank(group=self._ipc_gather_group) == slots[0] else ()

        # A reconnect can leave this rank uncovered (empty engine list on a
        # failed recovery); stale handles would route chunks to dead engines.
        self._ipc_engine = None
        self._ipc_engine_index = None
        for index, engine in enumerate(self.rollout_engines):
            start = engine_gpu_offsets[index]
            end = start + engine_gpu_counts[index]
            if start <= rank < end:
                self._ipc_engine = engine
                self._ipc_engine_index = index
                self._ple_tp_size = engine_gpu_counts[index] // self.args.sglang_pp_size
        self._expert_sync_mode_local = None
        self._expert_partition = None

    # ------------------------------------------------------------------
    # Weight sync
    # ------------------------------------------------------------------

    def _check_errors(self, error: str | None) -> None:
        """Fail every training rank when an engine leader's HTTP call fails."""
        errors = [None] * dist.get_world_size(group=get_gloo_group())
        dist.all_gather_object(errors, error, group=get_gloo_group())
        failures = [message for message in errors if message]
        if failures:
            raise RuntimeError("FSDPTurbo weight sync failed: " + " | ".join(failures))

    def _call_engines(self, method: str, *args, **kwargs) -> None:
        error = None
        if dist.get_rank(group=get_gloo_group()) == 0:
            try:
                results = ray.get([getattr(engine, method).remote(*args, **kwargs) for engine in self.rollout_engines])
                for result in results:
                    if isinstance(result, dict) and result.get("success") is False:
                        raise RuntimeError(str(result))
            except Exception as exc:
                error = f"{method}: {exc}; {getattr(exc, '__notes__', [])}"
        self._check_errors(error)

    def _retains_weights_across_offload(self) -> bool:
        if self._native_v41 and self.args.offload_rollout and self.args.sglang_config:
            # Each YAML group can override the CLI after parsing. Check the actual policy engines.
            return (
                bool(self.rollout_engines)
                and len(self._engine_server_infos) == len(self.rollout_engines)
                and all(info.get("enable_weights_cpu_backup") is True for info in self._engine_server_infos)
            )
        return _engine_retains_weights_across_offload(self.args)

    def _named_weights(self) -> Iterable[tuple[str, torch.Tensor]]:
        """Yield (name, tensor) pairs the rollout sync is allowed to send."""
        if self._native_v41 and not self._retains_weights_across_offload():
            raise ValueError(
                "DeepSeek V4.1 rollout offload requires a weights CPU backup on every policy engine. "
                "Check --sglang-enable-weights-cpu-backup and any enable_weights_cpu_backup overrides in YAML."
            )
        for name, tensor in self.model.named_parameters():
            if self.param_filter.should_skip(name):
                continue
            if self._native_v41:
                # The HF checkpoint seeds both sides. The host Engram table is
                # a local shard and cannot be materialized in the dense stream.
                if not tensor.requires_grad:
                    continue
                # Strip the extra adapter prefix. The shared stream will strip
                # the FSDPTurbo prefix and split packed experts by global id.
                name = name.removeprefix("model.").replace(".ffn.experts.", ".mlp.experts.")
            yield name, tensor

    def _dense_chunks(
        self,
        buffer_size_bytes: int,
        device: torch.device,
        *,
        skip_experts: bool,
        skip_raw_params: frozenset[str] | None,
    ) -> Iterable[list[tuple[str, torch.Tensor]]]:
        return _iter_weight_chunks(
            self._named_weights,
            buffer_size_bytes,
            device,
            # V4.1 retains FP32 mHC and attention sinks even in BF16 engines.
            # Leave the cast to its loader for both native sync and P2P fallbacks.
            None if self._native_v41 else _sglang_param_dtype(self.args),
            skip_frozen=self._skip_frozen_params(),
            skip_experts=skip_experts,
            skip_raw_params=skip_raw_params,
            gather_large_to_host=self._native_v41 and _SYNC_CPU_SHM and device.type == "npu",
        )

    def _skip_frozen_params(self) -> bool:
        """Whether the steady-state dense/expert streams may omit frozen
        tensors.

        ``_frozen_params_synced`` marks the first successful sync. Rollout
        offload without a weights CPU backup drops the engine's copy after
        every generation round, so frozen tensors must be re-sent each round or
        the rollout would generate with un-restored weights.
        """
        return self._frozen_params_synced and self._retains_weights_across_offload()

    def _resolve_expert_sync_mode(self) -> bool:
        """Whether fused experts take the per-expert stream, and with which
        coverage.

        The per-expert stream carries experts under HF per-expert names, and
        engines keep their own local experts through SGLang's stock per-expert
        filter. Coverage depends on how the training EP groups map onto the
        engine IPC gather groups *and* on each engine's resolved expert
        parallelism (``_query_engine_layouts``; SGLang defaults to
        ``ep_size=1``, where every worker holds a TP slice of all experts):
        when a rank's gather group coincides with its EP group and the engine
        shards experts across that whole group, each rank streams only its
        EFS-gathered EP group and every engine receives the union of its
        gather ranks' experts. Otherwise the stream switches to full
        coverage: each rank streams the contiguous expert block its engine
        slot maps to — ``block_id = group_rank // moe_tp`` with
        ``moe_tp = group_size // ep`` — so ranks of one MoE TP sub-group
        replicate the block their shared ``moe_ep_rank`` owns, and
        ``ep_size=1`` degenerates to every rank streaming the full set.
        Non-static layouts (EPLB, redundant experts, a non-trivial
        ``init_expert_location``, elastic EP, pipeline or MoE data
        parallelism) break the static slot-to-block mapping and are rejected.
        Ranks without a colocated rollout engine (GenRM split bundles) can
        neither stream to nor cover an engine, but the expert stream's
        ``full_tensor``/``_unshard_expert_group`` gathers are mesh-wide
        collectives, so they join the branch the covered ranks picked — a
        dummy ``(0, 1)`` partition under full coverage — while submitting
        nothing (``_prepare_chunk_for_engine`` returns empty without a
        group). They impose no coverage constraint on the negotiation.
        The negotiation carries a three-bit verdict over the world group ([0]
        the coverage constraint, [1] full-coverage divisibility, [2] layout
        staticity) — the EFS gather and ``full_tensor`` are different
        collectives, so the expert stream must stay rank-consistent or its
        collectives diverge — so that any failing rank raises on every rank at
        once: a rank raising alone would leave the others waiting forever in
        the next mesh-wide collective.
        Fused-name full-tensor expert sync (``full``) is not supported: the
        engine-side fused-name load path was never validated.

        Cached until ``connect_rollout_engines`` resets it: the geometry and
        negotiation are immutable for a fixed engine set.
        """
        if self._expert_sync_mode_local is not None:
            return self._expert_sync_mode_local
        if self._native_v41 and self.args.offload_rollout and self.args.sglang_config:
            # Every rank must agree before the first parameter walk, including ranks colocated with GenRM.
            self._ensure_engine_server_infos()
        expert_param = None
        for raw_name, param in self._named_weights():
            tensor = param.detach()
            if _is_fused_expert_param(_strip_turbo_param_prefix(raw_name)) and isinstance(tensor, DTensor):
                expert_param = tensor
                break
        partition = None
        reason = ""
        has_expert_stream = expert_param is not None
        uncovered = self._ipc_gather_group is None
        if has_expert_stream:
            self._ensure_engine_server_infos()
            layouts = self._engine_layouts
            feasible, reason = _expert_local_geometry(expert_param, self._ipc_gather_group)
            if uncovered:
                # GenRM split bundles: this rank's GPU slot hosts a reward
                # model engine, so it can neither stream to nor cover a
                # rollout engine. It must still join the branch the covered
                # ranks pick — the expert gathers are mesh-wide collectives —
                # while submitting nothing, so it imposes no constraint on the
                # negotiated coverage.
                feasible = True
                reason = "no colocated rollout engine (GenRM split bundles); collectives only"
            # Rank-local full-coverage validity: the engine's expert count
            # must divide its expert parallelism, and that parallelism must
            # span the gather group (an integer MoE TP sub-group per expert
            # shard). A locally feasible rank always divides its group (the
            # gather group then equals its EP group and the engine shards
            # experts across it), so the check never fires spuriously.
            group_size = 0
            moe_tp = 0
            engine_ep = 0
            partition_ok = 1
            static_ok = 1
            if not uncovered:
                # connect_rollout_engines builds the gather group and assigns
                # the engine index from the same group table, and the layout
                # query returns one entry per connected engine; a covered
                # rank always has a valid index. A silent {} fallback would
                # misread the engine as TP-only and mask a broken invariant.
                assert self._ipc_engine_index is not None
                config: dict = layouts[self._ipc_engine_index]
                group_size = dist.get_world_size(group=self._ipc_gather_group)
                engine_ep = int(config.get("ep_size") or 1)
                tp_size = int(config.get("tp_size") or 1)
                if tp_size != group_size:
                    static_ok = 0
                    reason = f"the engine's TP size {tp_size} does not match its {group_size}-rank gather group"
                elif not _engine_layout_is_static(config):
                    static_ok = 0
                    reason = "the engine's expert layout is not static (EPLB, redundant experts, a non-trivial init_expert_location, elastic EP, pipeline, MoE data parallel or dwdp > 1)"
                moe_tp = group_size // engine_ep if engine_ep and group_size % engine_ep == 0 else 0
                expert_count = expert_param.shape[0] if expert_param is not None else 0
                if not moe_tp or expert_count % engine_ep:
                    partition_ok = 0
            if feasible and not uncovered and moe_tp != 1:
                # The EFS gather delivers each rank's EP-group experts to one
                # engine slot; that covers every worker only when the engine
                # shards experts across the whole gather group.
                feasible = False
                reason = (
                    f"the engine's expert parallel size {engine_ep} does not span its {group_size}-rank "
                    "gather group, so the per-rank EFS blocks cannot cover the engine workers"
                )
            # Negotiate all three bits on every rank: a failing rank must
            # raise everywhere at once — ranks that raised alone would leave
            # the rest waiting forever in the next mesh-wide collective.
            flags = torch.tensor([int(feasible), partition_ok, static_ok], dtype=torch.int64)
            dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=get_gloo_group())
            if not flags[2].item():
                raise ValueError(
                    "fsdp_turbo per-expert sync requires a static engine expert layout; "
                    + (reason if not static_ok else "a non-static layout was detected on another rank")
                )
            feasible = bool(flags[0].item())
            if not flags[1].item():
                if partition_ok == 0:
                    if not moe_tp:
                        raise ValueError(
                            f"per-expert full coverage needs the {group_size}-rank gather group to divide "
                            f"evenly across the engine's expert parallel size {engine_ep}: {reason}"
                        )
                    raise ValueError(
                        f"per-expert full coverage needs the expert count {expert_param.shape[0]} to divide "
                        f"evenly across the {engine_ep} expert shards of each engine: {reason}"
                    )
                raise ValueError(
                    "per-expert full coverage needs the expert count to divide evenly across "
                    "the expert shards of some engine; failing on another covered rank"
                )
            if not feasible:
                if uncovered:
                    # Dummy partition: same full-coverage branch (full_tensor)
                    # as the covered ranks; every streamed row is discarded.
                    partition = (0, 1)
                else:
                    # SGLang orders slots as [MoE DP, EP, MoE TP]: ranks of the
                    # same moe_tp sub-group replicate the contiguous block their
                    # shared moe_ep_rank owns, so every worker receives exactly
                    # its own experts.
                    partition = (
                        dist.get_rank(group=self._ipc_gather_group) // moe_tp,
                        engine_ep,
                    )
        self._expert_sync_mode_local = has_expert_stream
        self._expert_partition = partition
        if dist.get_rank(group=get_gloo_group()) == 0:
            if not has_expert_stream:
                detail = "no DTensor fused experts; dense stream only"
            elif partition is None:
                detail = "per-expert stream with EFS-dim gather"
            else:
                detail = (
                    "per-expert stream with full-coverage partition: each moe_tp sub-group streams "
                    f"the contiguous expert block matching its engine slot ({reason})"
                )
            logger.info(f"[fsdp_turbo] expert sync mode: {detail}")
        return has_expert_stream

    def _ensure_engine_server_infos(self) -> None:
        if self._engine_server_infos:
            return
        self._engine_layouts, self._engine_server_infos = _query_engine_layouts(self.rollout_engines, get_gloo_group())

    def _shard_p2p_audit_zero_draft(self) -> bool | list[bool]:
        from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import (
            layout_uses_target_checkpoint_for_draft,
        )
        from relax.distributed.checkpoint_service.backends.shard_p2p.common import is_mtp_param_name

        sync_mtp = any(is_mtp_param_name(_strip_turbo_param_prefix(rn)) for rn, _ in self._named_weights())
        layouts = (
            self._engine_layouts
            if len(self._engine_layouts) == len(self.rollout_engines)
            else self._engine_server_infos
        )
        if not sync_mtp or len(layouts) != len(self.rollout_engines):
            return False
        return [layout_uses_target_checkpoint_for_draft(cfg) for cfg in layouts]

    def _select_shard_p2p_mode(self) -> str:
        if not getattr(self.args, "use_shard_p2p_weight_sync", False) or not self.rollout_engines:
            return "native"
        if self._shard_p2p_mode_decision is not None:
            return self._shard_p2p_mode_decision
        self._ensure_engine_server_infos()
        from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import (
            validate_shard_p2p_server_infos,
        )

        u_rej = (
            validate_shard_p2p_server_infos(self._engine_server_infos)
            if self._engine_server_infos
            else "rollout server_infos unavailable"
        )
        chosen, note = ("unified", "") if u_rej is None else ("native", f"unified ineligible ({u_rej})")
        self._shard_p2p_mode_decision = chosen
        if dist.get_rank(group=get_gloo_group()) == 0:
            logger.info("[fsdp_turbo] Shard P2P mode=%s%s", chosen, f" ({note})" if note else "")
        return chosen

    def _run_unified_shard_p2p_direct(
        self,
        *,
        device: torch.device,
        audit: Any | None = None,
        timings: dict[str, float] | None = None,
        target_dtype: torch.dtype | None = None,
        export_descriptor: Callable[[str, tuple[int, ...]], FSDPTurboExportSpec] | None = None,
        preserve_fp32_predicate: Callable[[str], bool] | None = None,
    ) -> frozenset[str]:
        from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import ShardP2PDriver
        from relax.distributed.checkpoint_service.backends.shard_p2p.fsdp_turbo_source import UnifiedFSDPTurboSource

        world_group = get_gloo_group()
        rank, world_size = dist.get_rank(group=world_group), dist.get_world_size(group=world_group)
        rpc_waiter = lambda refs: ray.get(list(refs))
        existing_driver = self._shard_p2p_unified_driver
        local_poisoned = int(
            existing_driver is not None
            and (
                getattr(existing_driver, "poisoned", False)
                or (existing_driver.pool is not None and existing_driver.pool.poisoned)
            )
        )
        if dist.is_initialized():
            pf = torch.tensor([local_poisoned], dtype=torch.int32, device="cpu")
            dist.all_reduce(pf, op=dist.ReduceOp.MAX, group=world_group)
            local_poisoned = int(pf.item())
        if local_poisoned:
            raise RuntimeError("Unified Shard P2P driver is poisoned; rollout engines must be restarted.")
        if (
            existing_driver is None
            or self._shard_p2p_unified_source is None
            or not getattr(existing_driver, "bound", True)
        ):
            self._shard_p2p_unified_source = None
            rpc_launcher = _make_shard_p2p_rpc_launcher(self.rollout_engines, self._engine_gpu_counts)
            source = UnifiedFSDPTurboSource(
                self.model,
                rank=rank,
                world_size=world_size,
                gloo_group=world_group,
                target_dtype=target_dtype or _sglang_param_dtype(self.args),
                export_descriptor=export_descriptor,
                preserve_fp32_predicate=preserve_fp32_predicate,
                param_filter=self.param_filter,
                skip_raw_predicate=lambda rn: _strip_turbo_param_prefix(rn).endswith(_PLE_TABLE_SUFFIX),
                named_params_fn=lambda: [(_strip_turbo_param_prefix(rn), p) for rn, p in self._named_weights()],
            )
            bres = source.build(skip_frozen=False)
            slot_bytes = max(1, int(getattr(self.args, "shard_p2p_staging_buffer_size", 128))) * 1024 * 1024
            if existing_driver is not None and getattr(existing_driver, "slot_bytes", None) == slot_bytes:
                driver = existing_driver
            else:
                if existing_driver is not None:
                    existing_driver.close()
                driver = ShardP2PDriver(
                    rank=rank,
                    local_rank=device.index if device.index is not None else 0,
                    world_size=world_size,
                    slot_bytes=slot_bytes,
                    gloo_group=world_group,
                    device=device,
                )
            self._shard_p2p_unified_driver, self._shard_p2p_unified_rpc_launcher = driver, rpc_launcher
            with _wsync_stage(timings, "unified_bind_s"):
                try:
                    sched = driver.plan_and_bind(
                        rollout_engines=self.rollout_engines,
                        source_regions=bres.source_regions,
                        all_logical_params=bres.all_logical_params,
                        rpc_caller=lambda eng, cmd: rpc_waiter([rpc_launcher(eng, cmd)])[0],
                        candidate_specs=bres.candidate_specs,
                        async_rpc_launcher=rpc_launcher,
                        rpc_waiter=rpc_waiter,
                        engine_gpu_counts=self._engine_gpu_counts,
                        atomic_source_groups=bres.atomic_source_groups,
                        source_rejected_logical_params=bres.rejected_logical_params,
                        has_cast_specs=bool(bres.cast_specs),
                    )
                except Exception:
                    any_poisoned = int(driver.poisoned or (driver.pool is not None and driver.pool.poisoned))
                    if dist.is_initialized():
                        pf = torch.tensor([any_poisoned], dtype=torch.int32, device="cpu")
                        dist.all_reduce(pf, op=dist.ReduceOp.MAX, group=world_group)
                        any_poisoned = int(pf.item())
                    if not any_poisoned:
                        driver.close()
                        self._shard_p2p_unified_driver = self._shard_p2p_unified_rpc_launcher = None
                    raise
            source.bind_direct_schedule(sched)
            self._shard_p2p_unified_source = source
            rem = int(
                any(
                    _strip_turbo_param_prefix(rn) not in source.direct_raw_params
                    for rn, p in self._named_weights()
                    if _is_fused_expert_param(_strip_turbo_param_prefix(rn)) and isinstance(p.detach(), DTensor)
                )
            )
            if dist.is_initialized():
                rf = torch.tensor([rem], dtype=torch.int32, device="cpu")
                dist.all_reduce(rf, op=dist.ReduceOp.MAX, group=world_group)
                rem = int(rf.item())
            self._shard_p2p_unified_has_fallback_experts = bool(rem)
        src_tensors: dict[str, torch.Tensor] = {}
        refresh_err: str | None = None
        try:
            src_tensors = self._shard_p2p_unified_source.refresh_source_tensors()
        except Exception as exc:
            refresh_err = str(exc) or type(exc).__name__

        def _clear_schedule() -> None:
            self._shard_p2p_unified_driver.schedule = None

        with _wsync_stage(timings, "unified_direct_s"):
            if audit is not None:
                self._shard_p2p_sync_seq += 1
                audit.run_pre_sync_verify(
                    self._shard_p2p_unified_driver,
                    version=self._shard_p2p_sync_seq,
                    source_tensors=src_tensors,
                    sync_rpc_launcher=self._shard_p2p_unified_rpc_launcher,
                    on_error=_clear_schedule,
                    cast_specs=self._shard_p2p_unified_source.cast_specs,
                    preflight_error=refresh_err,
                )
            self._shard_p2p_sync_seq += 1
            try:
                self._shard_p2p_unified_driver.sync_direct_weights(
                    version=self._shard_p2p_sync_seq,
                    source_tensors=src_tensors,
                    rollout_engines=self.rollout_engines,
                    async_rpc_launcher=self._shard_p2p_unified_rpc_launcher,
                    rpc_waiter=rpc_waiter,
                    verify=False,
                    cast_specs=self._shard_p2p_unified_source.cast_specs,
                    preflight_error=None if audit is not None else refresh_err,
                )
            except Exception:
                _clear_schedule()
                raise
        ds = self._shard_p2p_unified_source.direct_raw_params
        return frozenset(rn for rn, _ in self._named_weights() if _strip_turbo_param_prefix(rn) in ds)

    def _sync_ple_chunks(
        self,
        device: torch.device,
        buffer_size_bytes: int,
        group_rank: int,
        num_ple_shards: int,
        load_frozen_ple_from_hf: bool,
        timings: dict[str, float] | None = None,
    ) -> int:
        """Stream replicated CPU PLE tables as HF row shards over IPC.

        Split from the dense chain so per-stream timing stays exact; the
        pending-window pipeline is identical, just scoped to this stream.
        """
        chunks = _iter_ple_weight_chunks(
            self._named_weights,
            buffer_size_bytes,
            device,
            num_ple_shards,
            group_rank,
            self._ple_tp_size,
            (self._ple_tables_initialized or load_frozen_ple_from_hf)
            and _engine_retains_weights_across_offload(self.args),
            self.args.sglang_enable_dp_attention,
            _sglang_param_dtype(self.args),
        )
        num_chunks = 0
        pending: tuple[list[ObjectRef], list[dict]] | None = None
        pending_error = None
        try:
            for chunk in chunks:
                # Same double window as the dense stream: prepare the next
                # shard while the engine loads the previous one.
                preparation_error = None
                with _wsync_stage(timings, "ple_serialize_gather_s"):
                    try:
                        packets, payloads = self._prepare_chunk_for_engine(chunk, device, timings=timings, stage="ple")
                    except Exception as exc:
                        packets, payloads = [], []
                        preparation_error = f"chunk {num_chunks}: {exc}; {getattr(exc, '__notes__', [])}"
                if pending is not None:
                    with _wsync_stage(timings, "ple_ack_s"):
                        error = self._finish_chunk(pending)
                    pending = None
                    self._check_errors(pending_error or error)
                pending_error = preparation_error
                try:
                    pending = (self._submit_chunk_to_engine(packets), payloads)
                except Exception as exc:
                    pending = ([], payloads)
                    pending_error = f"chunk {num_chunks}: {exc}; {getattr(exc, '__notes__', [])}"
                del payloads
                num_chunks += 1
                del chunk
        finally:
            if pending is not None:
                with _wsync_stage(timings, "ple_ack_s"):
                    error = self._finish_chunk(pending)
                self._check_errors(pending_error or error)
        return num_chunks

    def _sync_local_expert_chunks(
        self,
        device: torch.device,
        buffer_size_bytes: int,
        timings: dict[str, float] | None = None,
        *,
        whole_projection: bool = False,
        skip_raw_params: frozenset[str] | None = None,
    ) -> int:
        """Stream per-expert chunks single-window: one bucket in flight at a
        time.

        The dense stream keeps its double window; expert buckets stay small and
        wait for the engine ACK (plus the IPC group barrier that closes each
        round) before the next EFS gather is issued. Ranks without a colocated
        engine (GenRM split bundles) walk the same chunk sequence only for its
        mesh-wide collectives and submit nothing, so their chunk count differs
        from the covered ranks': errors accumulate here and leave through one
        world-wide ``_check_errors`` after the loop instead of one per chunk,
        and a failed chunk never breaks out early — the per-parameter gathers
        inside the iterator must run to completion on every rank.
        """
        num_chunks = 0
        error = None
        # The 910C V4.1 engine stores its expert weights in BF16. Cast these
        # shards before EFS gather. Dense FP32 scales retain their own dtype.
        for chunk in _iter_local_expert_chunks(
            self._named_weights,
            buffer_size_bytes,
            device,
            torch.bfloat16 if whole_projection else _sglang_param_dtype(self.args),
            skip_frozen=self._skip_frozen_params(),
            expert_partition=self._expert_partition,
            whole_projection=whole_projection,
            skip_raw_params=skip_raw_params,
        ):
            try:
                packets, payloads = self._prepare_chunk_for_engine(chunk, device, timings=timings, stage="expert")
            except Exception as exc:
                packets, payloads = [], []
                error = error or f"expert chunk {num_chunks}: {exc}; {getattr(exc, '__notes__', [])}"
            try:
                with _wsync_stage(timings, "expert_ack_s"):
                    error = error or self._wait_chunk_refs(self._submit_chunk_to_engine(packets))
            except Exception as exc:
                error = error or f"expert chunk {num_chunks}: {exc}; {getattr(exc, '__notes__', [])}"
            if self._ipc_gather_group is not None:
                with _wsync_stage(timings, "expert_ack_s"):
                    dist.barrier(group=self._ipc_gather_group)
            num_chunks += 1
            del packets, payloads, chunk
        self._check_errors(error)
        return num_chunks

    def _maybe_log_ple_intro(self, rank: int, num_ple_shards: int, load_frozen_ple_from_hf: bool) -> None:
        if not self._ple_tables_initialized and rank == 0:
            if load_frozen_ple_from_hf:
                logger.info("[fsdp_turbo] Rollout loads frozen PLE tables from HF; syncing only trainable PLE tables")
            else:
                logger.info(
                    f"[fsdp_turbo] initial PLE table sync: streaming {num_ple_shards} shards per table "
                    f"(rollout_tp={self._ple_tp_size})"
                )

    @torch.no_grad()
    def update_weights(self) -> None:
        """version++, resolve the expert coverage, pause engines, then stream
        full-tensor chunks over IPC."""
        self.weight_version += 1
        # Resolve the expert coverage before any engine enters its weight
        # update session: the layout query and the negotiated verdict raise
        # on every rank, and the engines below stay paused-free — failing
        # after pause/begin would strand them inside an open session.
        expert_stream = self._resolve_expert_sync_mode()
        device = make_current_torch_device()
        v41_npu = device.type == "npu" and self._native_v41
        whole_projection = expert_stream and v41_npu
        if whole_projection and (not _SYNC_CPU_SHM or self._expert_partition is not None):
            raise ValueError("V4.1 NPU expert sync requires matching EP groups and FSDPTURBO_SYNC_CPU_SHM=1")
        self.param_filter.begin(("rollout",), get_gloo_group())
        sp2p_mode = self._select_shard_p2p_mode()
        if v41_npu and sp2p_mode == "unified" and os.environ.get("SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT") != "1":
            raise ValueError("V4.1 Shard P2P requires SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1 on all workers")
        rank = dist.get_rank(group=get_gloo_group())
        timings: dict[str, float] | None = {} if _WSYNC_TIMING else None

        self._call_engines("pause_generation")
        self._call_engines("flush_cache")
        self._call_engines("begin_weight_update")
        # begin_weight_update's restore unpacks in-place-packed quant weights
        # and frees the packed originals into the allocator pool; the flush
        # above ran before the restore, so those blocks plus any pre-window
        # fragmentation are still cached. Release them before streaming: the
        # draft (MTP) fused-expert load allocates a param-sized ~200MB layout
        # temporary per chunk and fails when the window floor hits zero
        # (16-machine run, weight-sync v68: 2.62GiB sat free-in-pool while the
        # device reported 2.23MiB free).
        self._call_engines("flush_cache")

        if _WSYNC_MEMORY:
            reset_peak = getattr(device_module, "reset_peak_memory_stats", None)
            if callable(reset_peak):
                reset_peak(device)
        buffer_size_bytes = int(self.args.update_weight_buffer_size or (1024**3))
        dense_bucket_bytes = (
            min(buffer_size_bytes, _DENSE_BUCKET_CAP_MB * 1024**2) if _DENSE_BUCKET_CAP_MB > 0 else buffer_size_bytes
        )
        if rank == 0 and dense_bucket_bytes < buffer_size_bytes:
            logger.info(
                f"[fsdp_turbo] dense sync bucket capped to {dense_bucket_bytes >> 20}MB "
                f"(update_weight_buffer_size={buffer_size_bytes >> 20}MB)"
            )
        hf_config = getattr(getattr(self.model, "model", self.model), "config", None)
        text_config = getattr(hf_config, "text_config", hf_config)
        num_ple_shards = int(getattr(text_config, "split_ngram_parts", getattr(hf_config, "split_ngram_parts", 512)))
        group_rank = dist.get_rank(group=self._ipc_gather_group) if self._ipc_gather_group is not None else -1
        load_frozen_ple_from_hf = getattr(self.args, "rollout_load_frozen_ple_from_hf", False)
        self._maybe_log_ple_intro(rank, num_ple_shards, load_frozen_ple_from_hf)
        if (
            self._frozen_params_synced
            and rank == 0
            and not self._retains_weights_across_offload()
            and any(not param.requires_grad for _, param in self.model.named_parameters())
        ):
            logger.info(
                "[fsdp_turbo] rollout offload without a weights CPU backup: re-sending frozen weights every round"
            )

        def _stream_native_weights(
            skip_raw: frozenset[str] | None, *, skip_experts_if_all_direct: bool, settled: bool
        ) -> int:
            streamed = 0
            pending: tuple[list[ObjectRef], list[dict]] | None = None
            pending_error = None
            settle_confirmed = bool(settled)
            with _wsync_stage(timings, "dense_stream_s"):
                try:
                    dense_iter = self._dense_chunks(
                        dense_bucket_bytes, device, skip_experts=expert_stream, skip_raw_params=skip_raw
                    )
                    for chunk in dense_iter:
                        # Materialize, serialize and gather the next window while the
                        # engine loads the previous one. Submit only after its ACK.
                        preparation_error = None
                        with _wsync_stage(timings, "dense_serialize_gather_s"):
                            try:
                                packets, payloads = self._prepare_chunk_for_engine(
                                    chunk,
                                    device,
                                    replicated=self._ipc_same_node or self._ipc_dense_slots is not None,
                                    timings=timings,
                                    stage="dense",
                                )
                            except Exception as exc:
                                packets, payloads = [], []
                                preparation_error = f"chunk {streamed}: {exc}; {getattr(exc, '__notes__', [])}"
                        chunk_bytes = sum(t.numel() * t.element_size() for _, t in chunk)
                        if (
                            not settle_confirmed
                            and self.args.offload_rollout
                            and self._ipc_gather_group is not None
                            and rank == self._ipc_gather_src
                            and not (skip_raw and chunk_bytes <= 64 * 1024 * 1024)
                        ):
                            # The gather source posts the chunks; give the engine's
                            # background weight swap-in (TMS DMA) a last bounded
                            # chance to drain before the draft expert load's
                            # param-sized temporaries hit the device floor. Only
                            # the offload_rollout mode swaps weights through TMS,
                            # so without it this poll always burns its full
                            # timeout for an event that never lands.
                            try:
                                with _wsync_stage(timings, "engine_memory_settle_s"):
                                    settled_s = _wait_engine_memory_settle(_SETTLE_TIMEOUT_S)
                                settle_confirmed = True
                                if settled_s > 1.0:
                                    logger.info(
                                        f"[fsdp_turbo] waited {settled_s:.1f}s for engine memory settle before chunk {streamed}"
                                    )
                            except Exception as exc:
                                preparation_error = preparation_error or f"engine memory settle: {exc}"
                        if pending is not None:
                            with _wsync_stage(timings, "dense_ack_s"):
                                error = self._finish_chunk(pending)
                            pending = None
                            self._check_errors(pending_error or error)
                        pending_error = preparation_error
                        if pending_error is not None:
                            pending = ([], payloads)
                        else:
                            try:
                                pending = (self._submit_chunk_to_engine(packets), payloads)
                            except Exception as exc:
                                pending = ([], payloads)
                                pending_error = f"chunk {streamed}: {exc}; {getattr(exc, '__notes__', [])}"
                        del payloads
                        streamed += 1
                        del chunk
                finally:
                    if pending is not None:
                        with _wsync_stage(timings, "dense_ack_s"):
                            error = self._finish_chunk(pending)
                        self._check_errors(pending_error or error)

            with _wsync_stage(timings, "ple_stream_s"):
                streamed += self._sync_ple_chunks(
                    device,
                    buffer_size_bytes,
                    group_rank,
                    num_ple_shards,
                    load_frozen_ple_from_hf,
                    timings,
                )

            if expert_stream and not (
                skip_experts_if_all_direct
                and skip_raw
                and not getattr(self, "_shard_p2p_unified_has_fallback_experts", True)
            ):
                # Dense-stream collectives (full_tensor over the whole mesh) must
                # finish on every rank before the expert stream issues its EFS-dim
                # or full-tensor expert gathers, or a rank still unsharding a
                # dense tensor deadlocks against one already waiting inside an
                # expert collective.
                with _wsync_stage(timings, "stream_barrier_s"):
                    if _SYNC_CPU_SHM and device.type == "npu":
                        # Vocab all-gathers leave multi-GiB segments cached on
                        # each die. The colocated engine needs this headroom
                        # when updating its FRACTAL_NZ expert storage.
                        device_module.empty_cache()
                    dist.barrier(group=get_gloo_group())
                with _wsync_stage(timings, "expert_stream_s"):
                    streamed += self._sync_local_expert_chunks(
                        device,
                        buffer_size_bytes,
                        timings,
                        whole_projection=whole_projection,
                        skip_raw_params=skip_raw,
                    )
            return streamed

        audit: Any | None = None
        # A partial update from the initial checkpoint can mask missing writes.
        # Also verify the first updated policy before serving the next rollout.
        if (
            sp2p_mode == "unified"
            and getattr(self.args, "check_shard_p2p_weight_consistency", False)
            and (self.weight_version == 1 or (v41_npu and self.weight_version == 2))
        ):
            from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import ConsistencyAuditSession

            audit = ConsistencyAuditSession.capture_native_baseline(
                engines=self.rollout_engines,
                rank=rank,
                gloo_group=get_gloo_group(),
                rpc_launcher=_make_shard_p2p_rpc_launcher(self.rollout_engines, self._engine_gpu_counts),
                rpc_waiter=lambda refs: ray.get(list(refs)),
                label="FSDPTurbo Shard P2P",
                partial_update=v41_npu,
                run_native_sync=lambda: (
                    _stream_native_weights(None, skip_experts_if_all_direct=False, settled=False),
                    dist.barrier(group=get_gloo_group()),
                ),
                zero_draft=self._shard_p2p_audit_zero_draft(),
            )

        direct_raw_params: frozenset[str] = frozenset()
        direct_settled = False
        if sp2p_mode == "unified":
            settle_probe = (
                self.args.offload_rollout
                and self._ipc_gather_group is not None
                and rank == self._ipc_gather_src
                and _SETTLE_TIMEOUT_S > 0
            )

            def _probe_free() -> int | None:
                try:
                    return int(device_module.mem_get_info(device_module.current_device())[0])
                except Exception:
                    return None

            free_before, t_direct0 = (_probe_free() if settle_probe else None), time.monotonic()
            direct_raw_params = self._run_unified_shard_p2p_direct(
                device=device,
                audit=audit,
                timings=timings,
                target_dtype=torch.bfloat16 if v41_npu else None,
                export_descriptor=_v41_export_descriptor if v41_npu else None,
            )
            free_after = _probe_free() if (settle_probe and direct_raw_params and free_before is not None) else None
            direct_settled = (
                free_after is not None
                and (time.monotonic() - t_direct0) >= 0.5
                and abs(free_after - free_before) <= _SETTLE_SLACK_BYTES
            )

        num_chunks = _stream_native_weights(
            direct_raw_params or None,
            skip_experts_if_all_direct=(sp2p_mode == "unified"),
            settled=bool(sp2p_mode == "unified" and direct_raw_params and direct_settled),
        )

        with _wsync_stage(timings, "final_barrier_s"):
            dist.barrier(group=get_gloo_group())
        if audit is not None:
            audit.verify_final()
        # The engine publishes its weight version only here: chunks carry no
        # inline version (the engine would publish the first successfully
        # applied chunk's version immediately, so a mid-stream failure would
        # publish a partial load), and publishing only after
        # end_weight_update keeps a failed repack from leaving a new version
        # behind. Rounds that stream zero chunks (every parameter filtered
        # or frozen) still advance the published version here - downstream
        # staleness tracking (#669) treats an engine left at the previous
        # round as unsynced.
        self._call_engines("end_weight_update")
        self._call_engines("update_weight_version", str(self.weight_version))
        self._call_engines("continue_generation")
        self._ple_tables_initialized = True
        self._frozen_params_synced = True
        with _wsync_stage(timings, "final_barrier_s"):
            dist.barrier(group=get_gloo_group())
        self.param_filter.complete(("rollout",))
        if _WSYNC_MEMORY:
            print_memory(f"fsdp_turbo weight-sync v{self.weight_version} end")
            peak_allocated = getattr(device_module, "max_memory_allocated", None)
            peak_reserved = getattr(device_module, "max_memory_reserved", None)
            if callable(peak_allocated) and callable(peak_reserved):
                logger.info(
                    f"[turbo-wsync-peak] v={self.weight_version} rank={rank} "
                    f"peak_allocated_GB={peak_allocated(device) / 1024**3:.2f} "
                    f"peak_reserved_GB={peak_reserved(device) / 1024**3:.2f}"
                )
            else:
                logger.warning("[turbo-wsync-peak] allocator peak counters unavailable on this backend")
        if rank == 0:
            logger.info(f"[fsdp_turbo] weight sync v{self.weight_version} done ({num_chunks} IPC chunks)")
            if timings is not None:
                stages = " ".join(f"{key}={value:.3f}" for key, value in timings.items())
                logger.info(f"[turbo-wsync-timing] v{self.weight_version} rank={rank} {stages}")

    def _finish_chunk(self, pending: tuple[list[ObjectRef], list[dict]]) -> str | None:
        refs, _payloads = pending
        error = self._wait_chunk_refs(refs)
        if self._ipc_gather_group is not None:
            dist.barrier(group=self._ipc_gather_group)
        return error

    @staticmethod
    def _wait_chunk_refs(refs: list[ObjectRef]) -> str | None:
        error = None
        for ref in refs:
            try:
                result = ray.get(ref)
                if isinstance(result, dict) and result.get("success") is False:
                    raise RuntimeError(f"update_weights_from_tensor failed: {result}")
            except Exception as exc:
                error = error or f"{type(exc).__name__}: {exc}"
        return error

    def _prepare_chunk_for_engine(
        self,
        hf_named_tensors: list[tuple[str, torch.Tensor]],
        device: torch.device,
        replicated: bool = False,
        timings: dict[str, float] | None = None,
        stage: str = "dense",
    ) -> tuple[list[list[str]], list[dict]]:
        """Collect per-rank IPC handles and keep their backing storage alive.

        ``replicated`` marks streams whose per-rank chunks are byte-identical
        (dense full-tensor sync): only one rank per host serializes its
        buckets. Each copy rides its host's /dev/shm - device IPC
        handles shared by multiple slots leak on the sender - while per-rank
        streams (PLE shards, local expert groups) keep the default and send
        their own device payloads. Each packet slot still gets its own
        serialization call: file_system segments carry one manager refcount
        per serialize, and every slot's rebuild consumes one.

        Preparation failures - pinned allocation on a replicated source,
        serialization on any rank, per-slot serialization ENOSPC on the
        source - are shared across the IPC group before the gather
        (``raise_if_any_rank_failed``) so no rank strands its peers inside a
        collective with the original error unreported.
        """
        if self._ipc_engine is None or self._ipc_gather_group is None:
            return [], []

        gather_src = self._ipc_gather_src
        is_src = dist.get_rank(group=self._ipc_gather_group) == 0
        slots = self._ipc_dense_slots if replicated else None
        publisher = is_src if slots is None else bool(slots)

        serialized_tensors = []
        # Serialized handles reference this memory; keep it alive until the
        # engine confirms the load to avoid dereferencing freed storage.
        long_live_tensors = []
        # Replicated streams serialize per slot at packet assembly; collect the
        # per-bucket payloads until then.
        payload_datas: list[dict] = []
        packets: list[list[str]] = []
        preparation_error = None
        try:
            if not replicated or publisher:
                if getattr(FlattenedTensorBucket, "supports_multi_dtypes", False):
                    serialized_by_dtype: dict[Any, list[tuple[str, torch.Tensor]]] = (
                        {"dtype": hf_named_tensors} if hf_named_tensors else {}
                    )
                else:
                    serialized_by_dtype = {}
                    for name, tensor in hf_named_tensors:
                        serialized_by_dtype.setdefault(tensor.dtype, []).append((name, tensor))

                copy_to_host = replicated or _SYNC_CPU_SHM
                for named_tensors in serialized_by_dtype.values():
                    with _wsync_stage(timings, f"{stage}_flatten_s"):
                        bucket = _flatten_weight_bucket(
                            named_tensors, allow_view=copy_to_host and named_tensors[0][1].device.type == "npu"
                        )
                        flat = bucket.get_flattened_tensor()
                    if copy_to_host:
                        # Replicated packets hand one serialization to every engine
                        # slot, and a NPU IPC handle opened by multiple slots never
                        # releases the sender's storage (rank 0 accumulates
                        # the flattened buckets every round). Route replicated streams
                        # through host /dev/shm instead - file-backed sharing has
                        # no IPC lifetime - and let the engine H2D-copy it.
                        # Copy into a pinned host buffer: CANN's pageable D2H
                        # crawl (~30MB/s measured, ~200s for a 6GB stream) while
                        # pinned destinations ride the DMA fast path. Per-rank
                        # streams keep NPU IPC.
                        with _wsync_stage(timings, f"{stage}_cpu_s"):
                            flat = _copy_bucket_to_host(flat)
                    tensor_data = {"flattened_tensor": flat, "metadata": bucket.get_metadata()}
                    long_live_tensors.append(tensor_data)
                    if replicated:
                        # Serialize once per slot at packet assembly instead of
                        # here; see the replicated branch below.
                        payload_datas.append(tensor_data)
                        continue
                    with _wsync_stage(timings, f"{stage}_serialize_s"):
                        serialized_tensors.append(_serialize_payload(tensor_data))
                    if timings is not None:
                        timings[f"{stage}_serialized_mb"] = (
                            timings.get(f"{stage}_serialized_mb", 0.0) + len(serialized_tensors[-1]) / 1e6
                        )
            if replicated and publisher:
                # Every rank holds the same full-tensor chunk, but each packet
                # slot still needs its own serialization. A file_system
                # shared-memory segment carries one torch_shm_manager refcount
                # for the producer plus one per serialize() call, while every
                # engine slot rebuild (decrement) consumes one; reusing a
                # single serialization across slots drives the count to zero
                # after the second rebuild, letting the manager unlink the
                # segment while slower schedulers still need to open it -
                # they crash with "unable to open shared memory object ...
                # No such file or directory" (16-machine run, chunk 4 of
                # weight-sync v14). Serializing per slot balances the count
                # even though the serialized bytes are identical.
                group_size = dist.get_world_size(self._ipc_gather_group) if slots is None else len(slots)
                for tensor_data in payload_datas:
                    with _wsync_stage(timings, f"{stage}_serialize_s"):
                        packets.append([_serialize_payload(tensor_data) for _ in range(group_size)])
                    if timings is not None:
                        timings[f"{stage}_serialized_mb"] = (
                            timings.get(f"{stage}_serialized_mb", 0.0)
                            + sum(len(payload) for payload in packets[-1]) / 1e6
                        )
        except Exception as exc:
            preparation_error = f"{type(exc).__name__}: {exc}"
        # The per-slot serialization above runs inside the try on purpose: it
        # writes this node's /dev/shm with no collective between slots, and a
        # mid-sequence failure (e.g. ENOSPC) must reach the whole gather group
        # here — at the end-of-round error check the peers would already have
        # submitted their chunks, and the earlier slots' shm refcounts leak
        # with nothing left to consume them.
        with _wsync_stage(timings, f"{stage}_check_s"):
            raise_if_any_rank_failed(preparation_error, self._ipc_gather_group, "Weight payload preparation failed")

        if slots is not None:
            # Gather only names/handles. Payloads remain on their producer
            # host through the engine ACK, including those on non-root hosts.
            size = dist.get_world_size(self._ipc_gather_group)
            gathered = [None] * size if is_src else None
            with _wsync_stage(timings, f"{stage}_gather_s"):
                dist.gather_object(
                    (slots, packets), object_gather_list=gathered, dst=gather_src, group=self._ipc_gather_group
                )
            if not is_src:
                return [], long_live_tensors
            ordered = [[""] * size for _ in packets]
            for local_slots, local_packets in gathered:
                if local_slots:
                    for dest, partial in zip(ordered, local_packets, strict=True):
                        for slot, handle in zip(local_slots, partial, strict=True):
                            dest[slot] = handle
            return ordered, long_live_tensors

        if replicated:
            # Every gather slot would carry an identical empty list (only the
            # source prepares payloads), so the gather moves nothing. Skip it;
            # the per-chunk ACK barrier and the unified error check pace the
            # group instead.
            if not is_src:
                return [], []
            return packets, long_live_tensors

        serialized_named_tensors = [None] * dist.get_world_size(self._ipc_gather_group) if is_src else None
        with _wsync_stage(timings, f"{stage}_gather_s"):
            dist.gather_object(
                serialized_tensors,
                object_gather_list=serialized_named_tensors,
                dst=gather_src,
                group=self._ipc_gather_group,
            )

        packets = []
        if is_src:
            num_buckets = max((len(tensors) for tensors in serialized_named_tensors), default=0)
            empty_serialized_tensor = None
            for bucket_index in range(num_buckets):
                serialized_for_bucket = []
                for tensors in serialized_named_tensors:
                    if bucket_index < len(tensors):
                        serialized_for_bucket.append(tensors[bucket_index])
                        continue
                    if empty_serialized_tensor is None:
                        empty_data = {
                            "flattened_tensor": torch.empty(
                                0, dtype=torch.uint8, device=None if _SYNC_CPU_SHM else device
                            ),
                            "metadata": [],
                        }
                        long_live_tensors.append(empty_data)
                        empty_serialized_tensor = _serialize_payload(empty_data)
                    serialized_for_bucket.append(empty_serialized_tensor)
                packets.append(serialized_for_bucket)
        return packets, long_live_tensors

    def _submit_chunk_to_engine(self, packets: list[list[str]]) -> list[ObjectRef]:
        refs: list[ObjectRef] = []
        try:
            for packet in packets:
                # No inline weight_version: the engine publishes the first
                # successfully applied chunk's version immediately, so a
                # mid-stream chunk failure would leave a new version
                # published from a partial load. The round-end
                # update_weight_version call is the single publish point.
                refs.append(
                    self._ipc_engine.update_weights_from_tensor.remote(
                        serialized_named_tensors=packet,
                        load_format="flattened_bucket",
                    )
                )
        except Exception:
            self._wait_chunk_refs(refs)
            raise
        return refs
