# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Synchronize FSDPTurbo weights to colocated SGLang engines.

Ordinary tensors are gathered and bucketed; replicated CPU PLE tables are
streamed as HF row shards. Both use per-engine Gloo gather and Ray IPC with
Megatron's ``flattened_bucket`` protocol. Colocate-only deployments have no
distributed-broadcast path.

Dense full-tensor chunks are byte-identical on every rank, so only the
per-engine gather source serializes its buckets and the engine packet reuses
that single copy for every rank slot. That copy rides host /dev/shm: a NPU
IPC handle opened by multiple engine slots never releases the sender's
storage, so only per-rank streams keep device IPC.

Fused expert tensors always take the per-expert stream: experts are streamed
as HF per-expert names — never fused-name full-tensor chunks, whose engine
load path was never validated — and SGLang's stock MoE loaders filter them per
engine slot. When an engine's IPC gather group coincides with one EP group,
only the EFS-dim shards are gathered and each rank streams its EP group's
experts, so every engine receives the union of its gather ranks' experts.
Otherwise (e.g. EP=256 while one engine's gather group holds 16 ranks) the
stream switches to full coverage: each rank materializes the whole expert
tensor and streams the contiguous expert block whose index equals its gather
rank (``gid // (num_experts // gather_group_size) == group_rank``). The
engine's per-expert update path hands slot *i* to engine worker *i* and
applies only that worker's own contiguous EP block, so a strided assignment
would be silently dropped (EP16-vs-EP256 A/B, 2026-12-16: identical 70 IPC
chunks per sync, strided layout still diverged while the contiguous EP16
layout stayed flat). The blocks still cover every global expert exactly once
per engine. Ranks without a colocated rollout engine (GenRM split bundles:
rollout + genrm GPUs sum to the actor budget) join the covered ranks' expert
branch for its mesh-wide collectives under a dummy partition and submit
nothing.
"""

from __future__ import annotations

import os
import time
from argparse import Namespace
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from typing import Any, NamedTuple

import ray
import torch
import torch.distributed as dist
from ray import ObjectRef
from ray.actor import ActorHandle
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Replicate, Shard

from relax.backends.megatron.sglang import FlattenedTensorBucket, MultiprocessingSerializer
from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.backends.megatron.weight_update.utils import raise_if_any_rank_failed
from relax.utils.device import device_module, make_current_torch_device
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.logging_utils import get_logger
from relax.utils.memory_utils import print_memory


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
    mem_get_info = getattr(device_module, "mem_get_info", None)
    if timeout_s <= 0 or not callable(mem_get_info):
        return 0.0
    dev = device_module.current_device()
    prev_free = mem_get_info(dev)[0]
    waited = 0.0
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        time.sleep(poll_s)
        waited += poll_s
        free = mem_get_info(dev)[0]
        if abs(free - prev_free) <= _SETTLE_SLACK_BYTES:
            break
        prev_free = free
    return waited


def _strip_turbo_param_prefix(name: str) -> str:
    return name[len(_TURBO_PARAM_PREFIX) :] if name.startswith(_TURBO_PARAM_PREFIX) else name


def _is_fused_expert_param(name: str) -> bool:
    """Whether ``name`` is a fused routed-expert tensor handled by the local
    expert stream."""
    if "mtp" in name:
        return False
    return any(marker in name for marker in _FUSED_EXPERT_MARKERS)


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
    presence means retention cannot be confirmed. Without one of the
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
    """This rank's slice of the expert dimension."""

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
    dim."""
    coord = mesh.get_coordinate()
    index = [slice(None)] * mesh.ndim
    for dim, value in enumerate(coord):
        index[dim] = value
    index[ep_dim] = slice(None)
    return sorted(mesh.mesh[tuple(index)].tolist())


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
    ipc_ranks = sorted(dist.get_process_group_ranks(ipc_group))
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


def _iter_weight_chunks(
    named_params_getter: Callable[[], Iterable[tuple[str, torch.Tensor]]],
    buffer_size_bytes: int,
    device: torch.device,
    target_dtype: torch.dtype | None = None,
    skip_frozen: bool = False,
    skip_experts: bool = False,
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
    chunk: list[tuple[str, torch.Tensor]] = []
    chunk_bytes = 0
    for raw_name, param in named_params_getter():
        name = _strip_turbo_param_prefix(raw_name)
        if name.endswith(_PLE_TABLE_SUFFIX):
            continue
        if skip_experts and _is_fused_expert_param(name) and isinstance(param.detach(), DTensor):
            continue
        if skip_frozen and not param.requires_grad:
            continue
        tensor = param.detach()
        cast = target_dtype is not None and tensor.is_floating_point() and tensor.dtype != target_dtype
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
        if chunk and chunk_bytes + item_bytes > buffer_size_bytes:
            yield chunk
            chunk = []
            chunk_bytes = 0
        chunk.append((name, tensor))
        chunk_bytes += item_bytes
    if chunk:
        yield chunk


def _iter_local_expert_chunks(
    named_params_getter: Callable[[], Iterable[tuple[str, torch.Tensor]]],
    buffer_size_bytes: int,
    device: torch.device,
    target_dtype: torch.dtype | None = None,
    skip_frozen: bool = False,
    expert_partition: tuple[int, int] | None = None,
):
    """Yield per-expert chunks covering this rank's share of the experts.

    Fused expert DTensors are emitted under HF per-expert names
    (``...experts.{gid}.gate_proj.weight`` and friends) with the global id,
    which SGLang's stock MoE weight loaders route through their own EP filter.
    With ``expert_partition`` unset — an engine's IPC gather group coincides
    with one EP group — only the EFS-dim shards are gathered
    (``_unshard_expert_group``), each rank materializes its EP group's experts,
    and every engine receives the union of its gather ranks' experts. With
    ``expert_partition`` set to ``(group_rank, group_size)`` — the EP group
    spans more ranks than one engine's gather group, e.g. EP=256 over 16 ranks
    per engine — every rank materializes the whole expert tensor through
    ``full_tensor()`` and streams the contiguous expert block
    ``[group_rank * block, (group_rank + 1) * block)`` with
    ``block = num_experts // group_size``, so slot *i* carries exactly the
    experts engine worker *i* owns and the gather group covers every global
    expert exactly once. Views share the gathered buffer's storage; the bucket
    flattening copies them out. The stream's peak resident weight memory is the
    larger of one materialized expert tensor and bucket_bytes.
    ``redistribute``/``full_tensor`` are collective, so every rank must walk
    parameters in the same deterministic order and take the same branch.
    """
    bucket_bytes = min(buffer_size_bytes, _LOCAL_EXPERT_BUCKET_BYTES)
    chunk: list[tuple[str, torch.Tensor]] = []
    chunk_bytes = 0
    for raw_name, param in named_params_getter():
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
            gathered = _unshard_expert_group(tensor).contiguous()
            expert_rows = ((info.gid_start + expert, expert) for expert in range(info.num_local))
        else:
            # Full-coverage mode: the EP group spans ranks beyond this
            # engine's gather group, so this rank's local experts alone
            # cannot cover its engine. Materialize every expert and keep
            # the contiguous block indexed by this gather rank: the engine's
            # per-expert update path hands slot i to engine worker i and
            # applies only that worker's own contiguous EP block, so the
            # blocks must tile the expert dim in engine worker order — a
            # strided assignment would be silently dropped (EP16-vs-EP256
            # A/B, 2026-12-16).
            group_rank, group_size = expert_partition
            num_experts = tensor.shape[0]
            if num_experts % group_size:
                raise ValueError(
                    f"per-expert full coverage needs the expert count {num_experts} to divide "
                    f"evenly across the {group_size} gather ranks of each engine: {name}"
                )
            block = num_experts // group_size
            gathered = tensor.full_tensor().contiguous()
            start = group_rank * block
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
                if chunk and chunk_bytes + item_bytes > bucket_bytes:
                    yield chunk
                    chunk = []
                    chunk_bytes = 0
                chunk.append((item_name, view))
                chunk_bytes += item_bytes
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
        first_shard, end_shard = _ple_shard_range(rows, shard_rows, group_rank, tp_size, dp_attention)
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
        self.weight_version = 0
        self.param_filter = WeightSyncFilter(args, [model])
        self._ple_tables_initialized = False
        self._frozen_params_synced = False
        self._ple_tp_size = 1
        self._ipc_gather_group = None
        self._ipc_group_ranks: tuple[tuple[int, ...], ...] | None = None
        self._ipc_gather_src: int | None = None
        self._ipc_engine: ActorHandle | None = None
        self.rollout_engines: list[ActorHandle] = []
        self._expert_sync_mode_local: bool | None = None
        self._expert_partition: tuple[int, int] | None = None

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
        if list(rollout_engines) != self.rollout_engines:
            self.param_filter.reset()
        self.rollout_engines = list(rollout_engines)
        self._ple_tables_initialized = False
        self._frozen_params_synced = False

        if engine_gpu_counts is None:
            engine_gpu_counts = [self.args.rollout_num_gpus_per_engine] * len(rollout_engines)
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
        gathered_actor_node_ids: list[str | None] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered_actor_node_ids, local_actor_node_id, group=get_gloo_group())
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
                if dist.get_rank() in ranks:
                    self._ipc_gather_group = new_group
                    self._ipc_gather_src = ranks[0]
            self._ipc_group_ranks = group_ranks

        for index, engine in enumerate(self.rollout_engines):
            start = engine_gpu_offsets[index]
            end = start + engine_gpu_counts[index]
            if start <= dist.get_rank() < end:
                self._ipc_engine = engine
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

    def _call_engines(self, method: str) -> None:
        error = None
        if dist.get_rank() == 0:
            try:
                results = ray.get([getattr(engine, method).remote() for engine in self.rollout_engines])
                for result in results:
                    if isinstance(result, dict) and result.get("success") is False:
                        raise RuntimeError(str(result))
            except Exception as exc:
                error = f"{method}: {exc}; {getattr(exc, '__notes__', [])}"
        self._check_errors(error)

    def _named_weights(self) -> Iterable[tuple[str, torch.Tensor]]:
        """Yield (name, tensor) pairs the rollout sync is allowed to send."""
        for name, tensor in self.model.named_parameters():
            if not self.param_filter.should_skip(name):
                yield name, tensor

    def _skip_frozen_params(self) -> bool:
        """Whether the steady-state dense/expert streams may omit frozen
        tensors.

        ``_frozen_params_synced`` marks the first successful sync. Rollout
        offload without a weights CPU backup drops the engine's copy after
        every generation round, so frozen tensors must be re-sent each round or
        the rollout would generate with un-restored weights.
        """
        return self._frozen_params_synced and _engine_retains_weights_across_offload(self.args)

    def _resolve_expert_sync_mode(self) -> bool:
        """Whether fused experts take the per-expert stream, and with which
        coverage.

        The per-expert stream carries experts under HF per-expert names, and
        engines keep their own local experts through SGLang's stock per-expert
        filter. Coverage depends on how EP groups map onto the engine IPC
        gather groups: when a rank's gather group coincides with its EP group
        (``_expert_local_geometry``), each rank streams only its EFS-gathered
        EP group and every engine receives the union of its gather ranks'
        experts; otherwise (e.g. EP=256 while one engine's gather group holds
        16 ranks) the stream switches to full coverage and each rank streams
        the contiguous expert block indexed by its gather rank, so slot *i*
        carries exactly the experts engine worker *i* owns.
        Ranks without a colocated rollout engine (GenRM split bundles) can
        neither stream to nor cover an engine, but the expert stream's
        ``full_tensor``/``_unshard_expert_group`` gathers are mesh-wide
        collectives, so they join the branch the covered ranks picked — a
        dummy ``(0, 1)`` partition under full coverage — while submitting
        nothing (``_prepare_chunk_for_engine`` returns empty without a
        group). They impose no coverage constraint on the negotiation.
        The negotiation carries a two-bit verdict over the world group ([0]
        the coverage constraint, [1] full-coverage divisibility) — the EFS
        gather and ``full_tensor`` are different collectives, so the expert
        stream must stay rank-consistent or its collectives diverge — so that
        any failing rank, an expert count not dividing an engine's gather
        group for full coverage, raises on every rank at once: a rank raising
        alone would leave the others waiting forever in the next mesh-wide
        collective.
        Fused-name full-tensor expert sync (``full``) is not supported: the
        engine-side fused-name load path was never validated.

        Cached until ``connect_rollout_engines`` resets it: the geometry and
        negotiation are immutable for a fixed engine set.
        """
        if self._expert_sync_mode_local is not None:
            return self._expert_sync_mode_local
        expert_param = None
        for raw_name, param in self.model.named_parameters():
            tensor = param.detach()
            if _is_fused_expert_param(_strip_turbo_param_prefix(raw_name)) and isinstance(tensor, DTensor):
                expert_param = tensor
                break
        partition = None
        reason = ""
        has_expert_stream = expert_param is not None
        uncovered = self._ipc_gather_group is None
        if has_expert_stream:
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
            # Rank-local full-coverage validity. A covered rank whose expert
            # count does not divide its engine's gather group cannot take the
            # partitioned stream; a locally feasible rank always divides its
            # group (the gather group then equals its EP group and the expert
            # count divides the EP size), so the check never fires spuriously.
            group_size = None
            partition_ok = 1
            if not uncovered:
                group_size = dist.get_world_size(group=self._ipc_gather_group)
                if expert_param.shape[0] % group_size:
                    partition_ok = 0
            # Negotiate both bits on every rank: a failing rank must raise
            # everywhere at once — ranks that raised alone would leave the
            # rest waiting forever in the next mesh-wide collective.
            flags = torch.tensor([int(feasible), partition_ok], dtype=torch.int64)
            dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=get_gloo_group())
            feasible = bool(flags[0].item())
            if not flags[1].item():
                if partition_ok == 0:
                    raise ValueError(
                        f"per-expert full coverage needs the expert count {expert_param.shape[0]} to divide "
                        f"evenly across the {group_size} gather ranks of each engine: {reason}"
                    )
                raise ValueError(
                    "per-expert full coverage needs the expert count to divide evenly across "
                    "the gather ranks of some engine; failing on another covered rank"
                )
            if not feasible:
                if uncovered:
                    # Dummy partition: same full-coverage branch (full_tensor)
                    # as the covered ranks; every streamed row is discarded.
                    partition = (0, 1)
                else:
                    partition = (
                        dist.get_rank(group=self._ipc_gather_group),
                        group_size,
                    )
        self._expert_sync_mode_local = has_expert_stream
        self._expert_partition = partition
        if dist.get_rank() == 0:
            if not has_expert_stream:
                detail = "no DTensor fused experts; dense stream only"
            elif partition is None:
                detail = "per-expert stream with EFS-dim gather"
            else:
                detail = (
                    "per-expert stream with full-coverage partition: each gather rank streams "
                    f"the contiguous expert block matching its engine slot ({reason})"
                )
            logger.info(f"[fsdp_turbo] expert sync mode: {detail}")
        return has_expert_stream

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
        for chunk in _iter_local_expert_chunks(
            self._named_weights,
            buffer_size_bytes,
            device,
            _sglang_param_dtype(self.args),
            skip_frozen=self._skip_frozen_params(),
            expert_partition=self._expert_partition,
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
        """version++, pause engines, then stream full-tensor chunks over
        IPC."""
        self.weight_version += 1
        self.param_filter.begin(("rollout",), get_gloo_group())
        rank = dist.get_rank()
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

        device = make_current_torch_device()
        if _WSYNC_MEMORY:
            reset_peak = getattr(device_module, "reset_peak_memory_stats", None)
            if callable(reset_peak):
                reset_peak(device)
        buffer_size_bytes = int(getattr(self.args, "update_weight_buffer_size", 1024**3) or (1024**3))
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
            and not _engine_retains_weights_across_offload(self.args)
            and any(not param.requires_grad for _, param in self.model.named_parameters())
        ):
            logger.info(
                "[fsdp_turbo] rollout offload without a weights CPU backup: re-sending frozen weights every round"
            )
        expert_stream = self._resolve_expert_sync_mode()
        num_chunks = 0
        pending: tuple[list[ObjectRef], list[dict]] | None = None
        pending_error = None
        with _wsync_stage(timings, "dense_stream_s"):
            try:
                dense_iter = _iter_weight_chunks(
                    self._named_weights,
                    dense_bucket_bytes,
                    device,
                    _sglang_param_dtype(self.args),
                    skip_frozen=self._skip_frozen_params(),
                    skip_experts=expert_stream,
                )
                for chunk in dense_iter:
                    # Materialize, serialize and gather the next window while the
                    # engine loads the previous one. Submit only after its ACK.
                    preparation_error = None
                    with _wsync_stage(timings, "dense_serialize_gather_s"):
                        try:
                            # Dense full-tensor chunks are identical on every rank;
                            # only the gather source serializes one copy.
                            packets, payloads = self._prepare_chunk_for_engine(
                                chunk, device, replicated=True, timings=timings, stage="dense"
                            )
                        except Exception as exc:
                            packets, payloads = [], []
                            preparation_error = f"chunk {num_chunks}: {exc}; {getattr(exc, '__notes__', [])}"
                    if num_chunks == 0 and self._ipc_gather_group is not None and rank == self._ipc_gather_src:
                        # The gather source posts the chunks; give the engine's
                        # background weight swap-in (TMS DMA) a last bounded
                        # chance to drain before the draft expert load's
                        # param-sized temporaries hit the device floor.
                        with _wsync_stage(timings, "engine_memory_settle_s"):
                            settled = _wait_engine_memory_settle(_SETTLE_TIMEOUT_S)
                        if settled > 1.0:
                            logger.info(f"[fsdp_turbo] waited {settled:.1f}s for engine memory settle before chunk 0")
                    if pending is not None:
                        with _wsync_stage(timings, "dense_ack_s"):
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
                    with _wsync_stage(timings, "dense_ack_s"):
                        error = self._finish_chunk(pending)
                    self._check_errors(pending_error or error)

        with _wsync_stage(timings, "ple_stream_s"):
            num_chunks += self._sync_ple_chunks(
                device,
                buffer_size_bytes,
                group_rank,
                num_ple_shards,
                load_frozen_ple_from_hf,
                timings,
            )

        if expert_stream:
            # Dense-stream collectives (full_tensor over the whole mesh) must
            # finish on every rank before the expert stream issues its EFS-dim
            # or full-tensor expert gathers, or a rank still unsharding a
            # dense tensor deadlocks against one already waiting inside an
            # expert collective.
            with _wsync_stage(timings, "stream_barrier_s"):
                dist.barrier(group=get_gloo_group())
            with _wsync_stage(timings, "expert_stream_s"):
                num_chunks += self._sync_local_expert_chunks(device, buffer_size_bytes, timings)

        with _wsync_stage(timings, "final_barrier_s"):
            dist.barrier(group=get_gloo_group())
        self._call_engines("end_weight_update")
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
        (dense full-tensor sync): only the gather source serializes its
        buckets, cutting the serialize/flatten/gather volume from world-size
        copies to one. The serialized copy rides host /dev/shm - device IPC
        handles shared by multiple slots leak on the sender - while per-rank
        streams (PLE shards, local expert groups) keep the default and send
        their own device payloads. Each packet slot still gets its own
        serialization call: file_system segments carry one manager refcount
        per serialize, and every slot's rebuild consumes one.

        Preparation failures - pinned allocation on a replicated source,
        serialization on any rank - are shared across the IPC group before
        the gather (``raise_if_any_rank_failed``) so no rank strands its
        peers inside a collective with the original error unreported.
        """
        if self._ipc_engine is None or self._ipc_gather_group is None:
            return [], []

        gather_src = self._ipc_gather_src
        is_src = gather_src == dist.get_rank()

        serialized_tensors = []
        # Serialized handles reference this memory; keep it alive until the
        # engine confirms the load to avoid dereferencing freed storage.
        long_live_tensors = []
        # Replicated streams serialize per slot at packet assembly; collect the
        # per-bucket payloads until then.
        payload_datas: list[dict] = []
        preparation_error = None
        try:
            if not replicated or is_src:
                if getattr(FlattenedTensorBucket, "supports_multi_dtypes", False):
                    serialized_by_dtype: dict[Any, list[tuple[str, torch.Tensor]]] = (
                        {"dtype": hf_named_tensors} if hf_named_tensors else {}
                    )
                else:
                    serialized_by_dtype = {}
                    for name, tensor in hf_named_tensors:
                        serialized_by_dtype.setdefault(tensor.dtype, []).append((name, tensor))

                for named_tensors in serialized_by_dtype.values():
                    with _wsync_stage(timings, f"{stage}_flatten_s"):
                        bucket = FlattenedTensorBucket(named_tensors=named_tensors)
                        flat = bucket.get_flattened_tensor()
                    if replicated or _SYNC_CPU_SHM:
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
                            host = torch.empty(flat.shape, dtype=flat.dtype, pin_memory=True)
                            host.copy_(flat)
                            flat = host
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
        except Exception as exc:
            preparation_error = f"{type(exc).__name__}: {exc}"
        raise_if_any_rank_failed(preparation_error, self._ipc_gather_group, "Weight payload preparation failed")

        if replicated:
            # Every gather slot would carry an identical empty list (only the
            # source prepares payloads), so the gather moves nothing. Skip it;
            # the per-chunk ACK barrier and the unified error check pace the
            # group instead.
            if not is_src:
                return [], []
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
            group_size = dist.get_world_size(self._ipc_gather_group)
            packets: list[list[str]] = []
            for tensor_data in payload_datas:
                with _wsync_stage(timings, f"{stage}_serialize_s"):
                    packets.append([_serialize_payload(tensor_data) for _ in range(group_size)])
                if timings is not None:
                    timings[f"{stage}_serialized_mb"] = (
                        timings.get(f"{stage}_serialized_mb", 0.0) + sum(len(payload) for payload in packets[-1]) / 1e6
                    )
            return packets, long_live_tensors

        serialized_named_tensors = [None] * dist.get_world_size(self._ipc_gather_group) if is_src else None
        with _wsync_stage(timings, f"{stage}_gather_s"):
            dist.gather_object(
                serialized_tensors,
                object_gather_list=serialized_named_tensors,
                dst=gather_src,
                group=self._ipc_gather_group,
            )

        packets: list[list[str]] = []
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
                refs.append(
                    self._ipc_engine.update_weights_from_tensor.remote(
                        serialized_named_tensors=packet,
                        load_format="flattened_bucket",
                        weight_version=str(self.weight_version),
                    )
                )
        except Exception:
            self._wait_chunk_refs(refs)
            raise
        return refs
