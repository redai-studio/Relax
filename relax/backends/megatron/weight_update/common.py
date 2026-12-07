# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import inspect
import re
from argparse import Namespace
from collections.abc import Iterator, Mapping, Sequence

import torch
import torch.distributed as dist
from megatron.core import mpu
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

from relax.backends.megatron.misc_utils import strip_param_name_prefix
from relax.backends.megatron.weight_update.train_offload import torch_memory_saver_preloaded
from relax.distributed.weight_sync import traffic
from relax.distributed.weight_sync.source_io import run_collective_steps
from relax.utils.device import is_npu_available
from relax.utils.misc import get_hf_config
from relax.utils.types import ParamInfo


def _allgather_dim0_uneven_steps(local: torch.Tensor, group):
    """Eager all-gather of ``local`` along tensor dim 0 over ``group``,
    tolerating unequal per-rank dim-0 sizes (DTensor ``Shard(0)`` gives the
    trailing ranks a smaller shard when dim 0 does not divide evenly).
    ``dist.all_gather`` requires identical shapes, so we exchange the per-rank
    sizes, pad everyone up to the max, gather, then trim each contribution back
    to its real size before concatenating in group-rank order.

    Uses plain ``dist.all_gather`` (monkey-patched to unwrap
    ReloadableProcessGroup and target the current NCCL comm) — the same eager
    path the TP all-gather uses. This deliberately avoids DTensor functional
    collectives, which resolve groups by name and deadlock on the reloaded FSDP
    groups.
    """
    world = dist.get_world_size(group) if group is not None else 1
    if world == 1:
        # Plain PP receivers and replicated parameters join both source-wide checks.
        yield None
        yield None
        return local
    local = local.contiguous()
    # Exchange each rank's dim-0 size so we can pad to a common length for all_gather.
    n0 = torch.tensor([local.shape[0]], device=local.device, dtype=torch.long)
    size_bufs = [torch.zeros_like(n0) for _ in range(world)]
    yield lambda: traffic.all_gather(size_bufs, n0, group=group)
    sizes = [int(s.item()) for s in size_bufs]  # one-shot sync; weight-sync path, not a hot loop
    max_n = max(sizes)
    if local.shape[0] < max_n:
        pad = torch.zeros((max_n - local.shape[0], *local.shape[1:]), dtype=local.dtype, device=local.device)
        local = torch.cat([local, pad], dim=0)
    bufs = [torch.empty_like(local) for _ in range(world)]
    yield lambda: traffic.all_gather(bufs, local, group=group)
    return torch.cat([b[: sizes[r]] for r, b in enumerate(bufs)], dim=0)


def fsdp_gather_local_param(param, name: str = "", *, agreement=None):
    """Undo Megatron-FSDP parameter sharding, returning the plain per-TP-rank
    tensor.

    Megatron-FSDP stores every parameter as a ``DTensor`` sharded over the FSDP
    (data-parallel) mesh dim(s). For TP-parallel params an extra trailing mesh
    dim carries the original Megatron TP placement (see megatron_fsdp
    ``param_and_grad_buffer._get_fsdp_tensor_spec``). HSDP may additionally have
    an outer mesh dim with ``Replicate()`` placement.

    We eagerly all-gather the FSDP shard dim over its DeviceMesh subgroup,
    excluding any replicated outer-DP dim and keeping the TP dim sharded, so the
    result matches the ordinary per-TP-rank Megatron parameter the TP all-gather
    path below already handles. DTensor's own ``redistribute`` / ``full_tensor``
    are avoided on purpose: use eager ``dist.all_gather`` as on the TP-gather
    path. Relax keeps the mesh's native process groups alive under Megatron-FSDP.

    Expert (MoE) params are sharded over the *expert* data-parallel submesh, not
    the regular one: megatron_fsdp builds their DeviceMesh with the SAME dim name
    (``dp_shard``) but ``is_expert_parallel=True`` (see
    ``param_and_grad_buffer.py`` FSDP tensor-spec / ``dist_index.get_submesh``).
    The parameter's own mesh therefore selects the correct expert or dense
    shard group without including unrelated ranks or outer replicas.

    Non-DTensor params (non-FSDP runs) pass through unchanged. Megatron TP metadata
    is re-attached so downstream code keeps working.

    The gathered result is checked against the shape implied by the DTensor spec.
    Megatron-FSDP guarantees the per-rank shards sum to the logical dim-0 size
    (``make_fsdp_dtensor`` is called with ``run_check=True`` for the optimizer
    params we read here, which runs ``validate_uneven_dtensor``), but that
    invariant lives in another repo and is not re-checked at this boundary. A
    violation would silently ship padded or truncated weights to the rollout
    engine — non-TP params return straight from here, skipping the TP all-gather
    and the bridge shape checks that would otherwise catch it.
    """
    from torch.distributed.tensor import DTensor

    if agreement is None and not isinstance(param.data, DTensor):
        return param
    return run_collective_steps(_fsdp_param_steps(param, name), agreement)


def _fsdp_param_steps(param, name):
    from torch.distributed.tensor import DTensor, Shard

    data = param.data
    if not isinstance(data, DTensor):
        yield from _allgather_dim0_uneven_steps(data, None)
        return param

    mesh = data.device_mesh
    dim_names = getattr(mesh, "mesh_dim_names", None) or ()
    placements = list(data.placements)

    # FSDP dims are every mesh dim NOT named like TP. Deciding by mesh dim name
    # (identical on all ranks) avoids per-parameter attribute skew that would make
    # ranks issue mismatched collectives.
    fsdp_dims = [i for i, n in enumerate(dim_names) if not _is_tp_mesh_dim(n)]
    fsdp_shard_dims = [i for i in fsdp_dims if isinstance(placements[i], Shard)]
    if len(fsdp_shard_dims) > 1:
        raise NotImplementedError(
            "[FSDP weight sync] more than one sharded FSDP mesh dim (hybrid FSDP) is not supported yet"
        )

    local = data.to_local()
    fsdp_group = None
    if fsdp_shard_dims:
        shard = placements[fsdp_shard_dims[0]]
        if shard.dim != 0:
            raise NotImplementedError(
                f"[FSDP weight sync] unexpected FSDP shard dim {shard.dim}, only dim 0 supported"
            )
        fsdp_group = mesh.get_group(fsdp_shard_dims[0])
    local = yield from _allgather_dim0_uneven_steps(local, fsdp_group)

    expected = fsdp_tp_local_shape(data)
    if local.shape != expected:
        raise RuntimeError(
            f"[FSDP weight sync] {name}: gathered shape {local.shape}, expected TP-local shape {expected}; "
            f"global_shape={data.shape} mesh_dim_names={dim_names} placements={placements}"
        )

    local = local.detach()
    # Preserve Megatron TP metadata that all_gather_param / bridge convert read.
    for attr in ("tensor_model_parallel", "partition_dim", "partition_stride", "parallel_mode", "allreduce"):
        if hasattr(param, attr):
            setattr(local, attr, getattr(param, attr))
    return local


def fsdp_tp_local_shape(param: torch.Tensor) -> torch.Size:
    """Shape after undoing DP sharding, keeping this rank's TP or ETP slice."""
    from torch.distributed.tensor import DTensor, Shard

    if not isinstance(param, DTensor):
        return param.shape
    shape = list(param.shape)
    mesh = param.device_mesh
    for i, name in enumerate(mesh.mesh_dim_names or ()):
        placement = param.placements[i]
        if _is_tp_mesh_dim(name) and isinstance(placement, Shard):
            # Megatron constructs the global shape by multiplying the native
            # TP-local dimension by the size of its TP mesh.
            shape[placement.dim] //= mesh.size(i)
    return torch.Size(shape)


def _is_tp_mesh_dim(name: str) -> bool:
    name = (name or "").lower()
    return "tp" in name and "dp" not in name


def gdn_component_sizes(config, tp_size: int, name: str) -> tuple[int, ...] | None:
    """Component-major GDN layout; unrelated parameters use ordinary TP
    metadata."""
    if not any(key in name for key in ("self_attention.conv1d.weight", "self_attention.in_proj.weight")):
        return None
    config = getattr(config, "text_config", None) or config
    if not all(
        hasattr(config, key)
        for key in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim")
    ):
        return None
    if config.linear_num_key_heads % tp_size or config.linear_num_value_heads % tp_size:
        raise ValueError("GDN head counts must be divisible by TP size")
    qk = config.linear_key_head_dim * (config.linear_num_key_heads // tp_size)
    value = config.linear_value_head_dim * (config.linear_num_value_heads // tp_size)
    heads = config.linear_num_value_heads // tp_size
    return (qk, qk, value) if "conv1d" in name else (qk, qk, value, value, heads, heads)


def _restore_tp_weight(name, partitions, partition_dim, split_sizes=None):
    if split_sizes is not None:
        # At TP=1 the gathered tensor already has every GDN component in order.
        if len(partitions) == 1:
            return partitions[0].contiguous()
        assert partition_dim == 0, "GDN components must be sharded along rows"
        components = [part.split(split_sizes, dim=0) for part in partitions]
        return torch.cat([parts[index] for index in range(len(split_sizes)) for parts in components], dim=0)
    if "linear_fc1.weight" in name and "vision_model" not in name:
        components = [part.chunk(2, dim=0) for part in partitions]
        partitions = [part[0] for part in components] + [part[1] for part in components]
        if is_npu_available:
            partition_dim = 0
    if "linear_fc2.weight" in name and "vision_model" not in name and partition_dim == 0:
        partition_dim = 1
    return torch.cat(partitions, dim=partition_dim)


def _gather_tp_weights(named_params, *, split_sizes, async_op, agreement=None):
    tasks, collectives, handles = [], [], []
    error = None
    try:
        for name, param in named_params:
            name = name.replace(".to_wrap.", ".")
            param = fsdp_gather_local_param(param, name)
            if "expert_bias" in name:
                tasks.append((name, param, None, None))
                continue
            if not hasattr(param, "tensor_model_parallel"):
                multimodal = any(part in name for part in (".audio_model.", ".vision_model.", ".video_model."))
                assert multimodal or not isinstance(param, torch.nn.Parameter), f"{name} lacks TP metadata"
                tasks.append((name, param, None, None))
                continue
            if not param.tensor_model_parallel or getattr(param, "parallel_mode", None) == "duplicated":
                tasks.append((name, param.data, None, None))
                continue
            expert = ".experts." in name
            size = (
                mpu.get_expert_tensor_parallel_world_size() if expert else mpu.get_tensor_model_parallel_world_size()
            )
            stride = getattr(param, "partition_stride", 1)
            if "linear_fc1" not in name:
                assert stride == 1, f"Unsupported partition stride for {name}"
            if size == 1:
                tasks.append((name, param.detach().contiguous(), None, None))
                continue
            group = mpu.get_expert_tensor_parallel_group() if expert else mpu.get_tensor_model_parallel_group()
            plain = name not in split_sizes and "linear_fc1.weight" not in name and "linear_fc2.weight" not in name
            if param.partition_dim == 0 and stride == 1 and plain:
                source = param.detach().contiguous()
                output = source.new_empty((source.size(0) * size, *source.shape[1:]))
                collectives.append((traffic.all_gather_into_tensor, output, source, group))
                tasks.append((name, output, None, None))
            else:
                partitions = [torch.empty_like(param.data) for _ in range(size)]
                collectives.append((traffic.all_gather, partitions, param.data, group))
                tasks.append((name, None, partitions, param.partition_dim))
    except Exception as caught:
        if agreement is None:
            raise
        error = f"{type(caught).__name__}: {caught}"
    if agreement is not None:
        agreement(error)
    # Finish allocation on every publisher rank before starting TP collectives.
    for gather, output, source, group in collectives:
        handle = gather(output, source, group=group, async_op=async_op)
        if handle is not None:
            handles.append(handle)
    for handle in handles:
        handle.wait()
    result, error = None, None
    try:
        result = [
            source if partitions is None else _restore_tp_weight(name, partitions, dim, split_sizes.get(name))
            for name, source, partitions, dim in tasks
        ]
    except Exception as caught:
        if agreement is None:
            raise
        error = f"{type(caught).__name__}: {caught}"
    if agreement is not None:
        agreement(error)
    return result


def all_gather_param(args, name: str, param: torch.Tensor, *, agreement=None) -> torch.Tensor:
    """Gather one parameter using the same layout rules as batched export."""
    error = None
    try:
        name = name.replace(".to_wrap.", ".")
        split_sizes = {}
        if (
            getattr(param, "tensor_model_parallel", False)
            and getattr(param, "parallel_mode", None) != "duplicated"
            and any(key in name for key in ("self_attention.conv1d.weight", "self_attention.in_proj.weight"))
        ):
            split_sizes[name] = gdn_component_sizes(
                get_hf_config(args.hf_checkpoint), mpu.get_tensor_model_parallel_world_size(), name
            )
    except Exception as caught:
        if agreement is None:
            raise
        error = f"{type(caught).__name__}: {caught}"
    if agreement is not None:
        agreement(error)
    return _gather_tp_weights([(name, param)], split_sizes=split_sizes, async_op=False, agreement=agreement)[0]


def all_gather_params_async(
    param_infos_and_params: list[tuple[ParamInfo, torch.Tensor]],
    *,
    gdn_split_sizes: Mapping[str, tuple[int, ...]] | None = None,
    agreement=None,
) -> list[torch.Tensor]:
    """Launch every parameter gather before waiting, then restore shared TP
    layouts."""
    return _gather_tp_weights(
        [(info.name, param) for info, param in param_infos_and_params],
        split_sizes=gdn_split_sizes or {},
        async_op=True,
        agreement=agreement,
    )


def _ensure_fsdp_params_distributed(args: Namespace, model: Sequence[torch.nn.Module]) -> None:
    """Normalize Megatron-FSDP params to their canonical *distributed* DTensor
    form.

    After a forward pass, Megatron-FSDP leaves the module's parameters in the "raw"
    state — unsharded / heterogeneous, with some shard storage already freed. Reading
    those raw params (for the colocate weight backup or the actor→rollout weight sync)
    is unsafe: ``copy_`` mixes DTensor with plain tensors or raises CUDA "invalid
    argument", and all-gathering them hits an "illegal memory access".

    ``MegatronFSDP._replace_param_with_distributed_if_needed()`` swaps the module
    params to the consistent, sharded DTensors held by the FSDP buffer (the same ones
    the optimizer uses) — a safe snapshot to copy and all-gather. It is idempotent
    (guarded by ``is_param_fsdp_distributed``) and does no collective, and the next
    ``MegatronFSDP.forward`` restores the raw state first, so this is safe to call
    before every param read.
    """
    if not getattr(args, "use_megatron_fsdp", False):
        return
    for chunk in model:
        for candidate in (chunk, getattr(chunk, "module", None)):
            fn = getattr(candidate, "_replace_param_with_distributed_if_needed", None)
            if callable(fn):
                fn()
                break


def named_params_and_buffers(
    args: Namespace,
    model: Sequence[torch.nn.Module],
    convert_to_global_name: bool = True,
    translate_gpu_to_cpu: bool = False,
    include_persistent_buffers: bool = False,
) -> Iterator[tuple[str, torch.Tensor]]:
    # Normalize raw FSDP parameters before backup or weight export reads them.
    _ensure_fsdp_params_distributed(args, model)

    if convert_to_global_name:
        ans = _named_params_and_buffers_global(args, model, include_persistent_buffers=include_persistent_buffers)
    else:
        ans = _named_params_and_buffers_vanilla(model, include_persistent_buffers=include_persistent_buffers)

    if translate_gpu_to_cpu:
        ans = ((name, _maybe_get_cpu_backup(tensor)) for name, tensor in ans)

    return ans


def _maybe_get_cpu_backup(x: torch.Tensor) -> torch.Tensor:
    # Selective offload (weight_update/train_offload.py): when the offloader
    # frees a param's GPU storage via storage().resize_(0), it stashes the CPU copy
    # on the tensor as ``_relax_cpu_offload_data``. If the GPU storage is empty, read
    # from that CPU copy instead of touching the now-invalid CUDA storage.
    if (
        getattr(x, "_relax_cpu_offload_data", None) is not None
        and getattr(x, "_local_tensor", x).untyped_storage().nbytes() == 0
    ):
        return x._relax_cpu_offload_data

    # torch_memory_saver path: only usable when its LD_PRELOAD hook is active;
    # otherwise get_cpu_backup() would assert on an uninitialized saver.
    # NOTE: with --selective-offload, actor_group.py does NOT LD_PRELOAD the TMS hook,
    # so torch_memory_saver_preloaded() is False here and this branch is skipped —
    # i.e. LD_PRELOAD is the single source of truth for "TMS is the active mechanism".
    if torch_memory_saver_preloaded():
        from torch.distributed.tensor import DTensor
        from torch_memory_saver import torch_memory_saver

        if isinstance(x, DTensor):
            local = x.to_local().detach()
            if local.numel() == 0:
                return DTensor(local.cpu(), x._spec, requires_grad=False)
            cpu_tensor = torch_memory_saver.get_cpu_backup(local)
            if cpu_tensor is None:
                return x
            return DTensor(cpu_tensor, x._spec, requires_grad=False)
        if (cpu_tensor := torch_memory_saver.get_cpu_backup(x)) is not None:
            return cpu_tensor

    return x


def _named_buffers_for_weight_update(
    model_module: torch.nn.Module, include_persistent_buffers: bool
) -> Iterator[tuple[str, torch.Tensor]]:
    if include_persistent_buffers:
        # Match Megatron Bridge: checkpoint state includes persistent buffers,
        # but excludes runtime caches and counters registered as non-persistent.
        for module_prefix, module in model_module.named_modules():
            non_persistent = getattr(module, "_non_persistent_buffers_set", ())
            for local_name, buffer in module.named_buffers(recurse=False):
                if local_name in non_persistent:
                    continue
                name = f"{module_prefix}.{local_name}" if module_prefix else local_name
                yield name, buffer
        return

    for name, buffer in model_module.named_buffers():
        if "expert_bias" in name:
            yield name, buffer


def _named_params_and_buffers_vanilla(
    model: Sequence[torch.nn.Module], include_persistent_buffers: bool = False
) -> Iterator[tuple[str, torch.Tensor]]:
    for vp_stage, model_module in enumerate(model):

        def _compute_fqn(name, vp_stage=vp_stage):
            return f"vp_stages.{vp_stage}.{strip_param_name_prefix(name)}"

        for name, param in model_module.named_parameters():
            yield _compute_fqn(name), param

        for name, buffer in _named_buffers_for_weight_update(model_module, include_persistent_buffers):
            yield _compute_fqn(name), buffer


def _named_params_and_buffers_global(
    args: Namespace, model: Sequence[torch.nn.Module], include_persistent_buffers: bool = False
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield (global_name, param/buffer) with consistent names across PP/EP.

    Adjusts indices for virtual PP + EP offsets. Handles decoder.layers,
    mtp.layers (Multi-Token Prediction), expert_bias.
    """
    ep_size = mpu.get_expert_model_parallel_world_size()
    ep_rank = mpu.get_expert_model_parallel_rank()
    if args.num_experts:
        expert_offset = ep_rank * args.num_experts // ep_size

    sig = inspect.signature(get_transformer_layer_offset)
    need_vp_stage = "vp_stage" in sig.parameters

    for vp_stage, model_module in enumerate(model):
        if need_vp_stage:
            layer_offset = get_transformer_layer_offset(model_module.config, vp_stage)
        else:
            layer_offset = get_transformer_layer_offset(model_module.config)
        for name, param in model_module.named_parameters():
            # Normalize wrapped and bare modules before applying PP offsets.
            name = "module.module." + strip_param_name_prefix(name)

            decoder_layers_pattern = r"module\.module\.(?:(.*)\.)?decoder\.layers\.(\d+)\.(.+)"
            match = re.match(decoder_layers_pattern, name)
            if not match:
                # MTP (Multi-Token Prediction) layers for speculative decoding
                mtp_layers_pattern = r"module\.module\.(?:(.*)\.)?mtp\.layers\.(\d+)\.(.+)"
                match = re.match(mtp_layers_pattern, name)
                if not match:
                    yield name, param
                    continue

                # MTP layer indices start from 0
                middle_path, layer_idx, rest = match.groups()
                # GPT MTP uses transformer_layer; hybrid MTP (e.g. Qwen3.8)
                # nests its transformer layer inside mtp_model_layer.layers.
                expert_pattern = (
                    r"((?:transformer_layer|mtp_model_layer\.layers\.\d+)\.mlp\.experts\..+)\.weight(\d+)$"
                )
                match = re.match(expert_pattern, rest)
                if not match:
                    yield name, param
                    continue

                rest, expert_idx = match.groups()
                expert_idx = int(expert_idx) + expert_offset
                if middle_path is None:
                    middle_path = ""
                else:
                    middle_path += "."
                yield (
                    f"module.module.{middle_path}mtp.layers.{layer_idx}.{rest}.weight{expert_idx}",
                    param,
                )
                continue

            middle_path, layer_idx, rest = match.groups()
            if middle_path is None:
                middle_path = ""
            else:
                middle_path += "."
            layer_idx = int(layer_idx) + layer_offset

            # this is hardcoded for te grouped matmul
            expert_pattern = r"mlp.experts\.(.+)\.weight(\d+)"
            match = re.match(expert_pattern, rest)
            if match:
                rest, expert_idx = match.groups()
                expert_idx = int(expert_idx) + expert_offset
                yield (
                    f"module.module.{middle_path}decoder.layers.{layer_idx}.mlp.experts.{rest}.weight{expert_idx}",
                    param,
                )
            else:
                yield f"module.module.{middle_path}decoder.layers.{layer_idx}.{rest}", param

        # Treat selected model-state buffers needed by rollout as normal parameters.
        for name, buffer in _named_buffers_for_weight_update(model_module, include_persistent_buffers):
            name = "module.module." + strip_param_name_prefix(name)

            decoder_layers_pattern = r"module\.module\.(?:(.*)\.)?decoder\.layers\.(\d+)\.(.+)"

            match = re.match(decoder_layers_pattern, name)
            if not match:
                yield name, buffer
            else:
                middle_path, layer_idx, rest = match.groups()
                if middle_path is None:
                    middle_path = ""
                else:
                    middle_path += "."
                layer_idx = int(layer_idx) + layer_offset
                yield f"module.module.{middle_path}decoder.layers.{layer_idx}.{rest}", buffer
