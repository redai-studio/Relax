# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Describe direct shard copies into SGLang's native loading buffers."""

from math import prod

import torch

from relax.distributed.checkpoint_service.backends.shard_p2p.common import IPC_DTYPES

from .tp_shard_adapters import full_copy_module, packed_copy_loader


def is_npu_fractal_nz(param: torch.Tensor) -> bool:
    """Fail-closed NPU internal format check (`ACL_FORMAT_ND == 2` only)."""
    if getattr(param, "_sglang_npu_fractal_nz", False):
        return True
    if param.device.type != "npu":
        return False
    try:
        import torch_npu

        return int(torch_npu.get_npu_format(param)) != 2
    except Exception:
        return True


def _matrix(shape: tuple[int, ...]) -> tuple[int, int]:
    if not shape or any(size <= 0 for size in shape):
        raise ValueError("Empty TP parameter")
    return shape[0], prod(shape[1:])


def _tp_pair(module: torch.nn.Module, *, kv: bool = False) -> tuple[int | None, int | None]:
    # v1 linear layers retain their layout owner. An explicit None means replicated,
    # even when the worker belongs to a larger TP or attention TP group.
    if hasattr(module, "tp_group"):
        if kv and not hasattr(module, "kv_tp_group"):
            return None, None
        group = module.kv_tp_group if kv else module.tp_group
        if group is None:
            return 0, 1
        return getattr(group, "rank_in_group", None), getattr(group, "world_size", None)

    rank, size = getattr(module, "tp_rank", None), getattr(module, "tp_size", None)
    if kv:
        return getattr(module, "kv_tp_rank", rank), getattr(module, "kv_tp_size", size)
    return rank, size


def _fp8_block_size(method) -> tuple[int, int] | None:
    """Return ``(block_m, block_n)`` when ``method`` is a plain blockwise FP8
    ``Fp8LinearMethod`` (no MXFP8, Marlin, or ROCm preshuffle)."""
    if type(method).__name__ != "Fp8LinearMethod":
        return None
    if (
        not getattr(method, "block_quant", False)
        or getattr(method, "use_mxfp8", False)
        or getattr(method, "convert_mxfp8_to_block", False)
        or getattr(method, "block_fp8_as_mxfp8", False)
        or getattr(method, "use_marlin", False)
    ):
        return None
    wbs = getattr(method, "weight_block_size", None)
    if wbs is None:
        wbs = getattr(getattr(method, "quant_config", None), "weight_block_size", None)
    if not isinstance(wbs, (list, tuple)) or len(wbs) != 2 or any(type(v) is not int or v <= 0 for v in wbs):
        return None
    return int(wbs[0]), int(wbs[1])


def _is_fp8_linear_param_subclass(param: torch.nn.Parameter, expected_name: str | None = None) -> bool:
    """Recognize SGLang's exact blockwise-FP8 linear parameter subclasses."""
    cls = type(param)
    if cls.__module__ != "sglang.srt.layers.parameter":
        return False
    if expected_name is not None:
        return cls.__name__ == expected_name
    return cls.__name__ in ("ModelWeightParameter", "BlockQuantScaleParameter")


def _linear_module(
    module,
    param: torch.nn.Parameter,
    tp_rank: int,
    *,
    valid_tp_pairs: set[tuple[int, int]] | None = None,
    require_cuda: bool = False,
) -> str | None:
    is_plain_param = type(param) is torch.nn.Parameter
    if (
        not (is_plain_param or _is_fp8_linear_param_subclass(param))
        or param.ndim == 0
        or (require_cuda and param.device.type not in ("cuda", "npu"))
        or str(param.dtype) not in IPC_DTYPES
        or not param.is_contiguous()
        or is_npu_fractal_nz(param)
        or any(
            getattr(param, flag, False)
            for flag in (
                "is_gguf_weight",
                "is_metadata",
                "use_bitsandbytes_4bit",
                "needs_scalar_to_array",
                "is_shuffled",
                "format_ue8m0",
            )
        )
    ):
        return None
    cls = type(module)
    is_replicated_linear = cls.__module__ == "sglang.srt.layers.linear" and cls.__name__ == "ReplicatedLinear"
    if is_plain_param and not is_replicated_linear and full_copy_module(module, param):
        return "ReplicatedCopy"
    embedding = cls.__module__ == "sglang.srt.layers.vocab_parallel_embedding" and cls.__name__ in (
        "VocabParallelEmbedding",
        "ParallelLMHead",
    )
    linear = cls.__module__ == "sglang.srt.layers.linear" and cls.__name__ in (
        "ReplicatedLinear",
        "ColumnParallelLinear",
        "RowParallelLinear",
        "MergedColumnParallelLinear",
        "MergedColumnParallelRepeatedLinear",
        "ColumnParallelBatchedLinear",
        "QKVParallelLinear",
    )
    if not (embedding or linear) or getattr(module, "use_presharded_weights", False):
        return None
    mod_tp_rank, mod_tp_size = (0, 1) if is_replicated_linear else _tp_pair(module)
    if valid_tp_pairs is not None:
        valid_tp_sizes = {sz for _, sz in valid_tp_pairs}
        tp_mismatch = (
            mod_tp_size not in valid_tp_sizes if embedding else (mod_tp_rank, mod_tp_size) not in valid_tp_pairs
        )
    else:
        tp_mismatch = not embedding and not is_replicated_linear and mod_tp_rank != tp_rank
    if tp_mismatch or type(mod_tp_size) is not int or mod_tp_size < 1:
        return None

    method = getattr(module, "quant_method", None)
    method_name = type(method).__name__
    fp8_bs = None
    if embedding:
        if (
            not is_plain_param
            or method_name != "UnquantizedEmbeddingMethod"
            or param.dtype
            not in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
            )
        ):
            return None
    elif cls.__name__ == "ColumnParallelBatchedLinear":
        if (
            not is_plain_param
            or param is not getattr(module, "weight", None)
            or param.ndim != 3
            or method is not None
            or param.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        ):
            return None
    else:
        fp8_bs = _fp8_block_size(method)
        if method_name == "UnquantizedLinearMethod":
            if not is_plain_param or param.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                return None
            if cls.__name__ == "MergedColumnParallelRepeatedLinear" and (
                param is not getattr(module, "weight", None) or param.ndim != 2
            ):
                return None
        elif fp8_bs is not None:
            if cls.__name__ == "MergedColumnParallelRepeatedLinear":
                return None
            if getattr(module, "aiter_bpreshuffled", False) or getattr(param, "packed_dim", None) is not None:
                return None
            is_w = (
                param is getattr(module, "weight", None)
                and param.dtype == torch.float8_e4m3fn
                and (is_plain_param or _is_fp8_linear_param_subclass(param, "ModelWeightParameter"))
            )
            is_s = (
                param is getattr(module, "weight_scale_inv", None)
                and param.dtype == torch.float32
                and (is_plain_param or _is_fp8_linear_param_subclass(param, "BlockQuantScaleParameter"))
            )
            if not (is_w or is_s):
                return None
        else:
            return None

    loader = getattr(param, "weight_loader", None)
    if getattr(loader, "__self__", None) is not module:
        loader = packed_copy_loader(module, param)
    valid_loader_funcs = (cls.weight_loader,)
    if fp8_bs is not None:
        loader_v2 = getattr(cls, "weight_loader_v2", None)
        if loader_v2 is not None:
            valid_loader_funcs = (cls.weight_loader, loader_v2)
    if getattr(loader, "__self__", None) is not module or getattr(loader, "__func__", None) not in valid_loader_funcs:
        return None
    if embedding and (getattr(param, "packed_dim", None) is not None or getattr(param, "output_dim", None) != 0):
        return None
    return cls.__name__


def _target_region(
    name: str,
    param: torch.nn.Parameter,
    module,
    kind: str,
    shard: str | int | slice | None,
    hf: str,
    spec: dict,
    *,
    valid_tp_pairs: set[tuple[int, int]] | None = None,
) -> dict | None:
    shape = tuple(param.shape)
    source_shape = tuple(spec["shape"])
    if kind == "ColumnParallelBatchedLinear":
        tp_rank, tp_size = _tp_pair(module)
        if (
            len(shape) != 3
            or len(source_shape) != 2
            or spec["dtype"] != str(param.dtype)
            or type(shard) is not int
            or not (0 <= shard < shape[0])
            or type(tp_rank) is not int
            or type(tp_size) is not int
            or not (0 <= tp_rank < tp_size)
        ):
            return None
        rows, width = shape[1], shape[2]
        if rows <= 0 or width <= 0 or source_shape != (rows * tp_size, width):
            return None
        return dict(
            hf=hf,
            param=name,
            global_shape=[source_shape[0], width],
            offset=[tp_rank * rows, 0],
            shape=[rows, width],
            storage_offset=shard * rows * width,
            stride=width,
            dtype=spec["dtype"],
        )
    if (
        len(shape) == 0
        or len(source_shape) == 0
        or spec["dtype"] != str(param.dtype)
        or len(source_shape) != len(shape)
    ):
        return None
    target_rows, width = _matrix(shape)
    source_rows, source_width = _matrix(source_shape)
    if kind != "RowParallelLinear" and width != source_width:
        return None
    tp_rank, tp_size = (0, 1) if kind in ("ReplicatedCopy", "ReplicatedLinear") else _tp_pair(module)
    is_fp8_scale = param is getattr(module, "weight_scale_inv", None)
    fp8_bs = _fp8_block_size(getattr(module, "quant_method", None)) if is_fp8_scale else None
    if is_fp8_scale and fp8_bs is None:
        return None
    start, rows, source_start = 0, target_rows, 0
    if kind == "ReplicatedLinear" and isinstance(shard, slice):
        raw_start, raw_stop, raw_step = shard.start, shard.stop, shard.step
        row_div = fp8_bs[0] if fp8_bs is not None else 1
        if (
            len(shape) != 2
            or raw_step not in (None, 1)
            or type(raw_start) is not int
            or type(raw_stop) is not int
            or raw_start < 0
            or raw_stop <= raw_start
            or raw_start % row_div != 0
            or raw_stop % row_div != 0
        ):
            return None
        start = raw_start // row_div
        rows = (raw_stop - raw_start) // row_div
        if source_rows != rows or start + rows > target_rows:
            return None
        global_shape = [rows, width]
        offset, region_shape = [0, 0], [rows, width]
    elif kind in ("ReplicatedCopy", "ReplicatedLinear"):
        if shard is not None or shape != source_shape:
            return None
        global_shape = [target_rows, width]
        offset, region_shape = [0, 0], [target_rows, width]
    elif kind in ("VocabParallelEmbedding", "ParallelLMHead"):
        indices = module.shard_indices
        begin, end = indices.org_vocab_start_index, indices.org_vocab_end_index
        if (
            shard is not None
            or len(shape) != 2
            or source_rows != module.org_vocab_size
            or module.num_embeddings != module.org_vocab_size
            or end - begin != target_rows
            or source_rows != target_rows * tp_size
            or begin < 0
            or end > source_rows
            or begin % target_rows != 0
        ):
            return None
        derived_rank = begin // target_rows
        if tp_rank is not None and tp_rank != derived_rank:
            return None
        if valid_tp_pairs is not None and (derived_rank, tp_size) not in valid_tp_pairs:
            return None
        global_shape = [source_rows, source_width]
        offset, region_shape = [begin, 0], [target_rows, width]
    elif kind == "RowParallelLinear":
        if shard is not None or len(shape) != 2 or getattr(param, "input_dim", None) != 1:
            return None
        if fp8_bs is not None and tp_size > 1:
            in_part = getattr(module, "input_size_per_partition", None)
            if type(in_part) is int and in_part % fp8_bs[1] != 0:
                return None
        if source_rows != target_rows or source_width != width * tp_size:
            return None
        source_start = tp_rank * width
        global_shape = [source_rows, source_width]
        offset, region_shape = [0, source_start], [target_rows, width]
    else:
        if getattr(param, "output_dim", None) != 0:
            return None
        row_div = fp8_bs[0] if fp8_bs is not None else 1
        if kind == "QKVParallelLinear":
            if shard not in ("q", "k", "v") or len(shape) != 2:
                return None
            raw_sizes = tuple(
                getattr(module, key, None)
                for key in (
                    "q_proj_shard_size",
                    "kv_proj_shard_size",
                    "v_proj_shard_size",
                )
            )
            replicas = getattr(module, "num_kv_head_replicas", None)
            metadata = tuple(
                getattr(module, key, None)
                for key in (
                    "total_num_heads",
                    "total_num_kv_heads",
                    "head_size",
                    "v_head_size",
                )
            )
            if (
                any(type(size) is not int or size <= 0 or size % row_div != 0 for size in raw_sizes)
                or any(type(size) is not int or size <= 0 for size in metadata)
                or type(replicas) is not int
                or replicas <= 0
                or tp_size % replicas
                or _tp_pair(module, kv=True) != (tp_rank, tp_size)
            ):
                return None
            sizes = tuple(s // row_div for s in raw_sizes)
            if (
                target_rows != sum(sizes)
                or metadata[0] * metadata[2] != raw_sizes[0] * tp_size
                or metadata[1] * metadata[2] != raw_sizes[1] * (tp_size // replicas)
                or metadata[1] * metadata[3] != raw_sizes[2] * (tp_size // replicas)
            ):
                return None
            index = ("q", "k", "v").index(shard)
            rows, start = sizes[index], sum(sizes[:index])
            repeat = 1 if shard == "q" else replicas
            if source_rows != rows * (tp_size // repeat):
                return None
            source_start = (tp_rank // repeat) * rows
        elif kind == "ColumnParallelLinear":
            if shard is not None or source_rows != target_rows * tp_size:
                return None
            if fp8_bs is not None and tp_size > 1:
                out_part = getattr(module, "output_size_per_partition", None)
                if type(out_part) is int and out_part % fp8_bs[0] != 0:
                    return None
            source_start = tp_rank * target_rows
        elif kind == "MergedColumnParallelLinear":
            raw_sizes = getattr(module, "output_sizes", ())
            raw_partitions = getattr(module, "output_partition_sizes", ())
            if type(shard) is not int or shard < 0 or shard >= len(raw_sizes):
                return None
            if (
                len(raw_sizes) != len(raw_partitions)
                or any(type(s) is not int or s <= 0 or s % row_div != 0 for s in raw_sizes)
                or any(type(p) is not int or p <= 0 or p % row_div != 0 for p in raw_partitions)
            ):
                return None
            sizes = tuple(s // row_div for s in raw_sizes)
            partitions = tuple(p // row_div for p in raw_partitions)
            if source_rows != sizes[shard] or sizes[shard] != partitions[shard] * tp_size:
                return None
            rows = partitions[shard]
            start = sum(partitions[:shard])
            source_start = tp_rank * rows
        elif kind == "MergedColumnParallelRepeatedLinear":
            raw_parts, num_col = (
                getattr(module, "output_partition_sizes", ()),
                getattr(module, "num_column_parallel", None),
            )
            if (
                is_fp8_scale
                or len(shape) != 2
                or len(source_shape) != 2
                or type(shard) is not int
                or not (0 <= shard < len(raw_parts))
                or type(num_col) is not int
                or not (0 <= num_col <= len(raw_parts))
                or any(type(p) is not int or p <= 0 for p in raw_parts)
                or sum(raw_parts) != target_rows
            ):
                return None
            rows, start = raw_parts[shard], sum(raw_parts[:shard])
            if source_rows != (rows * tp_size if shard < num_col else rows):
                return None
            source_start = tp_rank * rows if shard < num_col else 0
        else:
            return None
        if rows <= 0 or start + rows > target_rows:
            return None
        global_shape = [source_rows, width]
        offset, region_shape = [source_start, 0], [rows, width]
    return dict(
        hf=hf,
        param=name,
        global_shape=global_shape,
        offset=offset,
        shape=region_shape,
        storage_offset=start * width,
        stride=width,
        dtype=spec["dtype"],
    )


def _target_regions(
    name: str,
    param: torch.nn.Parameter,
    module,
    kind: str,
    shard,
    hf: str,
    spec: dict,
    *,
    valid_tp_pairs: set[tuple[int, int]] | None = None,
) -> list[dict]:
    is_fp8_scale = param is getattr(module, "weight_scale_inv", None)
    fp8_bs = _fp8_block_size(getattr(module, "quant_method", None)) if is_fp8_scale else None
    row_div = fp8_bs[0] if fp8_bs is not None else 1
    if kind == "QKVParallelLinear" and shard is None:
        source_shape = tuple(spec["shape"])
        metadata = tuple(
            getattr(module, key, None) for key in ("total_num_heads", "total_num_kv_heads", "head_size", "v_head_size")
        )
        if len(source_shape) != 2 or any(type(v) is not int or v <= 0 for v in metadata):
            return []
        q_rows = metadata[0] * metadata[2]
        k_rows = metadata[1] * metadata[2]
        v_rows = metadata[1] * metadata[3]
        if any(r % row_div != 0 for r in (q_rows, k_rows, v_rows)):
            return []
        q_rows, k_rows, v_rows = q_rows // row_div, k_rows // row_div, v_rows // row_div
        if source_shape[0] != q_rows + k_rows + v_rows:
            return []
        result, start = [], 0
        for shard_id, shard_rows in (("q", q_rows), ("k", k_rows), ("v", v_rows)):
            part = dict(spec, shape=[shard_rows, source_shape[1]])
            region = _target_region(name, param, module, kind, shard_id, hf, part, valid_tp_pairs=valid_tp_pairs)
            if region is None:
                return []
            region["global_shape"][0] = source_shape[0]
            region["offset"][0] += start
            result.append(region)
            start += shard_rows
        return result
    if type(shard) is not tuple:
        region = _target_region(name, param, module, kind, shard, hf, spec, valid_tp_pairs=valid_tp_pairs)
        return [region] if region is not None else []
    if kind == "QKVParallelLinear":
        if not shard or len(set(shard)) != len(shard) or any(s not in ("q", "k", "v") for s in shard):
            return []
        result = []
        for shard_id in shard:
            region = _target_region(name, param, module, kind, shard_id, hf, spec, valid_tp_pairs=valid_tp_pairs)
            if region is None:
                return []
            result.append(region)
        return result
    raw_sizes = getattr(module, "output_sizes", ())
    if (
        kind != "MergedColumnParallelLinear"
        or not shard
        or len(set(shard)) != len(shard)
        or any(type(index) is not int or not 0 <= index < len(raw_sizes) for index in shard)
        or any(type(s) is not int or s <= 0 or s % row_div != 0 for s in raw_sizes)
    ):
        return []
    sizes = tuple(s // row_div for s in raw_sizes)
    if sum(sizes[index] for index in shard) != spec["shape"][0]:
        return []
    result, start = [], 0
    for index in shard:
        part = dict(spec, shape=[sizes[index], *spec["shape"][1:]])
        region = _target_region(name, param, module, kind, index, hf, part, valid_tp_pairs=valid_tp_pairs)
        if region is None:
            return []
        region["global_shape"][0] = spec["shape"][0]
        region["offset"][0] += start
        result.append(region)
        start += sizes[index]
    return result
