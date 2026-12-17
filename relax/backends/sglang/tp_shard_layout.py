# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Describe direct shard copies into SGLang's native loading buffers."""

from math import prod

import torch

from .tp_shard_adapters import full_copy_module, packed_copy_loader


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


def _linear_module(
    module,
    param: torch.nn.Parameter,
    tp_rank: int,
    *,
    valid_tp_pairs: set[tuple[int, int]] | None = None,
    require_cuda: bool = False,
) -> str | None:
    if (
        type(param) is not torch.nn.Parameter
        or (require_cuda and param.device.type != "cuda")
        or param.dtype != torch.bfloat16
        or not param.is_contiguous()
        or any(
            getattr(param, flag, False)
            for flag in ("is_gguf_weight", "is_metadata", "use_bitsandbytes_4bit", "needs_scalar_to_array")
        )
    ):
        return None
    if full_copy_module(module, param):
        return "ReplicatedCopy"
    cls = type(module)
    embedding = cls.__module__ == "sglang.srt.layers.vocab_parallel_embedding" and cls.__name__ in (
        "VocabParallelEmbedding",
        "ParallelLMHead",
    )
    mod_tp_rank, mod_tp_size = _tp_pair(module)
    if valid_tp_pairs is not None:
        valid_tp_sizes = {sz for _, sz in valid_tp_pairs}
        tp_mismatch = (
            mod_tp_size not in valid_tp_sizes if embedding else (mod_tp_rank, mod_tp_size) not in valid_tp_pairs
        )
    else:
        tp_mismatch = not embedding and mod_tp_rank != tp_rank
    if (
        not (
            embedding
            or cls.__module__ == "sglang.srt.layers.linear"
            and cls.__name__
            in ("ColumnParallelLinear", "RowParallelLinear", "MergedColumnParallelLinear", "QKVParallelLinear")
        )
        or tp_mismatch
        or type(mod_tp_size) is not int
        or mod_tp_size < 1
        or getattr(module, "use_presharded_weights", False)
        or type(getattr(module, "quant_method", None)).__name__
        != ("UnquantizedEmbeddingMethod" if embedding else "UnquantizedLinearMethod")
    ):
        return None
    loader = getattr(param, "weight_loader", None)
    if getattr(loader, "__self__", None) is not module:
        loader = packed_copy_loader(module, param)
    if getattr(loader, "__self__", None) is not module or getattr(loader, "__func__", None) is not cls.weight_loader:
        return None
    if embedding and (getattr(param, "packed_dim", None) is not None or getattr(param, "output_dim", None) != 0):
        return None
    return cls.__name__


def _target_region(
    name: str,
    param: torch.nn.Parameter,
    module,
    kind: str,
    shard: str | int | None,
    hf: str,
    spec: dict,
    *,
    valid_tp_pairs: set[tuple[int, int]] | None = None,
) -> dict | None:
    shape = tuple(param.shape)
    source_shape = tuple(spec["shape"])
    if spec["dtype"] != str(torch.bfloat16) or len(source_shape) != len(shape):
        return None
    target_rows, width = _matrix(shape)
    source_rows, source_width = _matrix(source_shape)
    if kind != "RowParallelLinear" and width != source_width:
        return None
    tp_rank, tp_size = _tp_pair(module)
    start, rows, source_start = 0, target_rows, 0
    if kind == "ReplicatedCopy":
        if shard is not None or len(shape) != 2 or shape != source_shape:
            return None
        global_shape = list(shape)
        offset, region_shape = [0, 0], list(shape)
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
        if source_rows != target_rows or source_width != width * tp_size:
            return None
        source_start = tp_rank * width
        global_shape = [source_rows, source_width]
        offset, region_shape = [0, source_start], [target_rows, width]
    else:
        if getattr(param, "output_dim", None) != 0:
            return None
        if kind == "QKVParallelLinear":
            if shard not in ("q", "k", "v") or len(shape) != 2:
                return None
            sizes = tuple(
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
                any(type(size) is not int or size <= 0 for size in (*sizes, *metadata))
                or type(replicas) is not int
                or replicas <= 0
                or tp_size % replicas
                or _tp_pair(module, kv=True) != (tp_rank, tp_size)
                or target_rows != sum(sizes)
                or metadata[0] * metadata[2] != sizes[0] * tp_size
                or metadata[1] * metadata[2] != sizes[1] * (tp_size // replicas)
                or metadata[1] * metadata[3] != sizes[2] * (tp_size // replicas)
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
            source_start = tp_rank * target_rows
        elif kind == "MergedColumnParallelLinear":
            sizes = getattr(module, "output_sizes", ())
            partitions = getattr(module, "output_partition_sizes", ())
            if type(shard) is not int or shard < 0 or shard >= len(sizes):
                return None
            if (
                len(sizes) != len(partitions)
                or source_rows != sizes[shard]
                or sizes[shard] != partitions[shard] * tp_size
            ):
                return None
            rows = partitions[shard]
            start = sum(partitions[:shard])
            source_start = tp_rank * rows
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
    sizes = getattr(module, "output_sizes", ())
    if (
        kind != "MergedColumnParallelLinear"
        or not shard
        or len(set(shard)) != len(shard)
        or any(type(index) is not int or not 0 <= index < len(sizes) for index in shard)
        or sum(sizes[index] for index in shard) != spec["shape"][0]
    ):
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
