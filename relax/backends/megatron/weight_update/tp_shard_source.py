# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bridge-qualified ordinary TP views for Dense and MoE models.

Only layout-preserving local views qualify. Model-specific numerical or packed
conversions keep the native exporter; the receiver qualifies its own loader.
"""

from math import prod

import torch


def _gdn_regions(name: str, parameter: torch.Tensor, task, tp_rank: int, tp_size: int) -> list[dict] | None:
    if type(task.mapping).__name__ != "GDNLinearMappingSeparate":
        return None
    from megatron.bridge.models.conversion import param_mapping as bridge

    mapping = task.mapping
    if type(mapping) is not getattr(bridge, "GDNLinearMappingSeparate", None):
        return None
    config = mapping._get_config(task.megatron_module)
    dimensions = tuple(
        getattr(config, field, None)
        for field in (
            "hidden_size",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_num_key_heads",
            "linear_num_value_heads",
        )
    )
    names = mapping.hf_param
    if (
        type(parameter) not in (torch.Tensor, torch.nn.Parameter)
        or bridge._module_uses_fsdp(task.megatron_module)
        or any(type(size) is not int or size <= 0 for size in dimensions)
        or type(tp_size) is not int
        or tp_size < 1
        or type(tp_rank) is not int
        or not 0 <= tp_rank < tp_size
        or parameter.ndim != 2
        or getattr(parameter, "partition_dim", None) != 0
        or dimensions[3] % tp_size
        or dimensions[4] % tp_size
        or not isinstance(names, dict)
        or set(names) != {"qkv", "z", "b", "a"}
        or any(not isinstance(value, str) or not value for value in names.values())
        or len(set(names.values())) != 4
    ):
        raise NotImplementedError("GDN requires complete unquantized head-partitioned rows")
    hidden, key_dim, value_dim, key_heads, value_heads = dimensions
    q, v, n = key_dim * key_heads, value_dim * value_heads, value_heads
    sizes = (q, q, v, v, n, n)
    if tuple(parameter.shape) != (sum(sizes) // tp_size, hidden):
        raise NotImplementedError("GDN input storage differs from the native component layout")
    result, storage_offset_elements = [], 0
    for key, rows, full_rows, global_row_start in zip(
        ("qkv", "qkv", "qkv", "z", "b", "a"),
        sizes,
        (2 * q + v, 2 * q + v, 2 * q + v, v, n, n),
        (0, q, 2 * q, 0, 0, 0),
        strict=True,
    ):
        local_rows = rows // tp_size
        result.append(
            dict(
                hf=names[key],
                source=name,
                global_shape=[full_rows, hidden],
                offset=[global_row_start + tp_rank * local_rows, 0],
                shape=[local_rows, hidden],
                storage_offset=storage_offset_elements,
                stride=hidden,
                dtype=str(parameter.dtype),
                itemsize=parameter.element_size(),
            )
        )
        storage_offset_elements += local_rows * hidden
    return result


def _qkv_regions(name: str, parameter: torch.Tensor, task, tp_rank: int, tp_size: int) -> list[dict] | None:
    mapping = task.mapping
    if not any(base.__name__ == "QKVMapping" for base in type(mapping).__mro__):
        return None
    from megatron.bridge.models.conversion import param_mapping as bridge

    qkv_cls = getattr(bridge, "QKVMapping", None)
    if qkv_cls is None or not isinstance(mapping, qkv_cls):
        return None
    is_exact_qkv = type(mapping) is qkv_cls
    config = mapping._get_config(task.megatron_module)
    dimensions = tuple(
        getattr(config, field, None)
        for field in (
            "hidden_size",
            "num_attention_heads",
            "num_query_groups",
            "kv_channels",
        )
    )
    names = mapping.hf_param
    gate = getattr(config, "attention_output_gate", False)
    if not is_exact_qkv:
        raw_v_dim = getattr(config, "v_head_dim", None)
        if (
            type(raw_v_dim) is not int
            or raw_v_dim <= 0
            or raw_v_dim == dimensions[3]
            or gate
            or getattr(config, "head_wise_attn_gate", False)
        ):
            return None
    if (
        type(parameter) not in (torch.Tensor, torch.nn.Parameter)
        or bridge._module_uses_fsdp(task.megatron_module)
        or any(type(size) is not int or size <= 0 for size in dimensions)
        or type(gate) is not bool
        or type(tp_size) is not int
        or tp_size < 1
        or type(tp_rank) is not int
        or not 0 <= tp_rank < tp_size
        or parameter.ndim != 2
        or getattr(parameter, "partition_dim", None) != 0
        or getattr(parameter, "partition_stride", 1) != 1
        or not isinstance(names, dict)
        or set(names) != {"q", "k", "v"}
        or any(not isinstance(value, str) or not value for value in names.values())
        or len(set(names.values())) != 3
    ):
        raise NotImplementedError("QKV requires complete plain head-partitioned storage")
    hidden, heads, groups, qk_dim = dimensions
    v_dim = qk_dim if is_exact_qkv else raw_v_dim
    full_rows = ((1 + gate) * heads + groups) * qk_dim + groups * v_dim
    if heads % groups or parameter.shape[1] != hidden or parameter.shape[0] * tp_size != full_rows:
        raise NotImplementedError("QKV storage differs from native continuous TP chunks")
    per_group = heads // groups
    group_rows = ((1 + gate) * per_group + 1) * qk_dim + v_dim
    lower, upper = tp_rank * parameter.shape[0], (tp_rank + 1) * parameter.shape[0]
    result = []

    def add(key: str, packed: int, canonical: int, span: int) -> None:
        begin, end = max(lower, packed), min(upper, packed + span)
        if begin < end:
            if key == "q":
                global_rows = (1 + gate) * heads * qk_dim
            elif key == "k":
                global_rows = groups * qk_dim
            else:
                global_rows = groups * v_dim
            result.append(
                dict(
                    hf=names[key],
                    source=name,
                    group=sorted(names.values()),
                    global_shape=[global_rows, hidden],
                    offset=[canonical + begin - packed, 0],
                    shape=[end - begin, hidden],
                    storage_offset=(begin - lower) * hidden,
                    stride=hidden,
                    dtype=str(parameter.dtype),
                    itemsize=parameter.element_size(),
                )
            )

    for group in range(groups):
        start = group * group_rows
        if gate:
            for head in range(per_group):
                canonical = (group * per_group + head) * 2 * qk_dim
                add("q", start + head * qk_dim, canonical, qk_dim)
                add("q", start + (per_group + head) * qk_dim, canonical + qk_dim, qk_dim)
        else:
            add("q", start, group * per_group * qk_dim, per_group * qk_dim)
        add("k", start + (1 + gate) * per_group * qk_dim, group * qk_dim, qk_dim)
        add("v", start + ((1 + gate) * per_group + 1) * qk_dim, group * v_dim, v_dim)
    return result


def local_tp_regions(name: str, parameter: torch.Tensor, task, tp_rank: int, tp_size: int) -> list[dict]:
    """Express actual Bridge local views in canonical matrix coordinates."""
    mapping = task.mapping
    if (
        parameter.dtype != torch.bfloat16
        or parameter.ndim < 1
        or not parameter.is_contiguous()
        or getattr(mapping, "is_expert", False)
        or getattr(mapping, "is_adapter", False)
        or getattr(mapping, "tp_size", None) != tp_size
        or getattr(mapping, "tp_rank", None) != tp_rank
        or not hasattr(mapping, "local_hf_params")
    ):
        raise NotImplementedError("ordinary TP requires BF16 layout-preserving Bridge views")
    gdn = _gdn_regions(name, parameter, task, tp_rank, tp_size)
    if gdn is not None:
        return gdn
    qkv = _qkv_regions(name, parameter, task, tp_rank, tp_size)
    if qkv is not None:
        return qkv
    views = mapping.local_hf_params(
        parameter, global_param_name=task.global_param_name, megatron_module=task.megatron_module
    )
    if not views:
        raise NotImplementedError("Bridge has no local ordinary TP view contract")
    result = []
    for view in views:
        tensor = view.weight
        axis = view.shard_dim
        shape, full = tuple(tensor.shape), tuple(view.global_weight_shape)
        expected = list(shape)
        replicated = tp_size == 1 and view.shard_group == "replicated" and axis is None
        if replicated:
            axis = 0
        if type(axis) is not int or not -len(shape) <= axis < len(shape):
            raise NotImplementedError("Bridge view is replicated or lacks a shard axis")
        axis %= len(shape)
        expected[axis] *= tp_size
        if (
            (view.shard_group != "tp" and not replicated)
            or tuple(expected) != full
            or tensor.dtype != parameter.dtype
            or tensor.device != parameter.device
            or not tensor.is_contiguous()
            or tensor.untyped_storage().data_ptr() != parameter.untyped_storage().data_ptr()
            or tensor.storage_offset() < parameter.storage_offset()
            or tensor.storage_offset() + tensor.numel() > parameter.storage_offset() + parameter.numel()
        ):
            raise NotImplementedError("Bridge local TP view does not preserve complete source storage")
        if axis not in (0, len(shape) - 1) or axis != 0 and len(shape) != 2:
            raise NotImplementedError("TP shard cannot be represented as a matrix rectangle")
        rows, columns = shape[0], prod(shape[1:])
        result.append(
            dict(
                hf=view.name,
                source=name,
                global_shape=[full[0], prod(full[1:])],
                offset=[tp_rank * rows, 0] if axis == 0 else [0, tp_rank * columns],
                shape=[rows, columns],
                storage_offset=tensor.storage_offset() - parameter.storage_offset(),
                stride=columns,
                dtype=str(tensor.dtype),
                itemsize=tensor.element_size(),
            )
        )
    return result
