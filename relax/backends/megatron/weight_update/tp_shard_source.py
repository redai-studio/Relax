# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bridge-qualified ordinary TP views for Dense and MoE models.

Only layout-preserving local views qualify. Model-specific numerical or packed
conversions keep the native exporter; the receiver qualifies its own loader.
"""

import re
from math import prod

import torch


_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _gemma4_is_sliding_layer(config, layer_index: int) -> bool | None:
    """Match Megatron-Bridge's Gemma-4 sliding vs full-attention layer rule.

    Returns ``None`` if neither Dense (``window_size`` /
    ``window_attn_skip_freq``) nor MoE (``interleaved_attn_pattern``) layer
    pattern metadata is present.
    """
    layer_number = layer_index + 1
    pattern = getattr(config, "interleaved_attn_pattern", None)
    if pattern:
        if isinstance(pattern[0], str):
            if layer_index < len(pattern):
                return pattern[layer_index] == "sliding_attention"
            return None
        local_count = int(pattern[0])
        full_count = int(pattern[1])
        cycle = local_count + full_count
        if cycle > 0:
            return layer_index % cycle < local_count
        return None
    if not getattr(config, "window_size", None):
        return None
    skip_freq = getattr(config, "window_attn_skip_freq", None)
    if skip_freq is None:
        return True
    if isinstance(skip_freq, int) and skip_freq > 0:
        return layer_number % skip_freq != 0
    if isinstance(skip_freq, (list, tuple)) and layer_index < len(skip_freq):
        layer_type = skip_freq[layer_index]
        if isinstance(layer_type, str):
            return layer_type == "sliding_attention"
        return bool(layer_type)
    return None


def gemma4_omits_v_proj(mapping, megatron_module) -> bool | None:
    """Return whether a Gemma-4 QKV mapping omits ``v_proj``
    (``attention_k_eq_v`` on a non-sliding layer), ``False`` when V is
    independent or not Gemma-4 QKV, or ``None`` if Gemma-4 ``attention_k_eq_v``
    is enabled but the layer type cannot be resolved."""
    if type(mapping).__name__ not in ("_Gemma4QKVMapping", "_Gemma4DenseQKVMapping"):
        return False
    config = mapping._get_config(megatron_module)
    if not getattr(config, "attention_k_eq_v", False):
        return False
    names = getattr(mapping, "hf_param", None)
    if not isinstance(names, dict) or not isinstance(names.get("q"), str):
        return None
    match = _LAYER_INDEX_RE.search(names["q"])
    if match is None:
        return None
    is_sliding = _gemma4_is_sliding_layer(config, int(match.group(1)))
    if is_sliding is None:
        return None
    return not is_sliding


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
    is_gemma4_qkv = type(mapping).__name__ in ("_Gemma4QKVMapping", "_Gemma4DenseQKVMapping")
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
    omit_v = False
    if is_gemma4_qkv:
        if gate or getattr(config, "head_wise_attn_gate", False):
            raise NotImplementedError("Gemma-4 gated QKV is not supported for direct sync")
        if not isinstance(names, dict) or not isinstance(names.get("q"), str):
            raise NotImplementedError("Gemma-4 QKV requires dict hf_param with 'q' entry")
        match = _LAYER_INDEX_RE.search(names["q"])
        if match is None:
            raise NotImplementedError("Gemma-4 QKV requires layer index in hf_param['q']")
        layer_index = int(match.group(1))
        num_kv_shared = getattr(config, "num_kv_shared_layers", 0) or 0
        if num_kv_shared > 0:
            num_layers = getattr(config, "num_layers", 0) or 0
            if num_layers <= 0 or layer_index >= num_layers - num_kv_shared:
                raise NotImplementedError("Gemma-4 kv_shared QKV layers stay on native fallback")
        if getattr(config, "attention_k_eq_v", False):
            omit_flag = gemma4_omits_v_proj(mapping, task.megatron_module)
            if omit_flag is None:
                raise NotImplementedError("Gemma-4 attention_k_eq_v requires resolvable sliding/full layer type")
            omit_v = omit_flag
    elif not is_exact_qkv:
        raw_v_dim = getattr(config, "v_head_dim", None)
        if (
            type(raw_v_dim) is not int
            or raw_v_dim <= 0
            or raw_v_dim == dimensions[3]
            or gate
            or getattr(config, "head_wise_attn_gate", False)
        ):
            raise NotImplementedError("Unsupported QKVMapping subclass layout")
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
    v_dim = qk_dim if (is_exact_qkv or is_gemma4_qkv) else raw_v_dim
    full_rows = ((1 + gate) * heads + groups) * qk_dim + groups * v_dim
    if heads % groups or parameter.shape[1] != hidden or parameter.shape[0] * tp_size != full_rows:
        raise NotImplementedError("QKV storage differs from native continuous TP chunks")
    per_group = heads // groups
    group_rows = ((1 + gate) * per_group + 1) * qk_dim + v_dim
    lower, upper = tp_rank * parameter.shape[0], (tp_rank + 1) * parameter.shape[0]
    active_group = sorted(v for k, v in names.items() if not (omit_v and k == "v"))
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
                    group=active_group,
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
        if not omit_v:
            add("v", start + ((1 + gate) * per_group + 1) * qk_dim, group * v_dim, v_dim)
    return result


def _concat_qkv_regions(name: str, parameter: torch.Tensor, task, tp_rank: int, tp_size: int) -> list[dict] | None:
    """Express Megatron's interleaved ``ConcatenatedQKVMapping`` (e.g. Vision
    Attention QKV) as canonical ``[Q; K; V]`` matrix rectangles."""
    mapping = task.mapping
    if type(mapping).__name__ != "ConcatenatedQKVMapping":
        return None
    from megatron.bridge.models.conversion import param_mapping as bridge

    concat_cls = getattr(bridge, "ConcatenatedQKVMapping", None)
    if concat_cls is None or type(mapping) is not concat_cls:
        return None
    if parameter.ndim != 2:
        raise NotImplementedError("Concatenated QKV requires 2D weight tensor")
    config = mapping._get_config(task.megatron_module)
    hidden = getattr(config, "hidden_size", None)
    heads = getattr(config, "num_attention_heads", None)
    raw_groups = getattr(config, "num_query_groups", None)
    groups = heads if raw_groups is None else raw_groups
    raw_head_dim = getattr(config, "kv_channels", None)
    head_dim = (
        raw_head_dim
        if raw_head_dim is not None
        else (
            hidden // heads
            if type(hidden) is int and type(heads) is int and heads > 0 and hidden % heads == 0
            else None
        )
    )
    hf_name = mapping.hf_param
    if (
        type(parameter) not in (torch.Tensor, torch.nn.Parameter)
        or bridge._module_uses_fsdp(task.megatron_module)
        or getattr(config, "attention_output_gate", False)
        or getattr(config, "head_wise_attn_gate", False)
        or any(type(size) is not int or size <= 0 for size in (hidden, heads, groups, head_dim))
        or type(tp_size) is not int
        or tp_size < 1
        or type(tp_rank) is not int
        or not 0 <= tp_rank < tp_size
        or getattr(parameter, "partition_dim", None) != 0
        or getattr(parameter, "partition_stride", 1) != 1
        or not isinstance(hf_name, str)
        or not hf_name
        or heads % groups
    ):
        raise NotImplementedError("Concatenated QKV requires complete plain head-partitioned storage")
    q_rows = heads * head_dim
    kv_rows = groups * head_dim
    full_rows = q_rows + 2 * kv_rows
    if parameter.shape[1] != hidden or parameter.shape[0] * tp_size != full_rows:
        raise NotImplementedError("Concatenated QKV storage differs from native continuous TP chunks")
    per_group = heads // groups
    group_rows = (per_group + 2) * head_dim
    lower, upper = tp_rank * parameter.shape[0], (tp_rank + 1) * parameter.shape[0]
    result = []

    def add(packed: int, canonical: int, span: int) -> None:
        begin, end = max(lower, packed), min(upper, packed + span)
        if begin < end:
            result.append(
                dict(
                    hf=hf_name,
                    source=name,
                    global_shape=[full_rows, hidden],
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
        add(start, group * per_group * head_dim, per_group * head_dim)
        add(start + per_group * head_dim, q_rows + group * head_dim, head_dim)
        add(start + (per_group + 1) * head_dim, q_rows + kv_rows + group * head_dim, head_dim)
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
    concat_qkv = _concat_qkv_regions(name, parameter, task, tp_rank, tp_size)
    if concat_qkv is not None:
        return concat_qkv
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
